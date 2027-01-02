# The record phase reads the selected neurons of every member. A source has shape
# (N,) or (N, B). Windows add time as the last axis. Streaming reducers keep only
# their statistic (TemporalReducers.jl). The default schedule records after reset.

# Source descriptors: what to read (type-stable; the field/projection is a type parameter)
struct StateSrc{V} end                      # state.state.<V> (a model statevar column)
struct SynSrc{P, V} end                     # syns[P].acc.<V> (accumulator var of projection P)
struct AccumSrc{V} end                      # integ.<V>       (:gtot / :itot)
struct SpikeSrc end                         # integ.spiked
struct ProbeSrc{F}                          # f(integ) → a vector
    f::F
end
@inline _read(::StateSrc{V}, integ) where {V} = getproperty(integ.state.state, V)   # StructArray column
@inline _syn_acc(s) = _transmission(s).acc
@inline _read(::SynSrc{P, V}, integ) where {P, V} = getproperty(_syn_acc(getfield(integ.syns, P)), V)   # accumulator array under `.acc`
@inline _read(::AccumSrc{:gtot}, integ) = integ.gtot
@inline _read(::AccumSrc{:itot}, integ) = integ.itot
@inline _read(::SpikeSrc, integ) = integ.spiked
@inline _read(s::ProbeSrc, integ) = s.f(integ)

# Preserve the member axes when selecting neurons or a time column.
@inline _lead(a) = ntuple(_ -> Colon(), ndims(a) - 1)
@inline _select(a, ::Colon) = a
@inline _select(a, idx) = @inbounds view(a, idx, _lead(a)...)
@inline _selected(m, integ) = _select(_read(m.src, integ), m.idx)

# All neurons of a block network, whose members lie one after another. An aggregate keeps one row for each member.
struct _Members
    ranges::Vector{UnitRange{Int}}
end
Adapt.adapt_structure(to, m::_Members) = m            # the host reads them
@inline _select(a, ::_Members) = a

const _DEFAULT_WINDOW = 1024

mutable struct WindowBuffer{W <: AbstractArray, H <: Array}
    const window::W      # staging on the network's architecture
    const store::H       # full result on the host
    filled::Int          # columns staged in the current window
    flushed::Int         # columns already copied to the store
    host::Union{Nothing, H}   # landing buffer for a device window, allocated on first flush
end
# Only the staging window moves. Both host arrays stay on the host.
Adapt.adapt_structure(to, wb::WindowBuffer) =
    WindowBuffer(adapt(to, wb.window), wb.store, wb.filled, wb.flushed, wb.host)

function WindowBuffer(arch, ::Type{T}, dims::Dims, ncols::Int) where {T}
    window = fill!(allocate(arch, T, dims..., min(ncols, _DEFAULT_WINDOW)), zero(T))
    return WindowBuffer(window, zeros(T, dims..., ncols), 0, 0, nothing)
end

@inline _timecol(wb::WindowBuffer) = @inbounds view(wb.window, _lead(wb.window)..., wb.filled + 1)
@inline _timerange(a, r) = @inbounds view(a, _lead(a)..., r)

# Copy a contiguous device window in bulk. Copying between views can fall back
# to scalar indexing on the device. Slice only after the transfer.
@inline _host_window(wb::WindowBuffer{<:Array}) = wb.window
function _host_window(wb::WindowBuffer)
    wb.host === nothing && (wb.host = similar(wb.store, size(wb.window)))
    return copyto!(wb.host, wb.window)
end
function flush!(wb::WindowBuffer)
    wb.filled == 0 && return wb
    dest = _timerange(wb.store, (wb.flushed + 1):(wb.flushed + wb.filled))
    copyto!(dest, _timerange(_host_window(wb), 1:wb.filled))
    wb.flushed += wb.filled
    wb.filled = 0
    return wb
end
@inline function _advance!(wb::WindowBuffer)
    wb.filled += 1
    wb.filled == size(wb.window)[end] && flush!(wb)
    return nothing
end

struct PerUnitMonitor{S, I, B <: WindowBuffer}
    src::S
    idx::I
    buf::B
    every::Int
    bin::Int
end
Adapt.@adapt_structure PerUnitMonitor

struct AggMonitor{S, I, B <: WindowBuffer, R, A}
    src::S
    idx::I
    buf::B
    every::Int
    bin::Int
    reducer::Val{R}
    acc::A               # device reduction scratch, one sum per member
end
Adapt.@adapt_structure AggMonitor

# The fused step can skip storing the accumulators unless a monitor reads them.
# A probe can read anything. Resolve this from the types alone (see _accum_sinks).
@inline _reads_accum(::Type{M}) where {M} = fieldtype(M, :src) <: Union{AccumSrc, ProbeSrc}
# The annotation is for runs with code coverage, where Julia does not fold it on its own, and a step would allocate.
Base.@assume_effects :foldable _any_reads_accum(::Type{NT}) where {NT <: NamedTuple} = any(_reads_accum, fieldtypes(NT))

const WindowMonitor = Union{PerUnitMonitor, AggMonitor}
# The remainder that a bin discards is still part of the run.
_step_limit(m::WindowMonitor, nsteps) = max(nsteps, size(m.buf.store)[end] * max(m.every, m.bin))

# Events sum over a bin. Signals average.
@inline _closebin!(w, ::SpikeSrc, bin) = nothing
@inline _closebin!(w, src, bin) = (w ./= bin; nothing)

# A spike raster holds events even when the count and aggregates carry derivatives.
@inline _samples(src, vals) = vals

@inline _finalize(::Val{:sum}, x, n) = x
# Multiplying by the reciprocal can change the last bit.
@inline _finalize(::Val{:mean}, x, n) = x / n

# Counting Boolean spikes in integers vectorizes. A trained spike carries
# derivatives, and Float16 keeps its original rounding at large counts.
_sum_zero(T, S) = zero(T)
_sum_zero(::Type{<:Union{Float32, Float64}}, ::Type{Bool}) = 0

# The order of a floating-point sum decides its last bits. `@simd` leaves the order to the compiler, which chooses by the
# processor and by the shape of `vals`. So fill 32 lanes in turn, and add those: this gives the same bits everywhere.
@inline _add_to_lanes(lanes::NTuple{W}, vals, i, b) where {W} = ntuple(k -> (@inbounds lanes[k] + vals[i + k, b]), Val(W))
function _sum_column(z, vals, b)
    n = size(vals, 1)
    full = n - n % 32
    lanes = ntuple(_ -> z, Val(32))
    for i in 0:32:(full - 1)
        lanes = _add_to_lanes(lanes, vals, i, b)
    end
    total = foldl(+, lanes)
    for i in (full + 1):n
        total += @inbounds vals[i, b]
    end
    return total
end
function _sum_column(total::Integer, vals, b)       # in any order
    @inbounds @simd for i in axes(vals, 1)
        total += vals[i, b]
    end
    return total
end

# A vector has one implicit column. Reading through the selection directly avoids copying the indices of a view.
function _aggregate!(w, ::Array, reducer, vals, add)
    T = eltype(w)
    for b in axes(vals, 2)
        total = T(_sum_column(_sum_zero(T, eltype(vals)), vals, b))
        v = _finalize(reducer, total, size(vals, 1))
        @inbounds w[b] = add ? w[b] + v : v
    end
    return nothing
end

# The device's tree reduction runs in parallel over neurons. One thread per
# member would walk the whole population serially (7.9 s vs 0.10 s at 50k
# neurons and 32 members on an L40S). Always initialize separate scratch:
# sum!(slot; init = false) would add the open bin once per block. The reduction
# and the broadcast into the window queue on the same stream, with no host
# transfer until the flush.
function _aggregate!(w, acc, reducer, vals, add)
    sum!(acc, vals)
    totals = Base.broadcasted(_finalize, Ref(reducer), vec(acc), eltype(w)(size(vals, 1)))
    return _store!(w, totals, add)
end

@inline function _store!(w, vals, add)
    add ? (w .+= vals) : (w .= vals)
    return nothing
end
@inline _stage!(w, m::PerUnitMonitor, vals, add) = _store!(w, _samples(m.src, vals), add)
@inline _stage!(w, m::AggMonitor, vals, add) = _aggregate!(w, m.acc, m.reducer, vals, add)
function _stage!(w, m::AggMonitor{<:Any, _Members}, vals, add)
    ranges = m.idx.ranges
    n = length(first(ranges))
    if !(m.acc isa Array) && all(r -> length(r) == n, ranges)        # one reduction on the device for all members
        return _aggregate!(w, m.acc, m.reducer, reshape(vals, n, length(ranges)), add)
    end
    for (b, r) in enumerate(ranges)
        acc = m.acc isa Array ? m.acc : view(m.acc, b:b)
        _aggregate!(view(w, b:b), acc, m.reducer, view(vals, r), add)
    end
    return nothing
end

# A stride samples step zero and every kth step after it. A bin takes every
# step, overwriting the column at its start and closing it on its last step.
@inline function record!(m::WindowMonitor, integ)
    buf = m.buf
    buf.flushed + buf.filled < size(buf.store)[end] || return nothing
    m.every > 1 && integ.n % m.every != 0 && return nothing
    w = _timecol(buf)
    r = m.bin > 1 ? integ.n % m.bin : 0
    _stage!(w, m, _selected(m, integ), r != 0)
    if r == m.bin - 1
        m.bin > 1 && _closebin!(w, m.src, m.bin)
        _advance!(buf)
    end
    return nothing
end

# Walk the values tuple. Taking tails of a NamedTuple can allocate.
@inline _record_all!(ms::NamedTuple, integ) = _foreach_tuple!(record!, values(ms), integ)
@inline _finalize_all!(ms::NamedTuple) = _foreach_tuple!(_finalize!, values(ms))
@inline _finalize!(m::WindowMonitor) = flush!(m.buf)

# Specs (user-facing) → materialised at `init` into runtime monitors

# Time-axis reduction, mirroring the unit axis: `every =` selects steps as `of =` selects units,
# `bin =` reduces them as `Aggregate` does. They are alternatives, never combined. Striding an event
# record is refused outright: it thins spikes rather than coarse-graining them, and binning costs the
# same while keeping `sum(record) == sum(spike_count)`.
function _check_reduction(
        every::Int, bin::Int, isevent::Bool, what::AbstractString,
        advice = "Use `bin = $every` instead: same memory, every spike counted."
    )
    (every ≥ 1 && bin ≥ 1) || throw(ArgumentError("$what: `every` and `bin` must be ≥ 1"))
    (every > 1 && bin > 1) && throw(
        ArgumentError(
            "$what: pass `every` (keep one step in k) OR `bin` (reduce each window of k steps), not both"
        )
    )
    (isevent && every > 1) && throw(
        ArgumentError(
            "$what: `every = $every` would stride a spike record, keeping the spike bit at one step in " *
                "$every and discarding roughly $(round(100 * (1 - 1 / every); digits = 1))% of the spikes. $advice"
        )
    )
    return nothing
end
# The inner spec must be a per-unit source to reduce over. `Probe` carries `every`/`bin` too, so a
# stride check alone admitted it, and it then died on `inner.of` inside `_materialize`.
function _check_inner(inner, what)
    inner isa Union{Trace, Spikes} || throw(
        ArgumentError(
            "$what takes a `Trace` or `Spikes` as its inner spec; got $(nameof(typeof(inner))). " *
                "A `Probe` reduces for itself: return the scalar you want from its `f`."
        )
    )
    (inner.every == 1 && inner.bin == 1) || throw(
        ArgumentError(
            "$what: set `every`/`bin` on the $what, not on its inner spec (the inner one is ignored)"
        )
    )
    return nothing
end

"""
    Trace(var; of=:all, projection=nothing, every=1, bin=1)

Record the per-unit values of a state variable (`:V`, `:refrac`, …), a synaptic variable
(`:Isyn`/`:g` with `projection=i`), or an accumulator (`:gtot`/`:itot`), for the units selected by `of`: `:all`,
the name of a subpopulation, or a vector of indices in `1:N`. The result has shape `(units, time)`
or `(units, members, time)` in a batch.

`every = k` keeps one step in `k` (a stride: no filtering, so everything above the new Nyquist
folds into the band). `bin = k` instead averages each window of `k` steps, which is a box filter
and the better choice whenever the record will be spectrally analysed. The two are exclusive.
"""
struct Trace
    var::Symbol
    of::Any
    projection::Union{Nothing, Int}
    every::Int
    bin::Int
end
function Trace(var::Symbol; of = :all, projection = nothing, every::Integer = 1, bin::Integer = 1)
    _check_reduction(Int(every), Int(bin), false, "Trace(:$var)")
    return Trace(var, of, projection, Int(every), Int(bin))
end

"""
    Spikes(; of=:all, bin=1)

Record spikes for the selected units as a `Neuron × Time` boolean raster at `bin = 1`, or per-window
spike counts (`UInt16`, or `UInt32` from `bin = 65536`) when `bin > 1`, each column summing `bin` steps.
As for [`Trace`](@ref), a batch inserts the member axis before time.

`every > 1` is refused here; see `bin`. A `bin > 1` discards spike times within a window,
so [`raster`](@ref) and the statistics built on it require an unbinned recording.
"""
struct Spikes
    of::Any
    every::Int
    bin::Int
end
function Spikes(; of = :all, every::Integer = 1, bin::Integer = 1)
    _check_reduction(Int(every), Int(bin), true, "Spikes")
    return Spikes(of, Int(every), Int(bin))
end

"""
    Aggregate(inner, reducer; every=1, bin=1)

Reduce an inner [`Trace`](@ref)/[`Spikes`](@ref) over its selected units to one scalar per member and step.
The result has one row per member in every mode of a batch, including one row for a single run. On the CPU a
member sums in the same order as its own run. A GPU can round a floating-point sum differently.
`reducer` is `sum` (or `:sum`) or `:mean`: e.g. `Aggregate(Spikes(), sum)` is the population
spike count per step; `Aggregate(Trace(:V), :mean)` the population mean V. Arbitrary reductions go
through [`Probe`](@ref).

`bin = k` additionally reduces over time: spikes are summed over the window (so the column is the
population count in the bin, losing nothing), other sources are averaged. `every = k` strides
instead, and is refused over a spike source.
"""
struct Aggregate{S}
    inner::S
    reducer::Symbol
    every::Int
    bin::Int
end
function Aggregate(inner, reducer; every::Integer = 1, bin::Integer = 1)
    _check_reduction(Int(every), Int(bin), inner isa Spikes, "Aggregate")
    _check_inner(inner, "Aggregate")
    return Aggregate(inner, _reducer_sym(reducer), Int(every), Int(bin))
end
_reducer_sym(s::Symbol) = s in (:sum, :mean) ? s : throw(
        ArgumentError(
            "Aggregate reducer must be :sum or :mean (or the function `sum`); got :$s. " *
            "Arbitrary reductions go through `Probe`."
        )
    )
_reducer_sym(::typeof(sum)) = :sum
_reducer_sym(f) = throw(
    ArgumentError("Aggregate reducer must be :sum, :mean or the function `sum`; got $f. Use `Probe` for anything else.")
)

"""
    Probe(f; n, every=1, bin=1)

Record a derived quantity in a single run. A batch with `batch = B` refuses `Probe`.
`f(integrator)` must return a length-`n` vector each step
(must be GPU-kernel-safe, i.e. broadcast/reduction, no scalar indexing, when run on a device).
`bin = k` averages each window of `k` steps; `every = k` calls `f` once every `k` steps, so an `f` that reads
`spiked` then sees the spikes of those steps alone.
"""
struct Probe{F}
    f::F
    n::Int
    every::Int
    bin::Int
end
function Probe(f; n::Integer, every::Integer = 1, bin::Integer = 1)
    _check_reduction(Int(every), Int(bin), false, "Probe")
    return Probe(f, Int(n), Int(every), Int(bin))
end

_resolve_idx(arch, of::AbstractVector{<:Integer}) = on_architecture(arch, collect(Int, of))
_resolve_idx(arch, of::AbstractVector{Bool}) =        # read as indices, every `true` would be neuron 1
    throw(ArgumentError("a monitor's `of` takes neuron indices, not a mask: use `findall(mask)`"))

# Propagate literal selectors and specs through init so it infers the monitor types.
_resolve_of(arch, of::Colon, subpops) = Colon()
_resolve_of(arch, of::_Members, subpops) = of
_resolve_of(arch, of::AbstractVector{<:Integer}, subpops) = _resolve_idx(arch, of)
Base.@constprop :aggressive function _resolve_of(arch, of::Symbol, subpops)
    of === :all && return Colon()                                     # full-N fast path (no index vector)
    haskey(subpops, of) && return _resolve_idx(arch, subpops[of])
    avail = join(keys(subpops), ", ")
    throw(ArgumentError("unknown subpopulation/selector :$of (available: $avail, or an index vector)"))
end
function _selection(of, dims, ctx)
    idx = _resolve_of(ctx.arch, of, ctx.subpops)
    idx isa Union{Colon, _Members} && return idx, first(dims)
    _check_indices(idx, first(dims), "the neurons that a monitor records (`of`)")
    return idx, length(idx)
end

# Columns of the store. A stride keeps `cld` (the first step is always recorded); a bin keeps only
# complete windows, so the trailing remainder is discarded, matching `coarsegrain`.
function _ncols(nsteps, spec)
    every, bin = spec.every, spec.bin
    bin > nsteps && throw(
        ArgumentError(
            "bin = $bin exceeds the run length ($nsteps steps): no complete window would close, so the record would be empty"
        )
    )
    return bin > 1 ? fld(nsteps, bin) : cld(nsteps, every)
end

# A trace of a projection names one of its accumulators. Checked at init: the read is first compiled at a sample.
_check_source(src, syns) = nothing
function _check_source(::SynSrc{P, V}, syns) where {P, V}
    P in 1:length(syns) || throw(
        ArgumentError("a monitor reads `$V` of projection $P, but the network has $(length(syns)) projection$(length(syns) == 1 ? "" : "s")")
    )
    names = keys(_syn_acc(syns[P]))
    V in names || throw(
        ArgumentError("projection $P has no `$V` to record: " * (isempty(names) ? "its synapse jumps the voltage" : "it has $(join(names, ", "))"))
    )
    return nothing
end
_srcof(var::Symbol) = var in (:gtot, :itot) ? AccumSrc{var}() : StateSrc{var}()
_srcof(t::Trace) = t.projection === nothing ? _srcof(t.var) : SynSrc{t.projection, t.var}()
_srcof(::Spikes) = SpikeSrc()

# A binned spike column holds at most one spike per step.
_sample_type(::Trace, T) = T
_sample_type(s::Spikes, T) = s.bin == 1 ? Bool : s.bin ≤ typemax(UInt16) ? UInt16 : UInt32

Base.@constprop :aggressive function _materialize(spec::Union{Trace, Spikes}, ::Type{T}, dims, ctx) where {T}
    idx, n = _selection(spec.of, dims, ctx)
    cols = _ncols(ctx.nsteps, spec)
    buf = WindowBuffer(ctx.arch, _sample_type(spec, T), (n, Base.tail(dims)...), cols)
    return PerUnitMonitor(_srcof(spec), idx, buf, spec.every, spec.bin)
end
Base.@constprop :aggressive function _materialize(spec::Aggregate, ::Type{T}, dims, ctx) where {T}
    idx, _ = _selection(spec.inner.of, dims, ctx)
    cols = _ncols(ctx.nsteps, spec)
    members = idx isa _Members ? length(idx.ranges) : ctx.members
    buf = WindowBuffer(ctx.arch, T, (members,), cols)
    acc = idx isa _Members ? allocate(ctx.arch, T, 1, members) : allocate(ctx.arch, T, 1, Base.tail(dims)...)
    return AggMonitor(_srcof(spec.inner), idx, buf, spec.every, spec.bin, Val(spec.reducer), acc)
end
function _materialize(spec::Probe, ::Type{T}, ::Dims{1}, ctx) where {T}
    buf = WindowBuffer(ctx.arch, T, (spec.n,), _ncols(ctx.nsteps, spec))
    return PerUnitMonitor(ProbeSrc(spec.f), Colon(), buf, spec.every, spec.bin)
end
_materialize(::Probe, T, ::Dims{2}, ctx) =
    throw(ArgumentError("Probe is not supported in batched runs (needs an (n,B) batched layout); use Trace/Spikes/Aggregate"))

function _make_monitors(record, prob, alg, dims, nsteps, syns)
    # Keep dt as given. Rounding it to the state type can move a Fano window edge.
    ctx = (; prob.arch, prob.subpops, alg.dt, nsteps, members = get(dims, 2, 1))
    T = float_type(prob.model)
    return map(something(record, (;))) do spec
        m = _materialize(spec, T, dims, ctx)
        _check_source(m.src, syns)
        return m
    end
end

"""
    Record

What a monitor recorded, such as `sol.record.V`: an array on the host that also knows its neurons and times.

| field | holds |
|---|---|
| `data` | the values, as a plain array |
| `monitor` | the [`Trace`](@ref), [`Spikes`](@ref), or other monitor that made them |
| `neurons` | the neuron of each row, or `nothing` for an [`Aggregate`](@ref) or a [`Probe`](@ref) |
| `times` | the time of each column, or `nothing` for a temporal statistic |
| `start` | the time at which the run started |
| `unit` | the unit of the variable that the monitor read, such as `:mV`, or `nothing` if it is not known |

The analysis functions, the plots, and `Timeseries` take a record. Dispatch on the monitor with `Record{Spikes}`.
"""
struct Record{M, T, N, A <: AbstractArray{T, N}, I, X, S} <: AbstractArray{T, N}
    data::A
    monitor::M
    neurons::I
    times::X
    start::S
    unit::Union{Nothing, Symbol}
end
public Record
const RecordMatrix{M} = Record{M, T, 2} where {T}      # one run: a batch adds an axis for its members

Base.size(r::Record) = size(r.data)
Base.parent(r::Record) = r.data
Base.IndexStyle(::Type{<:Record{M, T, N, A}}) where {M, T, N, A} = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(r::Record, i::Int...) = r.data[i...]
convertfloat(::Type{T}, r::Record) where {T <: AbstractFloat} =
    Record(convertfloat(T, r.data), r.monitor, r.neurons, r.times, r.start, r.unit)

# A strided column holds the state after its step. A bin is stamped with the end of its last step.
_times(m::WindowMonitor, integ) =
    range(integ.t0 + m.bin * integ.dt; step = max(m.every, m.bin) * integ.dt, length = size(m.buf.store)[end])
_times(r::Record) = r.times === nothing ? _refuse(r, "a recording over time") : r.times
_interval(r::Record) = eltype(_times(r))(step(r.times))  # a range with a unit has its step in `Float64`
_refuse(r::Record, needed) = throw(ArgumentError("this needs $needed, and got a $(summary(r))"))

_numbers(::Union{Colon, _Members}, n) = 1:n
_numbers(idx, n) = adapt(Array, idx)
_of(::Union{Colon, _Members}, neurons) = :all          # as in the monitor that the user wrote
_of(idx, neurons) = neurons
_ids(r::Record) = something(r.neurons, axes(r, 1))     # of the rows: the neurons, or the numbers of what a probe returned
_ids(r::Record{<:Aggregate}) = _refuse(r, "the recording of each neuron")
function _rows(r::Record, neurons)                     # the rows that hold these neurons
    rows = indexin(neurons, _ids(r))
    any(isnothing, rows) && throw(ArgumentError("neurons $(neurons[isnothing.(rows)]) are not in this $(summary(r))"))
    return convert(Vector{Int}, rows)
end
_one_run(r::Record) = r
_one_run(r::Record{<:Aggregate}) = size(r, 1) == 1 ? r : _refuse(r, "the recording of one run")     # a row per member

# What the user asked for. A running monitor does not hold it, since Enzyme cannot differentiate a run that stores it.
_asked(::StateSrc{V}, of, m) where {V} = Trace(V, of, nothing, m.every, m.bin)
_asked(::AccumSrc{V}, of, m) where {V} = Trace(V, of, nothing, m.every, m.bin)
_asked(::SynSrc{P, V}, of, m) where {P, V} = Trace(V, of, P, m.every, m.bin)
_asked(::SpikeSrc, of, m) = Spikes(of, m.every, m.bin)
_asked(::ProbeSrc, of, m) = Probe(nothing, size(m.buf.store, 1), m.every, m.bin)   # no function, so that a solution can be saved

# The arrays are on the host by now. `_source_unit` is with the models, in Engine.jl.
function Record(m::PerUnitMonitor, integ)
    store = m.buf.store
    neurons = _numbers(m.idx, size(store, 1))
    asked = _asked(m.src, _of(m.idx, neurons), m)
    return Record(store, asked, m.src isa ProbeSrc ? nothing : neurons, _times(m, integ), integ.t0, _source_unit(m.src, integ, neurons))
end
function Record(m::AggMonitor{S, I, B, R}, integ) where {S, I, B, R}
    neurons = _numbers(m.idx, size(integ.spiked, 1))
    inner = _asked(m.src, _of(m.idx, neurons), (; every = 1, bin = 1))
    return Record(m.buf.store, Aggregate(inner, R, m.every, m.bin), nothing, _times(m, integ), integ.t0, _source_unit(m.src, integ, neurons))
end

# The part of a record that holds neurons of the range `r`, without a copy. An aggregate and a probe have no such part.
_part(rec::Record, r) = _part(rec, rec.neurons, r)
_part(rec, ::Nothing, r) = nothing
_part(rec, neurons::AbstractUnitRange, r) = _take(rec, intersect(neurons, r) .- (first(neurons) - 1))
_part(rec, neurons, r) = _take(rec, findall(in(r), neurons))
_take(rec, rows) = isempty(rows) ? nothing : Record(_select(rec.data, rows), rec.monitor, rec.neurons[rows], rec.times, rec.start, rec.unit)

# Spike times do not survive binning, so every statistic that reconstructs them refuses a binned
# record rather than quantising ISIs onto the bin grid.
function _unbinned(r::Record)
    _times(r)
    r.monitor.bin > 1 && throw(
        ArgumentError(
            "this needs unbinned spikes, but the monitor used `bin = $(r.monitor.bin)`: each column is a " *
                "per-window COUNT, so individual spike times no longer exist. Re-record with `bin = 1`, " *
                "or work with the counts directly."
        )
    )
    return r
end

export Trace, Spikes, Aggregate, Probe
