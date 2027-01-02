"""
    Calculated(rule)

Draw the connections of `rule` again each time a neuron spikes, instead of storing them. The seed gives a neuron the same
targets every time, and the spikes are those of the stored network. `rule` is [`FixedProbability`](@ref) or
[`DistanceKernel`](@ref) in [`project!`](@ref), and `FixedProbability` in [`drive!`](@ref). [`init`](@ref) visits every
connection once to size the delay buffer. There are no indices to store, so `index_type` is refused.

`weight` and `delay` are numbers, `f(pre)`, `f(pre, post)`, or [`by_distance(f)`](@ref by_distance), with units as for
stored connections. The functions must be pure, and return one concrete type each. On a GPU they run on the device, and
what they capture must be `isbits` once Adapt has moved it.

A distance or kernel that differs in its last digit on a GPU can change a connection of a `DistanceKernel`, about one in
10¹⁶ pairs. Plasticity, [`Differentiable`](@ref), `adjust`, plots of the weight matrix, and `batch(nets)` in the `:block`
mode need stored connections.
"""
struct Calculated{R <: AbstractConnectionRule} <: AbstractConnectionRule
    rule::R
    function Calculated(rule::R) where {R <: AbstractConnectionRule}
        if !(rule isa Union{FixedProbability, DistanceKernel})
            why = rule isa FixedIndegree ? "FixedIndegree draws by target" :
                rule isa DistanceFixedCount ? "DistanceFixedCount draws globally" : "Unsupported rule $(nameof(R))"
            throw(ArgumentError("$why. A spiking source cannot recover its row. Use FixedProbability, DistanceKernel, or stored connections."))
        end
        return new{R}(rule)
    end
end
export Calculated

_requires_stored(what) = throw(ArgumentError("$what currently needs stored connections. Pass SparseCSR or remove Calculated."))
correlate_weights!(::AbstractConnectivity, ::Number; kw...) = _requires_stored("correlate_weights!")
_distance_rule(r::Calculated) = _distance_rule(r.rule)

# The sampler and its coordinates retain their precision even when convertfloat changes the network.
struct _Drawn{S, D, W, L, C, T} <: AbstractConnectivity
    npre::Int
    npost::Int
    sources::S
    draw::D
    weight::W
    delay::L
    cast::C
    dt::T
end
Adapt.@adapt_structure _Drawn
Adapt.@adapt_structure _Pairs
Adapt.@adapt_structure _PerPair
Adapt.@adapt_structure _ByDistance
npre(c::_Drawn) = c.npre
npost(c::_Drawn) = c.npost

struct _Cast{T} end
(::_Cast{T})(x) where {T} = convertfloat(T, x)
convertfloat(::Type{T}, c::_Drawn) where {T <: AbstractFloat} =
    _Drawn(c.npre, c.npost, c.sources, c.draw, c.weight, c.delay, _Cast{T}() ∘ c.cast, c.dt)

function connectome(r::Calculated, n; weight, delay, seed, index_type = nothing)
    index_type === nothing || throw(ArgumentError("Calculated connections store no indices. Omit `index_type`."))
    return _drawn(r.rule, n, weight, delay, seed)
end
function _drawn(rule::FixedProbability, n, weight, delay, seed)
    draw = _gaps(_probability(rule.p), seed, n.targets, n.external || rule.allow_self)
    return _drawn(n, draw, _placed(weight, n.positions), _placed(delay, n.positions), nothing, nothing)
end
function _drawn(rule::DistanceKernel, n, weight, delay, seed)
    draw = _distance_pairs(domain_seed(seed, DOMAIN_DISTPROB), n.targets, rule.allow_self, rule.kernel, n.positions, rule.period)
    if draw.period !== nothing && !isempty(draw.positions)
        length(draw.period) == length(first(draw.positions)) || throw(DimensionMismatch("Give DistanceKernel one box length per coordinate."))
    end
    return _drawn(n, draw, weight, delay, draw.positions, draw.period)
end

function _drawn(n, draw, weight, delay, positions, period)
    function value(x, name)
        y = _connection_value(x, :Calculated, name, first(n.sources), positions, period)
        if y isa _PerPair{<:_ByDistance} && !isempty(n.sources) && !isempty(n.targets)
            _check_distance(y.f, last(n.sources), last(n.targets), :Calculated, name)
        end
        return y
    end
    w, d = value(weight, :weight), value(delay, :delay)
    return _Drawn(n.npre, n.npost, n.sources, draw, w, d, identity, nothing)
end

_result_type(x) = Base.promote_op(_value, typeof(x), Int, Int)

# In a stored projection the eltype of each column does this check once.
function _given(c::_Drawn)
    W, D = _result_type(c.weight), _result_type(c.delay)
    isconcretetype(W) && W <: Number || throw(ArgumentError("Calculated needs a single numeric weight type. Convert the result of the weight function."))
    isconcretetype(D) && D <: Union{Number, Steps} || throw(ArgumentError("Calculated needs one delay type. Return a time or steps(n) for every connection."))
    D <: Steps || _delayval(zero(D))
    return _weight_kind(zero(W))
end

_resolve_delays(c::AbstractConnectivity, dt) = c
function _resolve_delays(c::_Drawn, dt)
    c.dt === nothing || return c
    d = c.delay
    d isa Number && (d = steps(_ms_to_steps(c.cast(_delayval(d)), dt)))
    return _Drawn(npre(c), npost(c), c.sources, c.draw, c.weight, d, c.cast, dt)
end
@inline _delay_steps(d::Steps, cast, dt) = d.n
@inline function _delay_steps(d, cast, dt)
    dt === nothing && return cast(_delayval(d))
    ms = cast(Float64(to_time(d)))
    return 0 ≤ ms && ms / dt < typemax(Int) ? _ms_to_steps(ms, dt) : 0
end

struct _Connection{F, C}
    visit::F
    conn::C
    pre::Int
end
@inline function (f::_Connection)(post)
    c = f.conn
    w = c.cast(to_weight(_value(c.weight, f.pre, post)))
    d = _delay_steps(_value(c.delay, f.pre, post), c.cast, c.dt)
    return f.visit(post, w, d)
end
@inline for_each_post(f::F, c::_Drawn, pre::Integer) where {F} = _walk(f, c, pre, nothing)
@inline _walk(f::F, c, pre, table) where {F} = for_each_post(f, c, pre)
@inline function _walk(f::F, c::_Drawn, pre, table) where {F}
    pre in c.sources || return nothing
    _foreach_target(_Connection(f, c, Int(pre)), c.draw, pre, table)
    return nothing
end

# Carry a builder's population bounds to the same walk that sizes the ring.
struct _BoundedRows{C, S, T} <: AbstractConnectivity
    conn::C
    sources::S
    targets::T
end
Adapt.@adapt_structure _BoundedRows
npre(c::_BoundedRows) = npre(c.conn)
npost(c::_BoundedRows) = npost(c.conn)
_given(c::_BoundedRows) = _given(c.conn)
@inline for_each_post(f::F, c::_BoundedRows, pre) where {F} = for_each_post(f, c.conn, pre)
_bound_rows(c::AbstractConnectivity, n) = _BoundedRows(c, n.sources, n.targets)
_bound_rows(c::SparseCSR, n) = c
function _bound_rows(c::_Drawn, n)
    # A reused rule already carries its ranges. Keep the device sampler when it fits.
    issubset(c.sources, n.sources) && issubset(c.draw.targets, n.targets) ||
        throw(ArgumentError("The calculated rows extend outside the named populations. Pass the rule to project! to draw within them."))
    return c
end

_max_delay(c::_Prepared) = c.fit.longest
_ring_scale(c::_Prepared, N) = c.fit.scale
_can_share(c::_Prepared) = c.fit.floating
_source_rows(c::_Prepared) = _source_rows(c.conn)
_source_rows(c::Union{_Drawn, _BoundedRows}) = c.sources

# Every source owns one entry in each column. Only the sums over targets need atomic additions.
function _incoming(arch, c)
    column(x) = fill!(allocate(arch, typeof(x), npre(c)), x)
    return (;
        total = fill!(allocate(arch, Float64, npost(c)), 0.0),
        edges = column(0), longest = column(0), lightest = column(Inf), heaviest = column(0.0),
    )
end

struct _Measure{A, S, T}
    incoming::A
    pre::Int
    sources::S
    targets::T
end
_measure(a, c, pre) = _Measure(a, pre, 1:npre(c), 1:npost(c))
_measure(a, c::_BoundedRows, pre) = _Measure(a, pre, c.sources, c.targets)

@inline function (f::_Measure)(post, weight, delay)
    a, i = f.incoming, f.pre
    valid = post isa Integer && i in f.sources && post in f.targets &&
        weight isa Real && isfinite(weight) && delay isa Integer && 1 ≤ delay < typemax(Int)
    if !valid
        # A negative delay marks the bad source so a single reduction can report it after the kernel.
        a.longest[i] = -i
        return nothing
    end
    w = abs(Float64(weight))
    @inbounds begin
        _add_at!(a.total, (post,), w)
        a.edges[i] += 1
        a.longest[i] < 0 || (a.longest[i] = max(a.longest[i], delay))
        a.heaviest[i] = max(a.heaviest[i], w)
        weight isa Base.IEEEFloat || (a.lightest[i] = -Inf)   # as for a stored column, only floating weights set a scale
        iszero(w) || (a.lightest[i] = min(a.lightest[i], w))
    end
    return nothing
end

function _measure!(::CPU, a, c)
    for i in 1:npre(c)
        for_each_post(_measure(a, c, i), c, i)
    end
    return nothing
end

@kernel function _measure_kernel!(a, c, table)
    i = @index(Global)
    pre = Int(i)
    _walk(_measure(a, c, pre), c, pre, table)
end
# On devices without a kernel argument converter, check the fields that Adapt moved.
function _device_rows(arch, c)
    isbits(c) && return true
    c isa array_type(arch) && return isbitstype(eltype(c))
    ismutabletype(typeof(c)) && return false
    return all(i -> _device_rows(arch, getfield(c, i)), 1:fieldcount(typeof(c)))
end
function _measure!(arch, a, c)
    _device_rows(arch, c) || throw(ArgumentError("GPU wiring needs device-compatible functions and isbits captures after Adapt. Use stored connections."))
    npre(c) == 0 && return nothing
    _measure_kernel!(get_backend(a.total))(a, c, _log_table(arch); ndrange = npre(c))
    return nothing
end

# A reordering can change the scale only if the peak is near a power of two.
# Equal magnitudes already add in the same order on every device.
function _peak(a, c, arch, edges, lightest)
    peak = maximum(a.total; init = 0.0)
    arch isa CPU && return peak
    d = edges * eps(Float64)
    if isfinite(lightest) && _scale_from_peak(peak * (1 - d)) != _scale_from_peak(peak * (1 + d)) &&
            lightest < maximum(a.heaviest; init = 0.0)
        ordered = _incoming(CPU(), c)
        _measure!(CPU(), ordered, adapt(Array, c))
        return maximum(ordered.total; init = 0.0)
    end
    return peak
end

_prepare(arch, c::SparseCSR, dt) = _resolve_delays(c, dt)
function _prepare(arch, c::AbstractConnectivity, dt)
    c = _resolve_delays(c, dt)
    a = _incoming(arch, c)
    _measure!(arch, a, c)
    invalid = -minimum(a.longest; init = 0)
    invalid > 0 && throw(
        ArgumentError(
            "Invalid connection from source $invalid. Use indices in the named populations, " *
                "a finite weight and a positive integer delay in steps."
        )
    )
    edges = sum(a.edges)
    longest = maximum(a.longest; init = 0)
    lightest = minimum(a.lightest; init = Inf)
    floating = lightest != -Inf
    scale = floating ? _checked_scale(_peak(a, c, arch, edges, lightest), lightest) : _FP_DEFAULT_SCALE
    return _Prepared(c, (; edges, longest, scale, floating))
end

# Sharing and the state for a recorded projection both use the fit from this visit.
function _prepare_projections(prob, dt)
    return _map_values(prob.projections) do p
        _check_projection(p, prob.n)
        p.conn isa SparseCSR && return p
        return Projection(p.synapse, _prepare(prob.arch, p.conn, dt))
    end
end

_log_table(arch) = on_architecture(arch, collect(Base.Math.t_log_Float64))
@inline _product(table, x, y) = x * y

# Tang's two reductions as in Base.Math (special/log.jl). A nonzero draw is
# normal and below one. Keep Base's table in device memory, shared by all rows.
@inline function _draw_log(x::Float64, table)
    x == 0 && return -Inf
    if x > 0.9394130628134757
        f = x - 1
        g = 1 / (2 + f)
        u = _product(table, 2 * f, g)
        v = u * u
        p = evalpoly(v, (0.08333333333333179, 0.012500000003771751, 0.0022321399879194482, 0.0004348877777076146))
        return u + fma(fma(-u, f, 2 * (f - u)), g, u * v * p)
    end
    bits = reinterpret(UInt64, x)
    exponent = Float64(Int(bits >> 52) - 1023)
    y = reinterpret(Float64, (bits & 0x000fffffffffffff) | 0x3ff0000000000000)
    center = (y + 0x1p45) - 0x1p45
    hi, lo = @inbounds table[unsafe_trunc(Int, 128 * center) - 127]
    upper = exponent * 0.6931471805601177 + hi
    lower = _product(table, exponent, -1.7239444525614835e-13) + lo
    u = 2 * (y - center) / (y + center)
    v = u * u
    q = _product(table, u * v, fma(v, 0.012500053168098584, 0.08333333333303913))
    return upper + (u + (q + lower))
end

using KernelAbstractions: @localmem, @synchronize, @uniform

# One list per spike mask. Stored projections keep their choice of scatter.
struct _RowScratch{C, T, F}
    scratch::C
    table::T
    stored::F
end
Adapt.@adapt_structure _RowScratch
_has_rows(prob) = any(p -> !(_wiring(p) isa SparseCSR), prob.projections)
_scratch(arch, n, mask::AbstractVector) = CompactionScratch(arch, n)
_scratch(arch, n, mask::AbstractMatrix) = BatchedCompactionScratch(arch, n, size(mask, 2))
function _row_scratch(prob, mask, compaction)
    _has_rows(prob) || return compaction
    n = maximum(p -> npre(_wiring(p)), prob.projections; init = prob.n)
    scratch = compaction === nothing || n > prob.n ? _scratch(prob.arch, n, mask) : compaction
    return _RowScratch(scratch, _log_table(prob.arch), compaction === nothing ? _from_mask! : _from_list!)
end
@inline _from_mask!(s, list, integ) = _propagate_nosync!(s, integ)
@inline _from_list!(s, list, integ::DewdropIntegrator) = _compacted_propagate!(s, list.active, list.na, integ)
@inline _from_list!(s, list, integ::BatchedIntegrator) = _bcompacted_propagate!(s, list.active, list.na, list.most, integ)

@inline function _propagate_step!(r::_RowScratch, integ)
    integ.spiked isa Array && return _propagate_all_nosync!(integ.syns, integ)
    list = _compact!(r.scratch, integ.spiked)
    _foreach_tuple!(_send_spikes!, integ.syns, r, list, integ)
    return nothing
end
@inline _send_spikes!(s, r, list, integ) = r.stored(s, list, integ)
@inline _send_spikes!(s::SharedSyn, r, list, integ) = _deposits(_send_spikes!, s, r, list, integ)
@inline function _send_spikes!(s::Union{SynState, BatchedSyn, _Deposit}, r, list, integ)
    s.conn isa _Prepared || return r.stored(s, list, integ)
    list.most == 0 && return nothing
    return _launch_rows!(s.conn.conn, s.buf, list, integ.n, r.table)
end
# External masks are consumed before network spikes. Reuse the list storage on the same stream.
@inline function _scatter_source!(s, mask, integ)
    if s.conn isa _Prepared && !(mask isa Array)
        r = integ.compaction
        return _send_spikes!(s, r, _compact!(r.scratch, mask), integ)
    end
    return _scatter_nosync!(s.buf, s.conn, mask, integ)
end

@inline function _source(list, i, member)
    n = @inbounds list.na[member...]
    return i <= n ? Int(@inbounds list.active[i, member...]) : 0
end

# Each batch member deposits in its own column.
@kernel function _send_rows_kernel!(buf, c, list, now)
    I = @index(Global, NTuple)
    member = Base.tail(I)
    pre = _source(list, I[1], member)
    pre > 0 && for_each_post(_Arrival(buf, now, member, _atomic_add!), c, pre)
end
function _launch_rows!(c, buf, list, now, table)
    dims = (list.most, Base.tail(size(list.active))...)
    _send_rows_kernel!(get_backend(buf.slots))(buf, c, list, now; ndrange = dims)
    return nothing
end

const _LANES = 128
@inline _stages(::_Gaps) = trailing_zeros(_LANES)
@inline _stages(::_Pairs) = 0
@inline _advance(draw::_Gaps, start, lane, pre, table) = _stride(draw, start + lane, pre, table)
@inline _advance(::_Pairs, start, lane, pre, table) = lane

# One workgroup per spike. Gaps in a window depend only on their draw numbers.
# Their inclusive prefix sum places all successes, even those omitted as self.
# For distance sampling the lane already gives the candidate so the scan vanishes.
@kernel function _send_windows!(buf, c, list, now, table)
    lane = @index(Local, Linear)
    I = @index(Group, NTuple)
    sums = @localmem Int (_LANES, 2)
    @uniform carry = 0
    @uniform start = 0
    @uniform pre = 0
    @uniform stop = 0
    @uniform stages = _stages(c.draw)
    pre = _source(list, I[1], Base.tail(I))
    stop = pre in c.sources ? _ncandidates(c.draw, pre) : 0
    while carry < stop
        @inbounds sums[lane, 1] = _advance(c.draw, start, lane, pre, table)
        @synchronize
        for stage in 0:(stages - 1)
            @inbounds begin
                shift = 1 << stage
                src = 1 + (stage & 1)
                left = lane > shift ? sums[lane - shift, src] : 0
                sums[lane, 3 - src] = sums[lane, src] + left
            end
            @synchronize
        end
        @inbounds begin
            pos = carry + sums[lane, 1 + (stages & 1)]
            if pos <= stop
                arrival = _Arrival(buf, now, Base.tail(I), _atomic_add!)
                _visit_target(_Connection(arrival, c, pre), c.draw, pre, _candidate(c.draw, pre, pos))
            end
        end
        @synchronize
        @uniform carry += sums[_LANES, 1 + (stages & 1)]
        @uniform start += _LANES
        @synchronize
    end
end

# A workgroup pays only for a source with many targets to test.
_few(draw) = false
_few(draw::_Pairs) = draw.near !== nothing && draw.near.most ≤ _LANES
function _launch_rows!(c::_Drawn, buf, list, now, table)
    _few(c.draw) && return invoke(_launch_rows!, Tuple{Any, Any, Any, Any, Any}, c, buf, list, now, table)
    members = Base.tail(size(list.active))
    dims = (_LANES * list.most, members...)
    group = (_LANES, map(_ -> 1, members)...)
    _send_windows!(get_backend(buf.slots), group)(buf, c, list, now, table; ndrange = dims)
    return nothing
end
