# One step per cell. The CPU loop and the device kernel own disjoint cells until
# the scatter. Serial keeps the separate phases of the reference schedule.

import KernelAbstractions as _KA
using KernelAbstractions: @kernel, @index

# Each synapse sees the voltage at the start of the step. Apply the jumps only
# after all projections have contributed their currents and conductances.
@generated function _syn_contribute(syns::Tuple, x, vj, gtot, itot)
    each = (:((vj, gtot, itot) = _syn_one(syns[$i], x, vj, gtot, itot)) for i in 1:fieldcount(syns))
    return Expr(:block, Expr(:meta, :inline), each..., :((vj, gtot, itot)))
end

# Both operands are nonnegative. Unsigned remainder lets LLVM move the division
# out of the CPU loop even with an inlined exponential.
@inline function _ring_take!(buf, x)
    slot = buf.slots isa Array ? signed(unsigned(x.n) % unsigned(buf.L)) + 1 : _slotof(x.n, buf.L)
    index = CartesianIndex(x.index..., slot)
    held = @inbounds buf.slots[index]
    _store!(buf.slots, index, zero(eltype(buf.slots)), held)
    return _fp_value(held, buf.scale)
end

@inline function _syn_one(s, x, vj, gtot, itot, due = _ring_take!(_transmission(s).buf, x))
    syn = _transmission(s)
    return _syn_apply(_syn_couple(typeof(syn.model)), syn, x, due, vj, gtot, itot)
end
@inline _syn_apply(::Val{:jump}, s, x, due, vj, gtot, itot) = (vj + due, gtot, itot)
@inline function _syn_apply(::Union{Val{:current}, Val{:conductance}}, s, x, due, vj, gtot, itot)
    index = CartesianIndex(x.index)
    coeffs = _cellcoeffs(s.coeffs, x)
    old = _read_acc(s.acc, index)
    Δg, Δi, acc = _syn_kinetics(s.model, old, due, coeffs, x.v)
    _write_acc!(s.acc, index, acc, old)
    return (vj, gtot + Δg, itot + Δi)
end

# A coefficient can be shared, per neuron, or per member (ColCoeffs in Batch.jl).
@inline _cellcoeff(c::AbstractVector, i) = @inbounds c[i]
@inline _cellcoeff(c, i) = c
@inline function _cellcoeffs(c::NamedTuple, x)
    i = x.i
    return map(a -> _cellcoeff(a, i), c)
end

# Keep both totals in registers unless a monitor needs them. A Probe can read either.
@inline function _accum_sinks(integ)
    reads = _any_reads_accum(typeof(integ.monitors))::Bool    # every monitor answers with a Bool, even when any infers Missing
    return reads ? (integ.itot, integ.gtot) : (nothing, nothing)
end

# The rules for training are in Differentiable.jl.
struct ThresholdSpikes end

# The step of a custom model can return other number types than the columns hold, as with a literal. Test the threshold on
# what they will hold. Built-in models do so only in `Float16`, beside a wider stimulus, and keep that precision.
@inline _rounded(rule, m, cell, next) = _map_values(oftype, cell, next)
@inline _rounded(::ThresholdSpikes, ::Union{LIF, AdaptLIF, AdEx, FNSNeuron}, cell, next) = next

@inline function _hard_reset(m, r, dt, test_v, tref)
    r = _refrac_tick(r, dt)
    free = r ≤ zero(r)
    fired = free & threshold(m, test_v)
    r = fired ? _refrac_arm(tref, dt) : r     # only spiking neurons need the division
    return r, fired, free
end
@inline function _reset(::ThresholdSpikes, m, cell, r, dt)
    r, fired, _ = _hard_reset(m, r, dt, cell.V, refractory(m))
    return _spike(m, cell, fired), r, fired
end

@inline _write_cell!(::Nothing, val, x) = nothing
@inline _write_cell!(a, val, x) = (@inbounds a[x.index...] = val; nothing)
@inline _stream(::Nothing, b) = 0
@inline _stream(streams, b) = @inbounds streams[b]

# The step of one cell, for every way to run a network but `Serial` and `Turbo`. `index` is `(i,)`, or `(i, b)` in a batch.
@inline function _step_cell!(rule, model, state, inputs, clock, index)
    @inbounds begin
        m = _resolve(model, index...)
        b = get(index, 2, 1)
        dt = clock.dt
        cell = state.cells[index...]
        x = stim_ctx(m, cell.V, index, b, clock.n, clock.t, dt, _stream(inputs.streams, b))
        stimuli = inputs.stimuli
        # currents and conductances, at the voltage of the start of the step
        gtot = zero(cell.V)
        itot = oftype(gtot, _stim_itot(stimuli, gtot, x))
        jump, gtot, itot = _syn_contribute(inputs.syns, x, false, gtot, itot)
        Δg, Δi = _stim_gtot(stimuli, x)
        gtot = _addcond(gtot, Δg)
        itot = _addcond(itot, Δi)
        _write_cell!(state.itot, itot, x)
        _write_cell!(state.gtot, gtot, x)

        # voltage jumps, then the membrane
        v = (x.v + jump) + _stim_kick(stimuli, x)
        cell = _rounded(rule, m, cell, _advance_unit(rule, m, merge(cell, (; V = v)), gtot, itot, dt))
        noise = _stim_noise(stimuli, merge(x, (; v = cell.V)))          # drawn by refractory neurons too
        held = state.refrac[index...]
        cell, r, s = _reset(rule, m, _hold(m, cell, held, noise), held, dt)
        state.cells[index...] = cell
        _store!(state.refrac, CartesianIndex(index), r, held)
        state.spiked[index...] = s
        _count!(state.spike_count, CartesianIndex(index), s)
    end
    return nothing
end

# One concrete model and one set of state columns per group. Keep the integrator
# and its host data out of the kernel.
@inline _streams(::DewdropIntegrator) = nothing
@inline _threaded(integ::DewdropIntegrator, ::ThresholdSpikes) = integ.threaded
@inline _cell_groups(m, rows) = ((m, rows),)
@inline _cell_groups(mm::MultiModel, rows) = _map_values(tuple, mm.models, mm.ranges)

@inline function _launch_groups!(integ, rule)
    groups = _cell_groups(integ.model, axes(integ.spiked, 1))
    # Pass both destinations together so even a long tuple of monitors leaves the state type concrete.
    return _foreach_tuple!(_launch_group!, groups, integ, rule, _accum_sinks(integ))
end
@inline function _launch_group!((m, rows), integ, rule, (itot, gtot))
    st = integ.state.state
    state = (; cells = _cells(st, m), st.refrac, integ.spiked, integ.spike_count, itot, gtot)
    inputs = (; syns = _map_values(_cell_state, integ.syns), integ.stimuli, streams = _streams(integ))
    clock = (; integ.n, integ.dt, t = _step_time(integ))
    return _step_group!(get_backend(st.V), rule, m, state, inputs, clock, rows, _threaded(integ, rule))
end

@kernel function _fused_kernel!(rule, m, state, inputs, clock, offset)
    I = @index(Global, Cartesian)
    index = (I[1] + offset, Base.tail(Tuple(I))...)
    _step_cell!(rule, m, state, inputs, clock, index)
end
function _step_group!(backend, rule, m, state, inputs, clock, rows, threaded)
    ndrange = (length(rows), Base.tail(size(state.cells))...)
    any(iszero, ndrange) && return nothing        # CUDA cannot launch zero threads
    _fused_kernel!(backend)(rule, m, state, inputs, clock, first(rows) - 1; ndrange)
    return nothing
end

# A single run has no trailing axes, so CartesianIndices visits one empty tuple. A cell reads and writes only its own
# entries. LLVM cannot always tell, and then does not vectorize: in Julia 1.12 a column that it reads seems to overlap the
# same column that it writes, and in any version an emptied slot of the delay ring the table of a `Float64` exponential.
# Say so with `ivdep`, unless the function of a stimulus could share something between cells (methods of a model are pure).
@inline function _step_rows!(rule, m, state, inputs, clock, rows, member)
    if _vectorizes(m, inputs.syns, inputs.stimuli)
        @inbounds @simd ivdep for i in rows
            _step_cell!(rule, m, state, inputs, clock, (i, Tuple(member)...))
        end
    else
        @inbounds for i in rows
            _step_cell!(rule, m, state, inputs, clock, (i, Tuple(member)...))
        end
    end
    return nothing
end
function _step_group!(::_KA.CPU, rule, m, state, inputs, clock, rows, threaded)
    members = CartesianIndices(Base.tail(axes(state.cells)))
    cells = length(rows) * length(members)
    nt = Threads.nthreads()
    if threaded && nt > 1 && _threads_pay(m, inputs.syns, inputs.stimuli, cells, nt)
        # Split consecutive cells evenly, including when there are fewer columns than threads.
        Threads.@threads for worker in 1:nt
            start = (worker - 1) * cells ÷ nt
            stop = worker * cells ÷ nt
            while start < stop
                column, row = divrem(start, length(rows))
                len = min(stop - start, length(rows) - row)
                lo = first(rows) + row
                _step_rows!(rule, m, state, inputs, clock, lo:(lo + len - 1), members[column + 1])
                start += len
            end
        end
    else
        for member in members
            _step_rows!(rule, m, state, inputs, clock, rows, member)
        end
    end
    return nothing
end

# Thread the loop only if its work pays for starting tasks at every step, which takes 10 to 25 µs. With plain arrays and
# constant input the loop is vectorized, and its work is estimated from the cost of a cell. Random draws, arrays that are
# slow to read (sparse, or of `Real`s) and other number types take long enough for `_TIGHT_MIN_PER_THREAD` neurons per
# thread to pay. The choice changes only speed, since the cells are independent.
const _TIGHT_MIN_PER_THREAD = 256
function _threads_pay(m, syns, stimuli, N, nt)
    N ≥ _TIGHT_MIN_PER_THREAD * nt || return false
    _vectorizes(m, syns, stimuli) || return true
    pays(ns) = N * ns ≥ 1000 * (10 + nt)
    ns = _cell_ns(m) + 0.2 * _nstates(syns)
    return pays(ns) || (pays(ns + 2) && (_varies(m) || _any_tuple(_shunts, syns)))    # 2 ns if each cell finds its own coefficients
end
@generated _nstates(syns::Tuple) = count(!=(Nothing), fieldtypes(syns))
_vectorizes(m, syns, stimuli) =
    float_type(m) <: Union{Float32, Float64} && syns isa Tuple{Vararg{Union{SynState, BatchedSyn, _Watched, Nothing}}} &&
    stimuli isa Tuple{ConstantCurrent} && _plain(m) && _plain(only(stimuli).input)

# Time in ns for one cell without synapses, on one thread. For a model written by hand it is not known, and may be long.
_cell_ns(::AbstractNeuronModel) = Inf
_cell_ns(::LIF) = 0.5
_cell_ns(::AdaptLIF) = 0.75
_cell_ns(::AdEx) = 3.0
_cell_ns(::FNSNeuron) = 2.0
_cell_ns(h::Heterogeneous) = _cell_ns(h.base)

_plain(::Union{Number, AbstractNeuronModel}) = true
_plain(a::AbstractArray) = a isa Union{StridedArray, AbstractRange} && isbitstype(eltype(a))
_plain(h::Heterogeneous) = !_any_tuple(!_plain, values(h.params))
_varies(::AbstractNeuronModel) = false
_varies(h::Heterogeneous) = _any_tuple(k -> k in (:τ, :R, :tref, :C, :gL, :τw, :τK), keys(h.params))
_shunts(s) = _syn_couple(typeof(s.model)) === Val(:conductance)
_shunts(::Nothing) = false

# Device stream ordering keeps the scatter visible to the next step without a host sync.
@inline _propagate_nosync!(syn::AbstractSynapseState, integ) =
    _scatter_nosync!(syn.buf, syn.conn, integ.spiked, integ)
@inline _propagate_all_nosync!(s::Tuple, integ) = _foreach_tuple!(_propagate_nosync!, s, integ)
@inline _propagate_step!(::ThresholdSpikes, integ) = _propagate_step!(integ.compaction, integ)

function _fused_step!(integ, rule = ThresholdSpikes())
    _synprestep_all!(integ.syns, integ)
    _launch_groups!(integ, rule)
    _propagate_step!(rule, integ)
    _record_all!(integ.monitors, integ)
    return nothing
end

# `backend = Turbo`: the deliver / accumulate / decay / scatter / monitor work runs in phases, and only the dense
# membrane + threshold + reset + count phase is replaced by a SIMD `@turbo` kernel chosen per model
# (`turbo_kernel`, registered by the LoopVectorization extension). So this orchestration lives in the
# core; the vectorised kernels live in the extension. `_check_backend` (init) guarantees a supported
# model + a loaded extension, so `turbo_kernel(...)` is non-`nothing` here.
function _turbo_step!(integ::DewdropIntegrator)
    run_phase!(Val(:deliver), integ)                       # ring → synaptic accumulators
    _accum_base!(integ, integ.state.state.V, _StimStep(integ))
    turbo_kernel(typeof(integ.model))(integ)               # the SIMD dense membrane/threshold/reset/count kernel
    _decay_all!(integ.syns)                                # advance each projection's synaptic state
    _propagate_step!(integ.compaction, integ)              # sparse scatter (scalar / threaded as usual)
    _record_all!(integ.monitors, integ)
    return nothing
end

# Canonical schedule: route on the resolved execution backend × architecture. Any non-canonical
# schedule falls through to the generic `_run_step!` (broadcast phases).
_run_step!(::Schedule{DEFAULT_PHASES}, integ::DewdropIntegrator) =
    _step_backend!(integ.backend, get_backend(integ.state.state.V), integ)
@inline _step_backend!(::SimBackend, ::_KA.GPU, integ::DewdropIntegrator) = _fused_step!(integ)  # GPU = megakernel
@inline _step_backend!(::Serial, ::_KA.CPU, integ::DewdropIntegrator) = run_phases!(integ.schedule, integ)
@inline _step_backend!(::Fused, ::_KA.CPU, integ::DewdropIntegrator) = _fused_step!(integ)
@inline _step_backend!(::Turbo, ::_KA.CPU, integ::DewdropIntegrator) =
    integ.dt isa Float16 ? _fused_step!(integ) : _turbo_step!(integ)                 # no SIMD in `Float16`

# Periodic device synchronisation (safety valve for long runs)
# The fused/batched device steps pipeline on one stream with no per-step host sync, so a long
# run with no monitor flush (which would otherwise drain the stream every window) can deep-queue
# kernels and pressure the driver's command buffer. Draining every `sync_every` steps bounds the
# queue at negligible cost (one round-trip per ~1000 steps). `sync_every = 0` disables it; on the
# CPU the loop is synchronous, so there is nothing to drain.
@inline _device_sync!(::_KA.CPU) = nothing
@inline _device_sync!(backend) = (applicable(synchronize, backend) && synchronize(backend); nothing)
@inline function _maybe_sync!(integ)
    se = integ.sync_every
    (se > 0 && integ.n % se == 0) || return nothing
    _device_sync!(get_backend(integ.state.state.V))
    return nothing
end
