# * Fused device step: the dense per-neuron phases collapsed into one launch.
#
# At small/medium N the per-step cost is dominated by kernel launches, not compute: the
# broadcast-per-phase engine issues ~10 dense launches per step (deliver, drive, accumulate,
# membrane, refrac, decay, threshold, reset, count) plus the sparse scatter and the monitors,
# and the device `scatter!`/`_aggregate!` each `synchronize` (a host round-trip) every step.
#
# This module collapses the dense per-neuron phases of the canonical schedule into one
# KernelAbstractions megakernel and removes the per-step host synchronisation, so the step
# sequence pipelines on a single device stream (host syncs only at the windowed monitor flush
# and at host reads). The sparse scatter stays a separate kernel (folding it in would serialise
# it), and the monitors stay separate (they keep their own windowed device→host machinery).
#
# It is a device-only fast path: dispatched on `get_backend(V)`, the CPU backend keeps the
# tuned broadcast phases (CPU is not launch-bound, and this avoids any change to the CPU
# validation path). The fused kernel is model-generic (it calls the same `membrane_step` /
# `threshold` / `reset_value` / `refractory` hooks), so `@neuron` models fuse too, and it is
# numerically identical to the broadcast path (same operations, same order) up to the `exp` ULP
# difference between CPU `libm` and CUDA `libdevice` already accounted for in the GPU tests.

import KernelAbstractions as _KA
using KernelAbstractions: @kernel, @index

# Per-projection synaptic contribution for neuron `i`, unrolled over the projection tuple at
# compile time (mirrors the broadcast path's deliver → accumulate → decay, fused per neuron):
#   - read this projection's ring-buffer slot due at step `n` and clear it (the deliver),
#   - fold it into the running conductance `gtot` / input-current `itot` (the accumulate),
#   - decay the per-neuron synaptic state for the next step.
# CUBA contributes a decaying current; COBA a conductance (effective leak + reversal drive);
# delta an instantaneous voltage jump (added straight to `v`, no accumulator, no decay).
# `v0` is the frozen start-of-step membrane potential: every v-reading synapse evaluates against it,
# so the fold is independent of projection order. `vj` accumulates voltage jumps, applied by the
# caller after the fold. Both match BrainPy (`sum_current_inputs(V)` before `sum_delta_inputs()`) and
# Brian2 (the `groups` slot before the `synapses` slot).
# `x` is the context of the neuron's stimuli (`stim_ctx`), whose `v` is `v0`: a `SynapticInput` reads all of it, any
# other synapse the neuron, the step, and `v0`.
@inline _syn_contribute(::Tuple{}, x, vj, gtot, itot) = (vj, gtot, itot)
@inline function _syn_contribute(syns::Tuple, x, vj, gtot, itot)
    vj, gtot, itot = _syn_one(first(syns), x, vj, gtot, itot)
    return _syn_contribute(Base.tail(syns), x, vj, gtot, itot)
end
@inline _syn_one(s::AbstractSynapseState, x, vj, gtot, itot) = _syn_one(s, x.i, x.n, x.v, vj, gtot, itot)

# Read and clear neuron `i`'s due ring-buffer slot at step `n` (the per-projection "deliver"); shared
# by every `_syn_one` below. Both operands are nonnegative, so unsigned remainder lets LLVM
# move the division out of the CPU loop even with an inlined exponential.
@inline function _ring_take!(buf, i, n)
    slot = buf.slots isa Array ? signed(unsigned(n) % unsigned(buf.L)) + 1 : _slotof(n, buf.L)
    @inbounds due = _fp_value(buf.slots[i, slot], buf.scale)   # ring holds fixed-point counts
    @inbounds buf.slots[i, slot] = zero(eltype(buf.slots))
    return due
end

# Fused per-neuron synaptic contribution, generated from the descriptor: read + clear the ring slot, then
# apply the shared `_syn_kinetics` (deliver → membrane → decay), or the voltage-jump short-circuit for a
# `:jump` synapse (delta). For CUBA `Δgtot` is a strong-zero `false` (gtot untouched); the dual
# `g = a·(g_decay − g_rise)` is computed once in `_syn_membrane`; frozen injects `g·(Erev − v)` into itot only.
@inline function _syn_one(s::SynState, i, n, v0, vj, gtot, itot)
    due = _ring_take!(s.buf, i, n)
    return _syn_apply(_syn_couple(typeof(s.model)), s, i, due, v0, vj, gtot, itot)
end
@inline _syn_apply(::Val{:jump}, s, i, due, v0, vj, gtot, itot) = (vj + due, gtot, itot)
@inline function _syn_apply(::Union{Val{:current}, Val{:conductance}}, s, i, due, v0, vj, gtot, itot)
    Δg, Δi, newacc = _syn_kinetics(s.model, _read_acc(s.acc, i), due, _cellcoeffs(s.coeffs, i), v0)
    _write_acc!(s.acc, i, newacc)
    return (vj, gtot + Δg, itot + Δi)
end

# Resolve a coefficient to postsynaptic neuron `i`: a vector entry (a per-neuron τ) indexes, a scalar
# passes through, so the `map` folds away when nothing is per-neuron. The neuron-axis counterpart of
# `_resolve_coeffs` (Batch.jl), which resolves the ensemble axis; the two compose.
@inline _cellcoeff(x::AbstractVector, i) = @inbounds x[i]
@inline _cellcoeff(x, i) = x
@inline _cellcoeffs(c::NamedTuple, i) = map(x -> _cellcoeff(x, i), c)

# The per-neuron fused step body for neuron `i`: deliver + stimuli + accumulate + membrane + decay +
# threshold + reset + count. Written once as a plain `@inline` function so it drives both the GPU
# megakernel (`_fused_kernel!` below, one thread per neuron) and the CPU tight loop (`_tight_step!`,
# a plain Julia `for`/`@threads` loop). Each neuron writes only its own state, so the loop is
# embarrassingly parallel → bit-identical regardless of thread count or driver. Every external input is
# a stimulus in the `stimuli` tuple, applied at its compile-time point via the ctx unrolls (Stimuli.jl):
# `:current`/`:conductance` → itot/gtot, `:kick` → v after the synaptic fold, `:noise` → v at the membrane
# step; an absent kind folds to a strong-zero `false`, leaving its accumulator untouched.
# The fused step keeps `itot`/`gtot` in registers, so the array stores exist only so `Trace(:itot)` /
# `Trace(:gtot)` (or a `Probe`, whose `f` is opaque) can read them back. `_accum_sinks` passes `nothing`
# when nothing records them, folding both stores away: two N-length global stores per step, ~24% of a
# 10^6-neuron GPU step. Serial and Turbo genuinely read the arrays (`_accum_all!` / `_accum_base!`),
# so they are unaffected.
@inline _store_accum!(::Nothing, i, v) = nothing
@inline _store_accum!(a, i, v) = (@inbounds a[i] = v; nothing)
@inline _store_accum!(::Nothing, i, b, v) = nothing
@inline _store_accum!(a, i, b, v) = (@inbounds a[i, b] = v; nothing)
@inline _accum_sinks(integ) = _accum_sinks(Val(_any_reads_accum(typeof(integ.monitors))), integ)
@inline _accum_sinks(::Val{true}, integ) = (integ.itot, integ.gtot)
@inline _accum_sinks(::Val{false}, integ) = (nothing, nothing)

# Inline exp in the CPU LIF loop to avoid spilling the synapse state across a call per neuron.
@inline _inline_exp(x) = @inline exp(x)
@inline _fused_advance(V, m, v, w, gtot, itot, dt) = _advance_unit(m, v, w, gtot, itot, dt)
@inline _fused_advance(::Vector, m::LIF{T}, v, ::Nothing, gtot, itot, dt) where {T <: Union{Float32, Float64}} =
    (_coba_step(v, m.EL, m.R, m.τ, gtot, itot, dt, _inline_exp), nothing)

@inline function _fused_unit!(V, refrac, spiked, spike_count, stimuli, itotarr, gtotarr, syns, m, dt, n, t, aux, i)
    @inbounds begin
        v0 = V[i]
        r = refrac[i]
        z = zero(r)
        gtot = zero(eltype(V))
        # the per-neuron model: `_resolve(m, i) = m` for a scalar model (bit-identical), the i-th override values
        # for a Heterogeneous one.
        m_i = _resolve(m, i)
        x0 = stim_ctx(m_i, v0, i, 1, n, t, dt, 0)                    # :current/:kick/:conductance ctx (b=1, stream=0)
        itot = oftype(gtot, _stim_itot(stimuli, gtot, x0))           # itot base: first :current assigns
        # synaptic deliver + accumulate + decay, all against the frozen `v0`; jumps land below
        vj, gtot, itot = _syn_contribute(syns, x0, false, gtot, itot)
        # prescribed :conductance g(t), folded after synapse accumulation (a strong-zero identity when absent)
        Δg, Δi = _stim_gtot(stimuli, x0)
        gtot = _addcond(gtot, Δg)
        itot = _addcond(itot, Δi)
        # materialise the membrane accumulators so `Trace(:itot)`/`Trace(:gtot)` record real values under
        # the fused/GPU path too (bit-identical to what the Serial `_accum_all!` writes); one store each,
        # negligible against the membrane `exp`.
        _store_accum!(itotarr, i, itot)
        _store_accum!(gtotarr, i, gtot)
        v = (v0 + vj) + _stim_kick(stimuli, x0)                       # :jump synapses, then :kick stimuli → v
        # subthreshold (V, aux) advance + SDE noise (refractory clamps V to reset, no noise). For a
        # V-only model `aux` is `nothing`, which reduces to a plain `membrane_step`.
        w0 = _aux_read(aux, i)
        v_adv, w_adv = _fused_advance(V, m_i, v, w0, gtot, itot, dt)
        # :noise under the refractory gate; ctx carries the advanced v
        v = ifelse(r > z, reset_value(m_i), v_adv + _stim_noise(stimuli, stim_ctx(m_i, v_adv, i, 1, n, t, dt, 0)))
        r = _refrac_tick(r, dt)
        # threshold (respecting refractory), then reset + arm refractory + spike-triggered adaptation
        s = (r ≤ z) & threshold(m_i, v)
        v = ifelse(s, reset_value(m_i), v)
        w_new = _spike_aux(m_i, w_adv, s)
        r = s ? _refrac_arm(refractory(m_i), dt) : r         # a branch: the division runs for spiking neurons alone
        V[i] = v
        refrac[i] = r
        _aux_write!(aux, w_new, i)
        spiked[i] = s
        spike_count[i] += s                                          # always-on count (firing_rate)
    end
    return nothing
end

# The GPU megakernel: one thread per neuron, `offset` shifts a group's launch into its flat range.
# (`@index(Global)` on its own line: inlining the `+ offset` breaks KA's cartesian-context macro.)
@kernel function _fused_kernel!(V, refrac, spiked, spike_count, stimuli, itotarr, gtotarr, syns, m, dt, n, t, aux, offset)
    g = @index(Global)
    i = g + offset
    _fused_unit!(V, refrac, spiked, spike_count, stimuli, itotarr, gtotarr, syns, m, dt, n, t, aux, i)
end

# Launch the fused kernel (no synchronisation: it pipelines with the scatter and monitors on
# the device stream; host syncs happen at the windowed flush and at host reads). A single (scalar)
# model is one launch over `1:N` (offset 0); a `MultiModel` launches the same kernel once per group
# over the group's range with the group's concrete model (so each launch is monomorphic). The aux
# column is selected per group; `nothing` for a V-only group keeps its byte-identical fast path.
function _launch_fused!(integ::DewdropIntegrator)
    st = integ.state.state
    backend = get_backend(st.V)
    _launch_groups!(backend, integ.model, integ, st)
    return nothing
end

@inline _launch_groups!(backend, m::AbstractNeuronModel, integ, st) =
    _launch_group!(backend, m, integ, st, 0, size(st.V, 1))
@inline _launch_groups!(backend, mm::MultiModel, integ, st) =
    _launch_grouped!(backend, mm.models, mm.ranges, integ, st)
@inline _launch_grouped!(backend, ::Tuple{}, ::Tuple{}, integ, st) = nothing
@inline function _launch_grouped!(backend, models::Tuple, ranges::Tuple, integ, st)
    r = first(ranges)
    isempty(r) || _launch_group!(backend, first(models), integ, st, first(r) - 1, length(r))    # CUDA cannot launch 0 threads
    return _launch_grouped!(backend, Base.tail(models), Base.tail(ranges), integ, st)
end
@inline function _launch_group!(backend, m, integ, st, offset::Int, len::Int)
    ia, ga = _accum_sinks(integ)
    _fused_kernel!(backend)(
        st.V, st.refrac, integ.spiked, integ.spike_count, integ.stimuli, ia, ga,
        integ.syns, m, integ.dt, integ.n, _step_time(integ), _aux_col(st, m), offset;
        ndrange = len,
    )
    return nothing
end

# Scatter without the per-step host synchronisation (the launch-bound round-trip). Stream
# ordering keeps the next step's deliver correct; the host only reads at flush / solve-end.
@inline _propagate_nosync!(syn::AbstractSynapseState, integ) =
    _scatter_nosync!(syn.buf, syn.conn, integ.spiked, integ)
@inline _propagate_all_nosync!(s::Tuple, integ) = _foreach_tuple!(_propagate_nosync!, s, integ)

# One fused device step: dense megakernel → sparse scatter → monitors (the count is already in
# the megakernel, so `:record` here is just the monitors).
function _fused_step!(integ::DewdropIntegrator)
    _synprestep_all!(integ.syns, integ)         # streaming drives (host-side; the fused path has no global :deliver)
    _launch_fused!(integ)
    _propagate_step!(integ.compaction, integ)   # edge-parallel, or compacted if scatter = :compacted
    _record_all!(integ.monitors, integ)
    return nothing
end

# CPU tight step (backend = Fused): the same `_fused_unit!` body as the megakernel, driven by a
# plain Julia loop instead of KA; it drops the per-workitem KA machinery (measured ~2× over the
# KA.CPU megakernel and the multi-pass broadcast). Threaded when >1 thread; each neuron writes only
# its own state, so the dense loop is bit-identical regardless of thread count (only the existing
# threaded atomic scatter remains order-dependent). One range per group (MultiModel).
function _tight_step!(integ::DewdropIntegrator)
    st = integ.state.state
    _synprestep_all!(integ.syns, integ)         # streaming drives (the fused tight loop has no global :deliver)
    _tight_groups!(integ.model, integ, st)
    _propagate_step!(integ.compaction, integ)
    _record_all!(integ.monitors, integ)
    return nothing
end
@inline _tight_groups!(m::AbstractNeuronModel, integ, st) = _tight_range!(m, integ, st, 1, length(st.V))
@inline _tight_groups!(mm::MultiModel, integ, st) = _tight_grouped!(mm.models, mm.ranges, integ, st)
@inline _tight_grouped!(::Tuple{}, ::Tuple{}, integ, st) = nothing
@inline function _tight_grouped!(models::Tuple, ranges::Tuple, integ, st)
    r = first(ranges)
    _tight_range!(first(models), integ, st, first(r), last(r))
    return _tight_grouped!(Base.tail(models), Base.tail(ranges), integ, st)
end
# Thread the dense loop only if the work pays for the `@threads` dispatch of every step (5 µs on 2 threads, 25 µs on
# 16). Most neurons take 7 to 40 ns each, so `_TIGHT_MIN_PER_THREAD` of them per thread are enough. The loop of a `LIF`
# without random draws is vectorized and takes 0.5 ns, and more for each synapse and for coefficients that every neuron
# has to compute: with a conductance, or a `τ`, `R` or `tref` of its own. Its arrays must be plain, since others (sparse,
# or of `Real`s) take long to read. Bit-identical either way (the dense update is per-neuron-independent), so this only
# changes speed, never results.
const _TIGHT_MIN_PER_THREAD = 256
_threads_pay(m, syns, stimuli, N, nt) = N ≥ _TIGHT_MIN_PER_THREAD * nt
function _threads_pay(
        m::Union{LIF{T}, Heterogeneous{LIF{T}}}, syns::Tuple{Vararg{SynState}}, stimuli::Tuple{ConstantCurrent}, N, nt
    ) where {T <: Union{Float32, Float64}}
    N ≥ _TIGHT_MIN_PER_THREAD * nt || return false
    pays(ns) = N * ns ≥ 1000 * (10 + nt)
    ns = 0.5 + 0.85 * length(syns)
    (pays(ns) || !(_plain(m) && _plain(only(stimuli).input))) && return true
    return pays(ns + (T === Float32 ? 2.0 : 7.8)) && (_varies(m) || any(_shunts, syns))
end
_plain(::Union{Number, LIF}) = true
_plain(a::AbstractArray) = a isa Union{StridedArray, AbstractRange} && isbitstype(eltype(a))
_plain(h::Heterogeneous) = all(_plain, values(h.params))
_varies(::LIF) = false
_varies(h::Heterogeneous) = any(k -> k in (:τ, :R, :tref), keys(h.params))
_shunts(s::SynState) = _syn_couple(typeof(s.model)) === Val(:conductance)

function _tight_range!(m, integ::DewdropIntegrator, st, lo::Int, hi::Int)
    V, refrac, spiked, spike_count = st.V, st.refrac, integ.spiked, integ.spike_count
    stimuli, syns, dt, n = integ.stimuli, integ.syns, integ.dt, integ.n
    itotarr, gtotarr = _accum_sinks(integ)
    t, aux = _step_time(integ), _aux_col(st, m)
    if integ.threaded && Threads.nthreads() > 1 && _threads_pay(m, syns, stimuli, hi - lo + 1, Threads.nthreads())
        Threads.@threads for i in lo:hi
            _fused_unit!(V, refrac, spiked, spike_count, stimuli, itotarr, gtotarr, syns, m, dt, n, t, aux, i)
        end
    else
        @inbounds for i in lo:hi
            _fused_unit!(V, refrac, spiked, spike_count, stimuli, itotarr, gtotarr, syns, m, dt, n, t, aux, i)
        end
    end
    return nothing
end

# `backend = Turbo`: the deliver / accumulate / decay / scatter / monitor work stays scalar (it is not
# vectorisable: ring buffers, the projection tuple, the sparse scatter), and only the dense
# membrane + threshold + reset + count phase is replaced by a SIMD `@turbo` kernel chosen per model
# (`turbo_kernel`, registered by the LoopVectorization extension). So this orchestration lives in the
# core; the vectorised kernels live in the extension. `_check_backend` (init) guarantees a supported
# model + a loaded extension, so `turbo_kernel(...)` is non-`nothing` here.
function _turbo_step!(integ::DewdropIntegrator)
    run_phase!(Val(:deliver), integ)                       # ring → synaptic accumulators
    st = integ.state.state
    _accum_base!(integ, st.V)                              # itot ← input, gtot ← 0, + per-projection accumulate
    _deliver_jump_all!(integ.syns, integ)                  # :jump synapses → V, after the accumulate
    _apply_kicks!(integ.stimuli, st.V, integ.model, integ.n, _step_time(integ), integ.dt)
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
@inline _step_backend!(::Fused, ::_KA.CPU, integ::DewdropIntegrator) = _tight_step!(integ)
@inline _step_backend!(::Turbo, ::_KA.CPU, integ::DewdropIntegrator) =
    integ.dt isa Float16 ? _tight_step!(integ) : _turbo_step!(integ)                 # no SIMD in `Float16`

# Periodic device synchronisation (safety valve for long runs)
# The fused/batched device steps pipeline on one stream with no per-step host sync, so a long
# run with no monitor flush (which would otherwise drain the stream every window) can deep-queue
# kernels and pressure the driver's command buffer. Draining every `sync_every` steps bounds the
# queue at negligible cost (one round-trip per ~1000 steps). `sync_every = 0` disables it; on the
# CPU backend the broadcast step is synchronous, so there is nothing to drain (true no-op).
@inline _device_sync!(::_KA.CPU) = nothing
@inline _device_sync!(backend) = (applicable(synchronize, backend) && synchronize(backend); nothing)
@inline function _maybe_sync!(integ)
    se = integ.sync_every
    (se > 0 && integ.n % se == 0) || return nothing
    _device_sync!(get_backend(integ.state.state.V))
    return nothing
end
