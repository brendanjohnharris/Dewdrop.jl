# * Differentiable execution backend (surrogate-gradient SNN).
#
# `backend = Differentiable()` makes a CPU forward pass automatically differentiable so a scalar loss
# can be back-propagated to the model parameters through the whole time loop (gradient-based fitting and
# surrogate-gradient training). It is a separate step path, so the default `_fused_unit!` / `_tight_step!`
# carry none of its cost.
#
# Only two things differ from the ordinary step:
#   1. the discontinuous spike (hard threshold + reset + integer count) becomes a smooth fast-sigmoid
#      surrogate + soft reset + real-valued count (this file);
#   2. `spiked` / `spike_count` take the state float type so a `Dual`/`Active` eltype flows (Backends.jl
#      `_spiked_eltype` / `_count_eltype`, wired through `init`).
# The eltype-genericity needed for AD is already in the engine: `float_type(model)` flows to every state
# column via `Population`/`allocate`, so a `Dual`-typed model gives a `Dual`-typed run with no further
# change. Pair with `ForwardDiff` (few parameters) or `Enzyme` reverse-mode (many; the scalable path).
#
# The surrogate-weighted scatter (`slots += weight·s_pre`, `_surrogate_scatter!` below) makes synaptic
# weights trainable in connected / recurrent nets: build the connectome with a `Dual`/`Active` weight eltype
# and the gradient flows to the weights (and, through `s_pre`, back to the presynaptic voltages).

# the surrogate: a smooth, in-[0,1] replacement for the Heaviside threshold at the model's Vθ
"""
    threshold_voltage(model) -> V

The voltage the surrogate spike centres on (the model's spike threshold). Default models: `LIF`/`AdaptLIF`
fire at `Vθ`, `AdEx` at `Vpeak`. Define a method for a custom model to make it trainable.
"""
function threshold_voltage end
@inline threshold_voltage(m::LIF) = m.Vθ
@inline threshold_voltage(m::AdaptLIF) = m.Vθ
@inline threshold_voltage(m::AdEx) = m.Vpeak

# Take the value of x and the derivatives of y. Plain numbers need only the first argument.
@inline _with_gradient(x::AbstractFloat, y::AbstractFloat) = x
@inline _with_gradient(::Nothing, ::Nothing) = nothing            # a model without adaptation
@noinline _with_gradient(x, y) = throw(        # returning x would lose the gradient without a sign
    ArgumentError("training has no derivative rule for $(typeof(y)). Load ForwardDiff or Enzyme, and run Pkg.resolve() if one is loaded already.")
)
@inline _primal(x) = x

# Exponentiate only nonpositive arguments. Even a finite exp(-x) can overflow when
# multiplied by the incoming derivative before the reciprocal is differentiated.
@inline function _logistic(x)
    if x < zero(x)
        e = exp(x)
        return e / (one(e) + e)
    end
    return inv(one(x) + exp(-x))
end

# The smooth run keeps its previous rounding where exp is finite. The derivative of
# inv can underflow earlier than that, when it squares the reciprocal.
@inline function surrogate_spike(m, v, β)
    x = β * (v - threshold_voltage(m))
    limit = log(floatmax(typeof(float(_primal(x)))))
    _primal(x) ≤ -limit && return _logistic(x)
    _primal(x) < -limit / 2 && return _with_gradient(inv(one(x) + exp(-_primal(x))), _logistic(x))
    return inv(one(x) + exp(-x))
end

@inline _diff_spike_aux(m, ::Nothing, s) = nothing
@inline _diff_spike_aux(m, w, s) = w + s * spike_increment(m)

# A soft spike arms the timer in part, with a derivative that counting steps would lose. Only a time that is a whole
# number of steps but for rounding is counted, so that the neuron is held for no step more than after a hard spike.
@inline function _soft_tick(r, dt)
    r1, counted = r - dt, _refrac_tick(r, dt)
    return ifelse(abs(r1 - counted) ≤ dt / 1000 + 2 * eps(typeof(r)) * r, counted, max(r1, zero(r1)))
end

# One surrogate per-neuron step. Identical to `_fused_unit!` up to the spike block (marked below), which
# swaps the hard threshold + reset + integer count for the smooth surrogate + soft reset + real count.
@inline function _diff_unit!(V, refrac, spiked, spike_count, stimuli, syns, m, dt, n, t, aux, β, i)
    @inbounds begin
        v0 = V[i]
        r = refrac[i]
        z = zero(r)
        gtot = zero(eltype(V))
        x0 = stim_ctx(m, v0, i, 1, n, t, dt, 0)
        itot = oftype(gtot, _stim_itot(stimuli, gtot, x0))
        vj, gtot, itot = _syn_contribute(syns, x0, false, gtot, itot)   # no-op for an unconnected population
        Δg, Δi = _stim_gtot(stimuli, x0)
        gtot = _addcond(gtot, Δg)
        itot = _addcond(itot, Δi)
        v = (v0 + vj) + _stim_kick(stimuli, x0)
        m_i = _resolve(m, i)
        w0 = _aux_read(aux, i)
        v_adv, w_adv = _advance_unit(m_i, v, w0, gtot, itot, dt)
        v = ifelse(r > z, reset_value(m_i), v_adv + _stim_noise(stimuli, stim_ctx(m_i, v_adv, i, 1, n, t, dt, 0)))
        r = _soft_tick(r, dt)
        # surrogate spike block (the only difference from `_fused_unit!`)
        s = oftype(v, r ≤ z) * surrogate_spike(m_i, v, β)            # refractory-gated smooth spike ∈ [0,1)
        v = v - s * (v - reset_value(m_i))                           # soft reset (→ hard reset as s → 1)
        w_new = _diff_spike_aux(m_i, w_adv, s)                       # soft adaptation increment
        r = r + s * (_refrac_arm(refractory(m_i), dt) - r)           # soft refractory arm
        V[i] = v
        refrac[i] = r
        _aux_write!(aux, w_new, i)
        spiked[i] = s
        spike_count[i] += s                                          # real-valued surrogate count
    end
    return nothing
end

"""
    _surrogate_scatter!(buf, conn, spiked, now)

Deposit `weight·s_pre` into the delay ring, ungated: the seam that makes synaptic weights trainable
in a connected network.

The regular `scatter!` gates on `spiked[pre] || continue`, a branch a real-valued or `Dual`
surrogate spike cannot take. Here `iszero(s)` short-circuits only the exact zeros, which for a
logistic surrogate means the refractory-gated rows and the far-subthreshold ones that underflow. A
quiescent neuron just below threshold still carries a tiny non-zero `s`, so this walks most rows on
most steps: the cost is O(edges) per step rather than O(spikes·degree). That is acceptable for the
small networks this backend targets, and a magnitude threshold would recover the sparsity at the
price of dropping small gradient contributions.

The walk is serial per edge, so it needs no atomics and stays AD-safe (the differentiable path is
CPU-only and single-threaded). It differentiates through both `weight[e]`, giving trainable synapses
when the connectome weight has a `Dual`/`Active` eltype, and the presynaptic surrogate spike `s_pre`,
so gradients reach the presynaptic voltages; the scatter's adjoint is a gather, which the AD handles
implicitly.
"""
@inline function _surrogate_scatter!(buf::DelayBuffer, conn::SparseCSR, spiked, now::Integer)
    # A `Dual`/`Active` run gets a value ring (`_ring_eltype`), so `_fp_quantise` is the identity here
    # and the gradient flows through untouched; rounding to fixed point would kill it. This path is
    # CPU-serial anyway, so it is already order-deterministic and gains nothing from quantisation.
    slots, L, scale = buf.slots, buf.L, buf.scale
    rowptr, post, weight, delay = conn.rowptr, conn.post, conn.weight, conn.delay
    n = Int(now)
    @inbounds for pre in eachindex(spiked)
        s = spiked[pre]
        iszero(s) && continue
        for e in rowptr[pre]:(rowptr[pre + 1] - 1)
            slots[post[e], mod(n + delay[e], L) + 1] += _fp_quantise(eltype(slots), weight[e] * s, scale)
        end
    end
    return nothing
end
@inline _surrogate_propagate!(syn::AbstractSynapseState, integ) = (_surrogate_scatter!(syn.buf, syn.conn, integ.spiked, integ.n); nothing)
@inline _surrogate_propagate_all!(s::Tuple, integ) = _foreach_tuple!(_surrogate_propagate!, s, integ)

# Surrogate dense pass: single-threaded (clean for AD; the differentiable nets are small), then the
# surrogate-weighted scatter (a no-op for an unconnected population; the trainable-synapse seam for a
# connected one) and monitors. Mirrors `_tight_step!`.
function _diff_step!(integ::DewdropIntegrator)
    st = integ.state.state
    m = integ.model
    V, refrac, spiked, spike_count = st.V, st.refrac, integ.spiked, integ.spike_count
    stimuli, syns, dt, n = integ.stimuli, integ.syns, integ.dt, integ.n
    t, aux = _step_time(integ), _aux_col(st, m)
    β = integ.backend.β
    _synprestep_all!(integ.syns, integ)                             # streaming drives generate their events
    @inbounds for i in 1:length(V)
        _diff_unit!(V, refrac, spiked, spike_count, stimuli, syns, m, dt, n, t, aux, β, i)
    end
    _surrogate_propagate_all!(integ.syns, integ)                    # ungated weighted deposit (connected training)
    _record_all!(integ.monitors, integ)
    return nothing
end

# route the canonical-schedule CPU step to the surrogate path for `backend = Differentiable()`.
@inline _step_backend!(::Differentiable, ::_KA.CPU, integ::DewdropIntegrator) = _diff_step!(integ)
