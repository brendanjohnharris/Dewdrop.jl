# * Surrogate gradients on the CPU

"""
    threshold_voltage(model) -> V

The voltage at the center of the surrogate spike. This is `Vθ` for `LIF` and `AdaptLIF`, and `Vpeak`
for `AdEx`. Define it for a custom model alongside [`threshold`](@ref), which decides when it fires.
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

# Round the decay coefficients at the same precision as Serial.
@inline _syn_dt(::Differentiable{T, false}, dt) where {T} = _primal(dt)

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

# The optional smooth step keeps the original fused order of inputs and fractional reset.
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

# Use the model's exact reset and jump, including when v - (v - Vr) would round away Vr.
@inline function _hard_reset(m, v, w, r, dt, β)
    free = r ≤ zero(r)
    fired = free & threshold(m, _threshold_input(m, v))
    y = _logistic(β * (v - threshold_voltage(m)))
    s = free ? _with_gradient(oftype(v, fired), oftype(v, y)) : zero(v)
    vr = reset_value(m)
    v1 = _with_gradient(ifelse(fired, vr, v), v - s * (v - vr))
    w1 = _with_gradient(_spike_aux(m, w, fired), _diff_spike_aux(m, w, s))
    r1 = fired ? _refrac_arm(_primal(refractory(m)), _primal(dt)) : _primal(r)
    return v1, w1, r1, s
end
@inline _threshold_input(m, v) = v

# Only a fixed-point ring without derivatives can skip a silent neuron. In reverse mode
# even an exact zero can carry a derivative back to the presynaptic voltage.
@inline function _surrogate_scatter!(buf::DelayBuffer, conn::SparseCSR, spiked, now::Integer)
    isempty(conn.weight) && return nothing
    @inbounds for pre in eachindex(spiked)
        s = spiked[pre]
        eltype(buf.slots) <: Integer && iszero(s) && continue
        for e in conn.rowptr[pre]:(conn.rowptr[pre + 1] - 1)
            deposit!(buf, now, conn.post[e], conn.weight[e] * s, conn.delay[e])
        end
    end
    return nothing
end
@inline _surrogate_propagate!(syn::AbstractSynapseState, integ) =
    _surrogate_scatter!(syn.buf, syn.conn, integ.spiked, integ.n)

# The numerical cutoff must not cancel the derivative of V - Vpeak on a firing step.
@inline _training_V(m, args...) = _step_V(m, args...)
@inline function _training_V(m::AdEx, args...)
    v = _adex_voltage(m, args...)
    return _with_gradient(_adex_cutoff(m, v), v)
end

# Accumulate both components together without allocating a vector of pairs.
@inline _training_gtot!(g, I, stimuli, V, m, n, t, dt) =
    _foreach_tuple!(_training_conductance!, stimuli, g, I, V, m, n, t, dt)
@inline function _training_conductance!(s, g, I, V, m, n, t, dt)
    stim_point(typeof(s)) === Val(:conductance) || return nothing
    @inbounds for i in eachindex(V)
        Δg, Δi = _cond_bc(s, m, V[i], i, n, t, dt)
        g[i] += Δg
        I[i] += Δi
    end
    return nothing
end

# Use Serial's order of additions even for several jumps, conductances or noises in one step.
function _diff_step!(backend::Differentiable{T, false}, integ) where {T}
    run_phase!(Val(:deliver), integ)
    _integrate!(integ, _training_gtot!, _training_V)
    st = integ.state.state
    aux = _aux_col(st, integ.model)
    @inbounds for i in eachindex(st.V)
        v, w, r, s = _hard_reset(integ.model, st.V[i], _aux_read(aux, i), st.refrac[i], integ.dt, backend.β)
        st.V[i] = v
        st.refrac[i] = r
        _aux_write!(aux, w, i)
        integ.spiked[i] = s
        integ.spike_count[i] += s
    end
    return nothing
end

function _diff_step!(backend::Differentiable{T, true}, integ) where {T}
    st = integ.state.state
    m = integ.model
    V, refrac, spiked, spike_count = st.V, st.refrac, integ.spiked, integ.spike_count
    stimuli, syns, dt, n = integ.stimuli, integ.syns, integ.dt, integ.n
    t, aux = _step_time(integ), _aux_col(st, m)
    β = backend.β
    _synprestep_all!(integ.syns, integ)                             # streaming drives generate their events
    @inbounds for i in 1:length(V)
        _diff_unit!(V, refrac, spiked, spike_count, stimuli, syns, m, dt, n, t, aux, β, i)
    end
    return nothing
end

@inline function _step_backend!(backend::Differentiable, ::_KA.CPU, integ::DewdropIntegrator)
    _diff_step!(backend, integ)
    _foreach_tuple!(_surrogate_propagate!, integ.syns, integ)
    _record_all!(integ.monitors, integ)
    return nothing
end
