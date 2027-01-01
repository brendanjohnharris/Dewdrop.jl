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

# Exponentiate only nonpositive arguments. Even a finite exp(-x) can overflow when
# multiplied by the incoming derivative before the reciprocal is differentiated.
@inline function _logistic(x)
    if x < zero(x)
        e = exp(x)
        return e / (one(e) + e)
    end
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

# Fractional spikes for finite differences: value and derivative agree.
@inline function _soft_reset(m, v, w, r, dt, β)
    s = oftype(v, r ≤ zero(r)) * _logistic(β * (v - threshold_voltage(m)))
    v1 = v - s * (v - reset_value(m))
    return v1, _diff_spike_aux(m, w, s), r + s * (_refrac_arm(refractory(m), dt) - r), s
end

# Use the model's exact reset and jump, including when v - (v - Vr) would round away Vr.
@inline function _hard_reset(m, v, w, r, dt, β)
    free = r ≤ zero(r)
    fired = free & threshold(m, _threshold_input(m, v))
    y = _logistic(β * (v - threshold_voltage(m)))
    s = free ? _with_gradient(oftype(v, fired), oftype(v, y)) : zero(v)
    vr = oftype(v, reset_value(m))
    v1 = _with_gradient(ifelse(fired, vr, v), v - s * (v - vr))
    w1 = _with_gradient(_spike_aux(m, w, fired), _diff_spike_aux(m, w, s))
    r1 = fired ? _refrac_arm(_primal(refractory(m)), dt) : _primal(r)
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

_check_record(::SimBackend, monitor) = nothing
_check_record(::Differentiable{T, true}, ::PerUnitMonitor{SpikeSrc}) where {T} = throw(
    ArgumentError("`Spikes()` records whole spikes, and `smooth = true` gives fractions. Record `Aggregate(Spikes(), sum)`, or read `spike_count`.")
)

# The phases of Serial, with a spike that carries a derivative.
function _step_backend!(backend::Differentiable{T, Smooth}, ::_KA.CPU, integ::DewdropIntegrator) where {T, Smooth}
    run_phase!(Val(:deliver), integ)
    Smooth ? _integrate!(integ, _step_V, _soft_tick) : _integrate!(integ, _training_V, _refrac_tick)
    reset = Smooth ? _soft_reset : _hard_reset
    st = integ.state.state
    aux = _aux_col(st, integ.model)
    @inbounds for i in eachindex(st.V)
        v, w, r, s = reset(integ.model, st.V[i], _aux_read(aux, i), st.refrac[i], integ.dt, backend.β)
        st.V[i] = v
        st.refrac[i] = r
        _aux_write!(aux, w, i)
        integ.spiked[i] = s
        integ.spike_count[i] += s
    end
    _foreach_tuple!(_surrogate_propagate!, integ.syns, integ)
    _record_all!(integ.monitors, integ)
    return nothing
end
