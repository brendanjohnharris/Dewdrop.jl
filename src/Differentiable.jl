# * Surrogate gradients on the CPU

"""
    threshold_voltage(model) -> V

The voltage at the center of the logistic curve from which [`Differentiable`](@ref) takes the derivative of a spike,
or a fractional spike. This is `Vθ` for `LIF`, `AdaptLIF` and `FNSNeuron`, and `Vpeak` for `AdEx`. [`@neuron`](@ref) defines it for
thresholds such as `V ≥ x`. Define it for another model alongside [`threshold`](@ref), which decides when it fires.
"""
function threshold_voltage end
public threshold_voltage
@inline threshold_voltage(m::Union{LIF, AdaptLIF, FNSNeuron}) = m.Vθ
@inline threshold_voltage(m::AdEx) = m.Vpeak

struct SurrogateSpikes{T}
    β::T
end
struct FractionalSpikes{T}
    β::T
end
@inline _spike_rule(b::Differentiable{T, false}) where {T} = SurrogateSpikes(b.β)
@inline _spike_rule(b::Differentiable{T, true}) where {T} = FractionalSpikes(b.β)

# Take the value of x and the derivatives of y. Plain numbers need only the first argument.
@inline _with_gradient(x::AbstractFloat, y::AbstractFloat) = x
@noinline _with_gradient(x, y) = throw(        # returning x would lose the gradient without a sign
    ArgumentError("training has no derivative rule for $(typeof(y)). Load ForwardDiff or Enzyme, and run Pkg.resolve() if one is loaded already.")
)
@inline _primal(x) = x

# Exponentiate only nonpositive arguments. Even a finite exp(-x) can overflow when
# multiplied by the incoming derivative before the reciprocal is differentiated.
@inline function _logistic(x)
    if x < zero(x)
        e = _inline_exp(x)
        return e / (one(e) + e)
    end
    return inv(one(x) + _inline_exp(-x))
end

# Interpolate each variable between its values before and after a spike.
@inline _fractional(m, cell, reset, s) = _map_values((x, y) -> x - s * (x - y), cell, reset)
# Keep the increment itself, since (w + b) - w can lose bits of b.
@inline _fractional(m::Union{AdaptLIF, AdEx, FNSNeuron}, cell, reset, s) =
    (; V = cell.V - s * (cell.V - reset.V), w = cell.w + s * spike_increment(m))

# A soft spike arms the timer in part, with a derivative that counting steps would lose. Only a time that is a whole
# number of steps but for rounding is counted, so that the neuron is held for no step more than after a hard spike.
@inline function _soft_tick(r, dt)
    r1, counted = r - dt, _refrac_tick(r, dt)
    return ifelse(abs(r1 - counted) ≤ dt / 1000 + 2 * eps(typeof(r)) * r, counted, max(r1, zero(r1)))
end

# Only a neuron that could spike has a jump, which may be undefined at the voltage of a refractory one.
@inline _jumped(m, cell, free) = free ? _map_values(oftype, cell, spike_state(m, cell)) : cell

# Fractional spikes for finite differences: value and derivative agree, so keep the precision of wider inputs.
@inline _rounded(::FractionalSpikes, m, cell, next) = _map_values((x, y) -> convert(promote_type(typeof(x), typeof(y)), y), cell, next)
@inline function _reset(rule::FractionalSpikes, m, cell, r, dt)
    r = _soft_tick(r, dt)
    free = r ≤ zero(r)
    s = oftype(cell.V, free) * _logistic(rule.β * (cell.V - threshold_voltage(m)))
    next = _fractional(m, cell, _jumped(m, cell, free), s)
    return next, r + s * (_refrac_arm(refractory(m), dt) - r), s
end

# Use the model's exact reset and jump, including when v - (v - Vr) would round away Vr.
@inline function _reset(rule::SurrogateSpikes, m, cell, r, dt)
    v = cell.V
    r1, fired, free = _hard_reset(m, _primal(r), dt, _threshold_input(m, v), _primal(refractory(m)))
    y = _logistic(rule.β * (v - threshold_voltage(m)))
    s = free ? _with_gradient(oftype(v, fired), oftype(v, y)) : zero(v)
    reset = _jumped(m, cell, free)
    next = _map_values(_with_gradient, ifelse(fired, reset, cell), _fractional(m, cell, reset, s))
    return next, r1, s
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
@inline function _advance_unit(::SurrogateSpikes, m::AdEx, cell::NamedTuple{(:V, :w)}, gtot, itot, dt)
    w = _step_w(m, cell.V, cell.w, dt)
    v = _adex_voltage(m, cell.V, w, gtot, itot, dt)
    return (; V = _with_gradient(_adex_cutoff(m, v), v), w)
end

_check_record(::SimBackend, monitor) = nothing
_check_record(::Differentiable{T, true}, ::PerUnitMonitor{SpikeSrc}) where {T} = throw(
    ArgumentError("`Spikes()` records whole spikes, and `smooth = true` gives fractions. Record `Aggregate(Spikes(), sum)`, or read `spike_count`.")
)

@inline _threaded(integ, ::Union{SurrogateSpikes, FractionalSpikes}) = false
@inline _propagate_step!(::Union{SurrogateSpikes, FractionalSpikes}, integ) =
    _foreach_tuple!(_surrogate_propagate!, integ.syns, integ)
@inline _step_backend!(backend::Differentiable, ::_KA.CPU, integ::DewdropIntegrator) =
    _fused_step!(integ, _spike_rule(backend))
