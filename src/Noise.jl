# The other neuron models and @neuron supply their own membrane time constants.
@inline _tau(m::LIF) = m.τ

@inline _strength(σ::Union{Number, AbstractVector}, x) = _binputval(σ, x.i, x.b)
@inline _strength(f, x) = to_noise(_call_it(f, x))

# Exact Ornstein-Uhlenbeck increment. For a linear membrane the variance of the
# increment replaces the fraction 1 - exp(-2dt/τ) lost to the drift each step.
@inline function stim_noise(w::WhiteNoise, x, neuron = x.i)
    dt = x.dt
    σ = _narrow(typeof(dt), _strength(w.σ, x))
    iszero(σ) && return -zero(dt)    # adding -0.0 preserves either sign of zero
    τ = _tau(x.m)
    s = σ * sqrt((τ / 2) * (-expm1(-2 * dt / τ)))
    return s * draw_normal(typeof(dt), w.seed, x.n, neuron, x.stream)
end
