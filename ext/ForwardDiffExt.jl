module ForwardDiffExt

using Dewdrop
using ForwardDiff: Dual, value, partials

@inline Dewdrop._primal(x::Dual) = Dewdrop._primal(value(x))
@inline Dewdrop._with_gradient(x, y::Dual{Tag}) where {Tag} =
    Dual{Tag}(Dewdrop._with_gradient(value(x), value(y)), partials(y))

@inline Dewdrop._samples(::Dewdrop.SpikeSrc, vals::AbstractVector{<:Dual}) = Base.broadcasted(Dewdrop._primal, vals)

# ForwardDiff breaks ties by the partials. Give the model its own threshold on a tie,
# so both strict and inclusive predicates make the same decision as on plain numbers.
@inline function Dewdrop._threshold_input(m, v::Dual)
    θ = Dewdrop.threshold_voltage(m)
    return Dewdrop._primal(v) == Dewdrop._primal(θ) ? oftype(v, θ) : v
end

# Draw at the network's precision. The sample is constant, its amplitude need not be.
@inline Dewdrop.draw_normal(::Type{D}, seed::Integer, n::Integer, i::Integer, b::Integer) where {T, D <: Dual{<:Any, T}} =
    D(Dewdrop.draw_normal(T, seed, n, i, b))
@inline Dewdrop.draw_uniform(::Type{D}, seed::Integer, n::Integer, i::Integer) where {T, D <: Dual{<:Any, T}} =
    D(Dewdrop.draw_uniform(T, seed, n, i))

end
