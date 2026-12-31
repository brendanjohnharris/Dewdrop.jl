module EnzymeCoreExt

using Dewdrop
using EnzymeCore: EnzymeRules, within_autodiff

EnzymeRules.@easy_rule(Dewdrop._with_gradient(x::AbstractFloat, y::AbstractFloat), (zero(x), one(y)))
EnzymeRules.inactive(::typeof(Dewdrop._primal), x::AbstractFloat) = true

# Rounding to an integer would cut the gradient. Carry the unrounded sum alongside
# the exact counts during differentiation and use only its derivative at delivery.
struct Slot{T}
    count::Dewdrop.FPCount
    weight::T
end
@inline Dewdrop._ring_eltype(::Type{T}) where {T <: Union{Float32, Float64}} =
    within_autodiff() ? Slot{T} : Dewdrop.FPCount
@inline Base.zero(::Type{Slot{T}}) where {T} = Slot(zero(Dewdrop.FPCount), zero(T))
@inline Base.:+(a::Slot, b::Slot) = Slot(a.count + b.count, a.weight + b.weight)
@inline Dewdrop._fp_quantise(::Type{Slot{T}}, w, scale) where {T} =
    Slot(Dewdrop._fp_quantise(Dewdrop.FPCount, w, scale), T(w))
@inline Base.:*(x::Slot, inv_scale::Real) = Dewdrop._with_gradient(x.count * inv_scale, x.weight)
@inline Dewdrop._fp_value(x::Slot, scale) = x * inv(scale)

end
