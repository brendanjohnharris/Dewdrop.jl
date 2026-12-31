module ForwardDiffExt

using Dewdrop
using ForwardDiff: Dual, value, partials

@inline Dewdrop._primal(x::Dual) = Dewdrop._primal(value(x))
@inline Dewdrop._with_gradient(x, y::Dual{Tag}) where {Tag} =
    Dual{Tag}(Dewdrop._with_gradient(value(x), value(y)), partials(y))

end
