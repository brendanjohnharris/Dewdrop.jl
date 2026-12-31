module EnzymeCoreExt

using Dewdrop
using EnzymeCore: EnzymeRules

EnzymeRules.@easy_rule(Dewdrop._with_gradient(x::AbstractFloat, y::AbstractFloat), (zero(x), one(y)))
EnzymeRules.inactive(::typeof(Dewdrop._primal), x::AbstractFloat) = true

end
