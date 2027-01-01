# * @neuron: linear neuron models

# Rewrite parameter symbols to `m.<param>` field accesses; leave reserved args (V, I) and
# everything else (functions, literals) untouched.
_subparams(ex, ::Vector{Symbol}) = ex
_subparams(ex::Symbol, params::Vector{Symbol}) = ex in params ? :(m.$ex) : ex
_subparams(ex::Expr, params::Vector{Symbol}) = Expr(ex.head, map(a -> _subparams(a, params), ex.args)...)
_mentions(ex, names) = ex in names || (ex isa Expr && any(a -> _mentions(a, names), ex.args))
_has_unit(ex) = Meta.isexpr(ex, :macrocall) && ex.args[1] === Symbol("@u_str") || ex isa Expr && any(_has_unit, ex.args)

# The method of `threshold_voltage` for a predicate that compares `V` with an expression without `V`; else `nothing`.
function _threshold_voltage(name, ex)
    Meta.isexpr(ex, :call, 3) || return nothing
    op, left, right = ex.args
    x = if left === :V && op in (:≥, :>=, :>)
        right
    elseif right === :V && op in (:≤, :<=, :<)
        left
    else
        return nothing
    end
    _mentions(x, (:V,)) && return nothing
    D = @__MODULE__
    return :(@inline $D.threshold_voltage(m::$name) = Base.convert($D.float_type(m), $x))
end

"""
    @neuron Name begin ... end

Define a linear (LIF-family) neuron model from hook expressions, without the struct + interface
boilerplate. The block lists `@parameters`, `@state`, and the membrane hooks `@asymptote`,
`@resistance`, `@timeconstant`, `@threshold`, `@reset` and `@refractory`; parameter symbols in any
expression are rewritten to field accesses `m.<param>`. The membrane must be linear in `V` (the exact
propagator applies), so `@resistance` and `@timeconstant` are expressions of the parameters alone, such as
`1 / g` and `C / g`. Generated models run on [`Serial`](@ref) and [`Fused`](@ref). [`Turbo`](@ref) needs a
SIMD kernel for the model.

The hook expressions compute with plain numbers in Dewdrop's [units](@ref Units). With `Unitful` loaded, a default such
as `τ = 20.0u"ms"` and the values given to the constructor may have units; a parameter whose default is written with a
unit refuses values of another dimension.

For [`Differentiable`](@ref), the macro defines [`threshold_voltage`](@ref) if `@threshold` compares `V` with
an expression without `V`, such as `V ≥ Vθ` or `Vθ < V`. For another predicate, define the method yourself.

    @neuron MyLIF begin
        @parameters   τ=20.0 EL=-60.0 Vθ=-50.0 Vr=-60.0 R=1.0 tref=5.0
        @state        V refrac
        @asymptote    EL + R * I     # steady-state V for total input current I
        @resistance   R              # ∂V∞/∂I: couples COBA synapses
        @timeconstant τ
        @threshold    V ≥ Vθ
        @reset        Vr
        @refractory   tref
    end
"""
macro neuron(name, block)
    params = Symbol[]
    kwargs = Any[]            # constructor keyword args (with defaults where given)
    states = Symbol[]
    asym = Rparam = τparam = thr = rst = refr = nothing
    for line in block.args
        (line isa Expr && line.head === :macrocall) || continue
        mname = line.args[1]::Symbol
        args = line.args[3:end]                      # past the macro symbol + LineNumberNode
        if mname === Symbol("@parameters")
            for a in args
                if a isa Symbol
                    push!(params, a); push!(kwargs, a)
                elseif a isa Expr && a.head === :(=)
                    push!(params, a.args[1]); push!(kwargs, Expr(:kw, a.args[1], a.args[2]))
                end
            end
        elseif mname === Symbol("@state")
            append!(states, args)
        elseif mname === Symbol("@asymptote")
            asym = args[1]
        elseif mname === Symbol("@resistance")
            Rparam = args[1]
        elseif mname === Symbol("@timeconstant")
            τparam = args[1]
        elseif mname === Symbol("@threshold")
            thr = args[1]
        elseif mname === Symbol("@reset")
            rst = args[1]
        elseif mname === Symbol("@refractory")
            refr = args[1]
        end
    end
    any(isnothing, (asym, Rparam, τparam, thr, rst, refr)) &&
        error("@neuron $name: needs @asymptote, @resistance, @timeconstant, @threshold, @reset and @refractory")
    # `_subparams` rewrites every parameter symbol to `m.<param>`, which would silently replace the
    # reserved hook arguments in the membrane expressions with a constant field.
    clash = intersect(params, (:V, :I))
    isempty(clash) ||
        error("@neuron $name: parameter name(s) $(join(clash, ", ")) shadow the reserved `V` (membrane) and `I` (total input current)")

    # Interpolate the module itself rather than the name `Dewdrop`: the whole quote is escaped into the
    # caller's scope, where `using Dewdrop: @neuron` leaves no binding for that name.
    D = @__MODULE__
    fields = [:($p::T) for p in params]
    # A default written with a unit, as in `EL = -70.0u"mV"`, fixes the dimension of its parameter, and so does one that
    # builds on such defaults, as in `Vθ = EL + 20.0u"mV"`. No other default is evaluated before its model is made.
    fixed = Expr[]
    for kw in filter(kw -> kw isa Expr, kwargs)
        p, default = kw.args
        known = first.(getfield.(fixed, :args))
        _has_unit(default) && issubset(filter(q -> _mentions(default, (q,)), params), known) && push!(fixed, :($p = $default))
    end
    units = [Expr(:kw, ex.args[1], :($D._like($(ex.args[1])))) for ex in fixed]
    statetuple = Expr(:tuple, QuoteNode.(states)...)
    sa, st, sr, sf = _subparams(asym, params), _subparams(thr, params),
        _subparams(rst, params), _subparams(refr, params)
    sR, sτ = _subparams(Rparam, params), _subparams(τparam, params)
    for (hook, ex, s) in (("@resistance", Rparam, sR), ("@timeconstant", τparam, sτ))
        _mentions(s, (:V, :I, :gtot, :itot, :dt)) &&   # bound in `membrane_step`, so these would be used silently
            error("@neuron $name: $hook must be an expression of the parameters alone (got `$ex`), since the propagator holds it constant over a step")
    end

    return esc(
        quote
            struct $name{T} <: $D.AbstractNeuronModel
                $(fields...)
            end
            # floats: all-integer defaults would otherwise give a `{Int}` model, hence integer
            # state columns, hence an InexactError on the first membrane store.
            $name(; $(kwargs...)) = $name($D._promote_float($D._plain($name, (; $(params...)))...)...)
            let units = let $(fixed...)
                    (; $(units...))
                end
                $D._parameter_units(::Type{<:$name}) = units
            end
            $D.statevars(::Type{<:$name}) = $statetuple
            $D.float_type(::$name{T}) where {T} = T
            @inline $D.asymptote(m::$name, I) = $sa
            # The default initial V. The generic `_resting` reads a field named `EL`, which a model is
            # free not to have; the asymptote at zero input is the resting potential, whatever it is called.
            @inline $D._resting(m::$name) = $D.asymptote(m, 0)
            @inline $D.membrane_step(m::$name, V, gtot, itot, dt) =
                $D._linear_membrane_step($D.asymptote(m, itot), Base.convert($D.float_type(m), $sR), $D._tau(m), V, gtot, dt)
            @inline $D._tau(m::$name) = Base.convert($D.float_type(m), $sτ)   # SDE noise needs the membrane time constant
            @inline $D.threshold(m::$name, V) = $st
            $(_threshold_voltage(name, st))
            @inline $D.reset_value(m::$name) = $sr
            @inline $D.refractory(m::$name) = $sf
            $D._cell_ns(::$name) = 0.5         # its loop vectorizes like that of `LIF`
            $name
        end
    )
end
export @neuron
