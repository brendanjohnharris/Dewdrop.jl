# * @neuron: linear neuron models

# Rewrite parameter symbols to `m.<param>` field accesses; leave reserved args (V, I) and
# everything else (functions, literals) untouched.
_subparams(ex, params, m = :m) = ex
_subparams(ex::Symbol, params, m = :m) = ex in params ? :($m.$ex) : ex
_subparams(ex::Expr, params, m = :m) = Expr(ex.head, map(a -> _subparams(a, params, m), ex.args)...)
_mentions(ex, names) = ex in names || (ex isa Expr && any(a -> _mentions(a, names), ex.args))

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

const _NEURON_LINES = "Each line starts with @parameters, @state, @step, @jump, @asymptote, @resistance, @timeconstant, @threshold, @reset or @refractory."

"""
    @neuron Name begin ... end

Define a model with a linear membrane. Give its parameters, state variables and the six
membrane expressions as below. The exact voltage step requires a resistance and time
constant that depend only on the parameters. [`Turbo`](@ref) needs a SIMD kernel for the model.

For each variable in `@state` besides `V` and `refrac`, give one assignment such as
`@step u = u * exp(-dt / τu)`. Each step can read the parameters, the state, `dt`, `gtot`
and the total current `I`. Steps run in order before the voltage step. Use the new values
in `@asymptote`. Optional assignments such as `@jump u = u + b` run in order at a spike,
before `@reset`, and read the state and the parameters. For another order, write
[`step_state`](@ref) and [`spike_state`](@ref) directly.

The hook expressions compute with plain numbers in Dewdrop's [units](@ref Units). With `Unitful` loaded, a default such
as `τ = 20.0u"ms"` and the values given to the constructor may have units; a parameter whose default has a unit refuses
values of another dimension.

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
    steps, jumps = Expr[], Expr[]
    asym = Rparam = τparam = thr = rst = refr = nothing
    for line in block.args
        line isa LineNumberNode && continue
        Meta.isexpr(line, :macrocall) || throw(ArgumentError("@neuron $name cannot read `$line`. $_NEURON_LINES"))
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
        elseif mname in (Symbol("@step"), Symbol("@jump"))
            length(args) == 1 && Meta.isexpr(only(args), :(=), 2) && only(args).args[1] isa Symbol ||
                throw(ArgumentError("@neuron $name needs an assignment such as `$mname u = u + 1`."))
            push!(mname === Symbol("@step") ? steps : jumps, only(args))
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
        else
            throw(ArgumentError("@neuron $name does not know `$mname`. $_NEURON_LINES"))
        end
    end
    any(isnothing, (asym, Rparam, τparam, thr, rst, refr)) &&
        throw(ArgumentError("@neuron $name: needs @asymptote, @resistance, @timeconstant, @threshold, @reset and @refractory"))
    # `_subparams` rewrites every parameter symbol to `m.<param>`, which would silently replace the
    # reserved hook arguments in the membrane expressions with a constant field.
    clash = intersect(params, isempty(steps) ? (:V, :I) : (:V, :I, :gtot, :dt))
    isempty(clash) ||
        throw(ArgumentError("@neuron $name: parameter name(s) $(join(clash, ", ")) shadow the reserved `V` (membrane), `I` (total input current), and in a `@step` `gtot` (total conductance) and `dt`. Rename them."))

    # Interpolate the module itself rather than the name `Dewdrop`: the whole quote is escaped into the
    # caller's scope, where `using Dewdrop: @neuron` leaves no binding for that name.
    D = @__MODULE__
    fields = [:($p::T) for p in params]
    # The default of a parameter tells its dimension, also if it builds on other defaults, as in `Vθ = EL + 20.0u"mV"`.
    known = Expr[]
    units = Expr[]
    for kw in filter(kw -> kw isa Expr, kwargs)
        p, default = kw.args
        issubset(filter(q -> _mentions(default, (q,)), params), first.(getfield.(known, :args))) || continue
        in_order = Expr(:let, Expr(:block, known...), Expr(:block, default))
        push!(units, Expr(:kw, p, :($D._like(() -> $in_order))))
        push!(known, :($p = $default))
    end
    _check_names(name, states)
    statetuple = Expr(:tuple, QuoteNode.(states)...)
    vars = filter(!=(:refrac), states)
    extra = filter(!=(:V), vars)
    for k in extra
        (k in (:I, :dt) || k in params) &&
            throw(ArgumentError("@neuron $name uses `$k` as a parameter or step argument. Rename the variable in @state."))
    end
    for (hook, ex) in (("@threshold", thr), ("@reset", rst), ("@refractory", refr))
        _mentions(ex, extra) &&
            throw(ArgumentError("@neuron $name cannot read additional state in `$hook $ex`. Use parameters or write the model methods directly."))
    end
    for (hook, updates) in (("@step", steps), ("@jump", jumps))
        seen = Symbol[]
        for ex in updates
            k = ex.args[1]
            k in extra || throw(ArgumentError("@neuron $name needs a further variable from @state in `$hook $ex`. Use @reset for V."))
            k in seen && throw(ArgumentError("@neuron $name has two $hook lines for $k. Combine them in one assignment."))
            push!(seen, k)
            absent = filter(x -> _mentions(ex.args[2], (x,)), setdiff(hook == "@step" ? [:itot] : [:dt, :gtot, :itot, :I], params))
            isempty(absent) || throw(
                ArgumentError("@neuron $name cannot read $(join(absent, ", ")) in `$hook $ex`. " * (hook == "@step" ? "The total current is `I`." : "A jump has the state and the parameters alone."))
            )
        end
        missing = setdiff(extra, seen)
        hook == "@step" && !isempty(missing) &&
            throw(ArgumentError("@neuron $name needs @step for $(join(missing, ", ")). Give each variable in @state besides V and refrac a step."))
    end
    model, cell = gensym(:model), gensym(:cell)
    sa, sR = _subparams(asym, params, model), _subparams(Rparam, params, model)
    st, sr, sf, sτ = map(ex -> _subparams(ex, params), (thr, rst, refr, τparam))
    for (hook, ex) in (("@resistance", Rparam), ("@timeconstant", τparam))
        _mentions(ex, setdiff((:V, :I, :gtot, :itot, :dt, extra...), params)) &&   # bound in `membrane_step`, so these would be used silently
            throw(ArgumentError("@neuron $name: $hook must be an expression of the parameters alone (got `$ex`), since the propagator holds it constant over a step"))
    end

    # Additional variables advance in the order written, then set the asymptote for the voltage step.
    defaults = [Expr(:kw, k, :(Base.zero($D.float_type($model)))) for k in extra]
    voltage = :($D._linear_membrane_step($D.asymptote($model, I, $(extra...)), Base.convert($D.float_type($model), $sR), $D._tau($model), V, gtot, dt))
    dynamics = if isempty(extra)
        :(@inline $D.membrane_step($model::$name, V, gtot, I, dt) = $voltage)
    else
        quote
            @inline function $D.step_state($model::$name, $cell, gtot, I, dt)
                (; $(vars...)) = $cell
                $(_subparams(Expr(:block, steps...), params, model))
                V = $voltage
                return (; $(vars...))
            end
            @inline function $D.spike_state($model::$name, $cell)
                (; $(vars...)) = $cell
                $(_subparams(Expr(:block, jumps...), params, model))
                V = $D.reset_value($model)
                return (; $(vars...))
            end
        end
    end

    return esc(
        quote
            struct $name{T} <: $D.AbstractNeuronModel
                $(fields...)
            end
            # floats: all-integer defaults would otherwise give a `{Int}` model, hence integer
            # state columns, hence an InexactError on the first membrane store.
            $name(; $(kwargs...)) = $name($D._promote_float($D._plain($name, (; $(params...)))...)...)
            let units = (; $(units...))
                $D._parameter_units(::Type{<:$name}) = units
            end
            $D.statevars(::Type{<:$name}) = $statetuple
            $D.float_type(::$name{T}) where {T} = T
            @inline $D.asymptote($model::$name, I, $(defaults...)) = $sa
            # The default initial V. The generic `_resting` reads a field named `EL`, which a model is
            # free not to have; the asymptote at zero input is the resting potential, whatever it is called.
            @inline $D._resting(m::$name) = $D.asymptote(m, 0)
            $dynamics
            @inline $D._tau(m::$name) = Base.convert($D.float_type(m), $sτ)   # SDE noise needs the membrane time constant
            @inline $D.threshold(m::$name, V) = $st
            $(_threshold_voltage(name, st))
            @inline $D.reset_value(m::$name) = $sr
            @inline $D.refractory(m::$name) = $sf
            $(isempty(extra) ? :($D._cell_ns(::$name) = 0.5) : nothing)
            $name
        end
    )
end
export @neuron
