# * Neuron models, "model as code": a small isbits parameter struct plus pure,
# scalar, allocation-free functions for its dynamics, threshold and reset.
#
# The built-in models use the exact linear propagator for the membrane and
# a separate step for adaptation (Baronig et al. 2025).

"""
    AbstractNeuronModel

A neuron model is a struct of parameters with methods [`statevars`](@ref),
[`float_type`](@ref), [`threshold`](@ref), [`reset_value`](@ref), [`refractory`](@ref)
and either [`membrane_step`](@ref) for voltage alone or [`step_state`](@ref) for coupled variables.
[`spike_state`](@ref) sets their values at a spike. Models broadcast as scalars. By default a run starts at the field `EL`, or at
the reset value of a model without one; [`FNSNeuron`](@ref) starts at `VL`, and an [`@neuron`](@ref) model at its
asymptote for zero input. See [`rebuild`](@ref) for models with derived fields or constructors that change arguments.
"""
abstract type AbstractNeuronModel end
Base.Broadcast.broadcastable(m::AbstractNeuronModel) = Ref(m)
Adapt.adapt_structure(to, m::AbstractNeuronModel) =
    _move_fields(m, adapt(to, _fields(m)), "Adapt.adapt_structure")

"""
    statevars(model) -> NTuple{K,Symbol}

The per-unit state variable names (the SoA column names) the model needs. Defined per
model type so the names are available at compile time for type-stable state allocation;
the instance form delegates to the type form. Include `:V` and `:refrac`. For example,
`(:V, :refrac, :u)` gives [`step_state`](@ref) and [`spike_state`](@ref) the pair `(; V, u)`.
"""
function statevars end
statevars(m::AbstractNeuronModel) = statevars(typeof(m))

"""
    float_type(model) -> Type

The floating-point type of the model's parameters and state.
"""
function float_type end

"""
    LIF(; τ, EL, Vθ, Vr, R, tref)

Leaky integrate-and-fire neuron: `τ dV/dt = -(V - EL) + R·I`; spike when `V ≥ Vθ`;
reset to `Vr`; absolute refractory period `tref`, rounded up to whole steps. Parameters share a float type `T`
(plain floats; units are handled at the API boundary). State variables: `V`, `refrac`.
"""
struct LIF{T} <: AbstractNeuronModel
    τ::T
    EL::T
    Vθ::T
    Vr::T
    R::T
    tref::T
end
_parameter_units(::Type{<:LIF}) =
    (; τ = to_time, EL = to_voltage, Vθ = to_voltage, Vr = to_voltage, R = to_resistance, tref = to_time)
LIF(; τ, EL, Vθ, Vr, R, tref) = LIF(_promote_float(_plain(LIF, (; τ, EL, Vθ, Vr, R, tref))...)...)
export LIF

statevars(::Type{<:LIF}) = (:V, :refrac)
float_type(::LIF{T}) where {T} = T

"""
    convertfloat(T, x)

Recursively rebuild `x` with every `AbstractFloat` leaf converted to the float type `T`, recursing through
structs, `Tuple`s, `NamedTuple`s and arrays. Integers, booleans, symbols, strings, ranges, and **functions**
(distance kernels, weight adjusters; they produce the right element type downstream) pass through
unchanged. So a whole neuron/synapse model, a `NetworkBuilder`, or a frozen one switches precision in one call:
`convertfloat(Float32, build(...))`. Of a spec from [`defer`](@ref), only the captured arguments are converted. Lets
a model be written in convenient `Float64` literals and converted to `Float32` afterwards (halving the state /
recorded-trace / connectome footprint), instead of wrapping every parameter by hand. Stored fields are converted individually, without calling
constructors or recomputing derived values. An array of the requested float type is shared. Type parameters
that do not occur in the converted fields stay the same. If the fields cannot hold the converted values
(for example, `x::Float64`), define a method of `convertfloat` for that type.
"""
convertfloat(::Type{T}, x::AbstractFloat) where {T <: AbstractFloat} = convert(T, x)
convertfloat(::Type{<:AbstractFloat}, x::Real) = x                      # Integer / Bool / Unsigned: unchanged
convertfloat(::Type{<:AbstractFloat}, x::Union{Symbol, AbstractString, Function, Type, AbstractRange, WeightKind}) = x
convertfloat(::Type{T}, x::Tuple) where {T <: AbstractFloat} = _map_values(e -> convertfloat(T, e), x)
convertfloat(::Type{T}, x::NamedTuple) where {T <: AbstractFloat} = _map_values(e -> convertfloat(T, e), x)
function convertfloat(::Type{T}, x::AbstractArray) where {T <: AbstractFloat}
    E = eltype(x)
    E <: Union{T, Integer, Symbol, AbstractString} && return x
    y = map(e -> convertfloat(T, e), x)
    # Even a map that changes nothing can narrow a Vector{Real} to a Vector{Int}.
    return x isa Array && !isempty(x) && all(i -> y[i] === x[i], eachindex(x)) ? x : y
end
function convertfloat(::Type{T}, x) where {T <: AbstractFloat}
    (isstructtype(typeof(x)) && fieldcount(typeof(x)) > 0) || return x
    return _move_fields(x, convertfloat(T, _fields(x)), "Dewdrop.convertfloat")
end
export convertfloat

# Linear subsystem: the exact propagator (exact for LIF over dt at constant input)
"""
    asymptote(model, I) -> V∞

The steady-state membrane potential `V∞` for constant input `I` (LIF: `EL + R·I`).
"""
@inline asymptote(m::LIF, I) = m.EL + m.R * I

"""
    propagator_decay(model, dt) -> decay

The precomputable propagator coefficient `exp(-dt/τ)` for the linear subsystem.
"""
@inline propagator_decay(m::LIF, dt) = exp(-dt / m.τ)

"""
    subthreshold_step(V, V∞, decay) -> V

One exact linear-propagator update toward the fixed point `V∞`:
`V ← V∞ + (V - V∞)·decay`.
"""
@inline subthreshold_step(V, V∞, decay) = V∞ + (V - V∞) * decay

# Inlined, an exponential no longer stops the loop over neurons from vectorizing, with the same bits.
@inline _inline_exp(x) = @inline exp(x)

# Exact step of a linear membrane, shared by the built-in and `@neuron` models. A conductance `gtot` sets an effective
# leak `denom`, which scales both the fixed point and the decay rate. `V∞I` is the asymptote for the current alone.
@inline function _linear_membrane_step(V∞I, R, τ, V, gtot, dt)
    denom = 1 + R * gtot
    V∞ = V∞I / denom
    return V∞ + (V - V∞) * _inline_exp(-dt * denom / τ)
end
# `itot` includes any adaptation current, reversal drive and spike current of `AdEx`.
@inline _coba_step(V, EL, R, τ, gtot, itot, dt) = _linear_membrane_step(EL + R * itot, R, τ, V, gtot, dt)

# Threshold / reset / refractory
"""
    threshold(model, V) -> Bool

Whether membrane potential `V` crosses `model`'s spike threshold. Part of the neuron-model interface
(provided directly or via [`@neuron`](@ref)).
"""
@inline threshold(m::LIF, V) = V ≥ m.Vθ

"""
    reset_value(model)

The post-spike reset potential for `model`. Part of the neuron-model interface.
"""
@inline reset_value(m::LIF) = m.Vr

"""
    refractory(model)

The absolute refractory duration for `model`. Part of the neuron-model interface. The neuron is held for
`ceil(refractory(model) / dt)` steps after a spike, where a quotient that rounding, or less than 1e-3, puts above a
whole number counts as that number. A positive duration takes at least one step. Durations of more than 1e6 steps in
`Float32`, or 500 in `Float16`, are not exact. As a number of steps, the duration has no gradient under
[`Differentiable`](@ref).
"""
@inline refractory(m::LIF) = m.tref
public AbstractNeuronModel, statevars, float_type, threshold, reset_value, refractory

"""
    step_state(model, s, gtot, itot, dt) -> NamedTuple

Advance one neuron by `dt` ms with total conductance `gtot` (nS) and current `itot` (pA).
`s` holds the values of [`statevars`](@ref) except the refractory timer `:refrac`.
Return the same names in the same order. Update the variables in any order within the method.

The values are stored in the number type of the network ([`float_type`](@ref)), and the threshold is tested on
what is stored. Voltage jumps precede the step and noise follows it. During the refractory period the other
variables still advance, but Dewdrop holds `V` at [`reset_value`](@ref). A model with only
`:V` and `:refrac` uses [`membrane_step`](@ref).
"""
function step_state end

"""
    spike_state(model, s) -> NamedTuple

Return the state after a spike, with the same names as [`step_state`](@ref). The argument
`s` holds the values just before reset. By default only `V` changes, to [`reset_value`](@ref).
For the surrogate gradient, [`Differentiable`](@ref) also calls it below threshold, for neurons that are not refractory.
"""
@inline spike_state(m::AbstractNeuronModel, s) = merge(s, (; V = reset_value(m)))
public step_state, spike_state

"""
    state_unit(::Type{<:Model}, var) -> Symbol or nothing

Give the unit of a state variable for [`with_units`](@ref). Return `:mV`, `:ms`, `:pA`,
`:nS` or `nothing` for a plain number. By default only `:V` and `:refrac` have units. Like
[`statevars`](@ref), this is a method on the type, since the parameters may differ between neurons.
"""
function state_unit end
public state_unit

@inline _cell_names(m) = _cell_names(Val(statevars(typeof(m))))
@generated _cell_names(::Val{vars}) where {vars} = QuoteNode(Tuple(filter(!=(:refrac), collect(vars))))

function _check_names(model, vars)
    (:V in vars && :refrac in vars && allunique(vars)) ||
        throw(ArgumentError("In statevars of $model, include :V and :refrac and list each variable once. Got $vars."))
    for key in (:itot, :gtot)
        key in vars && throw(ArgumentError("Trace(:$key) records the total input. Rename :$key in statevars of $model."))
    end
    return nothing
end

function _check_state(model)
    m = _scalar(model)
    vars = statevars(typeof(m))
    _check_names(typeof(m), vars)
    for k in vars
        unit = state_unit(typeof(m), k)
        unit in (nothing, :mV, :ms, :pA, :nS) ||
            throw(ArgumentError("Dewdrop.state_unit of $(typeof(m)) gives $(repr(unit)) for $k. Use :mV, :ms, :pA, :nS or nothing."))
    end
    length(vars) == 2 && return nothing
    names = _cell_names(m)
    T = float_type(m)
    S = NamedTuple{names, NTuple{length(names), T}}
    args = (typeof(m), S, T, T, typeof(_primal(zero(T))))
    hasmethod(step_state, Tuple{args...}) || throw(
        ArgumentError("DewdropNetwork needs a step for $(join(names, ", ")) of $(typeof(m)). Define Dewdrop.step_state(m::$(nameof(typeof(m))), s, gtot, itot, dt).")
    )
    # Check the names without running the model on invented initial values.
    for (f, types) in ((step_state, args), (spike_state, (typeof(m), S)))
        R = Base.promote_op(f, types...)
        all(Q -> !isconcretetype(Q) || Q <: NamedTuple{names}, Base.uniontypes(R)) || throw(       # each branch may return its own
            ArgumentError("DewdropNetwork got $R from $f for $(typeof(m)). Return a named tuple with fields $(join(names, ", ")) in that order.")
        )
    end
    return nothing
end

# Select the columns that belong to this group. The timer is updated by the engine.
@inline _cells(st, m) = _cells(st, Val(_cell_names(m)))
@generated _cells(st, ::Val{names}) where {names} =
    Expr(:block, Expr(:meta, :inline), :(StructArray(NamedTuple{$names}(($((:(getproperty(st, $(QuoteNode(k)))) for k in names)...),)))))

@inline _advance_unit(rule, m, s::NamedTuple{(:V,)}, gtot, itot, dt) =
    (; V = membrane_step(m, s.V, gtot, itot, dt))
@inline _advance_unit(rule, m, s, gtot, itot, dt) = step_state(m, s, gtot, itot, dt)
@inline _spike(m, s, fired) = fired ? _map_values(x -> convert(float_type(m), x), spike_state(m, s)) : s
@inline _hold(m, s, r, noise) = merge(s, (; V = ifelse(r > zero(r), oftype(r, reset_value(m)), s.V + noise)))

# The separate :integrate and :reset phases of Serial and custom schedules.
@inline function _advance_held(m, s, gtot, itot, dt, r)
    next = _advance_unit(ThresholdSpikes(), m, s, gtot, itot, dt)
    return _hold(m, next, r, false)
end

# The refractory timer is a remaining time, but it counts whole steps: each tick finds their number anew, since the
# rounding of a repeated `r - dt` would add up to a step. A `NaN` fails every comparison and silences the neuron for good.
@inline function _refrac_arm(tref, dt)
    q = tref / dt
    k = round(q)
    k += q - k > max(oftype(q, 1.0e-3), 3 * eps(typeof(dt)) / 2 * q)    # `tref`, `dt` and `q` are each off by `eps / 2`
    return oftype(dt, dt * max(k, ceil(tref) > 0))                      # a dual 0 with a derivative is above 0, but not its `ceil`
end
@inline _refrac_tick(r, dt) = (k = round(r * _steps_per(dt)) - 1; oftype(r, dt * ifelse(k ≤ 0, zero(k), k)))
@inline function _refrac_tick(r::Float16, dt::Float16)                  # from 1000 steps on, one step less may round to `r`
    r1 = Float16(_refrac_tick(Float32(r), Float32(dt)))
    return ifelse(r1 < r, r1, max(r - dt, zero(r)))
end
# Steps per unit of time, less what rounding can add to the product with `r`: a step too many would stop the timer.
@inline _steps_per(dt) = inv(dt) * (1 - 2 * eps(typeof(dt)))

# Type-stable state allocation: a SoA `Population` with one zero-initialised column per
# `statevars(model)`. The names are carried in a `Val` so they reach the constructor as a type
# parameter (a concrete StructArray, not `Population{S} where S`); constant propagation folds
# `statevars(M)` for a concrete `M` at the call site. Unlike a `@generated` body (whose
# generator runs in this module's world and so cannot see a `@neuron`-defined model's
# `statevars`), this resolves at the call world, so user models work too.
function Population(arch::AbstractArchitecture, model::AbstractNeuronModel, N::Integer)
    return _build_population(arch, float_type(model), Int(N), Val(statevars(typeof(model))))
end
@inline function _build_population(arch, ::Type{T}, N::Int, ::Val{names}) where {T, names}
    cols = ntuple(_ -> fill!(allocate(arch, T, N), zero(T)), Val(length(names)))
    return Population(StructArray(NamedTuple{names}(cols)))
end
