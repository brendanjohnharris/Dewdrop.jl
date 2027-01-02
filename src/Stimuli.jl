# External inputs are stimuli. Each contributes at one point in the step. The tuple sums below
# apply to single neurons, whole populations and batches.

using LinearAlgebra: Adjoint, Transpose

"""
    AbstractStimulus

Supertype of the inputs that act on neurons without a synapse, such as [`ConstantCurrent`](@ref),
[`TimedArray`](@ref), [`InhomogeneousPoisson`](@ref), and [`WhiteNoise`](@ref). Pass one, or a tuple of them, as
`stimuli` to a [`DewdropNetwork`](@ref), or to [`stimulate!`](@ref). [`stim_point`](@ref) says where each enters the step.
For a waveform of your own, wrap a function in [`FunctionalCurrent`](@ref), [`FunctionalKick`](@ref), or
[`FunctionalConductance`](@ref).
"""
abstract type AbstractStimulus end
Base.Broadcast.broadcastable(s::AbstractStimulus) = Ref(s)

# A type trait (isbits + JET-stable; never a runtime field).
"""
    stim_point(::Type{<:AbstractStimulus}) -> Val

Where a stimulus enters the step of a neuron:

- `Val(:current)`: added to the total current `itot`
- `Val(:conductance)`: added to the total conductance and, times its reversal potential, to `itot`
- `Val(:kick)`: added to `V` after the synaptic inputs and before the membrane advances
- `Val(:noise)`: added to `V` after the membrane advances, except in the refractory period

Call it with a type, as in `stim_point(typeof(stimulus))`.
"""
stim_point(::Type{S}) where {S <: AbstractStimulus} = throw(ArgumentError("$(nameof(S)) must define stim_point (one of :current/:conductance/:kick/:noise)"))

# What a stimulus sees of a cell: the model with the parameters of the neuron, the voltage, the neuron `i` and member `b`
# (1 in a single run), the step and its time, and the stream of random numbers (0 in a single run). `index`, `(i,)` or
# `(i, b)`, addresses the state of the cell. A stimulus of a stacked batch gets the `i` and `b` of its own network.
@inline stim_ctx(m, v, index::Tuple, b, n, t, dt, stream) = (; m, v, i = first(index), b, n, t, dt, stream, index)

# The current step's simulation time, from the step count (so no accumulated-float drift under Float32).
# Generic over the integrator (scalar and batched both carry n/dt/t0). No `muladd`: the product must be rounded
# (`50 * 0.01f0 == 0.5f0`), or a run from -0.5 passes 0 one step late.
@inline _step_time(integ) = integ.t0 + integ.n * integ.dt

# Per-neuron input reader: a shared scalar, a per-neuron vector, or a per-(neuron,member) matrix (b ignored by
# the first two). Shared by `ConstantCurrent` and the batched megakernel.
@inline _binputval(input::Number, i, b) = input
@inline _binputval(input::AbstractVector, i, b) = @inbounds input[i]
@inline _binputval(input::AbstractMatrix, i, b) = @inbounds input[i, b]

# A `Float64` that enters the step of a `Float32` network would turn it into `Float64`, and every backend would round its
# sums at another point; whole numbers and fractions would add up without rounding, but not in an array with a `Float64`.
# Other mixtures stay as they are, since the narrower type may not hold the value (`Float16`) or what is needed of it
# (the derivative of a dual number).
@inline _narrow(::Type{Float32}, y::Union{Float64, Signed, Unsigned, Rational}) = Float32(y)     # not `false`, no contribution
@inline _narrow(::Type, y) = y
# A function of time may return a value with a unit, which is stripped here; for a plain number that does nothing.
@inline _current(s, x) = _narrow(typeof(x.dt), to_current(stim_current(s, x)))
@inline _kick(s, x) = _narrow(typeof(x.dt), to_voltage(stim_kick(s, x)))
@inline _noise(s, x) = _narrow(typeof(x.dt), to_voltage(stim_noise(s, x)))
@inline function _conductance(s, x)
    g, i = stim_conductance(s, x)
    return _narrow(typeof(x.dt), to_conductance(g)), _narrow(typeof(x.dt), to_current(i))
end

# * point-filtered tuple unrolls (compile-time)
# Each point sums only its own kind. An absent kick or noise preserves the type and sign of `v`
# because `v + false === v`.

# Kicks read the starting voltage and add to it after the synaptic jumps.
@inline _stim_kick(::Tuple{}, x) = false
@inline _stim_kick(rest::Tuple, x) = _kick1(stim_point(typeof(first(rest))), first(rest), _rest(rest), x)
@inline _kick1(::Val, s, r, x) = _stim_kick(r, x)
@inline _kick1(::Val{:kick}, s, r, x) = _kick(s, x) + _stim_kick(r, x)

# :noise → added to v_adv under the refractory gate
@inline _stim_noise(::Tuple{}, x) = false
@inline _stim_noise(rest::Tuple, x) = _noise1(stim_point(typeof(first(rest))), first(rest), _rest(rest), x)
@inline _noise1(::Val, s, r, x) = _stim_noise(r, x)
@inline _noise1(::Val{:noise}, s, r, x) = _noise(s, x) + _stim_noise(r, x)

# :current → the itot base. The first :current stimulus assigns (byte-preserving, incl. signed zero), the rest
# add; with no :current stimulus the base is `z`, the gtot-typed zero.
@inline _stim_itot(stimuli::Tuple, x) = _stim_itot(stimuli, zero(x.v), x)
@inline _stim_itot(::Tuple{}, z, x) = z
@inline _stim_itot(rest::Tuple, z, x) = _cur0(stim_point(typeof(first(rest))), first(rest), _rest(rest), z, x)
@inline _cur0(::Val, s, r, z, x) = _stim_itot(r, z, x)
@inline _cur0(::Val{:current}, s, r, z, x) = _curΣ(_current(s, x), r, x)
@inline _curΣ(acc, ::Tuple{}, x) = acc
@inline _curΣ(acc, r::Tuple, x) = _cur1(stim_point(typeof(first(r))), acc, first(r), _rest(r), x)
@inline _cur1(::Val, acc, s, r, x) = _curΣ(acc, r, x)
@inline _cur1(::Val{:current}, acc, s, r, x) = _curΣ(acc + _current(s, x), r, x)

# An absent conductance leaves both accumulators unchanged, including the sign of zero.
@inline _addcond(x, ::Bool) = x
@inline _addcond(x, Δ) = x + Δ

# :conductance → (Δg, Δi), COBA-shaped, appended after synapse accumulation (prescribed g(t) only; Poisson
# conductance is a synapse/projection). Summed with the `(false, false)` strong-zero identity.
@inline _stim_gtot(::Tuple{}, x) = (false, false)
@inline _stim_gtot(rest::Tuple, x) = _cond1(stim_point(typeof(first(rest))), first(rest), _rest(rest), x)
@inline _cond1(::Val, s, r, x) = _stim_gtot(r, x)
@inline function _cond1(::Val{:conductance}, s, r, x)
    (g, i) = _conductance(s, x)
    (gr, ir) = _stim_gtot(r, x)
    return (g + gr, i + ir)
end

# The unrolls recurse through pairs of functions. Inference gives up on such recursion once a tuple holds
# several wrapped stimuli (a batch member's drive and noise), and the step then dispatches at run time.
if hasfield(Method, :recursion_relation)                    # internal to Julia: without it the step is slower, not wrong
    for f in (_stim_kick, _kick1, _stim_noise, _noise1, _stim_itot, _cur0, _curΣ, _cur1, _stim_gtot, _cond1)
        foreach(m -> m.recursion_relation = Returns(true), methods(f))
    end
end

# A phase broadcasts the same sum that the fused kernel calls. A SynapticInput has a single stimulus.
struct _StimStep{S, M, T}
    stimuli::S
    model::M
    n::Int
    t::T
    dt::T
end
Adapt.@adapt_structure _StimStep
Base.broadcastable(step::_StimStep) = (step,)   # a `Ref` of an argument allocates in Julia 1.12
@inline _StimStep(integ, stimuli = integ.stimuli) = _StimStep(stimuli, integ.model, integ.n, _step_time(integ), integ.dt)
@inline function _stim_at(f::F, step::_StimStep, v, i) where {F}
    x = stim_ctx(_resolve(step.model, i), v, (i,), 1, step.n, step.t, step.dt, 0)
    return f(step.stimuli, x)
end
@inline _has_stim(step, point) = _any_tuple(s -> stim_point(typeof(s)) === point, step.stimuli)

# Read the pair once. Only a device needs an array of pairs.
@inline function _stim_gtot!(gtot, itot, step, V)
    _has_stim(step, Val(:conductance)) || return nothing
    if get_backend(V) isa _KA.CPU
        @inbounds for i in eachindex(V)
            Δg, Δi = _stim_at(_stim_gtot, step, V[i], i)
            gtot[i] = _addcond(gtot[i], Δg)
            itot[i] = _addcond(itot[i], Δi)
        end
    else
        gi = _stim_at.(_stim_gtot, step, V, eachindex(V))
        gtot .= _addcond.(gtot, first.(gi))
        itot .= _addcond.(itot, last.(gi))
    end
    return nothing
end

# Keeping this broadcast out of the caller speeds up the step with delta synapses.
@noinline function _apply_kicks!(step, V, jumps)
    jumps === false && !_has_stim(step, Val(:kick)) && return nothing
    V .= (V .+ jumps) .+ _stim_at.(_stim_kick, step, V, eachindex(V))
    return nothing
end

# Every neuron draws noise, even while refractory.
@inline function _apply_noises!(step, V, refrac, z)
    _has_stim(step, Val(:noise)) || return nothing
    V .= ifelse.(refrac .> z, V, V .+ _stim_at.(_stim_noise, step, V, eachindex(V)))
    return nothing
end

# * ConstantCurrent (the `input=` default)
"""
    ConstantCurrent(input)

A time-invariant external input current, applied to `itot`: a shared scalar, a per-neuron vector or, in a
batched run, an `N × B` matrix with one column per member. This is what `input =` on a
[`DewdropNetwork`](@ref) lowers to; use it (in `stimuli =`) to combine a constant input with other stimuli.
"""
struct ConstantCurrent{In} <: AbstractStimulus
    input::In
end
Adapt.@adapt_structure ConstantCurrent
stim_point(::Type{<:ConstantCurrent}) = Val(:current)
@inline stim_current(c::ConstantCurrent, x) = _binputval(c.input, x.i, x.b)
# A single row or column of `N` values is a per-neuron vector; other matrices hold one column per batch member.
_per_neuron(x, N) = x
_per_neuron(x::AbstractMatrix, N) = length(x) == N && 1 in size(x) ? vec(x) : x
_per_neuron(c::ConstantCurrent, N) = ConstantCurrent(_per_neuron(c.input, N))
stim_upload(c::ConstantCurrent, arch) = ConstantCurrent(on_architecture(arch, to_current(c.input)))
function stim_validate(c::ConstantCurrent, N, nsteps, dt)
    c.input isa AbstractArray && size(c.input, 1) != N &&         # `_batched_init` checks the columns of a matrix
        throw(ArgumentError("input holds currents for $(size(c.input, 1)) neurons, but N = $N"))
    return nothing
end
export ConstantCurrent

# * init-time hooks: device upload + shape validation
# Two optional per-stimulus hooks the engine applies once (upload at network construction, validate at init),
# defaulting to no-ops: `stim_upload` moves a
# stimulus's backing arrays to the run architecture (mirrors `on_architecture(arch, input)`); `stim_validate`
# checks its shapes against the run's `(N, nsteps, dt)`. Applied across a stimulus tuple by the `_*_stimuli`.
stim_upload(s, arch) = s
stim_validate(s, N, nsteps, dt) = nothing
@inline _upload_stimuli(stimuli::Tuple, arch) = map(s -> stim_upload(_check_stimulus(s), arch), stimuli)
_validate_stimuli(stimuli::Tuple, N, nsteps, dt) = foreach(s -> stim_validate(s, N, nsteps, dt), stimuli)
# a single run would read the first column of a matrix that holds one column per batch member
_check_single(s) = nothing
_check_single(c::ConstantCurrent) = size(c.input, 2) == 1 || throw(
    ArgumentError("input is a $(size(c.input)) matrix, one column per batch member: pass `batch = $(size(c.input, 2))`")
)

# Membership is `stim_point`, so a stimulus need not be an `AbstractStimulus`. Checked once, where the tuple is built,
# so a wrong object says so there rather than deep inside a kernel. The sums skip a point they do not know, which would
# drop a stimulus with a misspelled one.
const _STIM_POINTS = (Val(:current), Val(:conductance), Val(:kick), Val(:noise))
function _check_stimulus(s)
    applicable(stim_point, typeof(s)) || throw(
        ArgumentError(
            "$(typeof(s)) is not a stimulus: it defines no `stim_point` (one of " *
                ":current / :conductance / :kick / :noise). Pass an AbstractStimulus (ConstantCurrent, " *
                "FunctionalCurrent, TimedArray, InhomogeneousPoisson, …), a WhiteNoise, or a PoissonDrive; " *
                "a SpikeSourceArray or PoissonSource is the synapse of a Projection."
        )
    )
    stim_point(typeof(s)) in _STIM_POINTS || throw(
        ArgumentError("`stim_point` of $(nameof(typeof(s))) is $(stim_point(typeof(s))), but must be one of $(join(_STIM_POINTS, ", ", ", or "))")
    )
    _check_live(s)
    return s
end
_check_live(s) = nothing

# * FunctionalCurrent / FunctionalKick / FunctionalConductance (live f)
# Settle the call form when the user makes the stimulus. The wrappers for f(t) and f(i, t, b)
# keep the per-neuron call static and move to the device with Adapt.
struct _Uniform{F}
    f::F
end
@inline (u::_Uniform)(i, t) = u.f(t)
struct _PerMember{F}
    f::F
end
Adapt.@adapt_structure _PerMember
# A function of the time since `t0` that jumps, such as a `step_input`. The time of a step is rounded and can fall just
# short of a jump at its start, so the function also takes the time by which it may be short: 1e-3 of a step, or more
# where rounding can make more.
struct _Jumps{F, T}
    f::F
    t0::T
end
Adapt.@adapt_structure _Jumps
@inline (u::_Jumps)(i, t) = u.f(t - u.t0, zero(t))
_innermost(f) = f
_innermost(f::ComposedFunction) = _innermost(f.inner)              # a composition itself accepts any arguments
_lift_it(f::Union{_Uniform, _PerMember, _Jumps}) = f
function _lift_it(f)
    g, t = _innermost(f), oneunit(Float64)
    applicable(g, 1, t) && return f
    f isa ComposedFunction || !applicable(g, t) || return _Uniform(f)     # the common case, before the slow `methods`
    takes(T...) = !isempty(methods(g, Tuple{T...}))                # at any time: a method may serve Float32 or dual numbers alone
    takes(Int, Real) && return f                                  # a composition always preferred two arguments
    applicable(g, t) && return _Uniform(f)
    takes(Int, Real, Int) && return _PerMember(f)
    return takes(Real) ? _Uniform(f) : _in_unit(f, takes)         # a narrower f(t) must not displace an existing call
end
# A function that takes no plain number but a time with a unit, as in `f(t::Unitful.Time)`, gets the time in ms with its
# unit. The three forms are those of a plain time.
struct _InUnit{F, U}
    f::F
    unit::U
end
Adapt.@adapt_structure _InUnit
@inline (u::_InUnit)(t) = u.f(t * u.unit)
@inline (u::_InUnit)(i, t) = u.f(i, t * u.unit)
@inline (u::_InUnit)(i, t, b) = u.f(i, t * u.unit, b)
_lift_it(u::_InUnit) = _lift_it(u.f)                              # after a move, from the function itself
function _in_unit(f, takes)
    unit = _unit(Val(:ms))
    unit === nothing && return f
    timed(before, after) = any(T -> takes(before..., typeof(one(T) * unit), after...), _FLOATS)
    timed((Int,), ()) && return _InUnit(f, unit)
    timed((), ()) && return _Uniform(_InUnit(f, unit))
    return timed((Int,), (Int,)) ? _PerMember(_InUnit(f, unit)) : f
end
# `t -> t > 50u"ms"` takes any `t` and so gets a plain number, with which it always throws. The compiler knows, so say
# so before the run. Only the message depends on inference, and the function is not called.
_check_time(f) = nothing
_check_time(u::_Uniform) = _check_time(u.f, Float64)
_check_time(u::_PerMember) = _check_time(u.f, Int, Float64, Int)
_check_time(f::Function) = _check_time(f, Int, Float64)
function _check_time(f, T...)
    unit = _unit(Val(:ms))
    unit === nothing && return nothing
    timed = map(S -> S === Float64 ? typeof(1.0 * unit) : S, T)
    Base.promote_op(f, T...) === Union{} && Base.promote_op(f, timed...) !== Union{} && throw(
        ArgumentError(
            "a function of time gets `t` as a plain number of ms, but this one uses it as a quantity. Type the argument, as in " *
                "`f(t::Unitful.Time)` or `(i, t::Unitful.Time) -> …`, to get a time with a unit"
        )
    )
    return nothing
end
@inline _call_it(f, x) = f(x.i, x.t)
@inline _call_it(u::_PerMember, x) = u.f(x.i, x.t, x.b)
@inline function _call_it(u::_Jumps, x)
    s, run = x.t - u.t0, x.n * x.dt
    # in units of `eps / 2`: `dt` and its product, the time and the jump, the start of the run, the period and `s` itself
    δ = eps(typeof(x.t)) * (run + abs(x.t) + abs(x.t - run) / 2 + abs(s))
    return u.f(s, clamp(δ, x.dt / 1000, x.dt / 2))
end
# On the CPU a function keeps the arrays it holds, which the caller may change between steps; a device needs its own.
_upload_f(arch, f) = on_architecture(arch, f)
_upload_f(::CPU, f) = f
_upload_f(arch::CPU, a::AbstractArray) = on_architecture(arch, a)

"""
    FunctionalCurrent(f)

An external input current evaluated LIVE at every step from `f(t)` (space-uniform), `f(i, t)` (per neuron
`i` at simulation time `t`), or `f(i, t, b)` (also per member `b` of a batch; 1 in a single run), folded into
`itot`. The time has the number type of the network. For example, `f(t::Float32)` works in a `Float32` network
and `f(t::Float64)` alone raises a `MethodError` there. It is a plain number of ms; the value of `f`
may have a unit. For untyped arguments Dewdrop picks the first available
form in the order `f(i, t)`, `f(t)`, `f(i, t, b)`. With `Unitful` loaded, a function that types its time as
a quantity, as in `f(t::Unitful.Time)`, gets a time with a unit. An optional third argument or `f(args...)` gets no member.
Keep `f` pure and stateless. It may use numbers and arrays. A network built for the GPU copies those that `f`
captures to the device (write `f` in a `let` block or a function, since it does not capture global variables; a
callable struct needs `Adapt.@adapt_structure`). For recorded / tabulated signals use [`TimedArray`](@ref); for common
analytic shapes see [`ramp`](@ref) / [`step_input`](@ref) / [`sinusoid`](@ref) / [`pulses`](@ref).
"""
struct FunctionalCurrent{F} <: AbstractStimulus
    f::F
    FunctionalCurrent{F}(f) where {F} = new{F}(f)
end
FunctionalCurrent(f) = _rewrap(FunctionalCurrent, _lift_it(f))
_rewrap(::Type{S}, f) where {S} = S{typeof(f)}(f)
stim_point(::Type{<:FunctionalCurrent}) = Val(:current)
@inline stim_current(c::FunctionalCurrent, x) = _call_it(c.f, x)
export FunctionalCurrent

"""
    FunctionalKick(f)

A live voltage kick `f(t)` / `f(i, t)` / `f(i, t, b)` added straight to `v` each step (the deterministic analogue
of [`PoissonDrive`](@ref)); `f` is as in [`FunctionalCurrent`](@ref).
"""
struct FunctionalKick{F} <: AbstractStimulus
    f::F
    FunctionalKick{F}(f) where {F} = new{F}(f)
end
FunctionalKick(f) = _rewrap(FunctionalKick, _lift_it(f))
stim_point(::Type{<:FunctionalKick}) = Val(:kick)
@inline stim_kick(c::FunctionalKick, x) = _call_it(c.f, x)
export FunctionalKick

"""
    FunctionalConductance(f; Erev)

A live prescribed conductance `g = f(t)` / `f(i, t)` / `f(i, t, b)` with reversal potential `Erev`, folded
COBA-style into the membrane (`g` into the effective leak, `g·Erev` into `itot`); an external, stateless conductance
input (distinct from a conductance SYNAPSE, which is a projection). `f` is as in [`FunctionalCurrent`](@ref).
"""
struct FunctionalConductance{F, T} <: AbstractStimulus
    f::F
    Erev::T
end
FunctionalConductance(f; Erev) = FunctionalConductance(_lift_it(f), float(to_voltage(Erev)))
stim_point(::Type{<:FunctionalConductance}) = Val(:conductance)
@inline stim_conductance(c::FunctionalConductance, x) = (g = to_conductance(_call_it(c.f, x)); (g, g * c.Erev))
export FunctionalConductance

# * TimedArray (tabulated, indexed by step)
"""
    TimedArray(data; as = :current)

A precomputed, time-varying input read live by step index: `data` is a length-`nsteps` vector (space-uniform)
or an `N × nsteps` matrix (per neuron), applied at the `as` point (`:current` → `itot`, `:kick` → `v`). Use
for recorded / tabulated signals; for closed-form signals prefer [`FunctionalCurrent`](@ref).

A time series of TimeseriesBase can be passed directly, with time as either dimension. One with irregular times is
refused, and `init` refuses one whose sampling period is not the `dt` of the run, or that starts at another time. The
first sample may lie one step after the start of the run, as in a recording. A plain array plays one sample per step.
"""
struct TimedArray{P, A, C} <: AbstractStimulus
    data::A
    given::WeightKind     # of kicks, whose unit depends on the synapse that they pass through, if any
    clock::C              # the start and the sampling period of a time series (ms), or `nothing`
    TimedArray{P}(data, given, clock) where {P} = new{P, typeof(data), typeof(clock)}(data, given, clock)
end
TimedArray{P}(data) where {P} = TimedArray(data; as = P)
_given(ta::TimedArray) = ta.given
function TimedArray(data; as::Symbol = :current)
    # unchecked, `as` becomes a type parameter matching no application point, so the stimulus is a
    # silent no-op (a misspelling contributes nothing and raises nothing)
    as in (:current, :kick) ||
        throw(ArgumentError("TimedArray `as` must be :current or :kick (got :$as)"))
    plain = as === :kick ? to_weight(data) : to_current(data)
    return TimedArray{as}(plain, as === :kick ? _weight_kind(data) : any_weight, nothing)
end
Adapt.adapt_structure(to, ta::TimedArray{P}) where {P} = TimedArray{P}(adapt(to, ta.data), ta.given, ta.clock)
stim_point(::Type{<:TimedArray{P}}) where {P} = Val(P)
@inline _timed_read(data::AbstractVector, i, n) = @inbounds data[n + 1]     # step n (0-based) → 1-based slot
@inline _timed_read(data::AbstractMatrix, i, n) = @inbounds data[i, n + 1]
@inline stim_current(ta::TimedArray{:current}, x) = _timed_read(ta.data, x.i, x.n)
@inline stim_kick(ta::TimedArray{:kick}, x) = _timed_read(ta.data, x.i, x.n)
stim_upload(ta::TimedArray{P}, arch) where {P} = TimedArray{P}(on_architecture(arch, ta.data), ta.given, ta.clock)
_check_table(what, table) = ndims(table) ≤ 2 || throw(
    ArgumentError(
        "$what is an array of size $(size(table)), but a table has at most one row per neuron and one column per step; " *
            "for values that differ between the members of a batch, use a function `f(i, t, b)`"
    )
)
function stim_validate(ta::TimedArray, N, nsteps, dt)
    _check_table("TimedArray data", ta.data)
    L = size(ta.data)[end]
    L ≥ nsteps || throw(ArgumentError("TimedArray has $L time points < nsteps = $nsteps (need ≥ one value per step)"))
    ta.data isa AbstractMatrix && size(ta.data, 1) != N &&
        throw(ArgumentError("TimedArray is $(size(ta.data)) but N = $N (a matrix must be N × nsteps)"))
    return nothing
end
_step_limit(ta::TimedArray, nsteps) = size(ta.data)[end]
# A table is read one column per step, so a time series has to keep time with the run from `t0`, but for rounding.
_check_clock(s, t0, dt, nsteps) = nothing
function _check_clock(ta::TimedArray{<:Any, <:Any, <:Tuple}, t0, dt, nsteps)
    start, period = ta.clock
    advice = "or pass a plain array, with a row per neuron and a column per step, to play one sample per step"
    isapprox(period, dt; rtol = clamp(0.5 / nsteps, 5.0e-7, 1.0e-5)) || throw(
        ArgumentError("the time series of a TimedArray has a sample every $period ms, but the run a step every $dt ms. Resample the series, $advice")
    )
    late = start - t0
    min(abs(late), abs(late - dt)) ≤ dt / 100 + 2 * eps(Float32(start)) || throw(
        ArgumentError(
            "the time series of a TimedArray starts at $start ms, but the run at $t0 ms. Cut the series to the window of the run, $advice"
        )
    )
    return nothing
end
_check_clocks(stimuli, projections, run...) =
    (foreach(s -> _check_clock(s, run...), stimuli); foreach(p -> _check_clock(p.synapse, run...), projections))
# A table of a stimulus that keeps no times. The TimeseriesBase extension refuses a time series.
_untimed(what, table) = table
export TimedArray

# * InhomogeneousPoisson (:kick, per-neuron / time-varying rate)
# Resolve the instantaneous rate for neuron `i` at step `n` / time `t`: a shared scalar, a per-neuron vector
# `rate[i]`, an `N × nsteps` matrix `rate[i, n]`, or a live function `rate(t)` / `rate(i, t)` / `rate(i, t, b)` (lifted
# at construction). A per-neuron vector with zeros outside a subpopulation is the targeting mechanism.
@inline _rate_at(r::Number, x) = r
@inline _rate_at(r::AbstractVector, x) = @inbounds r[x.i]
@inline _rate_at(r::AbstractMatrix, x) = @inbounds r[x.i, x.n + 1]
@inline _rate_at(r, x) = to_rate(_call_it(r, x))                          # a lifted rate function

"""
    InhomogeneousPoisson(rate; weight, seed = nothing)

A Poisson voltage drive whose rate varies in space and/or time (the generalisation of [`PoissonDrive`](@ref)).
`rate` is in events per unit time, in the same units as `dt` (the canonical kHz, so 20 Hz is `0.02`), and
may be a shared scalar, a per-neuron vector `rate[i]`, an `N × nsteps` matrix `rate[i, n]`, or a
live function `rate(t)` / `rate(i, t)` / `rate(i, t, b)`, with `b` the member of a batch (see
[`FunctionalCurrent`](@ref)); each step every neuron draws `weight · Poisson(rate · dt)` from the
counter RNG keyed by `(seed, step, neuron[, stream])` (independent per batch column). Without a `seed`, it draws
as with `seed = 0`, unless a builder gives it a seed of its own (see [`drive!`](@ref)). A per-neuron vector
that is zero outside a subpopulation targets the drive to that subpopulation.

`init` refuses a scalar or an array whose largest mean in the run, `rate · dt`, is 700 or more events per step. The
rates of a function are not checked: from a mean of about 745, each draw is the rounded mean, without fluctuations.
"""
struct InhomogeneousPoisson{R, W} <: AbstractStimulus
    rate::R
    weight::W
    seed::UInt64
    given::WeightKind
    seeded::Bool          # as in `PoissonDrive`
end
InhomogeneousPoisson(rate, weight, seed, given = any_weight) = InhomogeneousPoisson(rate, weight, seed, given, true)
function InhomogeneousPoisson(rate; weight, seed = nothing)
    r = rate isa Number ? float(to_rate(rate)) : rate isa AbstractArray ? to_rate(_untimed("InhomogeneousPoisson", rate)) : _lift_it(rate)
    key = domain_seed(something(seed, 0), DOMAIN_INHOMPOISSON)
    return InhomogeneousPoisson(r, float(to_weight(weight)), key, _weight_kind(weight), seed !== nothing)
end
_given(d::InhomogeneousPoisson) = d.given
stim_point(::Type{<:InhomogeneousPoisson}) = Val(:kick)
@inline _poisson_mean(rate, dt) = _narrow(typeof(dt), _primal(rate)) * dt
@inline stim_kick(d::InhomogeneousPoisson, x) =
    d.weight * draw_poisson(_poisson_mean(_rate_at(d.rate, x), x.dt), d.seed, x.n, x.i, x.stream)
function stim_validate(d::InhomogeneousPoisson, N, nsteps, dt)
    d.rate isa AbstractArray && _check_table("InhomogeneousPoisson rate", d.rate)
    d.rate isa AbstractVector && length(d.rate) != N &&
        throw(ArgumentError("InhomogeneousPoisson rate vector length $(length(d.rate)) ≠ N = $N"))
    d.rate isa AbstractMatrix && (size(d.rate, 1) != N || size(d.rate, 2) < nsteps) &&
        throw(ArgumentError("InhomogeneousPoisson rate matrix $(size(d.rate)) must be N × ≥nsteps = $N × $nsteps"))
    d.rate isa Union{Number, AbstractVector} &&                   # a function's rates are only known as the run goes
        _check_poisson_mean("InhomogeneousPoisson", maximum(d.rate; init = zero(dt)), dt)
    return _check_rates(d, 1:nsteps, dt)
end
# The rates of a table count as they are used: `init` checks the columns of the run, and `step!` each one after them.
_check_rates(s, columns, dt) = nothing
_check_rates(d::InhomogeneousPoisson{<:AbstractMatrix}, columns, dt) =
    _check_poisson_mean("InhomogeneousPoisson", maximum(_columns(d.rate, columns); init = zero(dt)), dt)
# A device reduces a view of an array, but not of a wrapped one: that of a transposed array is a view of the array itself,
# and any other goes to the host.
_columns(a, js) = view(a isa DenseArray ? a : on_architecture(CPU(), a), :, js)
_columns(
    a::Union{Adjoint{<:Real, <:DenseMatrix}, Transpose{<:Real, <:DenseMatrix}, PermutedDimsArray{<:Any, 2, (2, 1), <:Any, <:DenseMatrix}}, js
) = view(parent(a), js, :)
_step_limit(d::InhomogeneousPoisson{<:AbstractMatrix}, nsteps) = size(d.rate, 2)
export InhomogeneousPoisson

"""
    WhiteNoise(σ; seed = nothing)

Add an independent Gaussian increment to each neuron's membrane potential at each step.
Give the strength `σ` in mV/√ms, as a number, a vector with one entry per neuron, or a function
`σ(t)`, `σ(i, t)`, or `σ(i, t, b)` as in [`FunctionalCurrent`](@ref). With `Unitful`, write
`WhiteNoise([0.67, 0.95] .* u"mV/ms^(1//2)")`. For a constant strength, the stationary variance of a
subthreshold [`LIF`](@ref) neuron that receives a constant current alone is `σ²τ/2` at any step size.

The seed, step, neuron index in the network, and batch stream determine the draw. Two noises with the
same seed share their draws on the neurons they have in common. Without a `seed`, a noise draws as with
`seed = 0`, unless a builder gives it a seed of its own (see [`stimulate!`](@ref)). A [`PoissonDrive`](@ref)
with the same seed stays independent.
"""
struct WhiteNoise{T} <: AbstractStimulus
    σ::T
    seed::UInt64
    seeded::Bool          # as in `PoissonDrive`
end
_white_noise(σ, seed) = WhiteNoise(σ, domain_seed(something(seed, 0), DOMAIN_NOISE), seed !== nothing)
WhiteNoise(σ::Number; seed = nothing) = _white_noise(float(to_noise(σ)), seed)
function WhiteNoise(σ::AbstractVector; seed = nothing)
    values = to_noise(σ)
    eltype(values) <: Real || all(x -> x isa Real, values) ||
        throw(ArgumentError("WhiteNoise(σ) needs a number in mV/√ms for each neuron. Use 0 for a neuron without noise."))
    isconcretetype(eltype(values)) ||                                 # a step cannot mix types
        (values = convert(AbstractVector{mapreduce(typeof, promote_type, values; init = Bool)}, values))
    return _white_noise(eltype(values) <: AbstractFloat ? values : float.(values), seed)
end
function WhiteNoise(σ; seed = nothing)
    f = _lift_it(σ)
    f isa _PerMember || !isempty(methods(f, Tuple{Int, Real})) || throw(
        ArgumentError("WhiteNoise(σ) got $(typeof(σ)). Give a number, a vector of strengths, or a function σ(t), σ(i, t), or σ(i, t, b).")
    )
    return _white_noise(f, seed)
end
stim_point(::Type{<:WhiteNoise}) = Val(:noise)
function stim_validate(w::WhiteNoise{<:AbstractVector}, N, nsteps, dt)
    axes(w.σ, 1) == Base.OneTo(N) || throw(
        DimensionMismatch("WhiteNoise(σ) got $(length(w.σ)) strengths for $N neurons. Give one number or a vector of length $N indexed from 1.")
    )
    return nothing
end
export WhiteNoise

_check_live(s::Union{FunctionalCurrent, FunctionalKick, FunctionalConductance}) = _check_time(s.f)
_check_live(d::InhomogeneousPoisson) = _check_time(d.rate)
_check_live(w::WhiteNoise) = _check_time(w.σ)

# Every move of a live input, to a device or another number type. It can change the type of the function and so
# the methods it has; only then is the call form settled again.
const _LiveInput = Union{_Uniform, FunctionalCurrent, FunctionalKick, FunctionalConductance, InhomogeneousPoisson, WhiteNoise}
_settled(old, new) = typeof(new) === typeof(old) || new isa Union{Number, AbstractArray} ? new : _lift_it(new)
_move_input(move, s, operation) = _move_fields(s, map(x -> _settled(x, move(x)), _fields(s)), operation)
_move_input(move, u::_Uniform, operation) = (f = move(u.f); typeof(f) === typeof(u.f) ? _Uniform(f) : _lift_it(f))
Adapt.adapt_structure(to, s::_LiveInput) = _move_input(x -> adapt(to, x), s, "Adapt.adapt_structure")
convertfloat(::Type{T}, s::_LiveInput) where {T <: AbstractFloat} = _move_input(x -> convertfloat(T, x), s, "Dewdrop.convertfloat")
stim_upload(s::_LiveInput, arch) = _move_input(x -> _upload_f(arch, x), s, "Adapt.adapt_structure")

# * analytic input shapes (live, → FunctionalCurrent)
"""
    ramp(; t1, to, t0 = 0, from = 0) -> FunctionalCurrent

A linear ramp from `from` (at `t0`) to `to` (at `t1`), flat outside `[t0, t1]`.
"""
function ramp(; t1, to, t0 = 0, from = 0)
    t0, t1, from, to = _promote_float(to_time(t0), to_time(t1), to_current(from), to_current(to))
    t1 == t0 && return step_input(; amplitude = to, t0, base = from)      # zero width: a step, not 0/0
    return FunctionalCurrent(t -> from + (to - from) * clamp((t - t0) / (t1 - t0), zero(t), oneunit(t)))
end

"""
    step_input(; amplitude, t0 = 0, base = 0) -> FunctionalCurrent

A step from `base` to `amplitude` at time `t0`. The first simulation step with `amplitude` is the one that starts at `t0`,
or before it by no more than rounding (in `Float32`, about 2e-7 of the time) or 1e-3 of a step.
"""
function step_input(; amplitude, t0 = 0, base = 0)
    amplitude, t0, base = _promote_float(to_current(amplitude), to_time(t0), to_current(base))
    return FunctionalCurrent(_Jumps((s, δ) -> ifelse(s < -δ, base, amplitude), t0))
end

"""
    sinusoid(; amplitude, freq, phase = 0, offset = 0) -> FunctionalCurrent

A sinusoid `offset + amplitude·sin(2π·freq·t + phase)`, with `freq` in kHz since `t` is in ms: 10 Hz is `0.01`, or
`10u"Hz"` with `Unitful`. The `phase` is in radians, or in degrees as `90u"°"`.
"""
function sinusoid(; amplitude, freq, phase = 0, offset = 0)
    amplitude, freq, phase, offset = _promote_float(to_current(amplitude), to_rate(freq), to_number(phase), to_current(offset))
    return FunctionalCurrent(t -> offset + amplitude * sin(2 * oftype(t, π) * freq * t + phase))
end

"""
    pulses(; amplitude, period, width, t0 = 0, base = 0) -> FunctionalCurrent

A periodic train of rectangular pulses of height `amplitude` and duration `width`, one per `period`, starting
at `t0` (value `base` between pulses). Edges are placed as in [`step_input`](@ref).
"""
function pulses(; amplitude, period, width, t0 = 0, base = 0)
    amplitude, period, width, t0, base =
        _promote_float(to_current(amplitude), to_time(period), to_time(width), to_time(t0), to_current(base))
    return FunctionalCurrent(
        _Jumps(t0) do s, δ
            p = mod(max(s, zero(s)), period)
            ε = min(δ, abs(period - width) / 2)                          # leaves a short gap in place
            on = p < max(width - ε, δ) || p ≥ period - ε                 # a short pulse is not lost at the start of a step
            ifelse(width > 0 && s ≥ -δ && on, amplitude, base)
        end
    )
end
export ramp, step_input, sinusoid, pulses

# Assemble the integrator's ordered stimulus tuple from the `input`/`drive`/`noise` fields plus any
# `stimuli =` extras. The `ConstantCurrent` base comes first (the itot seed), so it assigns; drive/noise and
# extras follow. Absent drive/noise contribute nothing (`nothing → ()`).
@inline _opt_stim(::Nothing) = ()
@inline _opt_stim(s) = (s,)
@inline _assemble_stimuli(input, drive, noise, extra = ()) =
    (ConstantCurrent(input), _opt_stim(drive)..., _opt_stim(noise)..., _stimtuple(extra)...)
@inline _stimtuple(::Nothing) = ()
@inline _stimtuple(s::AbstractStimulus) = (s,)
@inline _stimtuple(t::Tuple) = t
@inline _stimtuple(t) = applicable(iterate, t) ? Tuple(t) : (t,)   # a lone stimulus that is not an `AbstractStimulus`

export AbstractStimulus, stim_point
