# * Unified stimulus seam. Every external input (constant current, Poisson voltage drive, OU membrane
# noise, and the time-varying / functional / inhomogeneous families) is an `AbstractStimulus` applied
# at one point in the per-neuron step: `:current`/`:conductance` fold into `itot`/`gtot` at accumulate,
# `:kick` into `v` after the synaptic fold, `:noise` into `v` at the membrane step. A compile-time
# `stim_point` trait plus point-filtered tuple unrolls generate the Serial / fused / GPU / batched paths
# from one source, mirroring the synapse descriptor. The `input=` / `drive=` / `noise=` kwargs are the
# public sugar, lowering to `ConstantCurrent` / `PoissonDrive` / `WhiteNoise`.

using LinearAlgebra: Adjoint, Transpose

abstract type AbstractStimulus end
Base.Broadcast.broadcastable(s::AbstractStimulus) = Ref(s)

# The application point, a type trait (isbits + JET-stable; never a runtime field).
stim_point(::Type{S}) where {S <: AbstractStimulus} = error("$(nameof(S)) must define stim_point (one of :current/:conductance/:kick/:noise)")

# Per-(neuron, step) context, isbits, rebuilt inside every kernel. The only scalar-vs-batched delta is
# `b`/`stream` (scalar: b=1, stream=0, matching the 4-arg RNG; batched: b, streams[b]). `m` is the
# neuron's own model (`:noise` needs `_tau`); `v` the membrane; `t = t0 + n * dt` the current time.
# No kick below reads `v`. One that does gets the voltage at the start of the step from the fused and batched kernels,
# but from Serial and Turbo the voltage after the jumps that came before it in the step. (The kick of a `SynapticInput`
# gets the voltage at the start of the step on every path.)
@inline stim_ctx(m, v, i, b, n, t, dt, stream) = (; m, v, i, b, n, t, dt, stream)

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
@inline _current(s, x, T = typeof(x.dt)) = _narrow(T, stim_current(s, x))
@inline _kick(s, x, T = typeof(x.dt)) = _narrow(T, stim_kick(s, x))
@inline _noise(s, x, T = typeof(x.dt)) = _narrow(T, stim_noise(s, x))
@inline function _conductance(s, x, T = typeof(x.dt))
    g, i = stim_conductance(s, x)
    return _narrow(T, g), _narrow(T, i)
end

# * point-filtered tuple unrolls (compile-time, Base.tail)
# Each point sums only its own kind; non-matching stimuli compile to a no-op (so a wrong-kind stimulus never
# consumes an RNG counter at the wrong point). The strong-zero `false` is the additive identity: an all-absent
# unroll vanishes byte-identically (`v + false === v`, type-preserving), reproducing `_drive_kick(::Nothing)`.

# :kick → added to v at deliver
@inline _stim_kick(::Tuple{}, x) = false
@inline _stim_kick(rest::Tuple, x) = _kick1(stim_point(typeof(first(rest))), first(rest), Base.tail(rest), x)
@inline _kick1(::Val, s, r, x) = _stim_kick(r, x)
@inline _kick1(::Val{:kick}, s, r, x) = _kick(s, x) + _stim_kick(r, x)

# :noise → added to v_adv under the refractory gate
@inline _stim_noise(::Tuple{}, x) = false
@inline _stim_noise(rest::Tuple, x) = _noise1(stim_point(typeof(first(rest))), first(rest), Base.tail(rest), x)
@inline _noise1(::Val, s, r, x) = _stim_noise(r, x)
@inline _noise1(::Val{:noise}, s, r, x) = _noise(s, x) + _stim_noise(r, x)

# :current → the itot base. The first :current stimulus assigns (byte-preserving, incl. signed zero), the rest
# add; with no :current stimulus the base is `z`, the gtot-typed zero.
@inline _stim_itot(::Tuple{}, z, x) = z
@inline _stim_itot(rest::Tuple, z, x) = _cur0(stim_point(typeof(first(rest))), first(rest), Base.tail(rest), z, x)
@inline _cur0(::Val, s, r, z, x) = _stim_itot(r, z, x)
@inline _cur0(::Val{:current}, s, r, z, x) = _curΣ(_current(s, x), r, x)
@inline _curΣ(acc, ::Tuple{}, x) = acc
@inline _curΣ(acc, r::Tuple, x) = _cur1(stim_point(typeof(first(r))), acc, first(r), Base.tail(r), x)
@inline _cur1(::Val, acc, s, r, x) = _curΣ(acc, r, x)
@inline _cur1(::Val{:current}, acc, s, r, x) = _curΣ(acc + _current(s, x), r, x)

# Fold a conductance (Δg or Δi) into an accumulator. The strong-zero `false` (an all-non-conductance unroll)
# is the identity: returns the accumulator untouched, preserving a signed zero; unlike `x + false`, which
# flips -0.0 → +0.0. Keeps the conductance append a byte-identical no-op when no :conductance stimulus exists.
@inline _addcond(x, ::Bool) = x
@inline _addcond(x, Δ) = x + Δ

# :conductance → (Δg, Δi), COBA-shaped, appended after synapse accumulation (prescribed g(t) only; Poisson
# conductance is a synapse/projection). Summed with the `(false, false)` strong-zero identity.
@inline _stim_gtot(::Tuple{}, x) = (false, false)
@inline _stim_gtot(rest::Tuple, x) = _cond1(stim_point(typeof(first(rest))), first(rest), Base.tail(rest), x)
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

# * Phase by phase, stimuli at the same point add from left to right.
# A nondefault schedule uses these phases even on a device.
# Round plain inputs at the network precision even when the state carries derivatives.
# The fused smooth step keeps its original promotion of mixed inputs.
@inline _cur_bc(s, m, v, i, n, t, dt) = _current(s, stim_ctx(m, v, i, 1, n, t, dt, 0), typeof(_primal(dt)))
@inline _kick_bc(s, m, v, i, n, t, dt) = _kick(s, stim_ctx(m, v, i, 1, n, t, _kick_dt(s, dt), 0), typeof(_primal(dt)))
@inline _noise_bc(s, m, v, i, n, t, dt) = _noise(s, stim_ctx(m, v, i, 1, n, t, dt, 0), typeof(_primal(dt)))

# itot base: first :current assigns, rest add; no :current → itot .= 0 (never happens: init always adds a
# ConstantCurrent, so the assign path always runs and reproduces `itot .= input`).
function _stim_itot!(itot, stimuli, V, m, n, t, dt)
    _sitot!(itot, stimuli, V, m, n, t, dt) || fill!(itot, zero(eltype(itot)))
    return nothing
end
@inline _sitot!(itot, ::Tuple{}, V, m, n, t, dt) = false
@inline function _sitot!(itot, stims::Tuple, V, m, n, t, dt)
    return _sit1(stim_point(typeof(first(stims))), itot, first(stims), Base.tail(stims), V, m, n, t, dt)
end
@inline _sit1(::Val, itot, s, r, V, m, n, t, dt) = _sitot!(itot, r, V, m, n, t, dt)   # skip non-current
@inline function _sit1(::Val{:current}, itot, s, r, V, m, n, t, dt)
    idx = eachindex(itot)
    # `V`, not `itot`, in the ctx's membrane slot: the fused kernel builds its ctx from the frozen
    # start-of-step V, so passing the accumulator here would make a V-dependent :current stimulus
    # compute something different on this path.
    itot .= _cur_bc.(Ref(s), Ref(m), V, idx, n, t, dt)                         # first :current assigns
    _sitot_add!(itot, r, V, m, n, t, dt)                                       # subsequent :current add
    return true
end
@inline _sitot_add!(itot, ::Tuple{}, V, m, n, t, dt) = nothing
@inline function _sitot_add!(itot, stims::Tuple, V, m, n, t, dt)
    if stim_point(typeof(first(stims))) === Val(:current)
        idx = eachindex(itot)
        itot .+= _cur_bc.(Ref(first(stims)), Ref(m), V, idx, n, t, dt)
    end
    return _sitot_add!(itot, Base.tail(stims), V, m, n, t, dt)
end

# On the CPU update both accumulators together to avoid a vector of pairs.
@inline _stim_gtot!(gtot, itot, stimuli, V, m, n, t, dt) =
    _foreach_tuple!(_add_conductance!, stimuli, gtot, itot, V, m, n, t, dt)
@inline function _add_conductance!(s, gtot, itot, V, m, n, t, dt)
    stim_point(typeof(s)) === Val(:conductance) || return nothing
    if get_backend(V) isa _KA.CPU
        @inbounds for i in eachindex(V)
            Δg, Δi = _cond_bc(s, m, V[i], i, n, t, dt)
            gtot[i] += Δg
            itot[i] += Δi
        end
    else
        gi = _cond_bc.(Ref(s), Ref(m), V, eachindex(V), n, t, dt)
        gtot .+= first.(gi)
        itot .+= last.(gi)
    end
    return nothing
end
@inline _cond_bc(s, m, v, i, n, t, dt) = _conductance(s, stim_ctx(m, v, i, 1, n, t, dt, 0), typeof(_primal(dt)))

# :kick broadcast into V at deliver (per :kick stimulus). Reproduces `_apply_drive!` for a single PoissonDrive.
function _apply_kicks!(stimuli, V, m, n, t, dt)
    _akicks!(stimuli, V, m, n, t, dt)
    return nothing
end
@inline _akicks!(::Tuple{}, V, m, n, t, dt) = nothing
@inline function _akicks!(stims::Tuple, V, m, n, t, dt)
    s = first(stims)
    if stim_point(typeof(s)) === Val(:kick)
        idx = eachindex(V)
        V .+= _kick_bc.(Ref(s), Ref(m), V, idx, n, t, dt)
    end
    return _akicks!(Base.tail(stims), V, m, n, t, dt)
end

# :noise broadcast into V at the membrane step (refractory-gated), per :noise stimulus. Reproduces
# `_apply_noise!`: the increment is added only to non-refractory neurons; the draw itself is unconditional
# (evaluated for every neuron every step) so the counter-RNG never desyncs.
function _apply_noises!(stimuli, V, refrac, z, m, n, t, dt)
    _anoises!(stimuli, V, refrac, z, m, n, t, dt)
    return nothing
end
@inline _anoises!(::Tuple{}, V, refrac, z, m, n, t, dt) = nothing
@inline function _anoises!(stims::Tuple, V, refrac, z, m, n, t, dt)
    s = first(stims)
    if stim_point(typeof(s)) === Val(:noise)
        idx = eachindex(V)                                                     # Ref-wrap the (non-broadcast) stimulus + model
        V .= ifelse.(refrac .> z, V, V .+ _noise_bc.(Ref(s), Ref(m), V, idx, n, t, dt))
    end
    return _anoises!(Base.tail(stims), V, refrac, z, m, n, t, dt)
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

# * WhiteNoise gains the :noise point (struct in Noise.jl)
stim_point(::Type{<:WhiteNoise}) = Val(:noise)
@inline function stim_noise(w::WhiteNoise, x)
    s = _noise_scale(w, x.m, x.dt)                       # exact-OU scale (Noise.jl)
    return s * draw_normal(typeof(s), w.seed, x.n, x.i, x.stream)
end

# * init-time hooks: device upload + shape validation
# Two optional per-stimulus hooks the engine applies once (upload at network construction, validate at init),
# defaulting to no-ops (`drive`/`noise` and any isbits stimulus need neither): `stim_upload` moves a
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

# Membership is `stim_point`, not the abstract type: `WhiteNoise` and `PoissonDrive` are defined before
# `AbstractStimulus` and take part through the trait alone, so hooks keyed on the abstract type would
# miss them. Checked
# once, where the tuple is built, so a wrong object says so there rather than deep inside a kernel.
function _check_stimulus(s)
    applicable(stim_point, typeof(s)) || throw(
        ArgumentError(
            "$(typeof(s)) is not a stimulus: it defines no `stim_point` (one of " *
                ":current / :conductance / :kick / :noise). Pass an AbstractStimulus (ConstantCurrent, " *
                "FunctionalCurrent, TimedArray, InhomogeneousPoisson, …), a WhiteNoise, or a PoissonDrive; " *
                "a SpikeSourceArray or PoissonSource is the synapse of a Projection."
        )
    )
    return s
end

# * FunctionalCurrent / FunctionalKick / FunctionalConductance (live f)
# Settle the call form when the user makes the stimulus. The wrappers for f(t) and f(i, t, b)
# keep the per-neuron call static and move to the device with Adapt.
struct _Uniform{F}
    f::F
end
@inline (u::_Uniform)(i, t) = u.f(t)
# A narrow f(t) used to move unwrapped. Its new type can have an f(i, t) method.
function _moved(u::_Uniform, f)
    typeof(f) === typeof(u.f) || applicable(_innermost(u.f), 1.0) || return _lift_it(f)
    return _Uniform(f)
end
Adapt.adapt_structure(to, u::_Uniform) = _moved(u, adapt(to, u.f))
convertfloat(::Type{T}, u::_Uniform) where {T <: AbstractFloat} = _moved(u, convertfloat(T, u.f))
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
    return takes(Real) ? _Uniform(f) : f                          # a narrower f(t) must not displace an existing call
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

"""
    FunctionalCurrent(f)

An external input current evaluated LIVE at every step from `f(t)` (space-uniform), `f(i, t)` (per neuron
`i` at simulation time `t`), or `f(i, t, b)` (also per member `b` of a batch; 1 in a single run), folded into
`itot`. The time has the number type of the network. For example, `f(t::Float32)` works in a `Float32` network
and `f(t::Float64)` alone raises a `MethodError` there. For untyped arguments Dewdrop picks the first available
form in the order `f(i, t)`, `f(t)`, `f(i, t, b)`. An optional third argument or `f(args...)` gets no member.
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
# A move that changes the type of the function can change the methods it has; only then is the form settled again.
_moved(::Type{S}, f, g) where {S} = typeof(f) === typeof(g) ? _rewrap(S, g) : S(g)
Adapt.adapt_structure(to, c::FunctionalCurrent) = _moved(FunctionalCurrent, c.f, adapt(to, c.f))
stim_point(::Type{<:FunctionalCurrent}) = Val(:current)
@inline stim_current(c::FunctionalCurrent, x) = _call_it(c.f, x)
stim_upload(c::FunctionalCurrent, arch) = _moved(FunctionalCurrent, c.f, _upload_f(arch, c.f))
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
Adapt.adapt_structure(to, c::FunctionalKick) = _moved(FunctionalKick, c.f, adapt(to, c.f))
stim_point(::Type{<:FunctionalKick}) = Val(:kick)
@inline stim_kick(c::FunctionalKick, x) = _call_it(c.f, x)
stim_upload(c::FunctionalKick, arch) = _moved(FunctionalKick, c.f, _upload_f(arch, c.f))
export FunctionalKick

# A callable may accept a different number of arguments after a change of precision.
convertfloat(::Type{T}, s::FunctionalCurrent) where {T <: AbstractFloat} = _moved(FunctionalCurrent, s.f, convertfloat(T, s.f))
convertfloat(::Type{T}, s::FunctionalKick) where {T <: AbstractFloat} = _moved(FunctionalKick, s.f, convertfloat(T, s.f))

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
FunctionalConductance(f; Erev) = FunctionalConductance(_lift_it(f), float(Erev))
Adapt.@adapt_structure FunctionalConductance
stim_point(::Type{<:FunctionalConductance}) = Val(:conductance)
@inline stim_conductance(c::FunctionalConductance, x) = (g = _call_it(c.f, x); (g, g * c.Erev))
stim_upload(c::FunctionalConductance, arch) = FunctionalConductance(_upload_f(arch, c.f), c.Erev)
export FunctionalConductance

# * TimedArray (tabulated, indexed by step)
"""
    TimedArray(data; as = :current)

A precomputed, time-varying input read live by step index: `data` is a length-`nsteps` vector (space-uniform)
or an `N × nsteps` matrix (per neuron), applied at the `as` point (`:current` → `itot`, `:kick` → `v`). Use
for recorded / tabulated signals; for closed-form signals prefer [`FunctionalCurrent`](@ref). A TimeseriesBase
`RegularTimeseries` (with `samplingperiod == dt`) can be passed directly, via the TimeseriesBase extension.
"""
struct TimedArray{P, A} <: AbstractStimulus
    data::A
end
function TimedArray(data; as::Symbol = :current)
    # unchecked, `as` becomes a type parameter matching no application point, so the stimulus is a
    # silent no-op (a misspelling contributes nothing and raises nothing)
    as in (:current, :kick) ||
        throw(ArgumentError("TimedArray `as` must be :current or :kick (got :$as)"))
    return TimedArray{as, typeof(data)}(data)
end
Adapt.adapt_structure(to, ta::TimedArray{P}) where {P} = (d = adapt(to, ta.data); TimedArray{P, typeof(d)}(d))
stim_point(::Type{<:TimedArray{P}}) where {P} = Val(P)
@inline _timed_read(data::AbstractVector, i, n) = @inbounds data[n + 1]     # step n (0-based) → 1-based slot
@inline _timed_read(data::AbstractMatrix, i, n) = @inbounds data[i, n + 1]
@inline stim_current(ta::TimedArray{:current}, x) = _timed_read(ta.data, x.i, x.n)
@inline stim_kick(ta::TimedArray{:kick}, x) = _timed_read(ta.data, x.i, x.n)
stim_upload(ta::TimedArray{P}, arch) where {P} = (d = on_architecture(arch, ta.data); TimedArray{P, typeof(d)}(d))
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
export TimedArray

# * InhomogeneousPoisson (:kick, per-neuron / time-varying rate)
# Resolve the instantaneous rate for neuron `i` at step `n` / time `t`: a shared scalar, a per-neuron vector
# `rate[i]`, an `N × nsteps` matrix `rate[i, n]`, or a live function `rate(t)` / `rate(i, t)` / `rate(i, t, b)` (lifted
# at construction). A per-neuron vector with zeros outside a subpopulation is the targeting mechanism.
@inline _rate_at(r::Number, x) = r
@inline _rate_at(r::AbstractVector, x) = @inbounds r[x.i]
@inline _rate_at(r::AbstractMatrix, x) = @inbounds r[x.i, x.n + 1]
@inline _rate_at(r, x) = _call_it(r, x)                          # a lifted rate function

"""
    InhomogeneousPoisson(rate; weight, seed = 0)

A Poisson voltage drive whose rate varies in space and/or time (the generalisation of [`PoissonDrive`](@ref)).
`rate` is in events per unit time, in the same units as `dt` (the canonical kHz, so 20 Hz is `0.02`), and
may be a shared scalar, a per-neuron vector `rate[i]`, an `N × nsteps` matrix `rate[i, n]`, or a
live function `rate(t)` / `rate(i, t)` / `rate(i, t, b)`, with `b` the member of a batch (see
[`FunctionalCurrent`](@ref)); each step every neuron draws `weight · Poisson(rate · dt)` from the
counter RNG keyed by `(seed, step, neuron[, stream])` (independent per batch column). A per-neuron vector
that is zero outside a subpopulation targets the drive to that subpopulation.

`init` refuses a scalar or an array whose largest mean in the run, `rate · dt`, is 700 or more events per step. The
rates of a function are not checked: from a mean of about 745, each draw is the rounded mean, without fluctuations.
"""
struct InhomogeneousPoisson{R, W} <: AbstractStimulus
    rate::R
    weight::W
    seed::UInt64
end
function InhomogeneousPoisson(rate; weight, seed = 0)
    r = rate isa Number ? float(rate) : rate isa AbstractArray ? rate : _lift_it(rate)
    return InhomogeneousPoisson(r, float(weight), domain_seed(seed, DOMAIN_INHOMPOISSON))
end
Adapt.@adapt_structure InhomogeneousPoisson
stim_point(::Type{<:InhomogeneousPoisson}) = Val(:kick)
@inline _poisson_mean(rate, dt) = _narrow(typeof(dt), _primal(rate)) * dt
@inline stim_kick(d::InhomogeneousPoisson, x) =
    d.weight * draw_poisson(_poisson_mean(_rate_at(d.rate, x), x.dt), d.seed, x.n, x.i, x.stream)
stim_upload(d::InhomogeneousPoisson, arch) =
    InhomogeneousPoisson((d.rate isa AbstractArray ? on_architecture : _upload_f)(arch, d.rate), d.weight, d.seed)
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

# * analytic input shapes (live, → FunctionalCurrent)
"""
    ramp(; t1, to, t0 = 0, from = 0) -> FunctionalCurrent

A linear ramp from `from` (at `t0`) to `to` (at `t1`), flat outside `[t0, t1]`.
"""
function ramp(; t1, to, t0 = 0, from = 0)
    t0, t1, from, to = _promote_float(t0, t1, from, to)
    t1 == t0 && return step_input(; amplitude = to, t0, base = from)      # zero width: a step, not 0/0
    return FunctionalCurrent(t -> from + (to - from) * clamp((t - t0) / (t1 - t0), zero(t), oneunit(t)))
end

"""
    step_input(; amplitude, t0 = 0, base = 0) -> FunctionalCurrent

A step from `base` to `amplitude` at time `t0`. The first simulation step with `amplitude` is the one that starts at `t0`,
or before it by no more than rounding (in `Float32`, about 2e-7 of the time) or 1e-3 of a step.
"""
function step_input(; amplitude, t0 = 0, base = 0)
    amplitude, t0, base = _promote_float(amplitude, t0, base)
    return FunctionalCurrent(_Jumps((s, δ) -> ifelse(s < -δ, base, amplitude), t0))
end

"""
    sinusoid(; amplitude, freq, phase = 0, offset = 0) -> FunctionalCurrent

A sinusoid `offset + amplitude·sin(2π·freq·t + phase)` (`freq` in Hz when `t` is in seconds).
"""
function sinusoid(; amplitude, freq, phase = 0, offset = 0)
    amplitude, freq, phase, offset = _promote_float(amplitude, freq, phase, offset)
    return FunctionalCurrent(t -> offset + amplitude * sin(2 * oftype(t, π) * freq * t + phase))
end

"""
    pulses(; amplitude, period, width, t0 = 0, base = 0) -> FunctionalCurrent

A periodic train of rectangular pulses of height `amplitude` and duration `width`, one per `period`, starting
at `t0` (value `base` between pulses). Edges are placed as in [`step_input`](@ref).
"""
function pulses(; amplitude, period, width, t0 = 0, base = 0)
    amplitude, period, width, t0, base = _promote_float(amplitude, period, width, t0, base)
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
@inline _stimtuple(t) = applicable(iterate, t) ? Tuple(t) : (t,)   # a lone `WhiteNoise` or `PoissonDrive`

export AbstractStimulus, stim_point
