# * Synapse models. A synapse model defines how a delivered presynaptic spike affects
# the postsynaptic state and how that state decays between spikes. The exact exponential
# decay is the linear propagator for the synaptic subsystem (same structure as the neuron's
# subthreshold step), kept distinct from the spike-triggered jump (the delivered weight).

"""
    AbstractSynapseModel

A synapse model carries its parameters and provides [`synapse_decay`](@ref) (the
per-step propagator coefficient) and a rule for how a delivered weight enters the
postsynaptic state. Models broadcast as scalars.
"""
abstract type AbstractSynapseModel end
Base.Broadcast.broadcastable(s::AbstractSynapseModel) = Ref(s)

"""
    is_source_synapse(model) -> Bool

Whether `model` generates its own events for neurons it names itself (the `extconn` of virtual sources, or
`targets`) rather than from the network's spikes: [`PoissonSource`](@ref), [`SpikeSourceArray`](@ref) and
[`SynapticInput`](@ref) do, every ordinary synapse does not.

Every path that has to treat the two differently derives from this one method, so a new source model
declares the fact once. Plasticity refuses to wrap one (the wrapper would hide the event generator from
the pre-step, silently killing the drive), and block-diagonal batching refuses to share one across
members (its targets are member-local indices, so members 2..B would be left undriven). The
offset itself cannot be derived and needs a per-type `_offset_synapse`; test/blockbatch.jl checks that
every source model has one.
"""
is_source_synapse(::AbstractSynapseModel) = false

# The kind of weight that a synapse takes (src/Units.jl); `any_weight` for a model that does not say.
_takes(::AbstractSynapseModel) = any_weight

"""
    CurrentSynapse(; τ)

Current-based (CUBA) exponential synapse: a delivered spike of weight `w` adds `w` to the
postsynaptic synaptic current, which decays with time constant `τ` (`τ dI/dt = -I`) and
feeds the neuron's input current directly. The simplest synapse; conductance-based (COBA)
synapses, which couple to `V` via a reversal potential, are defined below.

The synaptic current is held during a step at its value after delivery. The response to a spike therefore
begins one step earlier than in Brian2, and its charge is larger than the exact value `w·τ` by the factor
`(dt/τ) / (1 - exp(-dt/τ))`: 1.01 for `dt = 0.1` and `τ = 5`, and 1.10 for `dt = 1`.
"""
struct CurrentSynapse{T} <: AbstractSynapseModel
    τ::T
end
_parameter_units(::Type{<:CurrentSynapse}) = (; τ = to_time)
CurrentSynapse(; τ) = CurrentSynapse(float(to_time(τ)))
_takes(::CurrentSynapse) = current_weight
export CurrentSynapse

"""
    synapse_decay(model, dt) -> decay

The exact per-step decay coefficient `exp(-dt/τ)` for the synaptic state (the linear
propagator of the synaptic current between spikes).
"""
@inline synapse_decay(s::CurrentSynapse, dt) = exp(-dt / s.τ)

"""
    DeltaSynapse()

Instantaneous (delta) synapse: a delivered spike of weight `w` adds `w` directly to the
postsynaptic membrane potential (a voltage jump), with no synaptic time constant. The
classic Brunel (2000) synapse, where the weight IS the PSP amplitude.
"""
struct DeltaSynapse <: AbstractSynapseModel end
_takes(::DeltaSynapse) = voltage_weight
export DeltaSynapse

"""
    ConductanceSynapse(; τ, Erev)

Conductance-based (COBA) exponential synapse: a delivered spike of weight `w` increments a
postsynaptic conductance that decays with time constant `τ`; the resulting synaptic current
is voltage-dependent, `g·(Erev − V)`, with reversal potential `Erev` (e.g. 0 mV for
excitation, −80 mV for inhibition).

The conductance is held during a step at its value after delivery, so the response to a spike begins one step
earlier than in Brian2, and the time integral of the conductance is larger than `w·τ` by the factor given for
[`CurrentSynapse`](@ref).
"""
struct ConductanceSynapse{T} <: AbstractSynapseModel
    τ::T
    Erev::T
end
_parameter_units(::Type{<:ConductanceSynapse}) = (; τ = to_time, Erev = to_voltage)
ConductanceSynapse(; τ, Erev) = ConductanceSynapse(_promote_float(_plain(ConductanceSynapse, (; τ, Erev))...)...)
_takes(::ConductanceSynapse) = conductance_weight
export ConductanceSynapse

@inline synapse_decay(s::ConductanceSynapse, dt) = exp(-dt / s.τ)

"""
    DualExpSynapse(; τr, τd, Erev)

Conductance-based (COBA) dual-exponential synapse: a delivered
spike of weight `w` kicks two accumulators `g_rise`/`g_decay`, which decay with rise time `τr` and
decay time `τd`; the conductance is `g(t) = a·(g_decay − g_rise)` (a difference of exponentials,
rise then decay) normalised by `a` so the peak conductance equals the delivered weight `w`. The
synaptic current is voltage-dependent, `g·(Erev − V)`. Requires `τr ≠ τd`.

Both accumulators are held during a step at their values after delivery, so a spike adds no conductance in the
step of its delivery.
"""
struct DualExpSynapse{T} <: AbstractSynapseModel
    τr::T
    τd::T
    Erev::T
end
_parameter_units(::Type{<:DualExpSynapse}) = (; τr = to_time, τd = to_time, Erev = to_voltage)
_takes(::DualExpSynapse) = conductance_weight
function DualExpSynapse(; τr, τd, Erev)
    r, d, e = _promote_float(_plain(DualExpSynapse, (; τr, τd, Erev))...)
    r == d && throw(ArgumentError("DualExpSynapse requires τr ≠ τd (got τr = τd = $r); use an alpha synapse for equal time constants"))
    return DualExpSynapse(r, d, e)
end
export DualExpSynapse

# peak-normalising coefficient: `a·(e^{-t/τd} − e^{-t/τr})` has continuous peak 1, so the delivered
# weight is the peak conductance change (BrainPy's default `A`).
@inline _dualexp_a(τr, τd) = (τd / (τd - τr)) * (τr / τd)^(τr / (τr - τd))

"""
    FrozenDualExpSynapse(; τr, τd, Erev)

Frozen-current variant of [`DualExpSynapse`](@ref): identical dual-exponential conductance kinetics
`g(t) = a·(g_decay − g_rise)`, but the synaptic current `g·(Erev − V)` is evaluated with `V` FROZEN at
its pre-update value and injected as an ordinary current; it does not enter the effective leak, so it
does not shunt the membrane time constant. This reproduces the BrainPy `sum_current_inputs`/`COBA`
integration. Exact COBA ([`DualExpSynapse`](@ref)) is the more accurate scheme (the conductance shunts);
use this only to reproduce frozen-current dynamics. A drop-in for `DualExpSynapse`. Requires `τr ≠ τd`.

As in [`DualExpSynapse`](@ref), both accumulators are held during a step at their values after delivery.
"""
struct FrozenDualExpSynapse{T} <: AbstractSynapseModel
    τr::T
    τd::T
    Erev::T
end
_parameter_units(::Type{<:FrozenDualExpSynapse}) = _parameter_units(DualExpSynapse)
_takes(::FrozenDualExpSynapse) = conductance_weight
function FrozenDualExpSynapse(; τr, τd, Erev)
    r, d, e = _promote_float(_plain(FrozenDualExpSynapse, (; τr, τd, Erev))...)
    r == d && throw(ArgumentError("FrozenDualExpSynapse requires τr ≠ τd (got τr = τd = $r); use an alpha synapse for equal time constants"))
    return FrozenDualExpSynapse(r, d, e)
end
export FrozenDualExpSynapse

# * Single-source synapse descriptor. Every execution path (serial broadcast, fused megakernel,
# batched (N,B) ensemble) is generated generically from five tiny trait methods per synapse; adding a
# synapse is these methods, not four kernels. `_syn_accumulators` allows K per-target channels,
# `_syn_membrane` reads `v` (V-dependent/nonlinear currents, e.g. NMDA), `_syn_couple` marks the
# coupling mode. In a `Float32` network the coefficients are `Float32`, whatever the type of the parameters.

# Init-time check of the data a source synapse holds (a replay pattern, a stimulus) against the run. The default
# is a no-op. The stimulus seam has `stim_validate` for the same job; a synapse model needs its own hook.
_check_synapse(::AbstractSynapseModel, N, nsteps, dt) = nothing

# Per-target accumulator field names (`()` for a stateless voltage-jump synapse). K = length.
_syn_accumulators(::Type{<:CurrentSynapse}) = (:Isyn,)
_syn_accumulators(::Type{<:ConductanceSynapse}) = (:g,)
_syn_accumulators(::Type{DeltaSynapse}) = ()
_syn_accumulators(::Type{<:DualExpSynapse}) = (:g_rise, :g_decay)
_syn_accumulators(::Type{<:FrozenDualExpSynapse}) = (:g_rise, :g_decay)

# Coupling mode: how a delivered event enters the cell. Drives the serial deliver skeleton and the
# fused voltage-jump short-circuit. `:current` feeds itot only; `:conductance` feeds gtot + itot;
# `:jump` is an instantaneous voltage jump with no accumulator (delta).
_syn_couple(::Type{<:CurrentSynapse}) = Val(:current)
_syn_couple(::Type{<:ConductanceSynapse}) = Val(:conductance)
_syn_couple(::Type{DeltaSynapse}) = Val(:jump)
_syn_couple(::Type{<:DualExpSynapse}) = Val(:conductance)
_syn_couple(::Type{<:FrozenDualExpSynapse}) = Val(:current)   # frozen current g·(Erev−V), no shunt

# Per-step derived coefficients. `τ` is narrowed before the `exp`, whose `Float32` method rounds unlike `Float64`'s.
_syn_coeffs(s::CurrentSynapse, dt, ::Type{T}) where {T} = (; decay = synapse_decay(CurrentSynapse(_narrow(typeof(dt), s.τ)), dt))
_syn_coeffs(s::ConductanceSynapse, dt, ::Type{T}) where {T} =
    (; decay = synapse_decay(ConductanceSynapse(_narrow(typeof(dt), s.τ), _narrow(typeof(dt), s.Erev)), dt), Erev = T(s.Erev))
_syn_coeffs(::DeltaSynapse, dt, ::Type{T}) where {T} = (;)
_syn_coeffs(s::DualExpSynapse, dt, ::Type{T}) where {T} =
    (; decay_r = T(exp(-dt / s.τr)), decay_d = T(exp(-dt / s.τd)), a = T(_dualexp_a(s.τr, s.τd)), Erev = T(s.Erev))
_syn_coeffs(s::FrozenDualExpSynapse, dt, ::Type{T}) where {T} =
    (; decay_r = T(exp(-dt / s.τr)), decay_d = T(exp(-dt / s.τd)), a = T(_dualexp_a(s.τr, s.τd)), Erev = T(s.Erev))

# Membrane coupling: the (Δgtot, Δitot) this synapse contributes given its current accumulator values
# `acc` (a tuple), coefficients `c`, and the (frozen) membrane potential `v`. `v` is threaded so a
# V-dependent current (frozen COBA today; NMDA later) needs no new seam. The frozen-vs-exact dual split
# is these two methods; `false` is a strong zero (gtot untouched, bit-identical + type-preserving).
@inline _syn_membrane(::CurrentSynapse, acc, c, v) = (false, acc[1])
@inline _syn_membrane(s::ConductanceSynapse, acc, c, v) = (acc[1], acc[1] * c.Erev)
@inline _syn_membrane(::DeltaSynapse, acc, c, v) = (false, false)   # jump mode; never called in the inner loop
@inline function _syn_membrane(s::DualExpSynapse, acc, c, v)
    g = c.a * (acc[2] - acc[1])
    return (g, g * c.Erev)
end
@inline function _syn_membrane(s::FrozenDualExpSynapse, acc, c, v)
    g = c.a * (acc[2] - acc[1])
    return (false, g * (c.Erev - v))
end

# Per-accumulator decay: the new accumulator tuple. Diagonal (each channel × its own coefficient) for
# every current synapse; a coupled `propagate` (GABA-B, alpha) would override this. Called with the real
# accumulator values (fused path) or a unit tuple (serial path extracts the diagonal coefficients).
@inline _syn_decay(::CurrentSynapse, acc, c) = (acc[1] * c.decay,)
@inline _syn_decay(::ConductanceSynapse, acc, c) = (acc[1] * c.decay,)
@inline _syn_decay(::DeltaSynapse, acc, c) = ()
@inline _syn_decay(::Union{DualExpSynapse, FrozenDualExpSynapse}, acc, c) = (acc[1] * c.decay_r, acc[2] * c.decay_d)
