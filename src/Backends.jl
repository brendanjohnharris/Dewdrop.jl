# * Execution backends: how the per-step engine runs, orthogonal to the CPU/GPU architecture
# (`arch`). The architecture chooses where the arrays live; the backend chooses how the dense
# per-neuron phases of a step are executed. Pick one with `solve(prob, alg; backend = …)`; the
# default `Auto()` lets the advisor choose. See the guide for reproducibility between backends.

"""
    SimBackend

Abstract supertype for execution backends: *how* a step's dense per-neuron phases run, orthogonal
to the architecture (*where* the state lives). See [`Auto`](@ref), [`Serial`](@ref), [`Fused`](@ref)
and [`Turbo`](@ref).
"""
abstract type SimBackend end

"""
    Auto()

The default backend: [`Fused`](@ref) at every network size, or [`Serial`](@ref) on the CPU for a [`Schedule`](@ref)
other than the default. Override explicitly with `Serial`/`Fused`/`Turbo`.
"""
struct Auto <: SimBackend end
public Auto

"""
    Serial()

The per-phase broadcast engine: single-threaded dense phases, **bit-reproducible and allocation-free**.
The predictable baseline: best for small networks, exact reproducibility, and debugging. (The
sparse scatter is still threaded when `Threads.nthreads() > 1`, as on every backend.)
"""
struct Serial <: SimBackend end

"""
    Fused()

One pass per step, in a threaded loop over neurons on the CPU or a single kernel on the GPU.
On the CPU, `Fused` adds all inputs in the same order as [`Serial`](@ref) and gives the same bits in
`Float32` and `Float64` at any thread count. The last bit can differ if Julia compiled the package without
fused multiply-add and the CPU supports it. Runs [`Heterogeneous`](@ref) and [`MultiModel`](@ref) models.
"""
struct Fused <: SimBackend end

"""
    Turbo()

A loop over the neurons written for each model with LoopVectorization. On one thread it can be faster than
[`Fused`](@ref) for `AdEx`, and for `LIF` with a conductance synapse. CPU-only; requires `using LoopVectorization`
and a model that provides a Turbo specialization (see the model-support table in the docs). Its `exp` rounds
differently, so the last digits of a voltage can differ from those of the other backends, and [`Auto`](@ref) never
selects it.
"""
struct Turbo <: SimBackend end

"""
    Differentiable(; β = 10, smooth = false)

Train a network on the CPU with real spikes. The spike takes its value from the model's threshold and
its derivative from the logistic curve `1 / (1 + exp(-β * (V - Vθ)))`. Here `Vθ` is
[`threshold_voltage`](@ref) and `β > 0` (1/mV) sets the steepness. The reset and adaptation jump use the spike
derivative. The refractory timer counts whole steps and has no derivative.

Use ForwardDiff or Enzyme to differentiate a loss through the run. Spikes and counts have the state
number type so gradients can reach the inputs, neuron parameters, synaptic weights and presynaptic
voltages. With ForwardDiff, build every group, including the base of a [`Heterogeneous`](@ref) model,
at the differentiated number type. Long runs can give very large gradients.

For checks by finite differences, `smooth = true` uses the logistic curve in the forward run as well.
It gives fractional spikes, resets and counts. A refractory period nearly silences the network in
this mode because even a small fraction of a spike starts the timer.
"""
struct Differentiable{T <: Real, Smooth} <: SimBackend
    β::T
    function Differentiable{T, Smooth}(β) where {T, Smooth}
        0 < β < Inf || _steepness_error()      # the derivative of a spike would vanish, or have the wrong sign
        return new{T, Smooth}(β)
    end
end
@noinline _steepness_error() = throw(ArgumentError("the steepness β of Differentiable must be positive and finite"))
Differentiable(β::T) where {T <: Real} = Differentiable{T, false}(β)
function Differentiable(; β::Number = 10, smooth::Bool = false)
    β = float(to_steepness(β))
    return Differentiable{typeof(β), smooth}(β)
end

# `Auto` is not exported: Makie exports a layout `Auto` too, and `using Dewdrop, CairoMakie` is the
# package's own documented plotting setup, which would make the bare name ambiguous. It is the default
# backend, so it rarely needs naming; write `Dewdrop.Auto()` when it does.
export SimBackend, Serial, Fused, Turbo, Differentiable

# To carry derivatives, `spiked` / `spike_count`
# take the state float type instead of `Bool` / `Int`. Every other backend keeps `Bool` / `Int`.
@inline _spiked_eltype(::SimBackend, ::Type{T}) where {T} = Bool
@inline _spiked_eltype(::Differentiable, ::Type{T}) where {T} = T
@inline _count_eltype(::SimBackend, ::Type{T}) where {T} = Int
@inline _count_eltype(::Differentiable, ::Type{T}) where {T} = T

# resolution: Auto → a concrete backend for this problem; explicit backends pass through
@inline _resolve_backend(b::SimBackend, prob) = b
function _resolve_backend(::Auto, prob)
    prob.arch isa GPU && return Fused()                       # the GPU path is the megakernel
    _is_hetero(prob.model) && return Fused()                  # Heterogeneous/MultiModel need the fused per-neuron path
    # `Fused` gives the bits of `Serial` in less time at every size, since it starts threads only where they pay.
    prob.schedule == default_schedule() && return Fused()
    return Serial()
end

# The deprecated `step::Symbol` kwarg maps onto a backend.
_choose_backend(backend, ::Nothing) = something(backend, Auto())
function _choose_backend(backend, step::Symbol)
    backend === nothing || throw(
        ArgumentError("`step = :$step` and `backend = $(nameof(typeof(backend)))(…)` both choose the backend. Give `backend` alone, since `step` is deprecated.")
    )
    Base.depwarn("`step = :$step` is deprecated and will be removed in Dewdrop 0.2. Use `backend = …`.", :init)
    step === :auto && return Auto()
    step === :fused && return Fused()
    step === :serial && return Serial()
    step === :turbo && return Turbo()
    throw(ArgumentError("step must be :auto, :serial, :fused or :turbo (got :$step); prefer the `backend = …` keyword"))
end

# Turbo availability + per-model specialisation (populated by the LoopVectorization extension)
"""
    turbo_kernel(::Type{M}) -> f | nothing

The SIMD dense-phase step function for model type `M`, or `nothing` when `M` has no [`Turbo`](@ref)
specialization. The LoopVectorization extension registers methods for the built-in models; a custom
model gains `Turbo` support by defining one (see the model-support table in the docs).
`supports_turbo(M)` reports availability.
"""
turbo_kernel(::Type) = nothing
public turbo_kernel
@inline supports_turbo(::Type{M}) where {M} = turbo_kernel(M) !== nothing
# the extension is loaded iff `Base.get_extension` resolves it (returns `nothing` when unloaded).
_turbo_available() = Base.get_extension(@__MODULE__, :DewdropLoopVectorizationExt) !== nothing

# Does this problem apply anything at the `:noise` point? The `noise =` kwarg is the usual route, but
# any stimulus in the `stimuli` tuple can carry `stim_point == Val(:noise)` too.
_has_noise_stim(prob) =
    prob.noise !== nothing || any(s -> stim_point(typeof(s)) === Val(:noise), prob.stimuli)

# validation of a resolved backend against the problem (clear errors over a late MethodError).
function _check_backend(b::SimBackend, prob)
    if b isa Serial && _is_hetero(prob.model)
        throw(ArgumentError("Serial cannot resolve a per-neuron model. Use Fused() or Auto() for Heterogeneous and MultiModel models."))
    end
    if b isa Turbo
        _turbo_available() ||
            throw(ArgumentError("backend = Turbo() requires `using LoopVectorization` (loads the DewdropLoopVectorizationExt extension)"))
        prob.arch isa GPU && throw(ArgumentError("backend = Turbo() is CPU-only; use Fused() on the GPU"))
        prob.schedule == default_schedule() ||
            throw(ArgumentError("backend = Turbo() requires the canonical schedule"))
        # Test the application point, not the `noise` field: any stimulus applied at `:noise` is
        # dropped by `_turbo_step!` (which has no `_apply_noises!`) and by the SIMD kernels, so a
        # field-only check lets one through silently.
        _has_noise_stim(prob) &&
            throw(ArgumentError("backend = Turbo() does not support a :noise stimulus (the SIMD kernel is deterministic); use Fused()"))
        supports_turbo(typeof(prob.model)) ||
            throw(ArgumentError("model $(typeof(prob.model)) has no Turbo specialization (define `Dewdrop.turbo_kernel(::Type{$(nameof(typeof(prob.model)))})`, or use Fused())"))
    end
    return nothing
end

function _check_backend(b::Differentiable, prob)
    _has_rows(prob) && _requires_stored("Differentiable()")
    prob.arch isa GPU &&
        throw(ArgumentError("backend = Differentiable() is CPU-only; run the forward pass on the GPU with Fused()"))
    prob.schedule == default_schedule() ||
        throw(ArgumentError("backend = Differentiable() requires the canonical schedule"))
    any(p -> p.plasticity !== nothing, prob.projections) &&
        throw(ArgumentError("backend = Differentiable() does not support plastic projections (STDP or STD). Train the weights with static projections."))
    return _foreach_tuple!(_check_threshold, _cell_groups(prob.model, 1:prob.n))
end

function _check_threshold((model, rows))
    isempty(rows) && return nothing
    m = _scalar(model)    # _resolve returns this type, and init checks array lengths later
    if !applicable(threshold_voltage, m)
        name = nameof(typeof(m))
        throw(ArgumentError("backend = Differentiable() needs the threshold voltage of $name. Define it for your model, for example `Dewdrop.threshold_voltage(m::$name) = m.Vθ`."))
    end
    return nothing
end
