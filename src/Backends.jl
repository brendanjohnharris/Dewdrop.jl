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

"""
    Serial()

The per-phase broadcast engine: single-threaded dense phases, **bit-reproducible and allocation-free**.
The predictable baseline: best for small networks, exact reproducibility, and debugging. (The
sparse scatter is still threaded when `Threads.nthreads() > 1`, as on every backend.)
"""
struct Serial <: SimBackend end

"""
    Fused()

One fused pass per step: on the CPU a tight, threaded plain-Julia loop over neurons; on a GPU the
KernelAbstractions megakernel. **Bit-identical** to `Serial` (same hooks, same order, same `libm`), except that
several jumps on one neuron in one step (delta synapses or kicks), several noises, or several conductance stimuli
add up in another order. Faster at scale (it collapses the ~10 dense phases into a single pass and threads it). The
recommended performance backend; required for heterogeneous (`Heterogeneous`) and multi-type (`MultiModel`) models.
"""
struct Fused <: SimBackend end

"""
    Turbo()

A SIMD-vectorised fused loop (via LoopVectorization). The fastest CPU backend: it vectorises
the membrane `exp`. CPU-only; requires `using LoopVectorization`
and a model that provides a Turbo specialization (see the model-support table in the docs). **Not
bit-identical**: SIMD `exp` differs from scalar `libm` at the ULP level, so results are
spike-identical but not bit-reproducible (hence opt-in, never an `Auto` default).
"""
struct Turbo <: SimBackend end

"""
    Differentiable(; β = 10, smooth = false)

Train a network on the CPU with real spikes. The spike takes its value from the model's threshold and
its derivative from the logistic curve `1 / (1 + exp(-β * (V - Vθ)))`. Here `Vθ` is
[`threshold_voltage`](@ref) and `β` sets the steepness. The reset and adaptation jump use the spike
derivative. The refractory timer counts whole steps and has no derivative.

Use ForwardDiff or Enzyme to differentiate a loss through the run. Spikes and counts have the state
number type so gradients can reach the inputs, neuron parameters, synaptic weights and presynaptic
voltages. With ForwardDiff, build the network at the differentiated number type. Long runs can give
very large gradients.

For checks by finite differences, `smooth = true` uses the logistic curve in the forward run as well.
It gives fractional spikes, resets and counts. A refractory period nearly silences the network in
this mode because even a small fraction of a spike starts the timer.
"""
struct Differentiable{T <: Real, Smooth} <: SimBackend
    β::T
end
Differentiable(β::T) where {T <: Real} = Differentiable{T, false}(β)
Differentiable(; β::Real = 10, smooth::Bool = false) = Differentiable{typeof(float(β)), smooth}(float(β))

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
    # Canonical CPU → the single-pass fused tight loop: bit-identical to Serial but ~2× the multi-pass
    # broadcast, and work-aware; it gates its own threading on the work per step, so it runs
    # single-threaded for small nets (no `@threads`-dispatch floor) and threads only once the work pays
    # for it. So it is the right pick at every size; Serial stays available for non-canonical schedules
    # (and explicitly, as the allocation-free reproducible baseline).
    prob.schedule == default_schedule() && return Fused()
    return Serial()
end

# The deprecated `step::Symbol` kwarg maps onto a backend.
_step_to_backend(::Nothing) = nothing
function _step_to_backend(step::Symbol)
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
        throw(ArgumentError("Heterogeneous / MultiModel models require `backend = Fused()` (or Auto); the per-phase Serial engine cannot resolve a per-neuron model"))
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

# The dense membrane accumulators `:gtot`/`:itot` are materialised into `integ.gtot`/`integ.itot` by the
# Serial/Turbo paths (`_accum_all!`), the fused tight loop / GPU megakernel (`_fused_unit!`), and the
# ensemble-batched megakernel (`_batched_fused_kernel!` writes them per column). The smooth
# training step is the exception (it does not materialise them). Reject recording `:gtot`/`:itot` on a
# backend that would leave them zero, with a clear pointer, rather than return wrong data. Synaptic state
# (`Trace(:g_decay; projection = i)`) is materialised on every backend regardless.
@inline _populates_accum(b::SimBackend) = (b isa Serial) || (b isa Turbo) || (b isa Fused)
@inline _populates_accum(::Differentiable{T, Smooth}) where {T, Smooth} = !Smooth
function _check_accum_record(bk::SimBackend, record)
    (record === nothing || _populates_accum(bk)) && return nothing
    for spec in values(record)
        # An `Aggregate` is determined by its inner spec (`_check_inner` admits only Trace/Spikes), so it is
        # caught exactly. A `Probe` is not: its `f` is opaque, and refusing every probe here would reject the
        # many that never touch these, so a probe that does read them still records zeros on such a backend.
        inner = spec isa Aggregate ? spec.inner : spec
        if inner isa Trace && inner.projection === nothing && inner.var in (:gtot, :itot)
            throw(
                ArgumentError(
                    "recording :$(inner.var) is not materialised by backend = $(nameof(typeof(bk)))(): that step " *
                        "keeps the $(inner.var) accumulator per-lane and never writes it back, so recording it " *
                        "here would silently return zeros. Use backend = Serial()/Fused(), or record a synaptic " *
                        "variable instead, e.g. `Trace(:g_decay; projection = i)`."
                )
            )
        end
    end
    return nothing
end

function _check_backend(b::Differentiable, prob)
    prob.arch isa GPU &&
        throw(ArgumentError("backend = Differentiable() is CPU-only; run the forward pass on the GPU with Fused()"))
    prob.schedule == default_schedule() ||
        throw(ArgumentError("backend = Differentiable() requires the canonical schedule"))
    any(p -> p.plasticity !== nothing, prob.projections) &&
        throw(ArgumentError("backend = Differentiable() does not support plastic (STDP) projections: the plastic scatter is a separately-gated path. Train weights via the surrogate-weighted scatter instead (Dual-typed connectome weights)."))
    _is_hetero(prob.model) &&
        throw(ArgumentError("backend = Differentiable() does not yet support Heterogeneous / MultiModel models"))
    return nothing
end
