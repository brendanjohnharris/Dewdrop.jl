# * Fixed-step engine behind the CommonSolve verb layer.
#
# SciML-faithful without its container convention: we implement CommonSolve's
# init/step!/solve!/solve over our own concrete types and SoA state, never a flat
# `u`-vector + `f(du,u,p,t)`. The within-step schedule is compiled to compile-time
# `Val(::Symbol)` dispatch (no runtime Symbol comparison in the step loop). The dense
# phases use broadcasts over the SoA and a CPU loop for prescribed conductances.

import CommonSolve: init, step!, solve!, solve
export init, step!, solve!, solve

"""
    Projection(synapse, conn)

A synaptic projection: a synapse model applied over connectivity `conn`, which carries the
per-synapse weights and (heterogeneous) delays. The projection acts within a single
population, so `conn` is `N × N` in a network of `N` neurons.
"""
struct Projection{SM <: AbstractSynapseModel, C <: AbstractConnectivity, PL}
    synapse::SM
    conn::C
    plasticity::PL       # an AbstractPlasticityRule (STDP) or `nothing` (static synapse); see Plasticity.jl
    function Projection(synapse::SM, conn::C, plasticity::PL) where {SM <: AbstractSynapseModel, C <: AbstractConnectivity, PL}
        source = is_source_synapse(synapse)
        source && !(conn isa SparseCSR) && throw(ArgumentError("A drive needs an empty outer connectome. Give its rows to the source."))
        plasticity === nothing || _wiring(synapse, conn) isa SparseCSR || _requires_stored(nameof(PL))
        taker = source && hasproperty(synapse, :synapse) ? synapse.synapse : synapse
        for giver in (conn, plasticity, source ? synapse : nothing)
            _check_kind(_given(giver), _takes(taker), giver, taker)
        end
        return new{SM, C, PL}(synapse, conn, plasticity)
    end
end
Projection(synapse::AbstractSynapseModel, conn::AbstractConnectivity; plasticity = nothing) =
    Projection(synapse, conn, plasticity)
export Projection


# A projection acts within the population, so its connectome is N × N; a drive's own one ends on the N neurons.
# A virtual source supplies its own connections.
_wiring(s, conn) = conn
_wiring(p::Projection) = _wiring(p.synapse, p.conn)

function _check_projection(p::Projection, N)
    s = p.synapse
    _check_wiring(s, "connectome", p.conn, N, N)
    is_source_synapse(s) || return nothing
    hasproperty(s, :synapse) && is_source_synapse(s.synapse) && throw(
        ArgumentError("a $(nameof(typeof(s))) cannot wrap a $(nameof(typeof(s.synapse))): give each source a projection of its own")
    )
    ext = _wiring(s, nothing)
    ext === nothing || _check_wiring(s, "`extconn`", ext, npre(ext), N)
    nedges(p.conn) == 0 || throw(      # its delays are not those the ring was sized for
        ArgumentError(
            "the connectome of a $(nameof(typeof(s))) projection has $(nedges(p.conn)) edges, but must be empty: the " *
                "drive holds its own targets, and a recurrent connectome needs a projection of its own"
        )
    )
    return nothing
end

# Runtime synaptic state, assembled at `init`. one generic state for every synapse; the per-synapse
# physics lives entirely in the descriptor methods (src/Synapses.jl: `_syn_accumulators`, `_syn_coeffs`,
# `_syn_membrane`, `_syn_decay`, `_syn_couple`), from which the serial / fused / batched paths are generated.
abstract type AbstractSynapseState end
@inline _cell_state(s::AbstractSynapseState) = s                   # what the step of a cell reads
@inline _transmission(s::AbstractSynapseState) = s                 # a wrapper (a source, a plastic projection) gives the synapse inside

# The per-target accumulators (`acc`, a NamedTuple of (N,) arrays keyed by `_syn_accumulators`), the delay
# ring, the connectivity, the synapse model (dispatches the descriptor hooks; frozen ≠ exact dual by model
# type), and the derived coefficients (a NamedTuple, from `_syn_coeffs`). Distinct model params ⇒ distinct
# concrete `SynState` per synapse; isbits + Adapt-movable (`acc`/`coeffs` are NamedTuples of concrete arrays
# / scalars, each its own field type).
struct SynState{S <: AbstractSynapseModel, ACC <: NamedTuple, R, C, K} <: AbstractSynapseState
    model::S
    acc::ACC
    buf::R
    conn::C
    coeffs::K
end
Adapt.@adapt_structure SynState
# A projection whose synapse serves others too (see SharedSynapses.jl). It deposits its connections into the ring `buf` of
# its group, whose synaptic state the first projection holds in `lead`. `own` is a copy for the monitors, or `nothing`, and
# `rows` the range of the neurons that have connections.
struct SharedSyn{S, R, C, O} <: AbstractSynapseState
    lead::S
    buf::R
    conn::C
    own::O
    rows::UnitRange{Int}
end

# Read / write the accumulators at neuron `i` as a plain tuple. `_map_values` over the NamedTuple's values unrolls
# at compile time (isbits tuple in/out, allocation-free, GPU-kernel-safe; the same shape as `_resolve`).
@inline _read_acc(acc::NamedTuple, i) = _map_values(a -> (@inbounds a[i]), values(acc))
@inline function _write_acc!(acc::NamedTuple, i, vals::Tuple, old::Tuple)
    _map_values((a, x, x0) -> _store!(a, i, x, x0), values(acc), vals, old)
    return nothing
end

# A step of a large network on a device is limited by memory traffic, so it writes only what changes. On the CPU the
# condition would stop the compiler from vectorizing the loop.
@inline _store!(a::Array, i, new, old) = (@inbounds a[i] = new; nothing)
@inline _store!(a, i, new, old) = (new === old || (@inbounds a[i] = new); nothing)
@inline _count!(a::Array, i, s) = (@inbounds a[i] += s; nothing)
@inline _count!(a, i, s) = (iszero(s) || (@inbounds a[i] += s); nothing)

# The shared per-target physics (index-free, so the fused and batched paths call it identically): kick every
# accumulator by the delivered `due`, read the membrane coupling, and decay. Returns (Δgtot, Δitot, newacc).
@inline function _syn_kinetics(model, acc0::Tuple, due, coeffs, v)
    acc = _map_values(a -> a + due, acc0)
    Δg, Δi = _syn_membrane(model, acc, coeffs, v)
    return (Δg, Δi, _syn_decay(model, acc, coeffs))
end

"""
    PoissonDrive(; rate, weight, seed=nothing)

External Poisson drive: each step every neuron receives `n ~ Poisson(rate·dt)` independent
external spikes, each an instantaneous voltage kick of `weight`. `rate` is the total external
rate per neuron (per unit time); `init` refuses a mean of 700 or more spikes per step, `rate·dt`.
Drawn reproducibly from the counter-based RNG keyed by `(seed, step, neuron)`, so the drive is
identical across runs, threads and devices. Without a `seed`, the drive draws as with `seed = 0`, unless a
builder gives it a seed of its own (see [`drive!`](@ref)). Through a synapse ([`SynapticInput`](@ref)), `weight`
is in the unit of the weights of that synapse instead.
"""
struct PoissonDrive{T} <: AbstractStimulus
    rate::T
    weight::T
    seed::UInt64
    given::WeightKind
    seeded::Bool          # whether the caller chose the seed, which a builder then keeps
end
PoissonDrive(rate, weight, seed, given = any_weight) = PoissonDrive(rate, weight, seed, given, true)
function PoissonDrive(; rate, weight, seed = nothing)
    r, w = _promote_float(to_rate(rate), to_weight(weight))
    return PoissonDrive(r, w, domain_seed(something(seed, 0), DOMAIN_DRIVE), _weight_kind(weight), seed !== nothing)
end
export PoissonDrive
_given(d::PoissonDrive) = d.given

# PoissonDrive as a `:kick` stimulus (src/Stimuli.jl): the scalar-rate voltage jump, unified with the seam.
stim_point(::Type{<:PoissonDrive}) = Val(:kick)
@inline stim_kick(d::PoissonDrive, x) = d.weight * draw_poisson(_poisson_mean(d.rate, x.dt), d.seed, x.n, x.i, x.stream)
stim_validate(d::PoissonDrive, N, nsteps, dt) = _check_drive(d, dt)

"""
    DewdropNetwork(model, N; input, tspan, arch=CPU(), schedule=default_schedule(), projection=nothing)

A simulation problem: `N` units of neuron `model` driven by external `input` (a scalar
constant current, or a per-unit array) over `tspan`. An optional recurrent [`Projection`](@ref)
adds synaptic coupling; a source that holds its own targets ([`SynapticInput`](@ref), [`PoissonSource`](@ref),
[`SpikeSourceArray`](@ref)) is a `projection` by itself. A run starts at `tspan[1]` and takes the whole number of steps
nearest to the length of `tspan`. The arrays of `model`, `input`, and `stimuli` move to `arch`; a connectome stays
where it was built.
"""
struct DewdropNetwork{M <: AbstractNeuronModel, In, A <: AbstractArchitecture, S <: Schedule, T, P <: Tuple, DR, NO, SP <: NamedTuple, PO, PG, SM <: Tuple}
    model::M
    n::Int
    input::In
    tspan::Tuple{T, T}
    arch::A
    schedule::S
    projections::P              # a (possibly empty) tuple of Projections
    drive::DR
    noise::NO                   # WhiteNoise, or `nothing` (compiles away); see Noise.jl
    subpops::SP                 # named-subpopulation registry: name → contiguous range into 1:N; see Builder.jl
    positions::PO               # per-neuron positions (host metadata for spatial measures), or `nothing`
    projlabels::PG              # per-projection `:src => :dst` names (host metadata, from the builder), or `nothing`
    stimuli::SM                 # extra AbstractStimulus tuple (TimedArray/Functional/…); folded with input/drive/noise
end
# normalise the `projection` (singular) / `projections` (plural) keywords to a tuple. A source holds its own targets,
# so it may come without the empty connectome of its projection.
_normalize_projections(::Nothing, ::Nothing, arch, N) = ()
_normalize_projections(p, ::Nothing, arch, N) = (_as_projection(p, arch, N),)
_normalize_projections(::Nothing, ps, arch, N) = map(p -> _as_projection(p, arch, N), Tuple(ps))
_as_projection(p::Projection, arch, N) = p
_as_projection(s::AbstractSynapseModel, arch, N) = is_source_synapse(s) ? Projection(s, _empty_csr(arch, N)) :
    throw(ArgumentError("a $(nameof(typeof(s))) between neurons needs their connectome: `Projection(synapse, connectome)`"))
# normalise the subpop registry: always carry an implicit `:all` spanning the whole population, with
# any user-named subpops layered on top (a user-supplied `:all` wins). Pure host-side metadata.
_normalize_subpops(::Nothing, N::Int) = (all = 1:N,)
_normalize_subpops(nt::NamedTuple, N::Int) = merge((all = 1:N,), nt)
_upload_projection(p, arch) = p        # its connectome is built on `arch`; a stimulus inside its synapse is not (SynapticInput)
function DewdropNetwork(model::AbstractNeuronModel, N::Integer; arch::AbstractArchitecture = CPU(), kw...)
    return _network(_upload_model(arch, model), N; arch, kw...)
end

# A model already on this architecture must not be uploaded again.
function _network(
        model::AbstractNeuronModel, N::Integer; input, tspan,
        arch::AbstractArchitecture = CPU(), schedule::Schedule = default_schedule(),
        projection = nothing, projections = nothing, drive = nothing, noise = nothing,
        subpops = nothing, positions = nothing, projlabels = nothing, stimuli = nothing
    )
    _check_state(model)
    :record in phases(schedule) || throw(
        ArgumentError("the schedule $(phases(schedule)) has no phase `:record`, which counts the spikes and fills the monitors; add it")
    )
    T = float_type(model)
    positions = to_length(positions)
    in_ = on_architecture(arch, _per_neuron(to_current(input), N))     # per-unit input arrays move to the architecture
    projs = map(p -> _upload_projection(p, arch), _normalize_projections(projection, projections, arch, Int(N)))
    stim = _upload_stimuli(map(s -> _per_neuron(s, N), _stimtuple(stimuli)), arch)  # extra AbstractStimulus data → architecture (validated at init)
    noise === nothing || (noise = stim_upload(_check_stimulus(noise), arch))
    for s in (_opt_stim(drive)..., _opt_stim(noise)..., stim...)
        _check_kind(_given(s), voltage_weight, s, "the voltage of the neurons")
    end
    return DewdropNetwork(model, Int(N), in_, (T(to_time(tspan[1])), T(to_time(tspan[2]))), arch, schedule, projs, drive, noise, _normalize_subpops(subpops, Int(N)), positions, projlabels, stim)
end
export DewdropNetwork

"""
    FixedStep(dt)

The fixed-step, clock-driven algorithm with time step `dt`.
"""
struct FixedStep{T}
    dt::T
    FixedStep{T}(dt) where {T} = new{T}(dt)   # explicit inner ctor suppresses the auto outer one
end
FixedStep(dt) = (d = to_time(dt); FixedStep{typeof(d)}(d))   # strips units; inner ctor → no recursion
FixedStep(; dt) = FixedStep(dt)
export FixedStep

"""
    DewdropIntegrator

Mutable, concretely-typed integrator cache (the CommonSolve `integrator`). Holds the SoA
state and preallocated buffers; only the step counter `n` and time `t` mutate.
"""
mutable struct DewdropIntegrator{M, ST, SM, A, S, T, B, C, SY, GT, AR, MO, CO, BK, SP, PO, PG}
    const model::M
    const state::ST
    const stimuli::SM            # the unified AbstractStimulus tuple (input/drive/noise + new stimuli); Stimuli.jl
    const dt::T
    n::Int
    t::T
    const t0::T                  # the start of the run, `tspan[1]`: step `n` begins at `t0 + n*dt`
    const tend::T                # the end of the last step (see `_window_end`)
    const nsteps::Int            # fixed total step count: the loop bound (== monitor buffer width). A
    # FixedStep run iterates this integer, never an accumulated-float time
    # comparison (which drifts under a Float32 `t` and truncates the run).
    const arch::A
    const schedule::S
    const spiked::B
    const spike_count::C
    const syns::SY               # a tuple of synapse states (one per projection; possibly empty)
    const gtot::GT               # per-neuron conductance accumulator (scratch, COBA)
    const itot::GT               # per-neuron input-current accumulator (scratch)
    const arrivals::AR           # scratch of a phase: weights for several accumulators, or voltage jumps; or `nothing`
    const monitors::MO           # NamedTuple of monitors (possibly empty); see Monitors.jl
    const sync_every::Int        # periodic device-sync cadence for long runs (0 = never); see Fused.jl
    const compaction::CO         # active sources for compacted scatter or calculated connections, or `nothing`
    const backend::BK            # resolved execution backend (Serial/Fused/Turbo); routes the step, see Fused.jl
    const threaded::Bool         # false when the batch already occupies the CPU threads
    const subpops::SP            # named-subpopulation registry (host-side metadata; travels onto the solution)
    const positions::PO          # per-neuron positions (host-side metadata; travels onto the solution)
    const progress::PG           # the `progress` kwarg spec (:auto/Bool/String/Int); host-side, read by solve!
end
# Device-movable: adapt the SoA state + buffers + the stimulus tuple, leave the host-side
# `subpops`/`positions` metadata (a custom rule keeps `positions` host-resident even on a GPU run).
Adapt.adapt_structure(to, integ::DewdropIntegrator) = DewdropIntegrator(
    adapt(to, integ.model), adapt(to, integ.state), adapt(to, integ.stimuli), integ.dt,
    integ.n, integ.t, integ.t0, integ.tend, integ.nsteps, integ.arch, integ.schedule, adapt(to, integ.spiked),
    adapt(to, integ.spike_count), _adapt_synstates(to, integ.syns), adapt(to, integ.gtot), adapt(to, integ.itot),
    adapt(to, integ.arrivals), adapt(to, integ.monitors), integ.sync_every, adapt(to, integ.compaction),
    integ.backend, integ.threaded, integ.subpops, integ.positions, integ.progress,
)

# `input` / `streams` / `syn_overrides` / `model_overrides` are per-member data and only the batched
# path reads them; `backend` / `step` choose a dense-step implementation and only the scalar path reads
# them (the batched step is always the fused megakernel). Accepting either set on the wrong path and
# ignoring it is a silent misconfiguration, so name the offender instead.
function _check_batch_kwargs(batch, input, streams, syn_overrides, model_overrides, backend, step)
    if batch === nothing
        for (k, v) in ((:input, input), (:streams, streams), (:syn_overrides, syn_overrides), (:model_overrides, model_overrides))
            v === nothing || throw(
                ArgumentError(
                    "`$k` is per-member data read only by a batched solve; pass `batch = B` as well, " *
                        "or set the value on the network itself"
                )
            )
        end
    else
        (backend isa Union{Nothing, Auto} && step === nothing) || throw(
            ArgumentError(
                "`backend` / `step` do not apply to a batched solve: `batch = B` always runs the fused " *
                    "megakernel. Drop the keyword, or run the members as separate scalar solves."
            )
        )
    end
    return nothing
end

"""
    init(prob::DewdropNetwork, alg::FixedStep; kwargs...) -> DewdropIntegrator

Build the integrator cache for `prob` under fixed-step `alg` without running it: allocate state on the
problem's architecture, resolve the scatter mode and backend, and wire the `record = (...)` monitors.
Advance it with [`step!`](@ref) or run to completion with [`solve!`](@ref); [`solve`](@ref) is
`solve! ∘ init`. Keywords include `record`, `v0`, `batch`, `backend` and `scatter`. With [`Differentiable`](@ref),
use `scatter = :auto` or `:edge` because silent neurons can contribute to the gradient. `advise` is
accepted but has no effect here. The advisor runs after a `solve`.
"""
CommonSolve.init(prob::DewdropNetwork, alg::FixedStep; kwargs...) = _init(prob, alg, true; kwargs...)

# Propagate the default scatter mode so the compiler knows the type of the compaction scratch.
Base.@constprop :aggressive function _init(
        prob::DewdropNetwork, alg::FixedStep, threaded::Bool;
        record = nothing, v0 = nothing, v0_seed::Integer = 0x05eed00d % UInt64,
        batch = nothing, input = nothing, streams = nothing, sync_every::Integer = _DEFAULT_WINDOW,
        scatter::Symbol = :auto, backend::Union{Nothing, SimBackend} = nothing, step::Union{Nothing, Symbol} = nothing,
        progress = :auto, syn_overrides = nothing, model_overrides = nothing, advise::Bool = true, _sharing = missing
    )
    # `scatter = :auto` (default): on the GPU pick edge-parallel vs compacted from the connectome size and the
    # number of members (see `_resolve_scatter`); CPU / plastic projections → always `:edge`.
    # Resolved before the batched dispatch so both the scalar and batched paths receive a concrete mode.
    scatter = _resolve_scatter(scatter, prob.arch, prob.projections, Int(something(batch, 1)))
    v0 = to_voltage(v0)
    # `batch = B` routes to the ensemble (tensor) batched path (src/Batch.jl); `batch = nothing`
    # (the default) takes the scalar path below. Each path reads a different subset of the keywords, so
    # say which ones do not apply rather than accepting them and quietly doing nothing with them.
    _check_batch_kwargs(batch, input, streams, syn_overrides, model_overrides, backend, step)
    batch === nothing || return _batched_init(
        prob, alg, Int(batch);
        record, v0, v0_seed, input, streams, sync_every, scatter, progress, syn_overrides, model_overrides, _sharing
    )
    # the execution backend (Auto/Serial/Fused/Turbo; see Backends.jl). `Auto` resolves to the best
    # available for this problem; the deprecated `step::Symbol` (:auto/:fused/…) maps onto a backend.
    bk = _resolve_backend(_choose_backend(backend, step), prob)
    _check_backend(bk, prob)
    arch = prob.arch
    T = float_type(prob.model)
    N = prob.n
    dt = _primal(T(alg.dt))                                 # nobody differentiates by time
    tspan = map(_primal, prob.tspan)
    _check_drive(prob.drive, dt)
    # a Heterogeneous / MultiModel model (per-neuron / per-group resolution) runs the fused per-neuron
    # path (`Fused` or `Differentiable`) and needs the canonical schedule. Validate the
    # override array lengths / group ranges against N.
    hetero = _is_hetero(prob.model)
    hetero && _check_hetero(prob.model, N)
    hetero && _check_hetero_schedule(prob.schedule)
    state = Population(arch, prob.model, N)                 # type-stable (names from model type)
    _init_voltage_model!(state.state.V, prob.model, v0, T, v0_seed)   # refrac stays 0; per-group EL via _resting
    # `spiked`/`spike_count` eltype is Bool/Int for every backend (bit-identical), except the
    # `Differentiable` backend, which carries spike derivatives in the state float type.
    ST = _spiked_eltype(bk, T)
    CT = _count_eltype(bk, T)
    spiked = fill!(allocate(arch, ST, N), zero(ST))
    spike_count = fill!(allocate(arch, CT, N), zero(CT))
    # plastic projections (STDP) build a PlasticState (mutable weights + traces); static ones the
    # base synapse state. The compacted scatter walks active sources only, so it cannot drive STDP's
    # postsynaptic-potentiation branch: plastic projections require the edge scatter.
    for p in prob.projections
        p.plasticity === nothing && continue
        scatter === :compacted &&
            throw(ArgumentError("scatter = :compacted is not supported with plasticity ($(nameof(typeof(p.plasticity)))). Use scatter = :edge or :auto."))
        # The spikes of a source that learns pair with those of the neurons in the same step.
        is_source_synapse(p.synapse) && filter(in((:threshold, :propagate)), phases(prob.schedule)) !== (:threshold, :propagate) &&
            throw(ArgumentError("$(nameof(typeof(p.synapse))) with plasticity fires in the phase `:propagate`, which the schedule must have once, after `:threshold`. Got $(phases(prob.schedule))."))
    end
    # resolve each projection's delays to integer steps at this dt (ms → steps; explicit steps pass through),
    # so a physical delay means a fixed latency regardless of dt and the scatter reads an integer connectome.
    projections = _prepare_projections(prob, dt)
    _sharing === missing && (_sharing = _find_sharing(projections, bk, N, nothing))
    syns = if _sharing === nothing
        _map_values(p -> _make_synstate(arch, p.synapse, _resolve_delays(p.conn, dt), p.plasticity, T, N, dt), projections)
    else
        _make_synstates(projections, _sharing, record, dt) do j, p, conn, options
            _make_synstate(arch, p.synapse, conn, p.plasticity, T, N, dt; options...)
        end
    end
    gtot = fill!(allocate(arch, T, N), zero(T))
    itot = fill!(allocate(arch, T, N), zero(T))
    arrivals = _any_tuple(_needs_arrivals, syns) ? allocate(arch, T, N) : nothing
    nsteps = round(Int, (tspan[2] - tspan[1]) / dt)
    monitors = _make_monitors(record, prob, alg, size(spiked), nsteps, syns)
    foreach(m -> _check_record(bk, m), monitors)
    compaction = _row_scratch(prob, spiked, _make_compaction(scatter, arch, N, bk))
    stimuli = _assemble_stimuli(prob.input, prob.drive, prob.noise, prob.stimuli)   # ConstantCurrent + drive? + noise? + extras
    _validate_stimuli(stimuli, N, nsteps, dt)                         # shape-check `input` and the extras vs (N, nsteps, dt)
    _check_clocks(stimuli, prob.projections, tspan[1], alg.dt, nsteps)
    _check_noise(prob)
    foreach(_check_single, stimuli)
    foreach(p -> _check_synapse(p.synapse, N, nsteps, dt), prob.projections)   # and the data a source synapse holds
    return DewdropIntegrator(
        prob.model, state, stimuli, dt,
        0, tspan[1], tspan[1], _window_end(tspan, nsteps, dt), nsteps, arch, prob.schedule, spiked, spike_count, syns,
        gtot, itot, arrivals, monitors, Int(sync_every), compaction, bk, threaded,
        prob.subpops, prob.positions, progress,
    )
end

_check_hetero_schedule(schedule) = schedule == default_schedule() ||
    throw(ArgumentError("Heterogeneous / MultiModel models require the canonical schedule (they run via the fused per-neuron step)"))

# `:edge` → the edge-parallel scatter (no per-step sync); `:compacted` → the compacted device fast path
# (src/Compaction.jl), allocating the per-step active-neuron scratch. `:auto` is resolved to one of these
# in `init` (see `_resolve_scatter`) before this is reached.
function _make_compaction(scatter::Symbol, arch, N, backend)
    scatter === :edge && return nothing
    scatter === :compacted || throw(ArgumentError("scatter must be :edge, :compacted or :auto (got :$scatter)"))
    backend isa Differentiable && throw(
        ArgumentError("scatter = :compacted skips silent neurons whose derivatives Differentiable needs. Use scatter = :auto or :edge.")
    )
    return CompactionScratch(arch, N)
end

# Default GPU L2 cache size (bytes) when the device can't be queried (CUDA unloaded / older driver); the
# CUDA extension overrides `_l2_cache_bytes(::GPU)` with the real device attribute.
const _DEFAULT_L2_BYTES = 40 * 1024 * 1024
_l2_cache_bytes(::AbstractArchitecture) = _DEFAULT_L2_BYTES

"""
    _resolve_scatter(scatter, arch, projections, members = 1) -> Symbol

Pick the scatter strategy for `scatter = :auto`.

The edge-parallel scatter reads one source index per edge every step (Θ(nedges) of memory traffic,
independent of how few neurons fire), so once the connectome's index array spills the L2 cache the
step turns bandwidth-bound and scales with edge count: a large GPU network then degrades
superlinearly. The compacted scatter (Compaction.jl) touches only active sources (work ∝ spikes, for
the usual sparse firing) and wins past that crossover despite its per-step host sync.

A batch visits every edge once per member and scatters each projection with one launch. On an L40S, a step of the
edge scatter takes 2 µs, 3 µs per projection, and 3.2 µs per 1e6 visits, and one of the compacted scatter 20 µs and
7 µs per projection, whatever the index type, so that the two cross over at 6e6 visits plus 1e6 per projection.

So: a CPU run always takes `:edge`, since the CPU scatter already walks only spiking rows and
compaction would add a compactify pass for nothing; a plastic projection always takes `:edge`, since
the compacted scatter cannot drive the postsynaptic potentiation branch; a GPU run takes
`:compacted` once the index footprint exceeds about half the L2 (calibrated to a measured crossover near
1.3e7 edges at 96 MB of L2) and `:edge` below it. A batch of two or more members also takes `:compacted` beyond 1e7
visits plus 1e6 per projection, where it saves about 14 µs per step (measured with 1 to 20 projections). Projections
in which one neuron reaches more than 10 times the mean number of targets do not count. The compacted scatter takes a
thread per target of that neuron for every neuron that fires, and is the slower of the two (by up to 24%) once those
threads number about half the visits of the edge scatter (measured at 5 to 50 times the mean, with 16 and 64 members):
at 10 times the mean, from about 5% of the neurons firing in a step; at 50 times, from between 1% and 2%.

The firing rate is unknown at init, so the GPU threshold assumes the sparse firing typical of
spiking networks. Pass `scatter = :edge` or `:compacted` to override it for a dense large network.
"""
function _resolve_scatter(scatter::Symbol, arch::AbstractArchitecture, projections, members::Integer = 1)
    scatter === :auto || return scatter
    (arch isa GPU && !isempty(projections) && all(p -> p.plasticity === nothing, projections)) || return :edge
    stored = _conns(projections)
    src_bytes = sum(c -> nedges(c) * sizeof(eltype(c.src)), stored; init = 0)
    src_bytes > _l2_cache_bytes(arch) ÷ 2 && return :compacted
    members > 1 || return :edge
    counted = [nedges(c) for c in stored if 0 < c.maxdeg * npre(c) ≤ 10 * nedges(c)]
    return members * sum(counted; init = 0) > 10^7 + 10^6 * length(counted) ? :compacted : :edge
end

# Guard the Poisson stimuli against the sampler's underflow cliff: `poisson_count` inverts the
# CDF from `exp(-λ)`, which underflows to 0 for λ ≳ 745 and then returns the mean without its
# fluctuations. λ = rate·dt is the mean events per step, so `rate` must be in events per unit
# time matching `dt`: passing a per-second rate with a per-millisecond `dt` overshoots 1000×.
_check_drive(::Nothing, dt) = nothing
_check_drive(d::PoissonDrive, dt) = _check_poisson_mean("PoissonDrive", d.rate, dt)
_check_drive(d, dt) = throw(ArgumentError("`drive` takes a PoissonDrive; give a $(nameof(typeof(d))) through `stimuli =`"))
function _check_poisson_mean(name, rate, dt)
    λ = rate * dt
    isless(λ, 700) || throw(                                      # refuses `NaN` and `missing` as well
        ArgumentError(
            "$name mean events/step λ = rate*dt = $λ is too large (≥ 700): the Poisson " *
                "sampler underflows. `rate` is in events per unit time matching `dt` " *
                "(here dt = $dt); did you pass a per-second rate with a per-millisecond dt (1000× too big)?"
        )
    )
    return nothing
end

# Initial membrane potential. `nothing` => the leak reversal `EL` (synchronous default); a
# scalar => a uniform clamp; a `(lo, hi)` tuple => uniform-random per neuron via the
# counter-based RNG (deterministic, GPU-safe, breaks initial synchrony; essential for the
# balanced asynchronous-irregular state); an explicit vector => copied verbatim.
_init_voltage!(V, EL, ::Nothing, ::Type{T}, seed) where {T} = (fill!(V, EL); V)
_init_voltage!(V, EL, v0::Real, ::Type{T}, seed) where {T} = (fill!(V, T(v0)); V)
function _init_voltage!(V, EL, v0::AbstractVector, ::Type{T}, seed) where {T}
    length(V) == length(v0) || throw(DimensionMismatch("v0 length $(length(v0)) ≠ N = $(length(V))"))
    return copyto!(V, v0)
end
function _init_voltage!(V, EL, v0::Tuple{<:Real, <:Real}, ::Type{T}, seed) where {T}
    lo, hi = T(v0[1]), T(v0[2])
    idx = eachindex(V)
    vseed = domain_seed(seed, DOMAIN_INITIALV)   # a `v0_seed` reused from a builder stays independent
    @. V = lo + (hi - lo) * draw_uniform(T, vseed, 0, idx)
    return V
end

# One generic synapse-state builder: allocate the accumulators named by `_syn_accumulators`, size the delay
# ring, and derive the coefficients. (`PoissonSource` and plastic projections keep their own more-specific
# `_make_synstate` methods, which wrap this.)
_max_delay(c::SparseCSR) = maximum(c.delay; init = 0)
_ring_scale(c::SparseCSR, N) = fixedpoint_scale(c.post, c.weight, N)
function _make_synstate(
        arch, m::AbstractSynapseModel, conn, ::Type{T}, N, dt;
        scale = _ring_scale(conn, N), longest = _max_delay(conn)
    ) where {T}
    names = _syn_accumulators(typeof(m))
    acc = NamedTuple{names}(ntuple(_ -> fill!(allocate(arch, T, N), zero(T)), length(names)))
    # empty projection → L=1 no-op. The ring's fixed-point scale is sized from this projection's
    # weights, so each ring gets the finest resolution its own worst case allows.
    buf = DelayBuffer(arch, T, N, longest; scale)
    return SynState(m, acc, buf, conn, _syn_coeffs(m, dt, T))
end

# Within-step phases. Synapse work iterates the projection tuple, dispatching each
# operation on the per-projection synaptic-state type (compile-time unrolled), so a
# population can carry any mix of CUBA / COBA / delta projections, and an unconnected
# population (`syns === ()`) compiles the synapse work away entirely.

# Per-projection serial (broadcast) phases, generated from the descriptor and dispatched on the coupling
# mode + accumulator arity. Broadcasts stay `@.` (GPU-safe); the membrane math lives only in `_syn_membrane`
# (broadcast through `_syn_Δgtot` / `_syn_Δitot`), so serial ≡ fused by construction.

# Both phases deliver to a tuple of arrays. Only the destination differs for a voltage jump.
@inline _is_jump(s) = _syn_couple(typeof(_transmission(s).model)) === Val(:jump)
_shared_arrivals(s) = false

_needs_arrivals(s) = _is_jump(s) || _shared_arrivals(s)

@inline _deliver!(s, integ) = _is_jump(s) ? nothing : _deliver_to!(s, values(_syn_acc(s)), integ)
@inline _deliver_jump!(s, integ) = _is_jump(s) ? _deliver_to!(s, (integ.arrivals,), integ) : nothing
@inline _deliver_to!(s, acc, integ) = deliver_due!(acc, _transmission(s).buf, integ.n)

@inline function _jumps!(integ, V)
    _any_tuple(_is_jump, integ.syns) || return false
    jumps = integ.arrivals
    @. jumps = -zero(V)    # like false in the fused sum, preserves a first -0.0
    _foreach_tuple!(_deliver_jump!, integ.syns, integ)
    return jumps
end

# accumulate: broadcast the two halves of `_syn_membrane` into gtot / itot. `m` broadcasts as a scalar (via
# `broadcastable`), `Ref(coeffs)` too; the accumulator arrays splat in. The conductance amplitude is
# recomputed in each of the two broadcasts rather than cached, so neither depends on the other.
@inline _syn_Δgtot(m, c, v, acc...) = _syn_membrane(m, acc, c, v)[1]
@inline _syn_Δitot(m, c, v, acc...) = _syn_membrane(m, acc, c, v)[2]
@inline function _accumulate!(s, gtot, itot, V, acc = values(_syn_acc(s)))
    syn = _transmission(s)
    return _syn_accumulate!(_syn_couple(typeof(syn.model)), syn, gtot, itot, V, acc)
end
@inline _syn_accumulate!(::Val{:jump}, s, gtot, itot, V, acc) = nothing
@inline function _syn_accumulate!(::Val{:current}, s, gtot, itot, V, acc)
    itot .+= _syn_Δitot.(s.model, Ref(s.coeffs), V, acc...)
    return nothing
end
@inline function _syn_accumulate!(::Val{:conductance}, s, gtot, itot, V, acc)
    c = Ref(s.coeffs)
    gtot .+= _syn_Δgtot.(s.model, c, V, acc...)
    itot .+= _syn_Δitot.(s.model, c, V, acc...)
    return nothing
end

# decay: diagonal (each channel × its own coefficient). Extract the coefficients via `_syn_decay` on a unit
# tuple (`true` is a strong one → the stored coefficient, bit-identical), then `@.` multiply each accumulator.
@inline function _decay!(s)
    syn = _transmission(s)
    return _syn_decay!(values(syn.acc), syn.model, syn.coeffs)
end
@inline _syn_decay!(::Tuple{}, m, c) = nothing
@inline function _syn_decay!(a::Tuple, m, c)
    d = _syn_decay(m, _map_values(_ -> true, a), c)
    _map_values((x, y) -> (x .*= y; nothing), a, d)
    return nothing
end

@inline _decay_all!(s::Tuple) = _foreach_tuple!(_decay!, s)

# Once-per-step global synapse hook, run at the very start of the step in every backend (before any
# per-neuron synaptic work). The default is a no-op (compiles away for ordinary synapses, so the step
# stays bit-identical and dispatch-free); a streaming drive overrides it to generate + scatter its own
# events each step (the external Poisson population, with no precomputed (N×nsteps) matrix). It is kept
# distinct from `_deliver!` because the Fused/megakernel path fuses delivery into the per-neuron
# `_syn_one` and never calls `_deliver!`, yet a global once-per-step generator still needs a home there.
@inline _synprestep!(::AbstractSynapseState, integ) = nothing
@inline _synprestep_all!(s::Tuple, integ) = _foreach_tuple!(_synprestep!, s, integ)

@inline function run_phase!(::Val{:deliver}, integ::DewdropIntegrator)
    _synprestep_all!(integ.syns, integ)                    # streaming drives generate + scatter their own events
    _foreach_tuple!(_deliver!, integ.syns, integ)
    return nothing
end

# Propagate through the compaction seam so `scatter = :compacted` is honoured on every backend
# (the CPU broadcast path included), matching the fused GPU path and the batched path, not a
# silent no-op. `nothing` → edge-parallel scatter; a CompactionScratch → the compacted scatter.
@inline run_phase!(::Val{:propagate}, integ::DewdropIntegrator) = _propagate_step!(integ.compaction, integ)

"""
    membrane_step(model, V, gtot, itot, dt) -> V

Advance the membrane potential `V` of one neuron by a step, below the threshold, for the summed conductance `gtot` and
current `itot` of its inputs. Part of the neuron-model interface. For additional variables, define [`step_state`](@ref).
"""
@inline membrane_step(m::LIF, V, gtot, itot, dt) = _coba_step(V, m.EL, m.R, m.τ, gtot, itot, dt)
public membrane_step

# Synapses and kicks read the voltage at the start of the step.
@inline function _accum_base!(integ, V, step)
    gtot, itot = integ.gtot, integ.itot
    itot .= _stim_at.(_stim_itot, step, V, eachindex(V))
    fill!(gtot, zero(eltype(gtot)))
    _foreach_tuple!(_accumulate!, integ.syns, gtot, itot, V)
    _stim_gtot!(gtot, itot, step, V)
    _apply_kicks!(step, V, _jumps!(integ, V))
    return nothing
end

@inline function run_phase!(::Val{:integrate}, integ::DewdropIntegrator)
    st = integ.state.state
    V, refrac = st.V, st.refrac
    m = integ.model
    dt = integ.dt
    gtot, itot = integ.gtot, integ.itot
    step = _StimStep(integ)
    _accum_base!(integ, V, step)
    cells = _cells(st, m)
    cells .= _advance_held.(m, cells, gtot, itot, dt, refrac)
    _apply_noises!(step, V, refrac, zero(eltype(refrac)))
    @. refrac = _refrac_tick(refrac, dt)
    _decay_all!(integ.syns)                                # advance each projection's synaptic state
    return nothing
end

@inline function run_phase!(::Val{:threshold}, integ::DewdropIntegrator)
    st = integ.state.state
    m = integ.model
    z = zero(eltype(st.refrac))
    @. integ.spiked = (st.refrac ≤ z) & threshold(m, st.V)   # model's threshold predicate
    return nothing
end

@inline function run_phase!(::Val{:reset}, integ::DewdropIntegrator)
    st = integ.state.state
    spiked = integ.spiked
    cells = _cells(st, integ.model)
    tref = _refrac_arm(refractory(integ.model), integ.dt)
    cells .= _spike.(integ.model, cells, spiked)
    @. st.refrac = ifelse(spiked, tref, st.refrac)
    return nothing
end

@inline function run_phase!(::Val{:record}, integ::DewdropIntegrator)
    @. integ.spike_count += integ.spiked       # always-on per-neuron count (drives firing_rate)
    _record_all!(integ.monitors, integ)        # the requested monitors (Monitors.jl)
    return nothing
end

# Compile-time unroll of the schedule (carried in its type parameter) into a straight-line
# sequence of phase calls: no runtime Symbol comparison, no dynamic dispatch.
@generated function run_phases!(::Schedule{P}, integ::DewdropIntegrator) where {P}
    calls = [:(run_phase!(Val($(QuoteNode(ph))), integ)) for ph in P]
    return Expr(:block, calls..., :(return nothing))
end

# A step runs the schedule's phases. `_run_step!` is the seam the fused device path
# (src/Fused.jl) specialises for the canonical schedule on a GPU backend; the generic method
# is the broadcast-per-phase execution used on the CPU and for any non-canonical schedule.
_run_step!(sched::Schedule, integ::DewdropIntegrator) = run_phases!(sched, integ)

# The end of the last step: the given end, if the window is a whole number of steps up to rounding.
function _window_end((t0, t1), nsteps, dt)
    t = t0 + nsteps * dt
    return abs(t - t1) ≤ nsteps * eps(dt) + 2 * eps(max(abs(t0), abs(t1))) ? t1 : t
end
_covered_tspan(integ) = (integ.t0, integ.n == integ.nsteps ? integ.tend : integ.t)   # stepped by hand, a run may end elsewhere

# The number of steps for which `x` (a stimulus, synapse state or monitor) holds data or has room.
_step_limit(x, nsteps) = typemax(Int)
function _check_room(x, integ)
    integ.n < _step_limit(x, integ.nsteps) || throw(
        ArgumentError(
            "cannot take step $(integ.n + 1): the run was set up for $(integ.nsteps) steps, and an input or monitor of it " *
                "($(nameof(typeof(x)))) covers only $(_step_limit(x, integ.nsteps)). Give the network a longer `tspan`."
        )
    )
    return _check_rates(x, (integ.n + 1):(integ.n + 1), integ.dt)
end
@noinline function _check_extra_step(integ)
    _foreach_tuple!(_check_room, integ.stimuli, integ)
    _foreach_tuple!(_check_room, integ.syns, integ)
    _foreach_tuple!(_check_room, values(integ.monitors), integ)
    return nothing
end

"""
    step!(integ::DewdropIntegrator) -> integ
    step!(integ, duration) -> integ

Advance the integrator by one fixed time step: run the schedule's phases, then update the time and
step count. With a `duration`, take the whole number of steps nearest to it: `step!(integ, 5)` advances 5 ms, and
`step!(integ, steps(5))` 5 steps. A step past the end of the run throws if a per-step input or a monitor does not
cover it.

`for _ in integ` takes the steps that remain in the run. [`solve!`](@ref) then returns the solution.
"""
function CommonSolve.step!(integ::DewdropIntegrator)
    integ.n < integ.nsteps || _check_extra_step(integ)
    _run_step!(integ.schedule, integ)
    integ.n += 1
    integ.t = _step_time(integ)
    _maybe_sync!(integ)            # bound the device queue depth on long runs (no-op on CPU / B=0)
    return integ
end

"""
    solve!(integ::DewdropIntegrator) -> DewdropSolution

Run `integ` to completion (its `nsteps` fixed steps), flush and finalise the monitors, and return the
[`DewdropSolution`](@ref).
"""
function CommonSolve.solve!(integ::DewdropIntegrator)
    rep = _progress_reporter(integ.progress, _progress_total(integ))   # nothing ⇒ every hook no-ops
    _progress_start!(rep)
    while integ.n < integ.nsteps               # integer count: exactly fills the monitor buffer (no float-time drift)
        step!(integ)
        _progress_step!(rep, integ.n)
    end
    _progress_finish!(rep)
    _finalize_all!(integ.monitors)             # flush each monitor's partial last window to host
    return DewdropSolution(integ)
end

"""
    DewdropSolution

The result of a run: final SoA `state`, per-unit `spike_count`, number of steps, `dt`, the `tspan` that these
steps cover, and `record`: a NamedTuple with the [`Record`](@ref) of each requested monitor (see [`firing_rate`](@ref),
[`raster`](@ref), and the `record` kwarg to `solve`).
"""
struct DewdropSolution{ST, C, T, R, SP, PO}
    state::ST
    spike_count::C
    nsteps::Int
    dt::T
    tspan::Tuple{T, T}
    record::R         # NamedTuple{names}(::Record...) keyed by monitor name
    subpops::SP       # named-subpopulation registry (name → range into 1:N); see `sol[:E]`
    positions::PO     # per-neuron positions (host metadata for spatial measures), or `nothing`
    units::Dict{Symbol, Union{Nothing, Symbol}}     # the unit of each column of `state`, such as `:V => :mV`
end
function DewdropSolution(integ::DewdropIntegrator)
    return DewdropSolution(
        integ.state, integ.spike_count, integ.n, integ.dt,
        _covered_tspan(integ), _map_values(m -> Record(m, integ), integ.monitors), integ.subpops, integ.positions, _state_units(integ),
    )
end
export DewdropSolution

# What a variable of a run measures, as a symbol such as `:mV`, or `nothing`.
state_unit(::Type{<:AbstractNeuronModel}, var) = get((; V = :mV, refrac = :ms), var, nothing)
state_unit(::Type{<:Union{AdaptLIF, AdEx}}, var) = get((; V = :mV, refrac = :ms, w = :pA), var, nothing)
state_unit(::Type{<:FNSNeuron}, var) = get((; V = :mV, refrac = :ms, w = :nS), var, nothing)
_state_unit(m, var, neurons = Colon()) = state_unit(typeof(_scalar(m)), var)
# The `w` of an `AdEx` and that of an `FNSNeuron` group differ, so a unit holds for neurons of groups that agree.
function _state_unit(mm::MultiModel, var, neurons = Colon())
    recorded(r) = !isempty(r) && (neurons isa Union{Colon, _Members} || any(in(r), neurons))
    units = Union{Nothing, Symbol}[_state_unit(m, var) for (m, r) in zip(mm.models, mm.ranges) if recorded(r) && var in statevars(typeof(m))]
    return !isempty(units) && allequal(units) ? first(units) : nothing
end
_source_unit(src, integ, neurons) = nothing                             # spikes, and what a `Probe` returns
_source_unit(::StateSrc{V}, integ, neurons) where {V} = _state_unit(integ.model, V, neurons)
_source_unit(::AccumSrc{V}, integ, neurons) where {V} = V === :gtot ? :nS : :pA
function _source_unit(::SynSrc{P}, integ, neurons) where {P}
    kind = _takes(_transmission(integ.syns[P]).model)
    return kind === any_weight ? nothing : Symbol(_unit_name(kind))
end
_state_units(integ) =
    Dict{Symbol, Union{Nothing, Symbol}}(k => _state_unit(integ.model, k) for k in propertynames(integ.state.state))

"""
    duration(sol)

Simulated duration (`nsteps · dt`).
"""
duration(sol::DewdropSolution) = sol.nsteps * sol.dt
public duration

"""
    firing_rate(sol)

Per-unit firing rate (`spike_count / duration`), in inverse units of `dt`.
"""
firing_rate(sol::DewdropSolution) = sol.spike_count ./ duration(sol)
export firing_rate

# Named-subpopulation reference API
# A subpop is a contiguous range into the flat SoA, looked up in the solution's registry. `sol[:E]`
# returns a lightweight view (no copy); `firing_rate(sol, :E)` / `raster(sol; of = :E)` restrict to it.

# resolve a subpop name to its range, with a clear error listing the available names.
function _subrange(subpops::NamedTuple, name::Symbol)
    haskey(subpops, name) || throw(
        ArgumentError(
            "unknown subpopulation :$name; available: $(join(keys(subpops), ", "))"
        )
    )
    return subpops[name]
end

"""
    SubSolution

A view of a [`DewdropSolution`](@ref) restricted to one named subpopulation (see `sol[:E]`): its `state`,
`spike_count`, and `positions`, and the part of each [`Record`](@ref) that holds neurons of the subpopulation. A record
with no such neuron is left out, as are an [`Aggregate`](@ref) and a [`Probe`](@ref), which have none to select.
The functions that read a solution take it too.
"""
struct SubSolution{ST, C, S, R, PO, RE}
    state::ST          # sub-StructArray view over the subpop range
    spike_count::C     # view over the subpop range
    parent::S          # the parent DewdropSolution
    name::Symbol
    range::R
    positions::PO      # per-neuron positions over the range (host metadata), or `nothing`
    record::RE         # the parts of the parent's records that hold neurons of the range
end
export SubSolution

# positions restricted to a subpop range (or `nothing` if the network carried none)
@inline _subpositions(::Nothing, r) = nothing
@inline _subpositions(positions::Tuple, r) = positions[r]
@inline _subpositions(positions, r) = @view positions[r]
function _parts(record, r)
    parts = map(rec -> _part(rec, r), record)
    return NamedTuple{filter(name -> parts[name] !== nothing, keys(parts))}(parts)
end

function Base.getindex(sol::DewdropSolution, name::Symbol)
    r = _subrange(sol.subpops, name)
    # a StructArray view is a StructArray of column views (no copy); re-wrap as a Population so the
    # sub-solution presents the same `state.state.<col>` shape as the parent.
    return SubSolution(
        Population(view(sol.state.state, r)), view(sol.spike_count, r), sol, name, r,
        _subpositions(sol.positions, r), _parts(sol.record, r)
    )
end

const AnySolution = Union{DewdropSolution, SubSolution}        # all of a run, or a subpopulation of it
_restrict(sol, of) = of === nothing || of === :all ? sol : sol[of]
_offset(::DewdropSolution) = 0                                  # a subpopulation counts from its first neuron
_offset(ss::SubSolution) = first(ss.range) - 1

# The record `name`, or else the first spikes.
_recorded(sol::AnySolution, name::Symbol) = haskey(sol.record, name) ? sol.record[name] : _not_recorded(sol, "`$name`")
function _recorded(sol::AnySolution, ::Nothing)
    for r in values(sol.record)
        r isa Record{Spikes} && return r
    end
    return _not_recorded(sol, "spikes")
end
_not_recorded(sol, what) = throw(
    ArgumentError(
        "no $what recorded$(_whose(sol)); the records are: $(isempty(sol.record) ? "none" : join(keys(sol.record), ", ")). " *
            "Name them for `solve`, as in `record = (V = Trace(:V), spikes = Spikes())`."
    )
)
_whose(::DewdropSolution) = ""
_whose(ss::SubSolution) = " for the neurons of `:$(ss.name)` (an aggregate or a probe cannot be divided among subpopulations)"

duration(ss::SubSolution) = duration(ss.parent)
firing_rate(ss::SubSolution) = ss.spike_count ./ duration(ss.parent)

"""
    firing_rate(sol, name::Symbol)

Per-unit firing rate of named subpopulation `name` (e.g. `firing_rate(sol, :E)`).
"""
firing_rate(sol::DewdropSolution, name::Symbol) = view(sol.spike_count, _subrange(sol.subpops, name)) ./ duration(sol)

"""
    raster(sol; name=nothing, of=nothing) -> (; times, ids)
    raster(record) -> (; times, ids)

The spikes of a [`Spikes`](@ref) record: `times[k]` and `ids[k]` are the time and the neuron of the k-th one. In a
solution, `name` picks the record, and the first spikes are the default. The neurons of a record have their numbers in
the network. Those of a subpopulation, as in `raster(sol[:E])` or `raster(sol; of = :E)`, count from its first neuron.
"""
function raster(r::RecordMatrix{Spikes})
    events = findall(_unbinned(r).data)              # CartesianIndex(row, column)
    dt = _interval(r)
    # Whole steps, not `r.times[column]`: that is rounded to a decimal such as 0.3, whose `floor(t / dt)` is 2 for `dt = 0.1`.
    return (; times = [r.start + e[2] * dt for e in events], ids = [r.neurons[e[1]] for e in events])
end
raster(r::Record) = _refuse(r, "the `Spikes()` of one run")
function raster(sol::AnySolution; name = nothing, of = nothing)
    part = _restrict(sol, of)
    times, ids = raster(_recorded(part, name))
    return (; times, ids = ids .- _offset(part))
end
export raster
