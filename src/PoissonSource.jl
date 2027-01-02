# Virtual sources supply the spikes and wiring. The inner synapse delivers the spikes.

"""
    PoissonSource(synapse, extconn; rate, seed=0x9e3779b97f4a7c15, plasticity=nothing)

Drive a network of `N` neurons with virtual Poisson sources firing at `rate` Hz each. The
[`AbstractConnectivity`](@ref) `extconn` has one row per source and `N` columns. Each source sends the
same spikes to all its targets through `synapse`, with the weights and delays of `extconn`.

Pass the source as a `projection` of a [`DewdropNetwork`](@ref). For stored connections, set `plasticity` to
[`STDP`](@ref) or [`STD`](@ref) to apply the rule to the connections of `extconn`.
For a given `seed`, the source fires on the same steps with or without plasticity.

!!! note "`rate` here is in Hz"
    This is the one deliberate exception to the coherent unit system: `rate` is in **Hz**, converted
    internally (`rate·dt/1000`, with `dt` in ms), because an external drive is conventionally quoted in
    Hz. [`PoissonDrive`](@ref) and [`InhomogeneousPoisson`](@ref) take the canonical per-`dt`-unit rate
    (kHz) instead, so 20 Hz is `rate = 20.0` here and `rate = 0.02` there. With `Unitful`, `20u"Hz"` means the
    same in both.
"""
struct PoissonSource{S <: AbstractSynapseModel, C, T, P} <: AbstractSynapseModel
    synapse::S       # inner postsynaptic synapse model (its kinetics define the response)
    extconn::C       # n_ext virtual sources → post indices (per-edge weights + delays)
    rate::T          # Poisson rate (Hz) per source
    seed::UInt64
    plasticity::P
end
PoissonSource(synapse, extconn, rate, seed) = PoissonSource(synapse, extconn, rate, seed, nothing)
# the firing stream is separated from the wiring builders, so `seed` may be reused across both
PoissonSource(synapse::AbstractSynapseModel, extconn; rate, seed = 0x9e3779b97f4a7c15, plasticity = nothing) =
    PoissonSource(synapse, extconn, Float64(to_hertz(rate)), domain_seed(seed, DOMAIN_POISSON), plasticity)
export PoissonSource

is_source_synapse(::PoissonSource) = true

# Per-step firing probability. Above 1 the uniform draw always succeeds and the source degenerates to
# a deterministic every-step spike train with no Poisson statistics, so refuse it. (`PoissonDrive` has
# the same guard in `_check_drive`, against its own sampler's underflow cliff.)
function _poisson_p(rate, dt, ::Type{T}) where {T}
    p = rate * dt / 1000
    p <= 1 || throw(
        ArgumentError(
            "PoissonSource rate = $rate Hz at dt = $dt ms gives a per-step spike probability of $p > 1: " *
                "every source would fire every step. Use rate <= $(1000 / dt) Hz, or spread the drive over more sources."
        )
    )
    return T(p)
end

# State: the wrapped synapse's real state (`inner`) + the Poisson generator (extconn, firing mask, p_spike,
# seed). `conn`/`buf` are exposed so the engine's per-state network scatter finds them: `conn` is empty
# (a no-op), and `buf` aliases `inner.buf` for both deposits and delivery.
struct PoissonSourceState{IS <: AbstractSynapseState, EC, CC, BUF, MV, T} <: AbstractSynapseState
    inner::IS
    extconn::EC
    conn::CC         # empty CSR → network scatter no-op (interface satisfaction)
    buf::BUF         # === inner.buf
    spiked::MV       # preallocated per-source firing mask (length n_ext)
    p_spike::T
    seed::UInt64
end
# `buf` is taken from the adapted `inner`: adapted by itself it would be a copy that nothing delivers from
function Adapt.adapt_structure(to, s::PoissonSourceState)
    inner = adapt(to, s.inner)
    return PoissonSourceState(inner, adapt(to, s.extconn), adapt(to, s.conn), inner.buf, adapt(to, s.spiked), s.p_spike, s.seed)
end

function _make_synstate(arch, syn::PoissonSource, conn, ::Type{T}, N, dt; kw...) where {T}
    ext = _prepare(arch, syn.extconn, dt)
    inner = _make_synstate(arch, syn.synapse, ext, T, N, dt; kw...)
    spiked = fill!(allocate(arch, Bool, npre(ext)), false)
    return PoissonSourceState(inner, ext, conn, inner.buf, spiked, _poisson_p(syn.rate, dt, T), syn.seed)
end

# Keying the draw on the source alone makes it shared across the B columns: the same drive realization per
# member, the right default for a parameter sweep at a fixed connectome.
function _make_batched_synstate(arch, syn::PoissonSource, conn, ::Type{T}, N, B, dt, over) where {T}
    ext = _prepare(arch, syn.extconn, dt)
    inner = _make_batched_synstate(arch, syn.synapse, ext, T, N, B, dt, over)   # recurse the sweep into the inner synapse
    next = npre(ext)
    spiked = fill!(allocate(arch, Bool, next, Int(B)), false)
    return BatchedPoissonSourceState(inner, ext, conn, inner.buf, spiked, _poisson_p(syn.rate, dt, T), syn.seed)
end

@inline function _source_spikes!(s::Union{PoissonSourceState, BatchedPoissonSourceState}, n)
    idx = axes(s.spiked, 1)
    @. s.spiked = draw_uniform(Float64, s.seed, n, idx) < s.p_spike
    return s.spiked
end


"""
    SpikeSourceArray(synapse, extconn, spikes; plasticity=nothing)

Replay the Boolean matrix `spikes` through `synapse`, with one row per virtual source and
one column per step. The [`AbstractConnectivity`](@ref) `extconn` has the same rows and one column per
neuron in the network. Members of a batch share the pattern.

Pass the source as a `projection` of a [`DewdropNetwork`](@ref). As for [`PoissonSource`](@ref),
`plasticity` attaches [`STDP`](@ref) or [`STD`](@ref) to the connections of `extconn`.
"""
struct SpikeSourceArray{S <: AbstractSynapseModel, C, SP, P} <: AbstractSynapseModel
    synapse::S       # inner postsynaptic synapse model (its kinetics define the response)
    extconn::C       # n_ext virtual sources → post indices (per-edge weights + delays)
    spikes::SP       # n_ext × nsteps replay pattern (source × step, boolean)
    plasticity::P
end
SpikeSourceArray(synapse, extconn, spikes; plasticity = nothing) = SpikeSourceArray(synapse, extconn, spikes, plasticity)
export SpikeSourceArray

is_source_synapse(::SpikeSourceArray) = true
_given(s::Union{PoissonSource, SpikeSourceArray}) = _given(s.extconn)
_wiring(s::Union{PoissonSource, SpikeSourceArray}, conn) = s.extconn
_plastic_conn(s::Union{PoissonSource, SpikeSourceArray}, conn) = _wiring(s, conn)

# Keep the rule on the projection, where the backend and batch checks look for it.
function _upload_projection(p::Projection{<:Union{PoissonSource, SpikeSourceArray}}, arch)
    s = p.synapse
    foreach(rule -> _check_plasticity(nameof(typeof(s)), rule), (s.plasticity, p.plasticity))
    s.plasticity === nothing && return p
    p.plasticity === nothing || throw(ArgumentError("Projection got `plasticity` twice. Give it only on the $(nameof(typeof(s))) or only on the projection."))
    source = s isa PoissonSource ? PoissonSource(s.synapse, s.extconn, s.rate, s.seed) : SpikeSourceArray(s.synapse, s.extconn, s.spikes)
    return Projection(source, p.conn; s.plasticity)
end

_check_clock(s::SpikeSourceArray, run...) = (_untimed("SpikeSourceArray", s.spikes); nothing)
# `_source_spikes!` reads column `n + 1` every step, so a pattern shorter than the run is a BoundsError
# deep in the loop. Say so at init instead, as `stim_validate` does for TimedArray.
function _check_synapse(s::SpikeSourceArray, N, nsteps, dt)
    s.spikes isa AbstractMatrix && (eltype(s.spikes) === Bool || all(x -> x == 0 || x == 1, s.spikes)) ||
        throw(ArgumentError("SpikeSourceArray needs a matrix of Boolean `spikes` with one row per source and one column per step."))
    size(s.spikes, 1) == npre(s.extconn) || throw(         # a single row would broadcast to every source
        ArgumentError(
            "SpikeSourceArray pattern has $(size(s.spikes, 1)) rows but `extconn` has $(npre(s.extconn)) sources " *
                "(need one row per source)"
        )
    )
    L = size(s.spikes, 2)
    L ≥ nsteps || throw(
        ArgumentError(
            "SpikeSourceArray pattern has $L steps but the run is $nsteps steps " *
                "(need one column per step; it is replayed as `spikes[:, n + 1]`)"
        )
    )
    return nothing
end

struct SpikeSourceArrayState{IS <: AbstractSynapseState, EC, CC, BUF, MV, SP} <: AbstractSynapseState
    inner::IS
    extconn::EC
    conn::CC         # empty outer CSR → the per-state network scatter is a no-op
    buf::BUF         # === inner.buf
    spiked::MV       # per-source firing-mask scratch (length n_ext), filled from `spikes` each step
    spikes::SP       # device n_ext × nsteps replay pattern
end
function Adapt.adapt_structure(to, s::SpikeSourceArrayState)   # `buf` as in `PoissonSourceState`
    inner = adapt(to, s.inner)
    return SpikeSourceArrayState(inner, adapt(to, s.extconn), adapt(to, s.conn), inner.buf, adapt(to, s.spiked), adapt(to, s.spikes))
end
_step_limit(s::SpikeSourceArrayState, nsteps) = size(s.spikes, 2)

function _make_synstate(arch, syn::SpikeSourceArray, conn, ::Type{T}, N, dt; kw...) where {T}
    ext = _prepare(arch, syn.extconn, dt)
    inner = _make_synstate(arch, syn.synapse, ext, T, N, dt; kw...)
    spiked = fill!(allocate(arch, Bool, npre(ext)), false)
    return SpikeSourceArrayState(inner, ext, conn, inner.buf, spiked, on_architecture(arch, syn.spikes))
end

# Batched (N,B) replay state (struct `BatchedSpikeSourceArrayState` in src/Batch.jl); the pattern is shared
# across the B columns, mirroring the batched Poisson source's shared draw.
function _make_batched_synstate(arch, syn::SpikeSourceArray, conn, ::Type{T}, N, B, dt, over) where {T}
    ext = _prepare(arch, syn.extconn, dt)
    inner = _make_batched_synstate(arch, syn.synapse, ext, T, N, B, dt, over)
    spiked = fill!(allocate(arch, Bool, npre(ext), Int(B)), false)
    return BatchedSpikeSourceArrayState(inner, ext, conn, inner.buf, spiked, on_architecture(arch, syn.spikes))
end

@inline function _source_spikes!(s::Union{SpikeSourceArrayState, BatchedSpikeSourceArrayState}, n)
    s.spiked .= view(s.spikes, :, n + 1)
    return s.spiked
end

const _SourceState = Union{PoissonSourceState, SpikeSourceArrayState, BatchedPoissonSourceState, BatchedSpikeSourceArrayState}
@inline _transmission(s::_SourceState) = s.inner

@inline function _synprestep!(s::_SourceState, integ)
    _scatter_source!(s.inner, _source_spikes!(s, integ.n), integ)
    return nothing
end

# With plasticity, scatter once both spike trains are known. Every delay is at least one step.
@inline function _prespikes!(s::Union{PlasticState{<:_SourceState}, BatchedSTDState{<:_SourceState}}, integ)
    _decay_traces!(s)
    return _source_spikes!(s.base, integ.n)
end
