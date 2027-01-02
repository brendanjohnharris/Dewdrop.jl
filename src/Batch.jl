# * Ensemble (tensor) batching: run B independent network instances at once.
#
# This is the outer/ensemble axis (parameter / seed / input sweeps), distinct from the inner
# device axis. The chosen strategy is the shared-connectivity tensor batch: one
# SparseCSR + one ring length L are broadcast across all B instances (read-only), while the
# per-neuron state gains a trailing batch dimension: V/refrac/spiked/spike_count/Isyn/g go
# (N,) → (N,B) and the delay ring (N_post,L) → (N_post,B,L). The loop or kernel of
# Fused.jl visits each cell (i,b), drawing on stream streams[b]. With stream 0 the
# member draws as in a single run. Each column scatters into its own ring slots.

using KernelAbstractions: @kernel, @index, get_backend, synchronize
import Atomix

# Batched population: a 2-D StructArray with (N,B) columns (one per state var)
function _build_batched_population(arch, ::Type{T}, N::Int, B::Int, ::Val{names}) where {T, names}
    cols = ntuple(_ -> fill!(allocate(arch, T, N, B), zero(T)), Val(length(names)))
    return Population(StructArray(NamedTuple{names}(cols)))
end
batched_population(arch, model::AbstractNeuronModel, N::Integer, B::Integer) =
    _build_batched_population(arch, float_type(model), Int(N), Int(B), Val(statevars(typeof(model))))
batched_population(arch, mm::MultiModel, N::Integer, B::Integer) =
    Population(StructArray(_union_columns(arch, float_type(mm), (Int(N), Int(B)), mm.models)))

# Batched delay ring: (N_post, B, L). The slot index mod(now+delay,L)+1 is shared across B
# (delay/L are per-structure), so only the target index gains a batch coordinate.
# Increments accumulate as fixed-point counts, exactly as in the scalar `DelayBuffer`; see the
# note there for why (atomic float accumulation is order-dependent, integer accumulation is not).
struct BatchedRing{A <: AbstractArray, T}
    slots::A     # (N_post, B, L), in counts
    L::Int
    scale::T     # counts per unit weight
end
Adapt.@adapt_structure BatchedRing
function BatchedRing(
        arch, ::Type{T}, N::Integer, B::Integer, maxdelay::Integer;
        scale::Real = _FP_DEFAULT_SCALE
    ) where {T}
    L = Int(maxdelay) + 1
    E = _ring_eltype(T)
    return BatchedRing(fill!(allocate(arch, E, Int(N), Int(B), L), zero(E)), L, _ring_scale(T, T(scale)))
end

# Batched synaptic state: one generic state (the (N,B) analogue of the scalar `SynState`) holding accumulators
# `(N,B)`, ring `(N_post,B,L)`, shared connectivity, the synapse model (dispatches the descriptor hooks),
# and the coefficients. The coefficients are either a uniform NamedTuple (the no-sweep default: a scalar
# per coefficient, held by value in the isbits struct → GPU-uniform, byte-identical to a scalar solve) or a
# `ColCoeffs` of length-B per-column device vectors (a per-member parameter sweep). The per-synapse physics
# is the same `_syn_kinetics` the scalar path uses, so batchability of any parameter is generic; no
# per-synapse batched type, no `_col`, no per-parameter plumbing.
struct BatchedSyn{S <: AbstractSynapseModel, ACC <: NamedTuple, R, C, K} <: AbstractSynapseState
    model::S
    acc::ACC
    buf::R
    conn::C
    coeffs::K
end
Adapt.@adapt_structure BatchedSyn

# A sweep holds one value of each coefficient per member.
struct ColCoeffs{NT <: NamedTuple}
    cols::NT
end
Adapt.@adapt_structure ColCoeffs
@inline _cellcoeffs(c::ColCoeffs, x) = _cellcoeffs(_changes(c.cols, x.i, x.b), x)

# The virtual sources fire together in all members. Each member holds a copy of the firing mask.
struct BatchedPoissonSourceState{IS <: AbstractSynapseState, EC, CC, BUF, MV, T} <: AbstractSynapseState
    inner::IS        # batched inner synapse state (its (N,B,L) ring is the deposit target)
    extconn::EC      # n_ext virtual sources → post (per-edge weights + delays)
    conn::CC         # empty outer CSR → the per-state network scatter is a no-op
    buf::BUF         # === inner.buf (BatchedRing)
    spiked::MV       # (n_ext, B) per-source firing mask
    p_spike::T
    seed::UInt64
end
function Adapt.adapt_structure(to, s::BatchedPoissonSourceState)   # `buf` as in `PoissonSourceState`
    inner = adapt(to, s.inner)
    return BatchedPoissonSourceState(
        inner, adapt(to, s.extconn), adapt(to, s.conn), inner.buf, adapt(to, s.spiked), s.p_spike, s.seed
    )
end

# Batched SpikeSourceArray: the deterministic sibling of the batched Poisson source. The replay pattern is
# shared across the B columns (like the Poisson source's shared draw); each step broadcasts this step's firing
# column into the (n_ext, B) mask and scatters into all B columns of the inner ring.
struct BatchedSpikeSourceArrayState{IS <: AbstractSynapseState, EC, CC, BUF, MV, SP} <: AbstractSynapseState
    inner::IS
    extconn::EC
    conn::CC
    buf::BUF          # === inner.buf (BatchedRing)
    spiked::MV        # (n_ext, B) firing-mask scratch, filled from `spikes` each step
    spikes::SP        # n_ext × nsteps shared replay pattern
end
function Adapt.adapt_structure(to, s::BatchedSpikeSourceArrayState)
    inner = adapt(to, s.inner)
    return BatchedSpikeSourceArrayState(
        inner, adapt(to, s.extconn), adapt(to, s.conn), inner.buf, adapt(to, s.spiked), adapt(to, s.spikes)
    )
end
_step_limit(s::BatchedSpikeSourceArrayState, nsteps) = size(s.spikes, 2)
# `_make_batched_synstate(::SpikeSourceArray)` lives in PoissonSource.jl (which defines the model type, included
# after this file); it constructs this state, exactly as the Poisson-source builder does.

# One generic batched synapse-state builder: allocate the `(N,B)` accumulators named by `_syn_accumulators`,
# size the batched ring, and build the coefficients: uniform when nothing is swept, else per-column.
# `over` is a NamedTuple keyed by a physical field or a coefficient name → length-B values. (`PoissonSource`
# keeps its own more-specific method, which forwards `over` to the inner synapse.)
# plasticity seam: `nothing` forwards to the plain builder (PoissonSource's own more-specific
# method keeps dispatching on the synapse model through the forward); rules that support batching
# (see `_batch_plastic_supported`) add their own method, e.g. STD in Plasticity.jl.
_make_batched_synstate(arch, m, conn, ::Nothing, ::Type{T}, N, B, dt, over; kw...) where {T} =
    _make_batched_synstate(arch, m, conn, T, N, B, dt, over; kw...)
function _make_batched_synstate(
        arch, m::AbstractSynapseModel, conn, ::Type{T}, N, B, dt, over; ringrows = N,
        scale = fixedpoint_scale(conn.post, conn.weight, N), longest = maximum(conn.delay; init = 0)
    ) where {T}
    names = _syn_accumulators(typeof(m))
    acc = NamedTuple{names}(ntuple(_ -> fill!(allocate(arch, T, Int(N), Int(B)), zero(T)), length(names)))
    buf = BatchedRing(
        arch, T, ringrows, B, longest;
        scale
    )
    return BatchedSyn(m, acc, buf, conn, _build_coeffs(arch, m, dt, Int(B), over, T))
end

# The batch coefficients: the uniform per-synapse coefficients (byte-identical to the scalar path) when nothing is
# swept, else a `ColCoeffs` of length-B device vectors. `over` may key on a physical parameter (τ, τr, τd, Erev, …) or
# a derived coefficient (a, decay_r, …); a physical sweep re-derives the coefficients per member through the synapse's
# own `_syn_coeffs`.
function _build_coeffs(arch, m, dt, B::Int, over, ::Type{T}) where {T}
    isempty(over) && return _syn_coeffs(m, dt, T)
    cols = adapt(Array, over)
    rows = [_coeffs_col(m, dt, cols, b, T) for b in 1:B]
    ks = keys(first(rows))
    return ColCoeffs(NamedTuple{ks}(ntuple(j -> on_architecture(arch, [r[ks[j]] for r in rows]), length(ks))))
end
# Member `b`'s coefficient NamedTuple: rebuild the synapse model with its swept physical fields, derive the
# coefficients, then overlay any directly-swept coefficients (e.g. `a`). An override key that is neither a
# model field nor a coefficient is a clear error rather than a silent no-op.
function _coeffs_col(m, dt, over, b, ::Type{T}) where {T}
    physk = filter(k -> hasfield(typeof(m), k), keys(over))
    coeffk = filter(k -> !hasfield(typeof(m), k), keys(over))
    mb = isempty(physk) ? m : _setparams(m, NamedTuple{physk}(map(k -> over[k][b], physk)))
    mb isa Union{DualExpSynapse, FrozenDualExpSynapse} && mb.τr == mb.τd &&      # `_dualexp_a` is NaN there
        throw(ArgumentError("$(nameof(typeof(mb))) requires τr ≠ τd (got τr = τd = $(mb.τr) for member $b); use an alpha synapse for equal time constants"))
    c = _syn_coeffs(mb, dt, T)
    all(k -> haskey(c, k), coeffk) ||
        throw(ArgumentError("syn_overrides key(s) $(filter(k -> !haskey(c, k), coeffk)) are neither a field of $(typeof(m)) nor a coefficient $(keys(c))"))
    return isempty(coeffk) ? c : merge(c, NamedTuple{Tuple(coeffk)}(map(k -> T(over[k][b]), coeffk)))
end
_check_syn_overrides(::Nothing, nproj::Int, B::Int) = nothing
function _check_syn_overrides(over, nproj::Int, B::Int)
    for (j, params) in pairs(over isa NamedTuple ? values(over) : over)     # `get` reads a NamedTuple by position
        j in 1:nproj ||
            throw(ArgumentError("syn_overrides: $(repr(j)) is not a projection of the network (its projections: $(nproj == 0 ? "none" : join(1:nproj, ", ")))"))
        for (k, a) in pairs(params)
            length(a) == B ||
                throw(DimensionMismatch("syn_overrides[$j]: `$k` must hold one value per member (B = $B), got $(summary(a))"))
        end
    end
    return nothing
end
# Resolve overrides for a member just as Heterogeneous resolves them for a neuron.
struct BatchedModel{M <: AbstractNeuronModel, NT <: NamedTuple, F} <: AbstractNeuronModel
    base::M
    params::NT
    make::F
end
_scalar(m) = m
_scalar(h::Heterogeneous) = h.base
# The values of members with models of their own: no constructor or method of `rebuild` has to accept them.
@inline _complete(m, fields) = _stored(m, fields)
BatchedModel(base, params) = BatchedModel(base, params, _custom(_scalar(base)) ? rebuild : _stored)
Base.Broadcast.broadcastable(bm::BatchedModel) = Ref(bm)
statevars(::Type{<:BatchedModel{M}}) where {M} = statevars(M)
float_type(bm::BatchedModel) = float_type(bm.base)
_state_unit(bm::BatchedModel, var, neurons = Colon()) = _state_unit(bm.base, var, neurons)
_check_state(bm::BatchedModel) = _check_state(bm.base)
_plain_model(bm::BatchedModel) = _plain_model(bm.base)
_resting(bm::BatchedModel) = _resting(bm.base)

# Member values take precedence over per-neuron values, including at the initial voltage.
@inline _resolve(bm::BatchedModel, i, b) = _resolved(bm.make, _resolve(bm.base, i), bm.params, i, b)
# The kernel ignores an override whose name matches no field and reads the arrays unchecked, so check both here.
_check_batched_model(m::AbstractNeuronModel, N::Int, B::Int) = _check_hetero(m, N)
function _check_batched_model(bm::BatchedModel, N::Int, B::Int)
    _check_hetero(bm.base, N)
    base = _scalar(bm.base)
    M = typeof(base)
    for (k, a) in pairs(bm.params)
        hasfield(M, k) ||
            throw(ArgumentError("model_overrides: `$k` is not a parameter of $(nameof(M)) (its parameters: $(join(fieldnames(M), ", ")))"))
        (a isa AbstractMatrix ? size(a) == (N, B) : length(a) == B) ||
            throw(DimensionMismatch("model_overrides: `$k` must hold one value per member (B = $B) or an N × B = $N × $B matrix, got $(summary(a))"))
    end
    bm.make === _complete && return nothing
    per_neuron = bm.base isa Heterogeneous ? bm.base.params : (;)
    return _check_updates(base, bm.params, N, B, per_neuron)
end
@inline _resolve(m::AbstractNeuronModel, i, b) = _resolve(m, i)
_threads_pay(m::BatchedModel, syns, stimuli, N, nt) = _threads_pay(m.base, syns, stimuli, N, nt)

# Batched edge-parallel scatter: one thread per (synapse, batch). The shared CSR is broadcast
# across B; the presynaptic source of edge e is read from the materialised `src` field (like the
# scalar kernel in Scatter.jl), and the deposit lands in this batch's ring slab
# `slots[post, b, slot]`. Distinct b touch disjoint slabs (no cross-batch contention); within a
# batch the atomic handles same-target collisions.
@kernel function _batched_scatter_edge_kernel!(slots, @Const(spiked), @Const(src), @Const(post), @Const(weight), @Const(delay), now, L, scale)
    I = @index(Global, Cartesian)
    e = I[1]
    b = I[2]
    @inbounds begin
        pre = src[e]
        if spiked[pre, b]
            slot = mod(now + delay[e], L) + 1
            Atomix.@atomic slots[post[e], b, slot] += _fp_quantise(eltype(slots), weight[e], scale)
        end
    end
end

function batched_scatter!(buf::BatchedRing, conn::SparseCSR, spiked, now::Integer; sync::Bool = false, rows = nothing)
    backend = get_backend(buf.slots)
    ne = nedges(conn)
    if ne > 0 && !isempty(spiked)
        _batched_scatter_edge_kernel!(backend)(
            buf.slots, spiked, conn.src, conn.post, conn.weight, conn.delay, Int(now), buf.L, buf.scale;
            ndrange = (ne, size(spiked, 2)),
        )
    end
    sync && applicable(synchronize, backend) && synchronize(backend)
    return nothing
end

# CPU fast path. The batch axis is a natural, contention-free parallelisation axis: distinct
# columns write disjoint slabs `slots[:, b, :]`, so threading over `b` needs no atomics. With the
# fixed-point ring it is bit-identical to the device kernel as well as to a serial scalar run.
function batched_scatter!(
        buf::BatchedRing{<:Array},
        conn::SparseCSR{<:Array, <:Array, <:Array, <:Array},
        spiked::AbstractArray, now::Integer; sync::Bool = false, rows = axes(spiked, 1),
    )
    slots, L, scale = buf.slots, buf.L, buf.scale
    rowptr, post, weight, delay = conn.rowptr, conn.post, conn.weight, conn.delay
    n = Int(now)
    B = size(spiked, 2)
    if Threads.nthreads() == 1 || _scatter_work(conn, spiked, rows) < Threads.nthreads() * _SCATTER_MIN_PER_THREAD
        @inbounds for b in 1:B, pre in rows
            spiked[pre, b] || continue
            for e in rowptr[pre]:(rowptr[pre + 1] - 1)
                slots[post[e], b, mod(n + delay[e], L) + 1] += _fp_quantise(eltype(slots), weight[e], scale)
            end
        end
    else
        Threads.@threads for b in 1:B
            @inbounds for pre in rows
                spiked[pre, b] || continue
                for e in rowptr[pre]:(rowptr[pre + 1] - 1)
                    slots[post[e], b, mod(n + delay[e], L) + 1] += _fp_quantise(eltype(slots), weight[e], scale)
                end
            end
        end
    end
    return nothing
end

@inline _scatter_nosync!(buf::BatchedRing, conn, spiked, integ; rows = axes(spiked, 1)) =
    batched_scatter!(buf, conn, spiked, integ.n; sync = false, rows)

# Batched compacted scatter (the per-column analogue of src/Compaction.jl)
# Each batch column has its own spiking set, so the compacted list is per-column: `active` is
# (npre, B) and `na` is (B,). The 2-level scatter is a 3-D launch over (maxdeg, max_na, B); a
# column with fewer than `max_na` active neurons early-exits its surplus `a` threads. `max_na` (the
# launch bound) is read to the host: the per-step sync, as in the scalar path.
struct BatchedCompactionScratch{AV, NV}
    active::AV    # (npre, B) Int32
    na::NV        # (B,) Int
    na_host::Vector{Int}   # reusable landing buffer for the per-step (B,) read of `na`
end
# `na_host` is host scratch: the device copy is the one Adapt moves.
Adapt.adapt_structure(to, c::BatchedCompactionScratch) =
    BatchedCompactionScratch(adapt(to, c.active), adapt(to, c.na), c.na_host)
BatchedCompactionScratch(arch, npre::Integer, B::Integer) =
    BatchedCompactionScratch(
    fill!(allocate(arch, Int32, Int(npre), Int(B)), Int32(0)),
    fill!(allocate(arch, Int, Int(B)), 0), zeros(Int, Int(B))
)

@kernel function _batched_compactify_kernel!(active, na, @Const(spiked))
    I = @index(Global, Cartesian)
    i = I[1]
    b = I[2]
    @inbounds if spiked[i, b]
        j = Atomix.@atomic na[b] += 1
        active[j, b] = i % eltype(active)
    end
end

@kernel function _batched_scatter_compacted_kernel!(slots, @Const(active), @Const(na), @Const(rowptr), @Const(post), @Const(weight), @Const(delay), now, L, scale)
    I = @index(Global, Cartesian)
    j = I[1]
    a = I[2]
    b = I[3]
    @inbounds if a ≤ na[b]
        pre = active[a, b]
        rs = rowptr[pre]
        if j ≤ rowptr[pre + 1] - rs
            e = rs + (j - 1)
            slot = mod(now + delay[e], L) + 1
            Atomix.@atomic slots[post[e], b, slot] += _fp_quantise(eltype(slots), weight[e], scale)
        end
    end
end

function batched_compacted_scatter!(buf::BatchedRing, conn::SparseCSR, active, na, max_na::Integer, now::Integer; sync::Bool = false)
    (max_na == 0 || conn.maxdeg == 0) && return nothing
    backend = get_backend(buf.slots)
    _batched_scatter_compacted_kernel!(backend)(
        buf.slots, active, na, conn.rowptr, conn.post, conn.weight, conn.delay, Int(now), buf.L, buf.scale;
        ndrange = (conn.maxdeg, Int(max_na), size(buf.slots, 2)),
    )
    sync && applicable(synchronize, backend) && synchronize(backend)
    return nothing
end

@inline function _bcompacted_propagate!(syn::AbstractSynapseState, active, na, max_na, integ)
    _compacts(syn.conn, max_na) || return _propagate_nosync!(syn, integ)       # the launch is as wide as the busiest member
    batched_compacted_scatter!(syn.buf, syn.conn, active, na, max_na, integ.n; sync = false)
    return nothing
end
@inline _bcompacted_propagate_all!(s::Tuple, active, na, max_na, integ) =
    _foreach_tuple!(_bcompacted_propagate!, s, active, na, max_na, integ)

function _propagate_step!(c::BatchedCompactionScratch, integ)
    isempty(integ.spiked) && return nothing
    backend = get_backend(integ.spiked)
    fill!(c.na, 0)
    _batched_compactify_kernel!(backend)(c.active, c.na, integ.spiked; ndrange = size(integ.spiked))
    copyto!(c.na_host, c.na)                      # bulk (B,)-vector DtoH into reused scratch (no scalar index)
    max_na = maximum(c.na_host; init = 0)         # a batch may have no members
    _bcompacted_propagate_all!(integ.syns, c.active, c.na, max_na, integ)
    return nothing
end

# Batched integrator (mutable cache; only n/t mutate)
mutable struct BatchedIntegrator{M, ST, SM, A, T, BL, C, IT, GT, SY, MO, STR, CO, PG, SP}
    const model::M
    const state::ST
    const stimuli::SM            # the unified AbstractStimulus tuple (input/drive/noise); see Stimuli.jl
    const dt::T
    n::Int
    t::T
    const t0::T                  # start of the run and end of the last step; see DewdropIntegrator
    const tend::T
    const nsteps::Int            # fixed total step count: the loop bound (== monitor buffer width); see DewdropIntegrator
    const arch::A
    const spiked::BL
    const spike_count::C
    const itot::IT               # (N,B) input-current accumulator, stored when recorded
    const gtot::GT               # (N,B) conductance accumulator, stored when recorded
    const syns::SY
    const monitors::MO
    const streams::STR
    const batch::Int
    const sync_every::Int        # periodic device sync cadence (0 = never; host reads still sync)
    const compaction::CO         # BatchedCompactionScratch (scatter = :compacted) or `nothing`
    const progress::PG           # the `progress` kwarg spec (:auto/Bool/String/Int); host-side, read by solve!
    const subpops::SP            # named-subpopulation registry (host metadata; travels onto the solution)
end
# As `Adapt.@adapt_structure`, but projections still share their ring.
function Adapt.adapt_structure(to, integ::BatchedIntegrator)
    moved(name) = name === :syns ? _adapt_synstates(to, integ.syns) : adapt(to, getfield(integ, name))
    return BatchedIntegrator(map(moved, fieldnames(BatchedIntegrator))...)
end

# Initial V for the batched state. `nothing`→EL, scalar→clamp, (lo,hi)→per-(neuron,batch) uniform
# drawn on the column's own RNG stream, so `streams` keys the initial condition exactly as it keys the
# dynamics and an all-zero `streams` reproduces the scalar draw, vector/matrix→broadcast/copy.
@kernel function _batched_v0_kernel!(V, lo, hi, seed, @Const(streams))
    I = @index(Global, Cartesian)
    i = I[1]
    b = I[2]
    @inbounds V[i, b] = lo + (hi - lo) * draw_uniform(eltype(V), seed, 0, i, streams[b])
end
# Model-level entry: a per-neuron model fills each row from its own resolved resting potential; every
# other model keeps the scalar fill.
_init_batched_voltage_model!(V, m, v0, ::Type{T}, seed, streams) where {T} =
    _init_batched_voltage!(V, T(_resting(m)), v0, T, seed, streams)
_init_batched_voltage_model!(V, bm::BatchedModel, v0, ::Type{T}, seed, streams) where {T} =
    _init_batched_voltage_model!(V, bm.base, v0, T, seed, streams)
# With no explicit v0 each cell starts at its own resolved resting potential, so a swept `EL` sets its
# member's initial condition instead of every column starting at the unswept base's. `_resolve`
# is the same function the cell step uses, so this stays GPU-safe.
@inline _resting_member(bm::BatchedModel, i, b) = _resting(_resolve(bm, i, b))
function _init_batched_voltage_model!(V, bm::BatchedModel, ::Nothing, ::Type{T}, seed, streams) where {T}
    V .= T.(_resting_member.(bm, 1:size(V, 1), reshape(1:size(V, 2), 1, :)))
    return V
end
_init_batched_voltage_model!(V, m::Union{Heterogeneous, MultiModel}, ::Nothing, ::Type{T}, seed, streams) where {T} =
    _init_voltage_model!(V, m, nothing, T, seed)

_init_batched_voltage!(V, EL, ::Nothing, ::Type{T}, seed, streams) where {T} = (fill!(V, EL); V)
_init_batched_voltage!(V, EL, v0::Real, ::Type{T}, seed, streams) where {T} = (fill!(V, T(v0)); V)
# a per-neuron vector v0 (length N) is broadcast across the batch: every column gets the same
# initial condition (matching the scalar path). A bare `copyto!(V, v0)` would linear-fill only
# column 1 of the (N,B) state and leave the rest at the allocation zero (a silent wrong v0).
function _init_batched_voltage!(V, EL, v0::AbstractVector, ::Type{T}, seed, streams) where {T}
    size(V, 1) == length(v0) || throw(DimensionMismatch("v0 length $(length(v0)) ≠ N = $(size(V, 1))"))
    col = similar(V, T, size(V, 1))
    copyto!(col, collect(T, v0))                         # host → arch (bulk), per-neuron v0
    V .= reshape(col, :, 1)                              # same v0 in every batch column
    return V
end
# an explicit (N,B) matrix v0 sets each column independently; the shape must match.
function _init_batched_voltage!(V, EL, v0::AbstractMatrix, ::Type{T}, seed, streams) where {T}
    size(V) == size(v0) || throw(DimensionMismatch("v0 size $(size(v0)) ≠ batched state $(size(V))"))
    copyto!(V, v0)
    return V
end
function _init_batched_voltage!(V, EL, v0::Tuple{<:Real, <:Real}, ::Type{T}, seed, streams) where {T}
    isempty(V) && return V
    backend = get_backend(V)
    _batched_v0_kernel!(backend)(V, T(v0[1]), T(v0[2]), domain_seed(seed, DOMAIN_INITIALV), streams; ndrange = size(V))
    applicable(synchronize, backend) && synchronize(backend)
    return V
end

Base.@constprop :aggressive function _batched_init(
        prob::DewdropNetwork, alg::FixedStep, B::Int;
        record = nothing, v0 = nothing, v0_seed::Integer = 0x05eed00d % UInt64,
        input = nothing, streams = nothing, sync_every::Integer = _DEFAULT_WINDOW,
        scatter::Symbol = :edge, progress = :auto, syn_overrides = nothing, model_overrides = nothing, _sharing = missing
    )
    arch = prob.arch
    T = float_type(prob.model)
    N = prob.n
    dt = T(alg.dt)
    _check_drive(prob.drive, dt)
    _is_hetero(prob.model) && _check_hetero_schedule(prob.schedule)
    # the fused step runs the phases of the canonical schedule in one pass
    prob.schedule == default_schedule() ||
        throw(ArgumentError("a batched run (`batch = B`) requires the canonical schedule; run the members one by one, or with `mode = :multirun` of a `batch([nets…])`"))
    # STDP in the ensemble batch needs per-column (nedges,B) weights + traces (a follow-on); the
    # shared-CSR batch deliberately keeps one immutable weight set. Rules that never mutate weights
    # (STD: only a per-member (N,B) resource) opt in via `_batch_plastic_supported`.
    for p in prob.projections
        (p.plasticity === nothing || _batch_plastic_supported(p.plasticity)) && continue
        _plastic_conn(p.synapse, p.conn)    # refuse a drive without connections as in a single run
        throw(
            ArgumentError(
                "$(nameof(typeof(p.plasticity))) needs separate weights for each member. " *
                    "`batch = B`, `mode = :shared`, and `mode = :fused` share weights. Use `mode = :block` or `mode = :multirun`."
            )
        )
    end
    # `model_overrides` (a NamedTuple of per-member (B) or per-(neuron,member) (N×B) field arrays) wraps the
    # model in a `BatchedModel`, so any neuron-model parameter can vary per member over the shared connectome.
    # The override arrays must be uploaded to `arch` first, exactly like `syn_overrides`, `input`, and
    # `streams` below. `adapt` only rewraps already-device arrays at launch
    # (CuArray → CuDeviceArray); it cannot upload a host array, so a host override would reach the GPU kernel
    # as a non-bitstype argument and fail to compile. (`on_architecture` is a no-op on CPU, so a host
    # override only shows up as a failure on a device.)
    swept = !(model_overrides === nothing || isempty(model_overrides))
    swept && prob.model isa MultiModel && throw(
        ArgumentError(
            "model_overrides: the network has a MultiModel, and the name of a parameter does not say which of its groups is meant. " *
                "Give each member its own model (`batch([nets…])`, with mode = :multirun), or merge groups of one model type into a `Heterogeneous` model"
        )
    )
    model = !swept ? prob.model :
        BatchedModel(prob.model, map(a -> a isa Number ? fill(a, B) : a, _plain(typeof(prob.model), model_overrides)))
    _check_batched_model(model, N, B)
    swept && (model = BatchedModel(model.base, on_architecture(arch, model.params), model.make))
    state = batched_population(arch, model, N, B)
    str = on_architecture(arch, collect(Int, streams === nothing ? (0:(B - 1)) : streams))
    # guard the per-column data shapes against B (the kernel reads streams[b]/input[i,b] @inbounds)
    length(str) == B || throw(ArgumentError("streams has length $(length(str)) but batch B = $B"))
    _init_batched_voltage_model!(state.state.V, model, v0, T, v0_seed, str)
    spiked = fill!(allocate(arch, Bool, N, B), false)
    spike_count = fill!(allocate(arch, Int, N, B), 0)
    itot = fill!(allocate(arch, T, N, B), zero(T))
    gtot = fill!(allocate(arch, T, N, B), zero(T))
    # per-projection batched synapse states; `syn_overrides[j]` (a NamedTuple like `(; a = avec)`) makes
    # chosen scalar params of projection j vary per member (the generic synaptic sweep, e.g. `delta`).
    _check_syn_overrides(syn_overrides, length(prob.projections), B)
    ov(j) = syn_overrides === nothing ? (;) : get(syn_overrides, j, (;))
    foreach(p -> _check_projection(p, N), prob.projections)
    _sharing === missing && (_sharing = _find_sharing(prob.projections, nothing, N, syn_overrides))
    syns = if _sharing === nothing
        ntuple(Val(length(prob.projections))) do j
            p = prob.projections[j]
            _make_batched_synstate(arch, p.synapse, _resolve_delays(p.conn, dt), p.plasticity, T, N, B, dt, ov(j))
        end
    else
        _make_synstates(prob.projections, _sharing, record, dt) do j, p, conn, options
            _make_batched_synstate(arch, p.synapse, conn, p.plasticity, T, N, B, dt, ov(j); options...)
        end
    end
    inp = input === nothing ? prob.input : on_architecture(arch, to_current(input))
    extras = (_opt_stim(prob.noise)..., prob.stimuli...)
    for c in (inp, (s.input for s in extras if s isa ConstantCurrent)...)
        c isa AbstractMatrix && size(c) != (N, B) && throw(ArgumentError("input matrix $(size(c)) ≠ (N, B) = ($N, $B)"))
        c isa AbstractVector && length(c) != N && throw(ArgumentError("input vector length $(length(c)) ≠ N = $N"))
    end
    nsteps = round(Int, (prob.tspan[2] - prob.tspan[1]) / dt)
    monitors = _make_monitors(record, prob, alg, size(spiked), nsteps, syns)
    # fail at init, not mid-solve: the compacted scatter has no plastic variant (STD deposits w·x)
    scatter === :compacted && any(p -> p.plasticity !== nothing, prob.projections) &&
        throw(ArgumentError("scatter = :compacted is not supported with plasticity (STD); use scatter = :edge (the default)"))
    compaction = scatter === :compacted ? BatchedCompactionScratch(arch, N, B) :
        scatter === :edge ? nothing :
        throw(ArgumentError("scatter must be :edge or :compacted (got :$scatter)"))
    _validate_stimuli(extras, N, nsteps, dt)                   # shape-check all but `input` vs (N, nsteps, dt)
    _check_clocks(extras, prob.projections, prob.tspan[1], alg.dt, nsteps)
    _check_noise(prob)
    foreach(p -> _check_synapse(p.synapse, N, nsteps, dt), prob.projections)   # and the data a source synapse holds
    stimuli = _assemble_stimuli(inp, prob.drive, prob.noise, prob.stimuli)    # ConstantCurrent(inp) + drive? + noise? + extras
    return BatchedIntegrator(
        model, state, stimuli, dt, 0, prob.tspan[1], prob.tspan[1], _window_end(prob.tspan, nsteps, dt), nsteps, arch,
        spiked, spike_count, itot, gtot, syns, monitors, str, B, Int(sync_every), compaction, progress,
        prob.subpops,
    )
end

@inline _streams(integ::BatchedIntegrator) = integ.streams
@inline _threaded(::BatchedIntegrator, ::ThresholdSpikes) = true

function CommonSolve.step!(integ::BatchedIntegrator)
    integ.n < integ.nsteps || _check_extra_step(integ)
    _fused_step!(integ)
    integ.n += 1
    integ.t = _step_time(integ)
    _maybe_sync!(integ)
    return integ
end

const _Integrator = Union{DewdropIntegrator, BatchedIntegrator}
function CommonSolve.step!(integ::_Integrator, duration::Steps)
    for _ in 1:duration.n
        step!(integ)
    end
    return integ
end
function CommonSolve.step!(integ::_Integrator, duration)
    n = oftype(integ.dt, to_time(duration)) / integ.dt             # in the number type of the run, as `init` counts its steps
    isfinite(n) && round(n) ≥ 1 || throw(ArgumentError("`step!` takes one step or more, but a duration of $duration is $n steps"))
    return step!(integ, Steps(round(Int, n)))
end
# A loop over an integrator takes the steps that remain.
Base.iterate(integ::_Integrator, _ = nothing) = integ.n < integ.nsteps ? (step!(integ), nothing) : nothing
Base.isdone(integ::_Integrator, _ = nothing) = integ.n ≥ integ.nsteps       # otherwise `isempty` takes a step
Base.length(integ::_Integrator) = max(integ.nsteps - integ.n, 0)
Base.eltype(::Type{I}) where {I <: _Integrator} = I

function CommonSolve.solve!(integ::BatchedIntegrator)
    rep = _progress_reporter(integ.progress, _progress_total(integ))   # nothing ⇒ every hook no-ops
    _progress_start!(rep)
    while integ.n < integ.nsteps               # integer count: exactly fills the monitor buffer (no float-time drift)
        step!(integ)
        _progress_step!(rep, integ.n)
    end
    _progress_finish!(rep)
    _finalize_all!(integ.monitors)
    return BatchedSolution(integ)
end

"""
    BatchedSolution

A batched run returns the final `(N,B)` state, per-cell `spike_count`, the batch size and
`record` (a named tuple of monitor results). Each column holds one member. All members
use the cell step of [`Fused`](@ref), in a CPU loop or a GPU kernel per model group.
The network's named subpopulations travel along, so `firing_rate(sol, :E)` restricts to
one of them (as on a scalar [`DewdropSolution`](@ref)). See [`firing_rate`](@ref).
"""
struct BatchedSolution{ST, C, T, R, SP}
    state::ST
    spike_count::C
    nsteps::Int
    dt::T
    tspan::Tuple{T, T}
    batch::Int
    record::R
    subpops::SP       # named-subpopulation registry (host metadata), as on DewdropSolution
    units::Dict{Symbol, Union{Nothing, Symbol}}     # as on DewdropSolution
end
function BatchedSolution(integ::BatchedIntegrator)
    return BatchedSolution(
        integ.state, integ.spike_count, integ.n, integ.dt,
        _covered_tspan(integ), integ.batch, _map_values(m -> Record(m, integ), integ.monitors),
        integ.subpops, _state_units(integ),
    )
end
export BatchedSolution

duration(sol::BatchedSolution) = sol.nsteps * sol.dt
firing_rate(sol::BatchedSolution) = sol.spike_count ./ duration(sol)   # (N,B) per-cell rate

"""
    firing_rate(sol::BatchedSolution, name::Symbol)

Per-cell firing rate of named subpopulation `name`, as a `(|name|, B)` array.
"""
firing_rate(sol::BatchedSolution, name::Symbol) =
    view(sol.spike_count, _subrange(sol.subpops, name), :) ./ duration(sol)
