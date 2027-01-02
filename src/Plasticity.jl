# The scatter reads the decayed traces and transmits the current weight before changing it.
# Only then do this step's spikes enter the traces. Each thread owns one edge.

using KernelAbstractions: @kernel, @index, @Const, get_backend
import KernelAbstractions as _KA
import Atomix

"""
    AbstractPlasticityRule

A rule that changes the weight or efficacy of a synapse on spikes. Attach [`STDP`](@ref)
or [`STD`](@ref) with the `plasticity` keyword.
"""
abstract type AbstractPlasticityRule end
Base.Broadcast.broadcastable(r::AbstractPlasticityRule) = Ref(r)

"""
    STDP(; Aplus, Aminus, τplus, τminus, wmin=-Inf, wmax=Inf)

Pair-based additive STDP. A post-after-pre pairing potentiates by `Aplus·exp(-|Δt|/τplus)`, a
pre-after-post pairing depresses by `Aminus·exp(-|Δt|/τminus)`; weights are clamped to `[wmin, wmax]`.
`Aplus`, `Aminus`, `wmin`, and `wmax` are in the unit of the weights.

Pass the rule as `plasticity` to [`project!`](@ref), [`drive!`](@ref), [`Projection`](@ref),
[`PoissonSource`](@ref), or [`SpikeSourceArray`](@ref). An external spike pairs at its emission
time. Two spikes in the same step do not pair with each other. Read the learned weights of
projection `i` from `integ.syns[i].weight` in the edge order of its connectome.

The delay ring of the projection has a fixed range. `init` therefore narrows wider bounds, such as the infinite
defaults, to the largest weight that the ring can hold on all synapses of a neuron at once: at least `2^19` (5e5)
times the larger of `Aplus` and `Aminus`, and `2^9` (5e2) times the largest weight at the start (or, for a rule in
`Float16`, the largest number of that type).

Pairings are timed at the two somata: `Δt = t_post - t_pre`, with the transmission `delay` playing no
part. A synapse physically sits between the somata, so the interval it sees is
`(t_post + d_dendritic) - (t_pre + d_axonal)`, and a simulator has to split the delay between the
axon and the back-propagating dendrite. Simulators disagree about that split, in both directions:
NEST's `stdp_synapse` assigns the whole delay to the dendrite (`Δt + d`), while Brian2 and BrainPy run
the depression from the arriving spike, assigning it all to the axon (`Δt - d`). The convention here
is the midpoint of those two, and matches NEST GPU. Expect weights to differ from any of them on a
projection whose delay is an appreciable fraction of `τplus`/`τminus`.

Splitting the delay explicitly (as GeNN does) would need the plasticity event to travel the delay ring
alongside the spike, or a per-edge trace.
"""
struct STDP{T} <: AbstractPlasticityRule
    Aplus::T
    Aminus::T
    τplus::T
    τminus::T
    wmin::T
    wmax::T
    given::WeightKind
end
STDP(Aplus, Aminus, τplus, τminus, wmin, wmax) = STDP(Aplus, Aminus, τplus, τminus, wmin, wmax, any_weight)
_parameter_units(::Type{<:STDP}) =
    (; Aplus = to_weight, Aminus = to_weight, τplus = to_time, τminus = to_time, wmin = to_weight, wmax = to_weight)
function STDP(; Aplus, Aminus, τplus, τminus, wmin = -1 // 0, wmax = 1 // 0)   # infinite bounds that take the type of the others
    given = mapreduce(_weight_kind, _join_kinds, (Aplus, Aminus, wmin, wmax))
    return STDP(_promote_float(_plain(STDP, (; Aplus, Aminus, τplus, τminus, wmin, wmax))...)..., given)
end
export STDP
_given(rule::STDP) = rule.given

@inline trace_decay_pre(r::STDP, dt) = exp(-dt / r.τplus)
@inline trace_decay_post(r::STDP, dt) = exp(-dt / r.τminus)

# A plastic projection's runtime state: the base synapse state (transmission), the mutable per-edge
# weights, the pre/post eligibility traces, and the precomputed per-step trace decays.
struct PlasticState{B <: AbstractSynapseState, W, XP, XO, R, T} <: AbstractSynapseState
    base::B
    weight::W      # (nedges,) mutable per-edge weights (initialised from conn.weight)
    x_pre::XP      # (npre,)  presynaptic eligibility trace (decays at τplus)
    x_post::XO     # (npost,) postsynaptic eligibility trace (decays at τminus)
    rule::R
    dpre::T        # exp(-dt/τplus)
    dpost::T       # exp(-dt/τminus)
end
Adapt.@adapt_structure PlasticState

# Only ordinary synapses learn on the network's connectome. Virtual sources supply their own.
# `_check_projection` has checked both sets of indices against the network.
_plastic_wrappable(s::AbstractSynapseModel) = !is_source_synapse(s)
function _plastic_conn(syn, conn)
    _plastic_wrappable(syn) && return conn
    throw(ArgumentError("Projection cannot apply `plasticity` to the external drive $(nameof(typeof(syn))). Use PoissonSource or SpikeSourceArray."))
end

# The delay ring keeps its scale for the whole run, so it is sized for the weights the rule allows. Bounds that are
# infinite, or so wide that they would cost the resolution, count as 2^11 times a weight at the start or a single
# update, and are then narrowed to what the ring holds if every synapse of a neuron has that weight. A larger factor
# rounds weak synapses beside strong ones (2^20: 1e-6 to 9.5e-7, beside 1000 of weight 1).
function _fit_ring(rule, post, w, N)
    eltype(w) <: Base.IEEEFloat || return rule, _FP_DEFAULT_SCALE        # a value ring has no limit
    bound = max(abs(rule.wmin), abs(rule.wmax))
    least = max(abs(rule.Aplus), abs(rule.Aminus), maximum(abs, w; init = zero(eltype(w))) / 2^10)   # keeps the limit above all of `w`
    targets = on_architecture(CPU(), post)
    scale = fixedpoint_scale(targets, w, N; reach = x -> max(x, min(bound, 2.0^11 * max(x, least))))
    indegree = zeros(Int, N)
    foreach(p -> indegree[p] += 1, targets)
    top = typemax(FPCount) / (2 * scale * maximum(indegree; init = 0))
    top = min(2.0^floor(log2(top)), floatmax(float(typeof(rule.wmax))))  # a power of two is the same for similar members of a batch
    return _setparams(rule, (; wmin = max(rule.wmin, -top), wmax = min(rule.wmax, top))), scale
end

# build the runtime state (called from `init`, dispatched on the projection's plasticity)
_make_synstate(arch, syn, conn, ::Nothing, ::Type{T}, N, dt; kw...) where {T} = _make_synstate(arch, syn, conn, T, N, dt; kw...)
function _make_synstate(arch, syn, conn, rule::AbstractPlasticityRule, ::Type{T}, N, dt) where {T}
    edges = _plastic_conn(syn, conn)
    w = clamp.(edges.weight, T(rule.wmin), T(rule.wmax))    # mutable working copy on the architecture, in bounds
    rule, scale = _fit_ring(rule, edges.post, w, N)
    base = _make_synstate(arch, syn, conn, T, N, dt; scale)
    xpre = fill!(allocate(arch, T, npre(edges)), zero(T))
    xpost = fill!(allocate(arch, T, N), zero(T))
    return PlasticState(base, w, xpre, xpost, rule, T(trace_decay_pre(rule, dt)), T(trace_decay_post(rule, dt)))
end

@inline function _decay_traces!(syn::PlasticState)
    @. syn.x_pre *= syn.dpre
    @. syn.x_post *= syn.dpost
    return nothing
end

@inline function _decay_cell!(::AbstractPlasticityRule, s, x)
    @inbounds s.x_pre[x.index...] *= s.dpre
    @inbounds s.x_post[x.index...] *= s.dpost
    return nothing
end

# the plastic scatter: deposit (current weight) + STDP weight update, one thread per edge
@kernel function _plastic_scatter_kernel!(
        slots, weight, @Const(prespiked), @Const(spiked), @Const(src), @Const(post), @Const(delay),
        @Const(x_pre), @Const(x_post), Aplus, Aminus, wmin, wmax, now, L, scale,
    )
    e = @index(Global)
    @inbounds begin
        pre = src[e]
        po = post[e]
        w = weight[e]
        if prespiked[pre]
            slot = mod(now + delay[e], L) + 1
            Atomix.@atomic slots[po, slot] += _fp_quantise(eltype(slots), w, scale)   # transmission: deposit the current weight
            w -= Aminus * x_post[po]                       # depression on the pre-spike
        end
        if spiked[po]
            w += Aplus * x_pre[pre]                        # potentiation on the post-spike
        end
        # Only a spiking edge can have changed, and a dense write of every edge every step is the
        # bandwidth cost of the kernel at biological rates.
        if prespiked[pre] | spiked[po]
            weight[e] = clamp(w, wmin, wmax)               # per-edge write: single owner, no atomic
        end
    end
end

# Dispatched on the KernelAbstractions backend (the same split Fused.jl uses): native CPU takes the
# serial fast path; every device backend (CUDA, the JLArrays reference GPU) takes the edge kernel.
# Backend dispatch avoids the parametric-method ambiguity of constraining the weight storage type.
@inline plastic_scatter!(syn::PlasticState, spiked::AbstractArray, now::Integer, prespiked = spiked) =
    _plastic_scatter!(get_backend(syn.weight), syn, prespiked, spiked, Int(now))

# device path: the edge-parallel kernel (one thread per synapse)
function _plastic_scatter!(backend, syn::PlasticState, prespiked, spiked, now::Int)
    base = _transmission(syn)
    buf, conn, rule = base.buf, base.conn, syn.rule
    ne = length(syn.weight)
    if ne > 0
        _plastic_scatter_kernel!(backend)(
            buf.slots, syn.weight, prespiked, spiked, conn.src, conn.post, conn.delay,
            syn.x_pre, syn.x_post, rule.Aplus, rule.Aminus, rule.wmin, rule.wmax, now, buf.L, buf.scale;
            ndrange = ne,
        )
    end
    return nothing
end

# CPU fast path: a serial per-edge walk (no KA launch round-trip → allocation-free, deterministic).
# Each edge is visited once, so the weight write order is fixed and the ring deposit accumulates in a
# fixed edge order (bit-reproducible, no atomics): matching the device kernel for exact weights.
function _plastic_scatter!(::_KA.CPU, syn::PlasticState, prespiked, spiked, now::Int)
    base = _transmission(syn)
    buf, conn, rule = base.buf, base.conn, syn.rule
    slots, L, scale, w = buf.slots, buf.L, buf.scale, syn.weight
    src, post, delay = conn.src, conn.post, conn.delay
    xpre, xpost = syn.x_pre, syn.x_post
    Ap, Am, lo, hi = rule.Aplus, rule.Aminus, rule.wmin, rule.wmax
    @inbounds for e in eachindex(w)
        pre, po = src[e], post[e]
        we = w[e]
        if prespiked[pre]
            slots[po, mod(now + delay[e], L) + 1] += _fp_quantise(eltype(slots), we, scale)   # deposit the current weight
            we -= Am * xpost[po]                            # depression on the pre-spike
        end
        spiked[po] && (we += Ap * xpre[pre])               # potentiation on the post-spike
        (prespiked[pre] | spiked[po]) && (w[e] = clamp(we, lo, hi))   # quiet edges cannot have changed
    end
    return nothing
end

# bump the eligibility traces for this step's spikes (after the scatter has read the decayed traces)
@inline function _bump_traces!(syn::PlasticState, prespiked, spiked)
    @. syn.x_pre += prespiked
    @. syn.x_post += spiked
    return nothing
end

# the :propagate hook for a plastic projection (overrides the base `_propagate_nosync!`): scatter +
# weight update, then the trace bump. Used by both the broadcast and fused paths.
@inline function _propagate_nosync!(syn::PlasticState, integ)
    pre = _prespikes!(syn, integ)
    plastic_scatter!(syn, integ.spiked, integ.n, pre)
    _bump_traces!(syn, pre, integ.spiked)
    return nothing
end

# * Short-term depression (Tsodyks-Markram), riding the same machinery.
# `PlasticState` already carries a per-presynaptic-neuron trace updated on spikes through the edge
# scatter; STD reuses it with the trace reinterpreted as the resource x ∈ (0,1]: recovery to 1
# replaces decay to 0, the deposit is w·x rather than w, and the pre-spike update is depletion of x
# rather than a weight write. Weights stay static, so the shared-CSR batched path can carry STD
# too: it only needs a per-member (N,B) resource, never per-column weights.

"""
    STD(; U = 0.2, τD = 400.0)

Tsodyks-Markram short-term synaptic depression: a presynaptic spike transmits `w·x_pre` and then
depletes the presynaptic resource, `x ← (1-U)·x`, which recovers towards 1 as `ẋ = (1-x)/τD` (ms).
Attach with `plasticity = STD(...)` as for [`STDP`](@ref). Each virtual source of a
[`PoissonSource`](@ref) or [`SpikeSourceArray`](@ref) shares one resource across its targets.

Depression makes the recurrent gain rate-dependent, `λ_eff = λ/(1 + U·ν·τD)`: an intrinsic
saturation that can sustain balanced activity without external drive (Vinci, Angulo-Garcia &
Torcini 2025); silence stays absorbing throughout.

Weights are never mutated, so unlike [`STDP`](@ref) the rule is supported on the batched
(ensemble) path with `scatter = :edge` (the default).
"""
struct STD{T} <: AbstractPlasticityRule
    U::T
    τD::T
end
_parameter_units(::Type{<:STD}) = (; U = to_number, τD = to_time)
STD(; U = 1 // 5, τD = 400) = STD(_promote_float(_plain(STD, (; U, τD))...)...)   # defaults that take the type of the other
export STD

const STDState = PlasticState{<:AbstractSynapseState, <:Any, <:Any, <:Any, <:STD}

# batched-support trait: STDP needs per-column (nedges,B) weights, which the shared-CSR batch
# forbids; STD only needs the (N,B) resource, so it opts in.
_batch_plastic_supported(::AbstractPlasticityRule) = false
_batch_plastic_supported(::STD) = true

# The resource starts full, so STDP's `_make_synstate` (traces at zero) cannot be inherited.
function _make_synstate(arch, syn, conn, rule::STD, ::Type{T}, N, dt) where {T}
    edges = _plastic_conn(syn, conn)
    base = _make_synstate(arch, syn, conn, T, N, dt)
    x = fill!(allocate(arch, T, npre(edges)), one(T))
    xpost = fill!(allocate(arch, T, N), zero(T))   # unused
    return PlasticState(base, copy(edges.weight), x, xpost, rule, T(exp(-dt / rule.τD)), one(T))
end

# Recovery 1 − (1−x)·e^(−dt/τD) replaces the trace decay, on both engine paths.
@inline _recover(x, decay) = 1 - (1 - x) * decay

# Deposit w·x, with x read before this step's depletion: the scatter runs before the bump.
function _plastic_scatter!(::_KA.CPU, s::STDState, spiked, _, now::Int)
    (; buf, conn) = _transmission(s)
    slots, L, scale, w = buf.slots, buf.L, buf.scale, s.weight
    rowptr, post, delay = conn.rowptr, conn.post, conn.delay
    x = s.x_pre
    # Walk only spiking rows: STDP's all-edge loop is needed for post-spike updates, but STD
    # touches nothing on quiet edges, and the all-edge walk is ~50× slower at ε = 0.1.
    @inbounds for pre in eachindex(x)
        spiked[pre] || continue
        xp = x[pre]
        for e in rowptr[pre]:(rowptr[pre + 1] - 1)
            slots[post[e], mod(now + delay[e], L) + 1] +=
                _fp_quantise(eltype(slots), w[e] * xp, scale)
        end
    end
    return nothing
end

# device path: the edge-parallel scatter (the STDP kernel minus every weight/trace write)
@kernel function _std_scatter_kernel!(
        slots, @Const(weight), @Const(spiked), @Const(src), @Const(post), @Const(delay),
        @Const(x_pre), now, L, scale,
    )
    e = @index(Global)
    @inbounds begin
        pre = src[e]
        if spiked[pre]
            slot = mod(now + delay[e], L) + 1
            Atomix.@atomic slots[post[e], slot] += _fp_quantise(eltype(slots), weight[e] * x_pre[pre], scale)
        end
    end
end
function _plastic_scatter!(backend, s::STDState, spiked, _, now::Int)
    (; buf, conn) = _transmission(s)
    ne = length(s.weight)
    if ne > 0
        _std_scatter_kernel!(backend)(
            buf.slots, s.weight, spiked, conn.src, conn.post, conn.delay,
            s.x_pre, now, buf.L, buf.scale; ndrange = ne,
        )
    end
    return nothing
end

# Depletion once per spiking neuron, not per edge: a neuron's out-edges share its resource.
@inline function _bump_traces!(s::STDState, spiked, _)
    @. s.x_pre *= 1 - s.rule.U * spiked
    return nothing
end

# * Batched STD: the shared-CSR ensemble batch (src/Batch.jl) plus a per-member (N,B) resource.
struct BatchedSTDState{BS <: AbstractSynapseState, X, R, T} <: AbstractSynapseState
    base::BS     # BatchedSyn: (N,B) accumulators + (N,B,L) ring + shared CSR
    x::X         # (N,B) presynaptic resource, initialised to one
    rule::R
    dpre::T      # exp(-dt/τD)
end
Adapt.@adapt_structure BatchedSTDState

function _make_batched_synstate(arch, m, conn, rule::STD, ::Type{T}, N, B, dt, over) where {T}
    edges = _plastic_conn(m, conn)
    base = _make_batched_synstate(arch, m, conn, T, N, B, dt, over)
    x = fill!(allocate(arch, T, npre(edges), Int(B)), one(T))
    return BatchedSTDState(base, x, rule, T(exp(-dt / rule.τD)))
end

@inline _resource(s::STDState) = s.x_pre
@inline _resource(s::BatchedSTDState) = s.x
@inline function _decay_traces!(s::Union{STDState, BatchedSTDState})
    x = _resource(s)
    @. x = _recover(x, s.dpre)
    return nothing
end
@inline function _decay_cell!(::STD, s, x)
    resource = _resource(s)
    @inbounds resource[x.index...] = _recover(resource[x.index...], s.dpre)
    return nothing
end

@inline _transmission(s::Union{PlasticState, BatchedSTDState}) = _transmission(s.base)
_step_limit(s::Union{PlasticState, BatchedSTDState}, nsteps) = _step_limit(s.base, nsteps)

# Only traces indexed by neurons can decay in the cell loop. Virtual sources have their own pass.
const _RecurrentPlastic = Union{PlasticState{<:SynState}, BatchedSTDState{<:BatchedSyn}}
@inline _prespikes!(s::_RecurrentPlastic, integ) = integ.spiked
@inline function _decay!(s::_RecurrentPlastic)
    _decay!(s.base)
    return _decay_traces!(s)
end
@inline function _syn_one(s::_RecurrentPlastic, x, vj, gtot, itot)
    _decay_cell!(s.rule, s, x)
    return _syn_one(s.base, x, vj, gtot, itot)
end

# STD edge scatter: `_batched_scatter_edge_kernel!` depositing weight[e]·x[pre,b]
@kernel function _batched_std_scatter_kernel!(
        slots, @Const(spiked), @Const(src), @Const(post), @Const(weight), @Const(delay),
        @Const(x), now, L, scale,
    )
    I = @index(Global, Cartesian)
    e = I[1]
    b = I[2]
    @inbounds begin
        pre = src[e]
        if spiked[pre, b]
            slot = mod(now + delay[e], L) + 1
            Atomix.@atomic slots[post[e], b, slot] += _fp_quantise(eltype(slots), weight[e] * x[pre, b], scale)
        end
    end
end
function _batched_std_scatter!(buf::BatchedRing, conn::SparseCSR, x, spiked, now::Integer)
    backend = get_backend(buf.slots)
    ne = nedges(conn)
    if ne > 0 && !isempty(spiked)
        _batched_std_scatter_kernel!(backend)(
            buf.slots, spiked, conn.src, conn.post, conn.weight, conn.delay, x,
            Int(now), buf.L, buf.scale; ndrange = (ne, size(spiked, 2)),
        )
    end
    return nothing
end
# CPU fast path: threaded per-column row-walk (disjoint slabs, no atomics), mirroring `batched_scatter!`.
function _batched_std_scatter!(
        buf::BatchedRing{<:Array}, conn::SparseCSR{<:Array, <:Array, <:Array, <:Array},
        x::Array, spiked::AbstractArray, now::Integer,
    )
    slots, L, scale = buf.slots, buf.L, buf.scale
    rowptr, post, weight, delay = conn.rowptr, conn.post, conn.weight, conn.delay
    n = Int(now)
    N, B = size(spiked)
    if Threads.nthreads() == 1 || _scatter_work(conn, spiked) < Threads.nthreads() * _SCATTER_MIN_PER_THREAD
        @inbounds for b in 1:B, pre in 1:N
            spiked[pre, b] || continue
            xp = x[pre, b]
            for e in rowptr[pre]:(rowptr[pre + 1] - 1)
                slots[post[e], b, mod(n + delay[e], L) + 1] +=
                    _fp_quantise(eltype(slots), weight[e] * xp, scale)
            end
        end
    else
        Threads.@threads for b in 1:B
            @inbounds for pre in 1:N
                spiked[pre, b] || continue
                xp = x[pre, b]
                for e in rowptr[pre]:(rowptr[pre + 1] - 1)
                    slots[post[e], b, mod(n + delay[e], L) + 1] +=
                        _fp_quantise(eltype(slots), weight[e] * xp, scale)
                end
            end
        end
    end
    return nothing
end

# Scatter before depleting the resource of each firing cell.
function _propagate_nosync!(syn::BatchedSTDState, integ)
    base = _transmission(syn)
    x = _resource(syn)
    pre = _prespikes!(syn, integ)
    _batched_std_scatter!(base.buf, base.conn, x, pre, integ.n)
    U = syn.rule.U
    @. x *= 1 - U * pre
    return nothing
end

_bcompacted_propagate!(syn::BatchedSTDState, active, na, max_na, integ) =
    throw(ArgumentError("STD does not support scatter = :compacted; use scatter = :edge (the default)"))
