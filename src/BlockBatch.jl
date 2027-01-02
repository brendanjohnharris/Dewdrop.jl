# * Batching: run B network "members" together. The general execution is block-diagonal: stack the B
# networks into one (ΣN)-neuron network whose connectome is block-diagonal (member b offset by ΣN_{<b}, no
# cross-member edges), solved by the existing scalar engine (no new kernels). This handles distinct
# models / weights / delays / topology across members; each member's block runs independently, at its own
# neuron indices and on its own random stream (so it is bit-identical to that member solved alone on that
# stream). Members that share a connectome without STDP run as the memory-optimal shared-CSR ensemble (`batch=B`)
# or as separate solves instead (`_choose_mode`), with the same results.
#
# Members are produced by `batch(...)`: an explicit vector (of networks or specs), a base + generator
# function, or a parameter sweep over a base. `solve(::NetworkBatch, alg; tspan, …)` materialises the
# members, chooses the mode, and returns a `BatchSolution`; the block-diagonal network addresses its members
# as the `memberK` subpopulations (`bs.raw[:member2]`, `firing_rate(bs.raw, :member1)`).

"""
    NetworkBatch

A batch of `B` network members run together (see [`batch`](@ref)). Each member materialises to a
`DewdropNetwork`. Solved with `solve(batch, alg; tspan, …)`, which returns a [`BatchSolution`](@ref).
"""
struct NetworkBatch{M}
    members::Vector{M}
end
export NetworkBatch

"""
    nmembers(b::NetworkBatch) -> Int

The number of members `B` in the batch.
"""
nmembers(b::NetworkBatch) = length(b.members)

"""
    batch(items::AbstractVector) -> NetworkBatch
    batch(f, base; n) -> NetworkBatch
    batch(base; param = values, …) -> NetworkBatch

Construct a [`NetworkBatch`](@ref) of `B` members, which must be networks or specs to be solved.
- a vector of `DewdropNetwork`s / [`AbstractNetworkSpec`](@ref)s: the members directly;
- a generator: member `i` is `f(base, i)` for `i in 1:n`;
- a parameter sweep over `base`: `B = length(values)`, member `i` sets each `param` to `values[i]` (zipped).
  `cartesian = true` sweeps the Cartesian product.

In a sweep over a built network, `param` is `input` or a parameter of its neuron model, set for every neuron
(also where the model has a per-neuron array); `params` replaces the arrays of a [`Heterogeneous`](@ref) model. In a
sweep over a [`defer`](@ref)red spec, `param` is a keyword of its constructor; `tspan` and `dt` cannot be swept. A
[`freeze`](@ref)d builder is refused, since a parameter may belong to any of its populations: use a generator.
"""
batch(items::AbstractVector) = NetworkBatch(collect(items))
batch(f, base; n::Integer) = NetworkBatch([f(base, i) for i in 1:Int(n)])
export batch, nmembers

# parameter sweep
# Replace whole groups or override arrays first, then apply the scalar changes to each group.
function _setparams(h::Heterogeneous, nt::NamedTuple)
    params = get(nt, :params, h.params)
    rest = _without(nt, (:params, :base))
    base = _setparams(get(nt, :base, h.base), rest)
    kept = _without(params, keys(rest))
    base === h.base && kept === h.params && return h
    return isempty(kept) ? base : Heterogeneous(base, kept)
end
function _setparams(mm::MultiModel, nt::NamedTuple)
    models = get(nt, :models, mm.models)
    rest = _without(nt, (:models, :ranges))
    groups = isempty(rest) ? models : map(m -> _setparams(m, rest), models)
    return MultiModel(groups, get(nt, :ranges, mm.ranges))
end

_without(nt::NamedTuple, ks) = NamedTuple{Tuple(filter(!in(ks), keys(nt)))}(nt)

# apply one member's sweep values. A neuron model varies its own params; on a network a pure `input` sweep
# keeps the same model + connectome (→ the fused Mode-0 ensemble), while a model-param sweep varies the
# model but shares the connectome (→ `:fused` for a plain model, else multi-run). A deferred spec takes the
# values as keywords.
_apply_sweep(base::AbstractNeuronModel, nt::NamedTuple) = _setparams(base, nt)
function _apply_sweep(net::DewdropNetwork, nt::NamedTuple)
    params = _without(nt, (:input,))
    model = isempty(params) ? net.model : _setparams(net.model, params)      # `===` if only `input` varies
    return _respec(net; model = model, input = get(nt, :input, net.input))
end
function _apply_sweep(spec::DeferredNetwork, nt::NamedTuple)
    for k in (:tspan, :dt)
        haskey(nt, k) && throw(ArgumentError("`$k` cannot be swept: `solve` sets it for all members of a batch"))
    end
    return DeferredNetwork(spec.build, merge(spec.kw, nt), spec.label)
end
_apply_sweep(base, nt::NamedTuple) = throw(
    ArgumentError(
        "`$(first(keys(nt)))` cannot be swept over a $(nameof(typeof(base))), where a parameter may belong to any of " *
            "several populations; make each member with a generator, `batch(f, base; n)`, or sweep a built network"
    )
)
# Rebuild a network with named fields replaced, carrying every other field through. The one place that
# knows `DewdropNetwork`'s field list, so a new field cannot be silently dropped by a mode's rebuild.
function _respec(net::DewdropNetwork; kw...)
    over = NamedTuple(kw)
    keep(f) = haskey(over, f) ? over[f] : getfield(net, f)
    model = keep(:model)
    model === net.model || (model = _upload_model(keep(:arch), model))
    new = _network(
        model, net.n; input = keep(:input), tspan = keep(:tspan), arch = keep(:arch),
        schedule = keep(:schedule), drive = keep(:drive), noise = get(over, :noise, nothing), subpops = keep(:subpops),
        positions = keep(:positions), projlabels = keep(:projlabels), stimuli = get(over, :stimuli, nothing),
    )
    # the projections and stimuli of a network are uploaded already, and a second upload could change them
    uploaded(f) = f === :projections || (f in (:stimuli, :noise) && !haskey(over, f))
    return DewdropNetwork((uploaded(f) ? keep(f) : getfield(new, f) for f in fieldnames(DewdropNetwork))...)
end

function batch(base; cartesian::Bool = false, kw...)
    isempty(kw) && throw(ArgumentError("batch(base; param = values, …) needs at least one swept parameter"))
    nt = (; kw...)
    if cartesian
        combos = vec(collect(Iterators.product(values(nt)...)))
        members = [_apply_sweep(base, NamedTuple{keys(nt)}(c)) for c in combos]
    else
        lens = map(length, values(nt))
        n = first(lens)
        all(==(n), lens) || throw(ArgumentError("zipped sweep needs equal-length vectors (got lengths $lens); use cartesian = true"))
        members = [_apply_sweep(base, NamedTuple{keys(nt)}(map(v -> v[i], values(nt)))) for i in 1:n]
    end
    return NetworkBatch(members)
end

# block-diagonal assembly
_expand_input(x::Number, n::Int) = fill(x, n)
function _expand_input(x::AbstractVecOrMat, n::Int)
    length(x) == n || throw(ArgumentError("input length $(length(x)) ≠ N = $n"))
    return vec(on_architecture(CPU(), x))
end

# A common type of all members, such as `Float32` for `Float32` and `Int`, could round some of them.
function _join_inputs(cat, nets, ::Type{T}) where {T}
    xs = [_expand_input(net.input, net.n) for net in nets]
    allequal(eltype.(xs)) && return reduce(cat, xs)
    return reduce(cat, [convert(Vector{T}, x) for x in xs])
end

# a member projection's edges shifted into its block (src/post offset by `off`); the delays pass through as
# they are, so members that mix ms and steps must be resolved first (`_resolve_members`).
function _offset_edges(conn::SparseCSR, off::Int)
    src, post, w, d = _host_edges(conn)
    return [(Int(src[e]) + off, Int(post[e]) + off, w[e], d[e]) for e in 1:nedges(conn)]
end

# The edge arrays as host `Array`s. A member built on a GPU holds them as device arrays, which the
# edge-list comprehensions above would otherwise read one scalar at a time (forbidden under
# `allowscalar(false)`, and ruinous otherwise). A no-op on CPU.
_host_edges(conn::SparseCSR) = (Array(conn.src), Array(conn.post), Array(conn.weight), Array(conn.delay))

# per-member stateful-synapse offset (so block-stacking carries every member's drive)
# A synapse is block-mergeable when its behaviour is fully captured by its edge list + shared scalar params,
# so the B members' projections share one synapse over a concatenated, offset connectome (the default:
# FrozenDualExpSynapse, DualExpSynapse, CUBA/COBA, delta). A synapse that carries its own internal per-member
# wiring is not mergeable: a streaming `PoissonSource` or replayed `SpikeSourceArray` drive holds an
# `extconn` targeting member-local indices `1:N`, so reusing member 1's would leave members 2..B undriven.
# Those get one projection per member, each offset into its block (see `_block_diagonal`).
_block_mergeable(s::AbstractSynapseModel) = !is_source_synapse(s)

# What `init` fits to the delay ring of a projection over `N` neurons of float type `T`: its fixed-point scale and, if
# the weights learn, their bounds.
_ring_fit(::Union{Nothing, STD}, conn, ::Type, N) = (; scale = _ring_scale(conn, N))
function _ring_fit(rule::AbstractPlasticityRule, conn, ::Type{T}, N) where {T}
    fitted, scale = _fit_ring(rule, conn.post, clamp.(conn.weight, T(rule.wmin), T(rule.wmax)), N)
    return (; scale, fitted.wmin, fitted.wmax)
end

# The fit a member needs in a stacked projection, given its `own` and the `coarsest` scale of all members. Scales are
# powers of two, so constant weights that are whole counts at the coarsest scale deliver the same values there as at
# their own: such members (`Float32` weights, mostly) can share one projection.
function _block_fit(p::Projection, own, coarsest)
    own.scale == coarsest && return own
    whole = p.plasticity === nothing && _whole(p, coarsest)
    return whole ? (; scale = coarsest) : own
end

# Shift a synapse's internal wiring into member b's block: targets += `off`, post-dimension grows to `Ntot`.
# Edge-defined synapses carry none → identity. A `PoissonSource` offsets its `extconn`'s post (targets) only;
# sources, weights, delays and `seed` are untouched, so the member's per-source Poisson draw is
# bit-identical to its standalone solve; only the deposit lands in the member's block.
_offset_synapse(syn::AbstractSynapseModel, off::Int, Ntot::Int, arch) = syn
_offset_synapse(p::PoissonSource, off::Int, Ntot::Int, arch) =
    PoissonSource(p.synapse, _shift_post(p.extconn, off, Ntot, arch), p.rate, p.seed)
# the replay pattern is shared verbatim; only the fan-out moves into the member's block
_offset_synapse(s::SpikeSourceArray, off::Int, Ntot::Int, arch) =
    SpikeSourceArray(s.synapse, _shift_post(s.extconn, off, Ntot, arch), s.spikes)
_offset_synapse(s::SynapticInput, off::Int, Ntot::Int, arch) = SynapticInput(s.synapse, s.stimulus, s.targets .+ off)

# A CSR with every post index shifted by `off` and the post dimension grown to `Ntot` (sources / weights /
# delays unchanged), rebuilt on `arch`. Mirrors `_offset_edges` but shifts only the target index.
function _shift_post(conn::SparseCSR, off::Int, Ntot::Int, arch)
    src, post, w, d = _host_edges(conn)
    edges = [(Int(src[e]), Int(post[e]) + off, w[e], d[e]) for e in 1:nedges(conn)]
    return _csr(identity, arch, edges; npre = npre(conn), npost = Ntot, given = _given(conn))
end

# `init` sees only the stacked network, where an index past the member's own neurons is one of the next member.
function _check_member_sizes(net::DewdropNetwork)
    _check_hetero(net.model, net.n)
    foreach(p -> _check_projection(p, net.n), net.projections)
    return nothing
end

# per-member view of the network's stimuli
# The scalar engine evaluates a stimulus at the flat neuron index, batch column 1 and random stream 0. For a
# member of a batch the wrapper puts the member's own values in their place, those the tensor batch would use.
struct MemberStimulus{S, C} <: AbstractStimulus
    stimulus::S
    cell::C       # (; b, stream) of a member solved alone, or a vector of (; i, b, stream) over stacked members
end
Adapt.@adapt_structure MemberStimulus
stim_point(::Type{<:MemberStimulus{S}}) where {S} = stim_point(S)
@inline _member_ctx(cell::NamedTuple, x) = merge(x, cell)
@inline _member_ctx(cells::AbstractVector, x) = merge(x, @inbounds cells[x.i])
@inline stim_current(s::MemberStimulus, x) = stim_current(s.stimulus, _member_ctx(s.cell, x))
@inline stim_kick(s::MemberStimulus, x) = stim_kick(s.stimulus, _member_ctx(s.cell, x))
@inline stim_conductance(s::MemberStimulus, x) = stim_conductance(s.stimulus, _member_ctx(s.cell, x))
@inline stim_noise(s::MemberStimulus, x) = stim_noise(s.stimulus, _member_ctx(s.cell, x))
_step_limit(s::MemberStimulus, nsteps) = _step_limit(s.stimulus, nsteps)
_check_rates(s::MemberStimulus, columns, dt) = _check_rates(s.stimulus, columns, dt)
stim_upload(s::MemberStimulus, arch) = MemberStimulus(s.stimulus, on_architecture(arch, s.cell))   # the member has uploaded its own

# drive, noise and stimuli in the order `_assemble_stimuli` gives them, each wrapped for `cell`; and the same for the
# stimulus of a synapse
_member_stimuli(net::DewdropNetwork, cell) =
    map(s -> MemberStimulus(s, cell), (_opt_stim(net.drive)..., _opt_stim(net.noise)..., net.stimuli...))
_member_synapse(s::AbstractSynapseModel, cell) = s
_member_synapse(s::SynapticInput, cell) = SynapticInput(s.synapse, MemberStimulus(s.stimulus, cell), s.targets)

"""
    _block_diagonal(nets; streams = 0:(length(nets) - 1)) -> DewdropNetwork

Stack networks `nets` into one block-diagonal network: member `b` occupies a contiguous block (no
cross-member edges), so the scalar engine runs the B members independently. Members must have the same number
of projections. Stimuli see the neuron index within the member, and member `b` draws from the random stream
`streams[b]`. Per-member ranges are recorded as `memberK` subpops.
"""
_block_diagonal(nets::AbstractVector{<:DewdropNetwork}; kw...) = first(_stack_members(nets; kw...))

# What each member gives its projections by itself: the lead and the ring scale of the group of each, or `nothing` without
# groups. Groups whose weights are whole counts at the coarsest scale of all members deliver the same values there.
function _member_groups(nets, backend)
    found = IdDict{Any, Any}()
    sharings = [get!(() -> _find_sharing(net.projections, backend, net.n, nothing), found, net.projections) for net in nets]
    any(isnothing, sharings) && return nothing
    groups = [[_can_share(p) ? (; lead = s.first[j], scale = s.scale[j]) : nothing for (j, p) in pairs(net.projections)] for (net, s) in zip(nets, sharings)]
    for lead in eachindex(first(groups))
        mine = [findall(g -> g !== nothing && g.lead == lead, gs) for gs in groups]
        coarsest = minimum(gs[js[1]].scale for (gs, js) in zip(groups, mine) if !isempty(js); init = Inf)
        for (net, gs, js) in zip(nets, groups, mine)
            isempty(js) || gs[js[1]].scale == coarsest || !all(j -> _whole(net.projections[j], coarsest), js) || (gs[js] .= Ref((; lead, scale = coarsest)))
        end
    end
    return groups
end
_whole(p, scale) = all(w -> isinteger(w * scale), Array(p.conn.weight))

# The block network, where it holds the projections of the members (`place[b, j]` for projection `j` of member `b`), and
# which of them share a synapse, as they do in the run of each member by itself.
function _stack_members(nets; streams = 0:(length(nets) - 1), backend = nothing)
    isempty(nets) && throw(ArgumentError("batch needs at least one member"))
    B = length(nets)
    arch = first(nets).arch
    all(net -> net.arch == arch, nets) || throw(ArgumentError("block batch: all members must share the architecture"))
    nproj = length(first(nets).projections)
    all(net -> length(net.projections) == nproj, nets) ||
        throw(ArgumentError("block batch: every member must have the same number of projections (got $(unique([length(net.projections) for net in nets])))"))

    Ns = [net.n for net in nets]
    offs = [0; cumsum(Ns)[1:(end - 1)]]   # exclusive prefix sum of member sizes (member b's base offset)
    Ntot = sum(Ns)
    foreach(_check_member_sizes, nets)
    model = _combine_models([net.model for net in nets], Ns, arch; stacked = true)
    input = _join_inputs(vcat, nets, float_type(model))
    # Stacked projections: members share one projection over their concatenated, offset edges when they agree in
    # everything the projection holds once. That is the synapse and the learning rule (otherwise members
    # differing in a constant would all run member 1's), and the weight type, scale and weight limits of the
    # delay ring (otherwise a member's input would depend on the others). A non-mergeable synapse (a
    # streaming drive) always gets one projection per member, offset into its block, so every member is driven
    # by its own source rather than member 1's.
    cells = on_architecture(arch, [(; i, b, stream = Int(streams[b])) for b in 1:B for i in 1:Ns[b]])
    projlist, place = Projection[], zeros(Int, B, nproj)
    groups, keys_of = _member_groups(nets, backend), Any[]
    Ts = [float_type(net.model) for net in nets]
    fits = IdDict{Any, NamedTuple}()       # members may share a connectome
    for j in 1:nproj
        ps = [net.projections[j] for net in nets]
        own = map(ps, Ts, Ns) do p, T, N
            get!(() -> _ring_fit(p.plasticity, p.conn, T, N), fits, (p.conn, p.plasticity, T))
        end
        coarsest = minimum(fit -> fit.scale, own)
        function stack(bs)
            p = ps[first(bs)]
            edges = reduce(vcat, [_offset_edges(ps[b].conn, offs[b]) for b in bs])
            syn = _member_synapse(_offset_synapse(p.synapse, offs[first(bs)], Ntot, arch), cells)
            given = mapreduce(b -> _given(ps[b].conn), _join_kinds, bs)
            return Projection(syn, _csr(identity, arch, edges; npre = Ntot, npost = Ntot, given); plasticity = p.plasticity)
        end
        shared = map(1:B) do b
            p = ps[b]
            _block_mergeable(p.synapse) || return b
            group = groups === nothing ? nothing : groups[b][j]
            return (p.synapse, p.plasticity, eltype(p.conn.weight), something(group, _block_fit(p, own[b], coarsest)))
        end
        for key in unique(shared)
            bs = findall(isequal(key), shared)
            proj = stack(bs)
            # under STDP the fit also depends on the largest weight of the projection, which another member may hold
            same = proj.plasticity === nothing || _ring_fit(proj.plasticity, proj.conn, float_type(model), Ntot) == own[first(bs)]
            for (members, p) in (same ? [(bs, proj)] : [([b], stack([b])) for b in bs])
                push!(projlist, p)
                push!(keys_of, key isa Tuple && groups !== nothing && groups[first(members)][j] !== nothing ? (key[1], key[4]) : nothing)
                place[members, j] .= length(projlist)
            end
        end
    end
    projs = Tuple(projlist)
    subpops = NamedTuple(Symbol("member", b) => (offs[b] + 1):(offs[b] + Ns[b]) for b in 1:B)
    # The members have the same drive, noise and stimuli (`_check_uniform_members`), so member 1's serve all of
    # them, evaluated per neuron at the member's own index and stream.
    net = _network(
        model, Ntot; input = input, tspan = first(nets).tspan, arch = arch,
        schedule = first(nets).schedule, projections = projs, subpops = subpops,
        stimuli = _member_stimuli(first(nets), cells)
    )
    groups === nothing && return net, place, nothing
    leads = [k === nothing ? i : k[2].lead == 0 ? 0 : findfirst(isequal(k), keys_of) for (i, k) in pairs(keys_of)]
    return net, place, Sharing(leads, [k === nothing ? NaN : k[2].scale for k in keys_of])
end

# the unified batch result
"""
    BatchSolution

The result of solving a [`NetworkBatch`](@ref): per-member per-neuron spike counts (`bs[b]`) over a shared
`duration`, the execution `mode` that ran, and `raw` (the underlying solution(s) for full access).
`firing_rate(bs)` gives the per-member rates.

`raw` depends on the mode: a [`BatchedSolution`](@ref) with one column per member (`:shared`, `:fused`), a
vector with the [`DewdropSolution`](@ref) of each member (`:multirun`), or the `DewdropSolution` of the stacked
network, where member 2 is the subpopulation `:member2` (`:block`).
"""
struct BatchSolution{T, D, R}
    spike_counts::Vector{Vector{T}}   # always host-resident: every mode collects (a device run included)
    duration::D                       # the member float type, so `firing_rate` keeps the model's precision
    mode::Symbol
    raw::R
end
Base.getindex(bs::BatchSolution, b::Integer) = bs.spike_counts[b]
Base.length(bs::BatchSolution) = length(bs.spike_counts)
nmembers(bs::BatchSolution) = length(bs.spike_counts)
firing_rate(bs::BatchSolution) = [sc ./ bs.duration for sc in bs.spike_counts]
firing_rate(bs::BatchSolution, b::Integer) = bs.spike_counts[b] ./ bs.duration
export BatchSolution

# execution modes (all reuse existing engines; only fused Mode A would touch a kernel)
_materialize_member(net::DewdropNetwork, alg, tspan) = tspan === nothing ? net : _respec(net; tspan = tspan)
_materialize_member(spec::AbstractNetworkSpec, alg, tspan) = materialize(spec, alg; tspan = tspan)
_materialize_member(m, alg, tspan) = throw(
    ArgumentError(
        "a batch member must be a DewdropNetwork or a network spec to be solved (got $(typeof(m))); " *
            "make each member with a generator, `batch(f, base; n)`"
    )
)

# Equality by content. Members built one by one hold equal data in distinct arrays, and on a device even the
# same host array is uploaded once per member. `isequal`: 0.0 and -0.0 can give different results, a NaN and itself cannot.
# So can 5.0 and 5.0f0, in an array too.
_same(::WeightKind, ::WeightKind) = true         # 1.0 and 1.0u"mV" give the same run
_same(a::AbstractArray, b::AbstractArray) =
    a === b || (eltype(a) === eltype(b) && size(a) == size(b) && isequal(on_architecture(CPU(), a), on_architecture(CPU(), b)))
function _same(a, b)
    a === b && return true
    typeof(a) === typeof(b) || return !(a isa Number) && isequal(a, b)
    (fieldcount(typeof(a)) == 0 || a isa Union{BigInt, BigFloat}) && return isequal(a, b)          # a big number holds a pointer
    return all(i -> _same(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end

# What counts is the run: the key of a seed, given or not, and the samples of a series, whose times `_check_member_input` checks.
_same(a::D, b::D) where {D <: Union{PoissonDrive, InhomogeneousPoisson}} =
    _same((a.rate, a.weight, a.seed), (b.rate, b.weight, b.seed))
_same(a::WhiteNoise, b::WhiteNoise) = _same((a.σ, a.seed), (b.σ, b.seed))
_same(a::TimedArray{P}, b::TimedArray{P}) where {P} = _same(a.data, b.data)
_same(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(_same, a, b))

# Every execution mode keys these off member 1, and none of them is expressible per member, so a
# member that differs is refused rather than silently replaced. Per-member external input belongs in
# `input` (which is per member), or in a per-member projection via `drive!` / `PoissonSource`.
function _check_uniform_members(nets)
    length(nets) <= 1 && return nothing
    for (field, what) in ((:drive, "drive"), (:noise, "noise"), (:stimuli, "stimuli"), (:schedule, "schedule"))
        vals = [getfield(n, field) for n in nets]
        all(v -> _same(v, first(vals)), vals) || throw(
            ArgumentError(
                "batch members differ in `$what`, which is not expressible per member; give every member the " *
                    "same `$what` and vary `input` (per member) or attach a per-member projection instead"
            )
        )
    end
    b = findfirst(n -> !_same_window(n.tspan, nets[1].tspan), nets)
    b === nothing || throw(
        ArgumentError(
            "batch members must cover one time window, but member 1 has tspan = $(nets[1].tspan) and " *
                "member $b has $(nets[b].tspan); pass `tspan` to `solve` to set it for all members"
        )
    )
    return nothing
end

_same_window(a::Tuple{A, A}, b::Tuple{B, B}) where {A, B} = A.(b) == a || B.(a) == b   # each is stored in its model's float type

# The tensor modes also take these from member 1. `:fused` compares the models itself.
function _check_tensor_members(nets, mode)
    for field in (mode === :shared ? (:n, :projections, :subpops, :model) : (:n, :projections, :subpops))
        b = findfirst(n -> !_same(getfield(n, field), getfield(nets[1], field)), nets)
        b === nothing || throw(
            ArgumentError(
                "mode = :$mode needs members with the same `$field`, but members 1 and $b differ in it; " *
                    "use mode = :multirun or :block"
            )
        )
    end
    return nothing
end

# The checks of `init` on a member's input. In `:multirun` and `:block` it reaches the engine behind a
# `MemberStimulus` or stacked, where `init` cannot make them.
function _check_member_input(net, alg, B)
    dt = float_type(net.model)(alg.dt)
    net.input isa AbstractMatrix && size(net.input, 2) != 1 &&
        throw(ArgumentError("the `input` of a batch member must be a scalar or a per-neuron vector (got a $(size(net.input)) matrix)"))
    nsteps = round(Int, (net.tspan[2] - net.tspan[1]) / dt)
    _check_drive(net.drive, dt)
    extras = (_opt_stim(net.noise)..., net.stimuli...)
    _validate_stimuli((ConstantCurrent(net.input), extras...), net.n, nsteps, dt)
    _check_clocks(extras, net.projections, net.tspan[1], alg.dt, nsteps)
    foreach(p -> _check_synapse(p.synapse, net.n, nsteps, dt), net.projections)
    for s in extras
        s isa ConstantCurrent && s.input isa AbstractMatrix && size(s.input, 2) != B &&
            throw(ArgumentError("input matrix $(size(s.input)) ≠ (N, B) = ($(net.n), $B)"))
    end
    return nothing
end

# pick the mode from what varies across members (cheap `===` identity checks).
function _choose_mode(nets)
    length(nets) ≤ 1 && return :block
    nets[1].schedule == default_schedule() || return :multirun    # only the scalar engine runs another one
    shared = all(n -> n.projections === nets[1].projections && n.n == nets[1].n, nets)
    shared || return :block                                   # distinct topology → block-diagonal
    all(p -> p.plasticity === nothing || _batch_plastic_supported(p.plasticity), nets[1].projections) ||
        return :block                                         # STDP: every member has its own weights
    # one tensor batch has one subpopulation registry; equal `MultiModel`s could share it (`mode = :shared`), but
    # keep their separate solutions in `bs.raw`
    all(n -> n.subpops == nets[1].subpops && !(n.model isa MultiModel), nets) || return :multirun
    all(n -> n.model === nets[1].model, nets) && return :shared   # same model too → fused Mode-0 ensemble
    # shared connectome, per-member model: prefer fused Mode A (one launch, O(edges)) if the model type is
    # uniform and its values can be stored per member; else the shared-connectome multi-run.
    M = typeof(nets[1].model)
    fuses = !(nets[1].model isa Heterogeneous) && all(n -> typeof(n.model) === M, nets) &&
        isnothing(_fusion_error(nets, _swept_fields(nets)))
    return fuses ? :fused : :multirun
end

function _fusion_error(nets, fields)
    isempty(fields) && return nothing
    nets[1].model isa MultiModel && return ArgumentError(":fused cannot sweep a MultiModel. Use mode = :multirun.")
    nets[1].arch isa CPU || all(f -> all(n -> isbits(getfield(n.model, f)), nets), fields) ||
        return ArgumentError(":fused needs isbits values in the per-member arrays on a device. Use mode = :multirun.")
    return nothing
end

# The fields in which the models of the members differ, all of one type.
function _swept_fields(nets)
    model = nets[1].model
    return filter(f -> !all(n -> _same(getfield(n.model, f), getfield(model, f)), nets), fieldnames(typeof(model)))
end

# Each member with its delays in steps at its own `dt`, as `init` resolves them for the member alone. A
# connectome that members share is resolved once and stays shared.
function _resolve_members(nets, alg)
    resolved = IdDict{Any, Any}()
    return map(nets) do net
        dt = float_type(net.model)(alg.dt)
        projs = map(net.projections) do p
            conn = get!(() -> _resolve_delays(p.conn, dt), resolved, (p.conn, dt))
            return Projection(p.synapse, conn; plasticity = p.plasticity)
        end
        return _respec(net; projections = projs)
    end
end

# The initial condition of each member, as the tensor batch reads `v0`: an interval is drawn on the member's
# own stream, a vector holds one value per neuron of a member (the same for all) or of all members in a row,
# and a matrix one column per member.
_member_v0(v0, nets, streams, seed) = fill(v0, length(nets))
function _member_v0(v0::Tuple{<:Real, <:Real}, nets, streams, seed)
    return map(nets, streams) do net, stream               # drawn on the device, which rounds unlike the host
        V = allocate(net.arch, float_type(net.model), net.n, 1)
        _init_batched_voltage!(V, nothing, v0, eltype(V), seed, on_architecture(net.arch, [Int(stream)]))
        return vec(on_architecture(CPU(), V))
    end
end
function _member_v0(v0::AbstractVecOrMat, nets, streams, seed)
    Ns = [net.n for net in nets]
    host = on_architecture(CPU(), v0)
    cols = if v0 isa AbstractVector && all(==(length(v0)), Ns)
        [host for _ in Ns]
    elseif length(v0) == sum(Ns) && (v0 isa AbstractVector || all(==(size(v0, 1)), Ns))
        [vec(host)[(e - n + 1):e] for (n, e) in zip(Ns, cumsum(Ns))]
    else
        throw(
            DimensionMismatch(
                "v0 has size $(size(v0)); expected one value per neuron of a member (N = $(join(unique(Ns), ", "))) " *
                    "or of all $(length(nets)) members ($(sum(Ns)) values)"
            )
        )
    end
    return [Vector{float_type(net.model)}(c) for (net, c) in zip(nets, cols)]
end

# The two tensor modes share a connectome and carry one input column per member.
function _solve_tensor(nets, alg, mode; input = nothing, kwargs...)
    B = length(nets)
    prob = mode === :shared ? first(nets) : _fused_network(nets)
    inputmat = input === nothing ? _join_inputs(hcat, nets, float_type(prob.model)) : input
    bsol = solve(prob, alg; batch = B, input = inputmat, kwargs...)
    return BatchSolution([collect(view(bsol.spike_count, :, b)) for b in 1:B], bsol.nsteps * bsol.dt, mode, bsol)
end

# Mode A-lite (multi-run): B separate scalar solves, each with its own model and projections. Members that
# share a connectome share its resolved arrays: Mode-A memory (O(edges)) with no kernel changes.
# The B solves are independent and a shared connectome is read-only, so `threads` runs them in parallel
# (a large member can also use spare threads). `threads = :auto` threads when there are
# ≥2 members and >1 thread.
function _solve_multirun(nets, alg; streams, v0 = nothing, v0_seed, threads = :auto, kwargs...)
    runs = map(enumerate(_resolve_members(nets, alg))) do (b, net)
        cell = (; b, stream = streams[b])
        projections = map(p -> Projection(_member_synapse(p.synapse, cell), p.conn, p.plasticity), net.projections)
        return _respec(net; drive = nothing, noise = nothing, stimuli = _member_stimuli(net, cell), projections)
    end
    v0s = _member_v0(v0, nets, streams, v0_seed)
    dothread = threads === true || (threads === :auto && length(nets) ≥ 2 && Threads.nthreads() > 1)
    sols = Vector{Any}(undef, length(nets))
    run!(b, inner) = (sols[b] = _solve(runs[b], alg, inner; v0 = v0s[b], kwargs...))
    if dothread
        full = length(runs) - length(runs) % Threads.nthreads()
        Threads.@threads for b in 1:full
            run!(b, false)                                    # the members occupy every thread
        end
        Threads.@threads for b in (full + 1):length(runs)
            run!(b, true)                                     # fewer members than threads: they share the spare ones
        end
    else
        foreach(b -> run!(b, true), eachindex(runs))
    end
    return BatchSolution([collect(s.spike_count) for s in sols], duration(first(sols)), :multirun, sols)
end

# Fused Mode A, per-member params in the (N,B) megakernel: one shared connectome, a `BatchedModel` with
# per-member override arrays, one fused launch. Best of both (fused throughput + O(edges) memory); needs a
# uniform model type across members.
function _fused_network(nets)
    base = first(nets)
    M = typeof(base.model)
    all(net -> typeof(net.model) === M, nets) ||
        throw(ArgumentError(":fused needs a uniform neuron-model type across members (got $(unique([typeof(net.model) for net in nets])))"))
    base.model isa Heterogeneous && throw(ArgumentError(":fused cannot sweep a Heterogeneous model. Use mode = :multirun."))
    fields = _swept_fields(nets)
    err = _fusion_error(nets, fields)
    isnothing(err) || throw(err)
    isempty(fields) && return base
    params = NamedTuple{fields}(map(f -> [getfield(net.model, f) for net in nets], fields))
    return _respec(base; model = BatchedModel(base.model, params, _complete))
end

# Mode B, block-diagonal: stack the B members into one network, one scalar solve.
function _solve_block(nets, alg; streams, v0 = nothing, v0_seed, record = nothing, kwargs...)
    stacked, place, sharing = _stack_members(_resolve_members(nets, alg); streams, backend = get(kwargs, :backend, nothing))
    record === nothing || (record = map(spec -> _stacked_spec(spec, stacked, place), record))
    v0s = _member_v0(v0, nets, streams, v0_seed)
    v = first(v0s) isa AbstractVector ? reduce(vcat, v0s) : v0
    sol = solve(stacked, alg; v0 = v, record = record, _sharing = sharing, kwargs...)
    Ns = [net.n for net in nets]
    offs = [0; cumsum(Ns)[1:(end - 1)]]   # exclusive prefix sum of member sizes (member b's base offset)
    return BatchSolution(
        [collect(sol.spike_count[(offs[b] + 1):(offs[b] + Ns[b])]) for b in eachindex(nets)],
        duration(sol), :block, sol
    )
end

# A monitor names projection `j` of a member; that of the block network names the one that holds `j` of all it records.
_stacked_spec(spec, net, place) = spec
# An aggregate over all neurons reduces each member on its own, as in the other modes.
function _stacked_spec(a::Aggregate, net, place)
    inner = _stacked_spec(a.inner, net, place)
    if inner.of === :all || inner.of isa Colon
        inner = _select_units(inner, _Members([net.subpops[Symbol(:member, b)] for b in axes(place, 1)]))
    end
    return Aggregate(inner, a.reducer, a.every, a.bin)
end
_select_units(t::Trace, of) = Trace(t.var, of, t.projection, t.every, t.bin)
_select_units(s::Spikes, of) = Spikes(of, s.every, s.bin)
function _stacked_spec(t::Trace, net, place)
    j = t.projection
    j === nothing && return t
    j in axes(place, 2) ||
        throw(ArgumentError("a monitor reads `$(t.var)` of projection $j, but a member of the batch has $(size(place, 2))"))
    of = _resolve_of(CPU(), t.of, net.subpops)
    reads(name) = of isa Colon || t.of === name || any(in(net.subpops[name]), of)      # by name, a member without neurons too
    held = unique(place[b, j] for b in axes(place, 1) if reads(Symbol("member", b)))
    length(held) > 1 && throw(
        ArgumentError(
            "cannot record projection $j of these members in one monitor, since they do not share it. Give each member a " *
                "monitor of its own (`of = :member1`), or use mode = :multirun"
        )
    )
    return Trace(t.var, t.of, get(held, 1, place[1, j]), t.every, t.bin)
end

"""
    solve(b::NetworkBatch, alg; tspan = nothing, mode = :auto, streams = 0:(B - 1), v0 = nothing,
          v0_seed, threads = :auto, kwargs…) -> BatchSolution

Solve all members, returning a [`BatchSolution`](@ref). `mode = :auto` routes by what varies:
- `:shared`, one fused ensemble: only `input`;
- `:fused`, one fused ensemble with per-member parameters: also the parameter values of a plain neuron model;
- `:multirun`, one solve per member (in parallel, unless `threads = false`): the model in any other way, or the
  subpopulations. Also for [`MultiModel`](@ref) members with one connectome, and for any schedule other than the
  default;
- `:block`, one block-diagonal network: the connectome. Also for members with [`STDP`](@ref).

Force one with `mode = …`; a mode that cannot hold the members is refused. The members must have the same `drive`,
`noise`, `stimuli`, `schedule`, and time window; `tspan` sets the window of all members, built networks included.

The result of a member does not depend on the mode. Member `b` draws its random input, and a `(lo, hi)` `v0`, from
the stream `streams[b]`: member 1 equals its own [`solve`](@ref), and `streams = zeros(Int, B)` gives all members the
same draws. The spikes of a [`PoissonSource`](@ref) follow its seed alone. `v0` is a scalar, a `(lo, hi)` interval, a
vector over the neurons of a member (the same for all) or of all members in a row, or an `(N, B)` matrix. Other
keywords, such as `record` and `sync_every`, go to the underlying `solve`; `syn_overrides`, and `input` for
members that share one, need `:shared` or `:fused`, and `model_overrides` needs `:shared`.
"""
function CommonSolve.solve(
        b::NetworkBatch, alg::FixedStep; tspan = nothing, mode::Symbol = :auto,
        threads = :auto, streams = nothing, v0 = nothing, v0_seed::Integer = 0x05eed00d % UInt64, kwargs...
    )
    isempty(b.members) && throw(ArgumentError("a batch needs at least one member"))
    haskey(kwargs, :batch) && throw(ArgumentError("`batch` is the number of members and cannot be passed to `solve`"))
    nets = DewdropNetwork[_materialize_member(m, alg, tspan) for m in b.members]
    v0 = to_voltage(v0)
    B = length(nets)
    str = collect(Int, streams === nothing ? (0:(B - 1)) : streams)
    length(str) == B || throw(ArgumentError("streams has length $(length(str)), but the batch has $B members"))
    _check_uniform_members(nets)
    foreach(net -> _check_member_input(net, alg, B), nets)
    m = mode === :auto ? _choose_mode(nets) : mode
    if m === :block && any(_has_rows, nets)
        mode === :auto || throw(ArgumentError("Block offsets require stored connections. Use mode = :multirun for calculated rows."))
        m = :multirun
    end
    data = (:input, :model_overrides, :syn_overrides)
    kwargs = NamedTuple(k => v for (k, v) in kwargs if !(k in data && v === nothing))      # `nothing` is the default
    for k in filter(in(keys(kwargs)), data)
        fused = k !== :model_overrides                      # there `:fused` holds the members' own parameters
        m === :shared || (fused && m === :fused) || throw(
            ArgumentError(
                "`$k` needs members with one " * (fused ? "connectome (mode = :shared or :fused)" : "model and connectome (mode = :shared)") *
                    ", but this batch runs with mode = :$m; give each member its own values instead"
            )
        )
    end
    get(kwargs, :input, nothing) === nothing || allequal(net.input for net in nets) ||
        throw(ArgumentError("`input` would replace the inputs of the members, which differ"))
    if m === :shared || m === :fused
        _check_tensor_members(nets, m)
        # the tensor batch reads every other form of `v0` itself
        split = v0 isa AbstractVector && length(v0) != nets[1].n
        v = split ? reduce(hcat, _member_v0(v0, nets, str, v0_seed)) : v0
        return _solve_tensor(nets, alg, m; streams = str, v0 = v, v0_seed, kwargs...)
    end
    m === :multirun && return _solve_multirun(nets, alg; streams = str, v0, v0_seed, threads, kwargs...)
    m === :block && return _solve_block(nets, alg; streams = str, v0, v0_seed, kwargs...)
    throw(ArgumentError("unknown batch mode :$m (use :auto / :shared / :multirun / :fused / :block)"))
end
