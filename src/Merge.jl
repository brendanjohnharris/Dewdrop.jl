# * Projections that share a synapse
# The responses of the built-in synapses to several inputs add up, so projections through the same synapse need one
# synaptic current and one delay ring in total. `init` joins their connections, and the cost of a step then does not
# depend on how many projections describe a network. The network itself keeps its projections as they were given.

_adds_up(::AbstractSynapseModel) = false      # a model of your own may saturate
_adds_up(::Union{CurrentSynapse, DeltaSynapse, ConductanceSynapse, DualExpSynapse, FrozenDualExpSynapse}) = true

# The joined projection of a group comes after all others, which keep their numbers. In the place of each that it contains
# is nothing, or a copy for the monitors, which does not act on the neurons. So recording does not change a run.
struct _Merged <: AbstractSynapseModel end
struct _Observed{S <: AbstractSynapseModel} <: AbstractSynapseModel
    synapse::S
end
_takes(s::_Observed) = _takes(s.synapse)
_make_synstate(arch, ::_Merged, conn, ::Type{T}, N, dt; kw...) where {T} = MergedSyn()
_make_synstate(arch, s::_Observed, conn, ::Type{T}, N, dt; kw...) where {T} = ObservedSyn(_make_synstate(arch, s.synapse, conn, T, N, dt; kw...))
_make_batched_synstate(arch, ::_Merged, conn, ::Type{T}, N, B, dt, over) where {T} = MergedSyn()
_make_batched_synstate(arch, s::_Observed, conn, ::Type{T}, N, B, dt, over) where {T} =
    ObservedSyn(_make_batched_synstate(arch, s.synapse, conn, T, N, B, dt, over))

Base.getproperty(::MergedSyn, name::Symbol) = throw(
    ArgumentError(
        "this projection has no `$name` of its own, since projections with the same synapse run as one. " *
            "Record its synaptic current with `Trace(…; projection = i)`."
    )
)
@inline _syn_one(::MergedSyn, x, vj, gtot, itot) = (vj, gtot, itot)
@inline _is_jump(::MergedSyn) = false
@inline _shunts(::MergedSyn) = false
@inline _deliver!(::MergedSyn, integ) = nothing
@inline _accumulate!(::MergedSyn, gtot, itot, V) = nothing
@inline _decay!(::MergedSyn) = nothing
@inline _propagate_nosync!(::MergedSyn, integ) = nothing
@inline _surrogate_propagate!(::MergedSyn, integ) = nothing
@inline _compacted_propagate!(::MergedSyn, active, na, integ) = nothing
@inline _bcompacted_propagate!(::MergedSyn, active, na, max_na, integ) = nothing

Adapt.@adapt_structure ObservedSyn
@inline _transmission(s::ObservedSyn) = s.inner
@inline _syn_one(s::ObservedSyn, x, vj, gtot, itot) = (_syn_one(s.inner, x, vj, gtot, itot); (vj, gtot, itot))
@inline _shunts(::ObservedSyn) = false
@inline _accumulate!(::ObservedSyn, gtot, itot, V) = nothing
@inline _propagate_nosync!(s::ObservedSyn, integ) = _propagate_nosync!(s.inner, integ)
@inline _surrogate_propagate!(s::ObservedSyn, integ) = _surrogate_propagate!(s.inner, integ)
@inline _compacted_propagate!(s::ObservedSyn, active, na, integ) = _compacted_propagate!(s.inner, active, na, integ)
@inline _bcompacted_propagate!(s::ObservedSyn, active, na, max_na, integ) = _bcompacted_propagate!(s.inner, active, na, max_na, integ)

_recorded(spec) = nothing
_recorded(t::Trace) = t.projection
_recorded(a::Aggregate) = _recorded(a.inner)
_all_recorded(::Nothing) = Int[]
_all_recorded(record) = Int[j for j in map(_recorded, collect(Any, values(record))) if j !== nothing]

# `syn_overrides` gives the synapse of a projection a value for each member, so such a projection runs by itself.
_overridden(::Nothing) = Int[]
_overridden(overrides) = collect(Any, keys(overrides isa NamedTuple ? values(overrides) : overrides))

# Training keeps the projections apart: Enzyme cannot follow types that depend on which synapses are equal.
_merge_projections(net::DewdropNetwork, ::Differentiable, record, overrides) = net
_merge_projections(net::DewdropNetwork, backend, record, overrides) =
    _with_projections(net, _merge_projections(net.projections, _all_recorded(record), _overridden(overrides), net.arch))
# The members of a batch may share their projections, and then share the joined ones. One monitor can record a projection
# of several members in a `block`, so each member gives it a copy for the monitors, also if it shares its synapse with no other.
function _merge_members(nets, record; block = false)
    recorded, done = _all_recorded(record), IdDict{Any, Any}()
    merged = [get!(() -> _merge_projections(net.projections, recorded, Int[], net.arch; block), done, net.projections) for net in nets]
    most = maximum(length, merged)                       # a block of members needs as many projections in each
    return map(nets, merged) do net, ps
        fill = ntuple(_ -> _nothing_left(net.arch, net.n, net.n), most - length(ps))
        return _with_projections(net, isempty(fill) ? ps : (ps..., fill...))
    end
end
_nothing_left(arch, pre, post) = Projection(_Merged(), _empty_csr(arch, pre, post))
_with_projections(net, ps) = ps === net.projections ? net :
    DewdropNetwork((f === :projections ? ps : getfield(net, f) for f in fieldnames(DewdropNetwork))...)
_merge_projections(ps::Union{Tuple{}, Tuple{Any}}, recorded, own, arch; block = false) = ps      # also keeps the types known to the compiler
function _merge_projections(ps::Tuple, recorded, own, arch; block = false)
    merged = _merge_list(Any[ps...], recorded, own, arch, block)
    return merged === nothing ? ps : Tuple(merged)
end
# Takes a list, and not the tuple, so that it compiles once for all networks. Gives `nothing` if there is nothing to merge.
function _merge_list(ps::Vector{Any}, recorded, own, arch, block)
    groups, empty = Vector{Int}[], Int[]
    for (j, p) in pairs(ps)
        _can_merge(p) && !(j in own) || continue
        nedges(p.conn) == 0 && (push!(empty, j); continue)
        k = findfirst(g -> _share_synapse(ps[first(g)], p), groups)
        k === nothing ? push!(groups, [j]) : push!(groups[k], j)
    end
    filter!(g -> (length(g) > 1 || (block && first(g) in recorded)) && sum(j -> nedges(ps[j].conn), g) < typemax(eltype(ps[first(g)].conn.rowptr)), groups)
    isempty(groups) && isempty(empty) && return nothing
    for j in Iterators.flatten((recorded, own))          # past the last one comes the first joined projection
        j in eachindex(ps) || throw(ArgumentError("`Trace` or `syn_overrides` names projection $(repr(j)), but the network has $(length(ps)) projections"))
    end
    merged = copy(ps)
    for g in groups
        conn = length(g) == 1 ? ps[only(g)].conn : _join_connectomes(arch, [ps[j].conn for j in g])
        push!(merged, Projection(ps[first(g)].synapse, conn))
    end
    for j in Iterators.flatten((empty, groups...))
        (; synapse, conn) = ps[j]
        merged[j] = j in recorded ? Projection(_Observed(synapse), conn) : _nothing_left(arch, npre(conn), npost(conn))
    end
    return merged
end
_can_merge(p) = p.plasticity === nothing && _adds_up(p.synapse) && p.conn isa SparseCSR
_share_synapse(p, q) = _same(p.synapse, q.synapse) && typeof(p.conn) === typeof(q.conn) &&
    npre(p.conn) == npre(q.conn) && npost(p.conn) == npost(q.conn)

# Row by row, the connections of each connectome in turn.
function _join_connectomes(arch, conns)
    rows = [Array(c.rowptr) for c in conns]
    rowptr = similar(first(rows))
    rowptr[1] = 1
    for i in 1:(length(rowptr) - 1)
        rowptr[i + 1] = rowptr[i] + sum(r -> r[i + 1] - r[i], rows)
    end
    join(name) = on_architecture(arch, _join_rows(rows, [Array(getfield(c, name)) for c in conns]))
    given = mapreduce(_given, _join_kinds, conns)
    return SparseCSR(
        on_architecture(arch, rowptr), join(:post), join(:weight), join(:delay), join(:src),
        Int(maximum(diff(rowptr); init = 0)), npre(first(conns)), npost(first(conns)), given
    )
end
# One array at a time, so that Enzyme can tell the weights, which may carry derivatives, from the indices.
function _join_rows(rows, values)
    joined = similar(first(values), sum(length, values))
    at = 1
    for i in 1:(length(first(rows)) - 1), (r, x) in zip(rows, values)
        n = Int(r[i + 1] - r[i])
        copyto!(joined, at, x, Int(r[i]), n)
        at += n
    end
    return joined
end
