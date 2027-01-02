# * Projections that share a synapse
# The responses of the built-in synapses to several inputs add up, so projections through the same synapse need one
# synaptic current and one delay ring in total. Each keeps its own connections and deposits them into the shared ring. The
# cost for each neuron then depends on the number of different synapses, and not on that of projections.

_adds_up(::AbstractSynapseModel) = false      # a model of your own may saturate
_adds_up(::Union{CurrentSynapse, DeltaSynapse, ConductanceSynapse, DualExpSynapse, FrozenDualExpSynapse}) = true

# For each projection, the first one of its group, or 0 if it needs no state, and the scale of its ring, or `NaN` if it has
# a ring of its own. Both follow from the network alone, so that a member of a batch runs alike in every mode.
struct Sharing
    first::Vector{Int}
    scale::Vector{Float64}
end

# A ring holds weights to about 16 digits of the largest input of a neuron. Projections share one only if this loses at most
# `_SHARED_RANGE` of the precision that each would have by itself. A scale leaves room for `_FP_SAFETY` times the largest
# input, so half as many projections cannot exceed what the ring holds.
const _SHARED_RANGE = 2.0^16
function _sharing(ps, N; apart = ())
    n = length(ps)
    sharing = Sharing(collect(1:n), fill(NaN, n))
    groups = NamedTuple{(:members, :low, :high), Tuple{Vector{Int}, Base.RefValue{Float64}, Base.RefValue{Float64}}}[]
    for (j, p) in enumerate(ps)
        _can_share(p) && !(j in apart) || continue
        nedges(p.conn) == 0 && (sharing.first[j] = 0; continue)
        scale = _ring_scale(p.conn, N)
        k = findfirst(groups) do g
            _same(ps[first(g.members)].synapse, p.synapse) && length(g.members) < _FP_SAFETY ÷ 2 &&
                max(g.high[], scale) ≤ _SHARED_RANGE * min(g.low[], scale)
        end
        k === nothing && (push!(groups, (; members = Int[], low = Ref(scale), high = Ref(scale))); k = length(groups))
        g = groups[k]
        push!(g.members, j)
        g.low[], g.high[] = min(g.low[], scale), max(g.high[], scale)
    end
    for g in groups
        sharing.first[g.members] .= first(g.members)
        sharing.scale[g.members] .= g.low[]
    end
    return sharing
end
_can_share(p::Projection) = p.plasticity === nothing && _adds_up(p.synapse) && _can_share(p.conn)
_can_share(c::SparseCSR) = eltype(c.weight) <: Base.IEEEFloat

# What `init` uses: nothing for a single projection, whose type the compiler then knows, and in training, since Enzyme
# cannot follow types that depend on which synapses are equal.
_find_sharing(::Union{Tuple{}, Tuple{Any}}, backend, N, overrides) = nothing
_find_sharing(::Tuple{Any, Any, Vararg}, ::Differentiable, N, overrides) = nothing
_find_sharing(ps::Tuple, backend, N, overrides) = _sharing(ps, N; apart = _overridden(overrides))
# `syn_overrides` gives the synapse of a projection values for each member, so it needs a state of its own.
_overridden(::Nothing) = ()
_overridden(overrides) = [j for (j, params) in pairs(overrides isa NamedTuple ? values(overrides) : overrides) if !isempty(params)]

# The states of all projections. `make(j, p, conn, options)` makes that of `p`, number `j`, whose delays are in steps in
# `conn`. It works on lists, so that it compiles once for all networks.
_make_synstates(make, ps::Tuple, sharing::Sharing, record, dt) = Tuple(_list_synstates(make, Any[ps...], sharing, record, dt))
function _list_synstates(make, ps::Vector{Any}, sharing, record, dt)
    (; first, scale) = sharing
    recorded = _recorded_projections(record)
    conns = Any[_resolve_delays(p.conn, dt) for p in ps]
    states = Any[]
    for (j, conn) in enumerate(conns)
        own(options = (;)) = make(j, ps[j], conn, options)
        group = findall(==(first[j]), first)
        if first[j] == 0
            push!(states, j in recorded ? own() : SharedSyn(nothing, nothing, conn, nothing, 1:0))
        elseif length(group) == 1
            push!(states, isnan(scale[j]) ? own() : own((; scale = scale[j])))
        else
            lead = j == first[j] ? own((; scale = scale[j], longest = maximum(k -> Int(_max_delay(conns[k])), group))) : nothing
            ring = lead === nothing ? states[first[j]].buf : lead.buf
            push!(states, SharedSyn(lead, ring, conn, j in recorded ? own() : nothing, _source_rows(conn)))
        end
    end
    return states
end
_recorded(spec) = nothing
_recorded(t::Trace) = t.projection
_recorded(a::Aggregate) = _recorded(a.inner)
_recorded_projections(::Nothing) = ()
_recorded_projections(record) = [_recorded(spec) for spec in values(record)]

# A current of the group must not pass for one of the projection.
function Base.getproperty(s::SharedSyn, name::Symbol)
    name in (:lead, :buf, :conn, :own, :rows) && return getfield(s, name)
    own = getfield(s, :own)
    own === nothing || return getproperty(own, name)
    throw(
        ArgumentError(
            "this projection has no `$name` of its own, since it shares its synapse with others. " *
                "Record its synaptic current with `Trace(…; projection = i)`."
        )
    )
end
@inline _transmission(s::SharedSyn) = s.own                  # for monitors, which read nothing else of it
@inline _both(f::F, s::SharedSyn, args...) where {F} =
    (s.lead === nothing || f(s.lead, args...); s.own === nothing || f(s.own, args...); nothing)
@inline _is_jump(s::SharedSyn) = s.lead !== nothing && _is_jump(s.lead)
@inline _deliver!(s::SharedSyn, integ) = _both(_deliver!, s, integ)
@inline _deliver_jump!(s::SharedSyn, integ) = s.lead === nothing ? nothing : _deliver_jump!(s.lead, integ)
@inline _accumulate!(s::SharedSyn, gtot, itot, V) = s.lead === nothing ? nothing : _accumulate!(s.lead, gtot, itot, V)
@inline _decay!(s::SharedSyn) = _both(_decay!, s)

# Deposits go to the shared ring, and to that of the copy.
struct _Deposit{R, C} <: AbstractSynapseState
    buf::R
    conn::C
end
@inline _deposits(f::F, s::SharedSyn, args...) where {F} =
    (s.buf === nothing || f(_Deposit(s.buf, s.conn), args...); s.own === nothing || f(s.own, args...); nothing)
@inline function _propagate_nosync!(s::SharedSyn, integ)
    s.buf === nothing || _scatter_nosync!(s.buf, s.conn, integ.spiked, integ; s.rows)
    return s.own === nothing ? nothing : _propagate_nosync!(s.own, integ)
end
# The neurons with connections, often one population of many, so that a step need not look at all for spikes.
_source_rows(conn) = 1:npre(conn)
function _source_rows(conn::SparseCSR{<:Array})
    (; rowptr) = conn
    nedges(conn) == 0 && return 1:0
    return (searchsortedlast(rowptr, rowptr[1])):(searchsortedfirst(rowptr, rowptr[end]) - 1)
end
@inline _compacted_propagate!(s::SharedSyn, active, na, integ) = _deposits(_compacted_propagate!, s, active, na, integ)
@inline _bcompacted_propagate!(s::SharedSyn, active, na, max_na, integ) = _deposits(_bcompacted_propagate!, s, active, na, max_na, integ)

# What the step of a cell reads: the state of a group once, and the copies without an effect on the neuron.
struct _Watched{S, O} <: AbstractSynapseState
    lead::S
    own::O
end
Adapt.@adapt_structure _Watched
@inline _cell_state(s::SharedSyn) = s.own === nothing ? s.lead : _Watched(s.lead, s.own)
@inline _syn_one(::Nothing, x, vj, gtot, itot) = (vj, gtot, itot)
@inline function _syn_one(s::_Watched, x, vj, gtot, itot)
    after = _syn_one(s.lead, x, vj, gtot, itot)
    _syn_one(s.own, x, vj, gtot, itot)
    return after
end
@inline _shunts(s::_Watched) = _shunts(s.lead)

# Moved one by one, each would get a ring of its own.
function _adapt_synstates(to, syns::Tuple)
    any(s -> s isa SharedSyn, syns) || return adapt(to, syns)
    rings = IdDict{Any, Any}()
    return map(syns) do s
        s isa SharedSyn || return adapt(to, s)
        lead = adapt(to, s.lead)
        lead === nothing || (rings[s.buf.slots] = lead.buf)
        return SharedSyn(lead, s.buf === nothing ? nothing : rings[s.buf.slots], adapt(to, s.conn), adapt(to, s.own), s.rows)
    end
end
