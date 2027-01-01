# * Network builder: a small, mutating helper for constructing networks
# with named subpopulations. The builder accumulates an ordered list of populations
# (`population!`), projections (`project!`), and an external drive (`drive!`), then `build`
# assembles them into a flat `DewdropNetwork`: the populations are concatenated into one SoA in
# declaration order, their ranges recorded in a subpop registry (`:E`, `:I`, …), and the per-group
# models merged. Same-type groups that differ only in parameter values collapse to one
# `Heterogeneous` model (block per-neuron arrays); a single shared model stays a bare model (the
# homogeneous fast path, byte-identical to a hand-built `DewdropNetwork`). Different model types per
# group are merged into a `MultiModel`.
#
# The accumulated populations/projections are heterogeneous (any model, any CUBA/COBA/delta
# synapse), so `build` is the single dynamic boundary: it materialises everything into concretely
# typed tuples via a function barrier, keeping the simulation step loop fully type-stable.

# What `build` turns into one projection, once the ranges and positions of the populations are known.
abstract type _ProjSpec end
struct _ConnSpec <: _ProjSpec      # `project!`: connections from `src` to `dst`
    src::Symbol
    dst::Symbol
    synapse::Any
    kw::Any            # NamedTuple of connectivity kwargs (p/weight/delay/seed/allow_self/kernel/period/connectivity)
    plasticity::Any
end
struct _SourceSpec <: _ProjSpec    # `drive!(nb, target, synapse; rate, …)`: virtual sources with connections of their own
    dst::Symbol
    synapse::Any
    kw::Any
end
struct _InputSpec <: _ProjSpec     # `drive!(nb, target, synapse, stimulus)`
    dst::Symbol
    synapse::Any
    stimulus::Any
end
# The name of the source that the network and its solution show.
_source_name(spec::_ConnSpec) = spec.src
_source_name(::_SourceSpec) = :poisson
_source_name(::_InputSpec) = :input
_wiring(spec::_ProjSpec) = spec.kw
_wiring(::_InputSpec) = (;)

"""
    NetworkBuilder

A mutable accumulator for a network with named subpopulations (see [`network`](@ref),
[`population!`](@ref), [`project!`](@ref), [`drive!`](@ref), [`build`](@ref)).
"""
mutable struct NetworkBuilder{A <: AbstractArchitecture, T}
    const arch::A
    const tspan::Tuple{T, T}
    const names::Vector{Symbol}
    const models::Vector{Any}
    const sizes::Vector{Int}
    const inputs::Vector{Any}
    const positions::Vector{Any}      # per-population positions vector or `nothing`
    const projspecs::Vector{_ProjSpec}
    drive::Any
    const stimuli::Vector{Any}        # extra AbstractStimulus inputs added by `stimulate!` (whole-network)
end

# Each builder grows its own lists, even when the elements need no conversion.
function convertfloat(::Type{T}, nb::NetworkBuilder{A}) where {T <: AbstractFloat, A}
    fields = map(_fields(nb)) do x
        x isa Vector ? map(y -> convertfloat(T, y), x) : convertfloat(T, x)
    end
    return NetworkBuilder{A, T}(values(fields)...)
end

"""
    network(; arch=CPU(), tspan) -> NetworkBuilder
    network(model, NE, NI; arch=CPU(), tspan) -> NetworkBuilder

Begin building a network. The keyword form starts empty; add named populations with
[`population!`](@ref). The 3-argument form is sugar for the common E/I case: it adds an `:E`
population of `NE` and an `:I` population of `NI`, both of `model` (one shared model → the
homogeneous fast path).
"""
function network(; arch::AbstractArchitecture = CPU(), tspan)
    T = float_type_of_tspan(tspan)
    return NetworkBuilder(
        arch, (T(to_time(tspan[1])), T(to_time(tspan[2]))),
        Symbol[], Any[], Int[], Any[], Any[], _ProjSpec[], nothing, Any[]
    )
end
function network(
        model::AbstractNeuronModel, NE::Integer, NI::Integer;
        arch::AbstractArchitecture = CPU(), tspan
    )
    nb = network(; arch = arch, tspan = tspan)
    population!(nb, :E, model, NE)
    population!(nb, :I, model, NI)
    return nb
end
export network

# the builder's float type from `tspan` (units stripped); falls back to Float64 for plain numbers.
float_type_of_tspan(tspan) = typeof(float(to_time(tspan[1]) + to_time(tspan[2])))

"""
    population!(nb, name, model, N; input=0.0, positions=nothing) -> nb

Add a named population of `N` `model` neurons. Populations are concatenated in declaration order;
`name` (e.g. `:E`) addresses the population in `project!` and on the solution (`sol[name]`).
The arrays of a [`Heterogeneous`](@ref) `model` hold one value per neuron of the population.
`input` is a per-population constant current (scalar or length-`N` vector); `positions` (optional)
are consumed by distance-kernel projections.
"""
function population!(
        nb::NetworkBuilder, name::Symbol, model::AbstractNeuronModel, N::Integer;
        input = 0.0, positions = nothing
    )
    name === :all && throw(ArgumentError("population name :all is reserved (it always denotes the whole network)"))
    name in nb.names && throw(ArgumentError("population :$name already defined"))
    positions = to_length(positions)            # may throw, so before anything is stored
    push!(nb.names, name)
    push!(nb.models, model)
    push!(nb.sizes, Int(N))
    push!(nb.inputs, input)
    push!(nb.positions, positions)
    return nb
end
export population!

# the registry of subpop ranges from population names + sizes (declaration order).
function _registry(names, sizes)
    ranges = Pair{Symbol, UnitRange{Int}}[]
    off = 0
    for (nm, sz) in zip(names, sizes)
        push!(ranges, nm => (off + 1):(off + sz))
        off += sz
    end
    return NamedTuple(ranges)
end
_registry(nb::NetworkBuilder) = _registry(nb.names, nb.sizes)

"""
    project!(nb, src => dst, synapse; p, weight, delay, seed, allow_self=false, plasticity=nothing) -> nb
    project!(nb, src => dst, synapse; indegree, replace=false, weight, delay, seed, …) -> nb
    project!(nb, src, synapse; …) -> nb

Add a projection from subpopulation `src` onto `dst` (a `src => dst` pair of subpop names; the
single-symbol form targets the whole network, `src => :all`). Connectivity is [`fixed_prob`](@ref) with
probability `p`; [`fixed_indegree`](@ref) with exactly `indegree` inputs from `src` for each neuron of `dst`;
[`distance_prob`](@ref) if a `kernel` is given (using the populations' `positions`), or
[`distance_fixed_count`](@ref) with a `count` beside it; or a prebuilt `connectivity`: an `N × N` [`SparseCSR`](@ref) over the flat indices of the
whole network, every edge from `src` to `dst`. `weight` and `delay` are numbers, functions `f(pre)` or
`f(pre, post)` of indices in the whole network, or, with a `kernel`, functions of the distance
([`by_distance`](@ref)); `delay` is a physical time in **milliseconds** (resolved to integer steps at
the solve `dt`), or use `steps(n)` for an explicit step count. An optional `adjust = conn -> …` hook
runs over the materialized connectivity (e.g. to rescale/correlate weights), or over a copy of a prebuilt
`connectivity`. (Named `project!` rather than `connect!` to avoid clashing with `Observables.connect!`,
which `Makie` re-exports.)
"""
function project!(
        nb::NetworkBuilder, pair::Pair{Symbol, Symbol}, synapse::AbstractSynapseModel;
        plasticity = nothing, kw...
    )
    nt = NamedTuple(kw)
    _check_projkw(nt, pair)
    push!(nb.projspecs, _ConnSpec(pair.first, pair.second, synapse, nt, plasticity))
    return nb
end

# `_build_projection` reads these as plain fields, so a missing one would otherwise surface as
# `type NamedTuple has no field weight` at `build` time, far from the offending call.
const _PROJ_KWARGS = (
    :p, :indegree, :weight, :delay, :seed, :connectivity, :kernel, :count, :allow_self, :replace, :period,
    :adjust, :index_type,
)

function _check_projkw(kw::NamedTuple, pair)
    # `_build_projection` reads the keywords it knows by name, so an unrecognised one (a misspelling,
    # typically) is silently dropped and the projection is built with that setting's default.
    unknown = filter(k -> !(k in _PROJ_KWARGS), keys(kw))
    isempty(unknown) || throw(
        ArgumentError(
            "project!(:$(pair.first) => :$(pair.second), …) got unknown keyword(s) " *
                join(("`$k`" for k in unknown), ", ", " and ") *
                "; supported: " * join(("`$k`" for k in _PROJ_KWARGS), ", ")
        )
    )
    _given(k) = haskey(kw, k) && getfield(kw, k) !== nothing
    _given(:indegree) && any(_given, (:p, :kernel, :count, :connectivity)) && throw(
        ArgumentError(
            "project!(:$(pair.first) => :$(pair.second), …) got `indegree` and " *
                join(("`$k`" for k in (:p, :kernel, :count, :connectivity) if _given(k)), ", ", " and ") *
                ", which set the connections in different ways; give one"
        )
    )
    get(kw, :replace, false) === true && !_given(:indegree) && throw(
        ArgumentError(
            "project!(:$(pair.first) => :$(pair.second), …): only `indegree` can connect a pair more than once, " *
                "so `replace = true` needs it"
        )
    )
    _given(:connectivity) && return nothing                    # prebuilt: nothing else is read
    needed = _given(:kernel) || _given(:indegree) ? (:weight, :delay, :seed) : (:p, :weight, :delay, :seed)
    missing_kw = filter(!_given, needed)
    isempty(missing_kw) || throw(
        ArgumentError(
            "project!(:$(pair.first) => :$(pair.second), …) is missing " *
                join(("`$k`" for k in missing_kw), ", ", " and ") *
                (
                _given(:kernel) ? " (a `kernel` projection needs `weight`, `delay` and `seed`)" :
                    " (pass `p` for fixed-probability wiring, `indegree` for a fixed number of inputs, `kernel` for distance-dependent, or `connectivity` for a prebuilt connectome)"
            )
        )
    )
    return nothing
end
project!(nb::NetworkBuilder, src::Symbol, synapse::AbstractSynapseModel; kw...) =
    project!(nb, src => :all, synapse; kw...)
export project!

"""
    drive!(nb, drive) -> nb
    drive!(nb, target, drive) -> nb

Set the external [`PoissonDrive`](@ref) for the network. The 3-argument form names a `target`
subpopulation; only `:all` (the whole network) is accepted.
"""
function drive!(nb::NetworkBuilder, drive)
    nb.drive = drive
    return nb
end
function drive!(nb::NetworkBuilder, target::Symbol, drive)
    target === :all || throw(ArgumentError("targeted drive (:$target) is not supported; use :all (the whole network)"))
    nb.drive = drive
    return nb
end

"""
    drive!(nb, target, synapse; rate, n_ext, p, weight=1.0, delay=1.0, seed=nothing, fire_seed=nothing, adjust=nothing) -> nb

Attach a streaming external Poisson drive to the `target` sub-population: `n_ext` virtual Poisson sources
(rate `rate` Hz) wired to `target` by `fixed_prob(p)`, delivering through any `synapse` model (the
postsynaptic kinetics). Appended as a drive projection (a [`PoissonSource`](@ref) over an empty outer
CSR), materialised at [`build`](@ref) once `target`'s global range is known. `adjust` (e.g.
[`correlate_weights`](@ref)) optionally rescales the external weights. A source reaches several neurons, and its
spikes are the same for every member of a batch; for events drawn anew by every neuron and member, give a stimulus
instead (`drive!(nb, target, synapse, stimulus)`).

`seed` keys the wiring and `fire_seed` the firing. A drive without a `seed` gets one from its position among
the drives of `nb`, so the drives are independent; without a `fire_seed`, `seed` keys the firing too. Drives
with the same `fire_seed` and `rate` share their external spikes (a common-mode source).
"""
function drive!(
        nb::NetworkBuilder, target::Symbol, synapse::AbstractSynapseModel;
        rate, n_ext::Integer, p::Real, weight = 1.0, delay = 1.0, seed = nothing,
        fire_seed = nothing, adjust = nothing, index_type::Type = Int
    )
    any(x -> x isa _ByDistance, (weight, delay)) && throw(
        ArgumentError("drive! cannot use `by_distance` because virtual sources have no positions. Use a number, `f(pre)` or `f(pre, post)`.")
    )
    seed === nothing && (seed = _drive_seed(count(s -> s isa _SourceSpec, nb.projspecs)))
    push!(
        nb.projspecs, _SourceSpec(
            target, synapse,
            (;
                rate = rate, n_ext = Int(n_ext), p = p, weight = weight, delay = delay,
                seed = seed % UInt64, fire_seed = fire_seed === nothing ? nothing : (fire_seed % UInt64),
                adjust = adjust, index_type = index_type,
            )
        )
    )
    return nb
end

"""
    drive!(nb, target, synapse, stimulus) -> nb

Deliver `stimulus` to the `target` sub-population through any `synapse` model: a [`SynapticInput`](@ref), in which
every neuron, and every member of a batch, draws its own events. `stimulus` is a [`PoissonDrive`](@ref), an
[`InhomogeneousPoisson`](@ref), a [`FunctionalKick`](@ref), or a `TimedArray(data; as = :kick)`, with values in the
unit of the synapse's weights and rates in events per unit of time (per ms, not Hz as for the virtual sources of the
form with `rate`, `n_ext`, and `p`). As for [`stimulate!`](@ref), its arrays and functions are indexed by the neuron
in the whole network.

A [`PoissonDrive`](@ref) or [`InhomogeneousPoisson`](@ref) left at seed 0 gets a seed from the position of its
input among those of `nb`, so the inputs are independent. Two inputs whose stimuli have the same type and the same
seed other than 0 draw from one stream (see [`SynapticInput`](@ref)).
"""
function drive!(nb::NetworkBuilder, target::Symbol, synapse::AbstractSynapseModel, stimulus)
    stimulus = _own_seed(_check_input_stimulus(stimulus), count(s -> s isa _InputSpec, nb.projspecs))
    push!(nb.projspecs, _InputSpec(target, synapse, stimulus))
    return nb
end
export drive!

# The stimulus of the input that follows `k` others: one left at seed 0 gets its own, as a drive of virtual sources does.
_own_seed(stimulus, k) = stimulus
_own_seed(d::PoissonDrive, k) =
    d.seed == domain_seed(0, DOMAIN_DRIVE) ? PoissonDrive(d.rate, d.weight, domain_seed(_drive_seed(k), DOMAIN_DRIVE), d.given) : d
_own_seed(d::InhomogeneousPoisson, k) = d.seed == domain_seed(0, DOMAIN_INHOMPOISSON) ?
    InhomogeneousPoisson(d.rate, d.weight, domain_seed(_drive_seed(k), DOMAIN_INHOMPOISSON), d.given) : d

# The default `seed` of a drive that follows `k` others. Mixed by Philox: `_rng_key` folds the source index in
# with `⊻`, so simply related seeds would give some sources of one drive the spikes of another's.
function _drive_seed(k::Integer)
    seed = 0x9e3779b97f4a7c15                                         # the first drive's
    return k == 0 ? seed : first(philox((seed,), (k % UInt64, zero(UInt64)), Val(10)))
end

"""
    stimulate!(nb, stimulus) -> nb

Attach an external stimulus (a [`FunctionalCurrent`](@ref), [`TimedArray`](@ref),
[`InhomogeneousPoisson`](@ref), analytic shape, …) to the whole network. Repeatable; the stimuli compose
with each other and with the populations' `input`, and are folded in at [`build`](@ref). Target a
subpopulation by using a per-neuron form that is zero elsewhere (e.g. an `InhomogeneousPoisson` vector rate).
See the [Inputs & stimuli](@ref) guide.
"""
function stimulate!(nb::NetworkBuilder, stimulus)
    push!(nb.stimuli, stimulus)
    return nb
end
export stimulate!

# model merge
# Merge the models of consecutive groups (the populations of a builder, the members of a block batch)
# into one engine model. A single group, or several groups with the identical model, stays a bare model
# (homogeneous fast path). Groups of one model type that differ in some field values collapse to a
# `Heterogeneous` whose overridden fields are block per-neuron arrays, hence one launch. Different model
# types, and one type that cannot be rebuilt from its fields, become a `MultiModel` (per-group launches over the
# union SoA).
function _combine_models(models::Vector, sizes::Vector{Int}, arch::AbstractArchitecture; stacked = false)
    length(models) == 1 && return first(models)
    ends = cumsum(sizes)
    groups = reduce(vcat, [_model_groups(m, (e - n + 1):e, last(ends)) for (m, e, n) in zip(models, ends, sizes)])
    base = first(groups).base
    all(g -> typeof(g.base) === typeof(base), groups) || return _multi_model(groups, arch)
    varies(f) = any(g -> haskey(g.params, f) || !_same(getfield(g.base, f), getfield(base, f)), groups)     # tells -0.0 from 0.0
    fields = filter(varies, fieldnames(typeof(base)))           # identical across groups → stays scalar
    isempty(fields) && return base                              # all fields identical → homogeneous
    # A custom update may depend on its own base. Keep those groups separate.
    any(g -> g.make === rebuild, groups) && return _multi_model(groups, arch)
    stacked || all(g -> _can_update(g.base), groups) || return _multi_model(groups, arch)
    columns = map(fields) do f
        blocks = [get(() -> fill(getfield(g.base, f), g.n), g.params, f) for g in groups]
        allequal(eltype.(blocks)) || return nothing    # concatenation would promote some entries
        arch isa CPU || isbitstype(eltype(first(blocks))) || return nothing
        return reduce(vcat, blocks)
    end
    any(isnothing, columns) && return _multi_model(groups, arch)
    params = NamedTuple{fields}(columns)
    return Heterogeneous(base, stacked ? on_architecture(arch, params) : params, _stored)
end

# The scalar models of the group at `r` of `1:N`, each with its per-neuron arrays cut to its own neurons:
# one entry, or one per group of a `MultiModel`. The arrays are gathered on the host, in the field's type if it is one type.
_model_groups(m::AbstractNeuronModel, r::UnitRange{Int}, N::Int) = [(; base = m, params = (;), make = _stored, n = length(r))]
function _model_groups(h::Heterogeneous{M}, r::UnitRange{Int}, N::Int) where {M}
    params = map(keys(h.params)) do k
        a = Array(h.params[k])
        length(a) in (length(r), N) ||                          # length `N`: indexed by the flat neuron index
            throw(ArgumentError("Heterogeneous override `$k` has length $(length(a)), but its population has $(length(r)) neurons"))
        own, T = length(a) == length(r) ? a : a[r], fieldtype(M, k)
        return isconcretetype(T) ? convert(Vector{T}, own) : own
    end
    return [(; h.base, params = NamedTuple{keys(h.params)}(params), h.make, n = length(r))]
end
function _model_groups(mm::MultiModel, r::UnitRange{Int}, N::Int)
    _check_hetero(mm, length(r))
    return reduce(vcat, [_model_groups(m, g, length(r)) for (m, g) in zip(mm.models, mm.ranges)])
end

# A `MultiModel` reads per-neuron arrays at the flat index, so they span all neurons. Groups of one model
# type share one array per field (and number type); one per group would need (groups × neurons) values.
function _multi_model(groups, arch::AbstractArchitecture)
    sizes = [g.n for g in groups]
    offs = cumsum(sizes) .- sizes
    key(g, k) = (typeof(g.base), k, eltype(g.params[k]))
    full = Dict{Tuple{Type, Symbol, Type}, Any}()
    for (g, off) in zip(groups, offs), (k, a) in pairs(g.params)
        copyto!(get!(() -> fill!(similar(a, sum(sizes)), getfield(g.base, k)), full, key(g, k)), off + 1, a, 1, g.n)
    end
    full = Dict(k => on_architecture(arch, a) for (k, a) in full)
    models = map(groups) do g
        isempty(g.params) && return g.base
        return Heterogeneous(g.base, NamedTuple{keys(g.params)}(map(k -> full[key(g, k)], keys(g.params))), g.make)
    end
    return MultiModel(models, sizes)
end

# input merge
# A single scalar if every group shares the same scalar input; otherwise a length-N block vector.
function _combine_inputs(inputs::Vector, sizes::Vector{Int}, ::Type{T}) where {T}
    if all(x -> x isa Number, inputs) && all(==(first(inputs)), inputs)
        return first(inputs)
    end
    blocks = map(eachindex(inputs)) do g
        x = inputs[g]
        x isa Number && return fill(T(to_current(x)), sizes[g])
        length(x) == sizes[g] || throw(ArgumentError("population $(g) input length $(length(x)) ≠ N = $(sizes[g])"))
        return T.(to_current.(x))
    end
    return reduce(vcat, blocks)
end

# concatenate per-group positions (all-or-nothing); `nothing` if no population gave positions.
function _combine_positions(positions::Vector, sizes::Vector{Int})
    all(isnothing, positions) && return nothing
    any(isnothing, positions) && throw(ArgumentError("positions must be given for all populations or none"))
    return reduce(vcat, positions)
end

function _check_prebuilt(conn, spec::_ConnSpec, sources, targets, N::Int)
    what = "project!(:$(spec.src) => :$(spec.dst), …): the prebuilt `connectivity`"
    npre(conn) == npost(conn) == N || throw(
        DimensionMismatch(
            "$what is $(npre(conn)) × $(npost(conn)), but this network needs $N × $N (flat indices over all populations)"
        )
    )
    return _check_populations(conn, what, "population :$(spec.src)" => sources, "population :$(spec.dst)" => targets)
end

# A connectome that the caller made, or rewired in an `adjust` hook, carries flat indices: with those of other
# populations it would run without an error.
function _check_populations(conn, what, sources::Pair, targets::Pair)
    nedges(conn) == 0 && return nothing
    for (role, idx, (name, rng)) in (("sources", conn.src, sources), ("targets", conn.post, targets))
        lo, hi = extrema(idx)
        (lo in rng && hi in rng) || throw(ArgumentError("$what has $role in $lo:$hi, but $name is $rng"))
    end
    return nothing
end

# build one projection's connectivity from its spec, resolving src/dst names against the registry.
_build_projection(spec::_InputSpec, reg::NamedTuple, positions, arch, N::Int) =
    Projection(SynapticInput(spec.synapse, spec.stimulus, _subrange(reg, spec.dst)), _empty_csr(arch, N))
function _build_projection(spec::_ConnSpec, reg::NamedTuple, positions, arch, N::Int)
    sources = _subrange(reg, spec.src)
    targets = _subrange(reg, spec.dst)
    kw = spec.kw
    it = get(kw, :index_type, Int)   # opt-in narrow connectome indices (e.g. Int32 halves the scatter bandwidth)
    # Build the connectome on the host (the top-k heap is host-side regardless of `arch`), run any `adjust`
    # weight hook host-side, then move the finished CSR onto `arch` at the end (the Projection below); so
    # adjusters like `correlate_weights` never touch a device array, with no host↔device round-trip.
    conn = if haskey(kw, :connectivity) && kw.connectivity !== nothing
        _check_prebuilt(kw.connectivity, spec, sources, targets, N)
        get(kw, :adjust, nothing) === nothing ? kw.connectivity : deepcopy(kw.connectivity)   # `adjust` works in place
    elseif haskey(kw, :kernel) && kw.kernel !== nothing
        positions === nothing && throw(ArgumentError("distance-kernel projection :$(spec.src)=>:$(spec.dst) needs population `positions`"))
        if haskey(kw, :count) && kw.count !== nothing
            distance_fixed_count(
                CPU(), positions; kernel = kw.kernel, count = kw.count, weight = kw.weight,
                delay = kw.delay, seed = kw.seed, allow_self = get(kw, :allow_self, false),
                period = get(kw, :period, nothing), sources = sources, targets = targets, index_type = it
            )
        else
            distance_prob(
                CPU(), positions; kernel = kw.kernel, weight = kw.weight, delay = kw.delay,
                seed = kw.seed, allow_self = get(kw, :allow_self, false),
                period = get(kw, :period, nothing), sources = sources, targets = targets, index_type = it
            )
        end
    elseif haskey(kw, :indegree) && kw.indegree !== nothing
        fixed_indegree(
            CPU(), N, N, kw.indegree; weight = kw.weight, delay = kw.delay, seed = kw.seed,
            allow_self = get(kw, :allow_self, false), replace = something(get(kw, :replace, nothing), false),
            sources = sources, targets = targets, index_type = it
        )
    else
        fixed_prob(
            CPU(), N, N, kw.p; weight = kw.weight, delay = kw.delay, seed = kw.seed,
            allow_self = get(kw, :allow_self, false), sources = sources, targets = targets, index_type = it
        )
    end
    # optional post-build hook: `project!(…; adjust = conn -> …)` runs over the materialised connectivity
    # (e.g. in-degree-scaled / spatially-correlated weights). A 2-arg adjuster `(conn, ctx)` additionally
    # receives the projection's resolved `(; sources, targets)` ranges: e.g. `correlate_weights`, which
    # normalises the in-degree over the destination sub-population.
    adj = get(kw, :adjust, nothing)
    if adj !== nothing
        _apply_adjust(adj, conn, sources, targets)
        _check_populations(
            conn, "project!(:$(spec.src) => :$(spec.dst), …): after `adjust`, the connectome",
            "population :$(spec.src)" => sources, "population :$(spec.dst)" => targets
        )
    end
    return Projection(spec.synapse, on_architecture(arch, conn); plasticity = spec.plasticity)   # host → device
end

# Materialise a targeted Poisson drive spec (`drive!(nb, target, synapse; …)`) into a
# drive projection: build the `n_ext × N` external connectome into the destination sub-population's
# global range, optionally rescale its weights (`adjust`), and wrap a `PoissonSource` over the chosen synapse
# with an empty outer CSR (so the network scatter is a no-op; the wiring lives inside the source).
function _build_projection(spec::_SourceSpec, reg::NamedTuple, positions, arch, N::Int)
    rng = _subrange(reg, spec.dst)
    kw = spec.kw
    wseed = kw.seed ⊻ 0x243f6a8885a308d3     # wiring stream, independent of the per-step firing stream
    extconn = fixed_prob(
        CPU(), kw.n_ext, N, kw.p; weight = kw.weight, delay = kw.delay,   # build host-side
        seed = wseed, sources = 1:(kw.n_ext), targets = rng, index_type = get(kw, :index_type, Int)
    )
    if kw.adjust !== nothing                                                                # adjust host-side
        _apply_adjust(kw.adjust, extconn, 1:(kw.n_ext), rng)
        _check_populations(
            extconn, "drive!(…, :$(spec.dst), …): after `adjust`, the connectome",
            "the range of the sources" => 1:(kw.n_ext), "population :$(spec.dst)" => rng
        )
    end
    extconn = on_architecture(arch, extconn)                                                # then move onto the device
    fseed = kw.fire_seed === nothing ? kw.seed : kw.fire_seed                               # firing stream (shareable)
    return Projection(PoissonSource(spec.synapse, extconn; rate = kw.rate, seed = fseed), _empty_csr(arch, N))
end

# Apply the post-build `adjust` hook, accepting either a 2-arg `(conn, ctx)` adjuster (given the resolved
# `(; sources, targets)` ranges) or a plain 1-arg `conn ->` adjuster.
_apply_adjust(adj, conn, sources, targets) =
    applicable(adj, conn, (; sources, targets)) ? adj(conn, (; sources, targets)) : adj(conn)

# The single assembly path, shared by `build(::NetworkBuilder)` and `materialize(::FrozenBuilder)` (the
# deferred spec; see NetworkSpec.jl). Concatenates the populations, merges models/inputs, materialises the
# projections, and records the named-projection labels: parameterised by `tspan` (so a frozen spec can
# override the builder's default duration). The dynamic boundary (heterogeneous models/projspecs) is here.
function _build_network(
        arch, tspan, names, models, sizes, inputs, positions_in, projspecs, drive;
        input = nothing, schedule::Schedule = default_schedule(), stimuli = ()
    )
    isempty(names) && throw(ArgumentError("network has no populations: add them with `population!`"))
    N = sum(sizes)
    reg = merge((all = 1:N,), _registry(names, sizes))   # include the implicit :all so projections can target it
    model = _combine_models(models, sizes, arch)
    T = float_type(model)
    in_ = input === nothing ? _combine_inputs(inputs, sizes, T) : input
    positions = _combine_positions(positions_in, sizes)
    projs = Tuple(_build_projection(spec, reg, positions, arch, N) for spec in projspecs)
    labels = isempty(projspecs) ? nothing :
        Tuple(_source_name(spec) => spec.dst for spec in projspecs)
    return DewdropNetwork(
        model, N; input = in_, tspan = tspan, arch = arch,
        schedule = schedule, projections = projs, drive = drive, subpops = reg, positions = positions,
        projlabels = labels, stimuli = Tuple(stimuli)
    )
end

"""
    build(nb; input=nothing, schedule=default_schedule()) -> DewdropNetwork

Assemble the builder into a [`DewdropNetwork`](@ref): concatenate the populations into one flat SoA
(recording their ranges in the subpop registry), merge the per-group models and inputs, and
materialise the projections. `input` overrides the per-population inputs with a single global value.
"""
build(nb::NetworkBuilder; input = nothing, schedule::Schedule = default_schedule()) =
    _build_network(
    nb.arch, nb.tspan, nb.names, nb.models, nb.sizes, nb.inputs, nb.positions, nb.projspecs,
    nb.drive; input = input, schedule = schedule, stimuli = Tuple(nb.stimuli)
)
export build
