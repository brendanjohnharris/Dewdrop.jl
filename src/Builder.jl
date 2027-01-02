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
    rule::Union{AbstractConnectionRule, AbstractConnectivity}
    kw::NamedTuple
    adjust::Any
    plasticity::Any
end
struct _SourceSpec <: _ProjSpec    # virtual sources with connections of their own
    dst::Symbol
    synapse::Any
    rule::AbstractConnectionRule
    kw::NamedTuple
    adjust::Any
    plasticity::Any
    n_ext::Int
    firing::Union{NamedTuple, AbstractMatrix}    # Poisson parameters or spikes by source and step
end
struct _InputSpec <: _ProjSpec     # `drive!(nb, target, synapse, stimulus)`
    dst::Symbol
    synapse::Any
    stimulus::Any
end
# The name of the source that the network and its solution show.
_source_name(spec::_ConnSpec) = spec.src
_source_name(spec::_SourceSpec) = spec.firing isa AbstractMatrix ? :replay : :poisson
_source_name(::_InputSpec) = :input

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
    const stimuli::Vector{Any}        # stimuli added by `stimulate!` or `drive!`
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
    project!(nb, src => dst, synapse, rule; weight, delay, seed, index_type=nothing, plasticity=nothing, adjust=nothing) -> nb
    project!(nb, src => dst, synapse, conn; plasticity=nothing, adjust=nothing) -> nb
    project!(nb, src, synapse, …; …) -> nb

Connect population `src` to `dst` through `synapse`. A single name `src` means `src => :all`.
Choose the pairs with [`FixedProbability`](@ref), [`FixedIndegree`](@ref), [`DistanceKernel`](@ref),
[`DistanceFixedCount`](@ref), or your own [`AbstractConnectionRule`](@ref).

The builder passes `weight` and `delay` to the rule unchanged. Each takes a number, a function `f(pre)`
or `f(pre, post)` of indices in the whole network, or [`by_distance(f)`](@ref by_distance), which uses the
`positions` of the populations. Give weights in the unit of the synapse and delays in ms or [`steps`](@ref).
The `seed` determines the random connections. Wrap `FixedProbability` or `DistanceKernel` in
[`Calculated`](@ref) to draw them at each spike. Functions must then be pure.
A prebuilt `conn` is an `N × N` [`AbstractConnectivity`](@ref) over all neurons, with every edge from
`src` to `dst` and the weights and delays already set.

Stored connections take a `plasticity` rule and an `adjust(conn)` or `adjust(conn, ranges)` function.
The function can change the connectome in place (a copy for a prebuilt one).
`ranges.sources` and `ranges.targets` give the indices of the two populations.

As a short form, omit the fourth argument and pass one of `p`, `indegree`, `kernel` (with
optional `count`), or `connectivity`. Give the options of that rule as keywords too.
"""
function project!(
        nb::NetworkBuilder, pair::Pair{Symbol, Symbol}, synapse::AbstractSynapseModel,
        rule::Union{AbstractConnectionRule, AbstractConnectivity, Nothing} = nothing;
        weight = nothing, delay = nothing, seed = nothing, index_type = nothing,
        plasticity = nothing, adjust = nothing, kw...
    )
    _check_plasticity(_project_call(pair), plasticity)
    rule = _connection_rule(pair, rule; kw...)
    if rule isa AbstractConnectivity
        _reject_options(
            pair, "prebuilt `connectivity`", "Give these when constructing the connectome.";
            weight, delay, seed, index_type
        )
        args = (;)
    else
        required = (; weight, delay, seed)
        missing = filter(k -> required[k] === nothing, keys(required))
        isempty(missing) || throw(
            ArgumentError("$(_project_call(pair)) is missing $(_kw_names(missing)). Pass `weight`, `delay` and `seed` with a rule.")
        )
        args = (; weight, delay, seed, index_type)
    end
    push!(nb.projspecs, _ConnSpec(pair.first, pair.second, synapse, rule, args, adjust, plasticity))
    return nb
end
project!(nb::NetworkBuilder, src::Symbol, synapse::AbstractSynapseModel, rule = nothing; kw...) =
    project!(nb, src => :all, synapse, rule; kw...)
export project!

_project_call(pair) = "project!(:$(pair.first) => :$(pair.second), …)"
_kw_names(names) = join(("`$k`" for k in names), ", ", " and ")

function _reject_options(pair, choice, advice; kw...)
    unused = filter(k -> kw[k] !== nothing, keys(kw))
    isempty(unused) || throw(ArgumentError("$(_project_call(pair)) got $choice and $(_kw_names(unused)). $advice"))
    return nothing
end

function _connection_rule(
        pair, rule; p = nothing, indegree = nothing, kernel = nothing, count = nothing,
        period = nothing, allow_self = nothing, replace = nothing, connectivity = nothing, unknown...
    )
    isempty(unknown) || throw(
        ArgumentError("$(_project_call(pair)) got unknown keyword(s) $(_kw_names(keys(unknown))). Check the spelling or omit them.")
    )
    if rule !== nothing
        _reject_options(
            pair, nameof(typeof(rule)), "Omit these keywords or use the keyword form alone.";
            p, indegree, kernel, count, period, allow_self, replace, connectivity
        )
        return rule
    end
    if indegree !== nothing
        _reject_options(
            pair, "`indegree`", "Give only `indegree` to set the number of inputs."; p, kernel, count, connectivity, period
        )
        return FixedIndegree(indegree; replace, allow_self)
    end
    replace === nothing || throw(
        ArgumentError(
            "$(_project_call(pair)) got `replace`, but only `indegree` can connect a pair more than once. " *
                "Omit `replace` or give `indegree`."
        )
    )
    if connectivity !== nothing
        _reject_options(pair, "`connectivity`", "Omit these keywords for a prebuilt connectome."; p, kernel, count, period, allow_self)
        connectivity isa AbstractConnectivity || throw(
            ArgumentError("$(_project_call(pair)) needs an `AbstractConnectivity` for `connectivity`. Pass a rule as the fourth argument.")
        )
        return connectivity
    end
    if kernel !== nothing
        _reject_options(pair, "`kernel`", "Give either `kernel` or `p`."; p)
        return count === nothing ? DistanceKernel(kernel; period, allow_self) : DistanceFixedCount(kernel, count; period, allow_self)
    end
    if count !== nothing || period !== nothing
        choice = p === nothing ? "" : " in place of `p`"
        throw(ArgumentError("$(_project_call(pair)) needs `kernel`$choice to use `count` or `period`."))
    end
    p === nothing && throw(
        ArgumentError("$(_project_call(pair)) is missing `p`. Pass a rule, `p`, `indegree`, `kernel` or `connectivity`.")
    )
    return FixedProbability(p; allow_self)
end

"""
    drive!(nb, drive) -> nb
    drive!(nb, target, drive) -> nb

Add a [`PoissonDrive`](@ref) or [`WhiteNoise`](@ref) to population `target` or to the
whole network (`:all`, the default). Repeated calls add their inputs. See [`stimulate!`](@ref).
"""
drive!(nb::NetworkBuilder, drive) = drive!(nb, :all, drive)
function drive!(nb::NetworkBuilder, target::Symbol, drive)
    before = Any[nb.drive, nb.stimuli...]
    if drive === nothing
        any(s -> _untargeted(s) isa Union{WhiteNoise, PoissonDrive}, before) &&
            throw(ArgumentError("drive!(nb, nothing) cannot take back an input, since repeated calls add up. Leave out the call that added it."))
        return nb
    end
    # The draws of an input without a seed depend on those before it, and `nb.drive` counts as the first.
    if target === :all && nb.drive === nothing && drive isa PoissonDrive && (drive.seeded || !any(s -> _untargeted(s) isa PoissonDrive, before))
        nb.drive = drive
        return nb
    end
    drive isa Union{WhiteNoise, PoissonDrive} || throw(
        ArgumentError("drive!(nb, :$target, …) takes WhiteNoise or PoissonDrive. Use stimulate!(nb, stimulus) for other stimuli.")
    )
    return stimulate!(nb, target, drive)
end

"""
    drive!(nb, target, synapse, connections; rate, n_ext, weight=1.0, delay=1.0,
           seed=nothing, fire_seed=nothing, plasticity=nothing, adjust=nothing, index_type=nothing) -> nb
    drive!(nb, target, synapse, connections; spikes, …) -> nb
    drive!(nb, target, synapse; p, …) -> nb

Connect virtual sources to `target` through `synapse`. Give `n_ext` and `rate` in Hz for
[`PoissonSource`](@ref), or a Boolean matrix `spikes` (one row per source, one column per
step) for [`SpikeSourceArray`](@ref). Replay takes no `rate` or `fire_seed`.

Choose `connections` with [`FixedIndegree`](@ref) for a fixed number of inputs per neuron, [`FixedProbability`](@ref)
(`p` in the short form), [`Calculated`](@ref) around `FixedProbability`, or a custom [`AbstractConnectionRule`](@ref). Virtual sources have no
positions and are distinct from every target, even one with the same index.

For stored connections, `plasticity` attaches [`STDP`](@ref) or [`STD`](@ref) to the connections,
and `adjust` can change the connectome before it moves to the device. Each source sends the same spikes
to all its targets and all members of a batch. For events drawn anew for each neuron and
member, pass a stimulus as the fourth argument.

`seed` keys the wiring and `fire_seed` the Poisson spikes. Each drive without a `seed` gets one
from its position among the drives of `nb`. The default `fire_seed` is `seed`. Drives with
the same `fire_seed` and `rate` share their external spikes.
"""
function drive!(
        nb::NetworkBuilder, target::Symbol, synapse::AbstractSynapseModel, connections::AbstractConnectionRule;
        rate = nothing, n_ext = nothing, spikes = nothing, weight = nothing, delay = nothing, seed = nothing,
        fire_seed = nothing, plasticity = nothing, adjust = nothing, index_type = nothing, p = nothing
    )
    _check_plasticity("drive!", plasticity)
    p === nothing || throw(ArgumentError("drive! got a rule and `p`. Omit `p` or pass only `p` for fixed probability."))
    _distance_rule(connections) && throw(
        ArgumentError(
            "drive! cannot use $(nameof(typeof(connections))) because virtual sources have no positions. " *
                "Use FixedProbability or FixedIndegree."
        )
    )
    any(x -> x isa _ByDistance, (weight, delay)) && throw(
        ArgumentError("drive! cannot use `by_distance` because virtual sources have no positions. Use a number, `f(pre)` or `f(pre, post)`.")
    )
    seed === nothing && (seed = _drive_seed(count(s -> s isa _SourceSpec, nb.projspecs)))
    if spikes === nothing
        rate !== nothing && n_ext isa Integer || throw(
            ArgumentError("drive! needs `rate` and an integer `n_ext` for Poisson sources, or a matrix `spikes` for replay.")
        )
        firing = (; rate, seed = something(fire_seed, seed) % UInt64)
    else
        spikes isa AbstractMatrix{Bool} || throw(ArgumentError("drive! needs a Boolean matrix `spikes` with one row per source and one column per step."))
        rate === nothing && fire_seed === nothing || throw(ArgumentError("drive! replays `spikes` as given. Omit `rate` and `fire_seed`."))
        n_ext === nothing || n_ext == size(spikes, 1) || throw(
            DimensionMismatch("drive! got `n_ext = $n_ext` but `spikes` has $(size(spikes, 1)) rows. Omit `n_ext` to use every row.")
        )
        n_ext = size(spikes, 1)
        firing = spikes
    end
    seed = seed % UInt64 ⊻ 0x243f6a8885a308d3     # wiring stream, independent of the per-step firing stream
    args = (; weight = something(weight, 1.0), delay = something(delay, 1.0), seed, index_type)
    push!(nb.projspecs, _SourceSpec(target, synapse, connections, args, adjust, plasticity, Int(n_ext), firing))
    return nb
end
function drive!(nb::NetworkBuilder, target::Symbol, synapse::AbstractSynapseModel; p = nothing, plasticity = nothing, kw...)
    _check_plasticity("drive!", plasticity)
    p isa Real || throw(ArgumentError("drive! needs connections. Pass the probability `p`, or a rule such as FixedIndegree(k) as the fourth argument."))
    return drive!(nb, target, synapse, FixedProbability(p); plasticity, kw...)
end
drive!(::NetworkBuilder, ::Symbol, ::AbstractSynapseModel, rule::AbstractPlasticityRule; kw...) =
    throw(ArgumentError("drive! got $(nameof(typeof(rule))) as the connection rule. Pass it as `plasticity` and choose connections with `p` or a rule such as FixedIndegree(k)."))

_check_plasticity(call, ::Union{Nothing, AbstractPlasticityRule}) = nothing
_check_plasticity(call, rule) = throw(
    ArgumentError(
        "$call got $(nameof(typeof(rule))) for `plasticity`. Use STDP, STD, or nothing." *
            (rule isa AbstractConnectionRule ? " Pass the rule for the connections as the fourth argument." : "")
    )
)

"""
    drive!(nb, target, synapse, stimulus) -> nb

Deliver `stimulus` to the `target` sub-population through any `synapse` model: a [`SynapticInput`](@ref), in which
every neuron, and every member of a batch, draws its own events. `stimulus` is a [`PoissonDrive`](@ref), an
[`InhomogeneousPoisson`](@ref), a [`FunctionalKick`](@ref), or a `TimedArray(data; as = :kick)`, with values in the
unit of the synapse's weights and rates in events per unit of time (per ms, not Hz as for the virtual sources of the
form with `rate`, `n_ext`, and `p`). The arrays and functions of a synaptic input are indexed by the neuron
in the whole network.

A [`PoissonDrive`](@ref) or [`InhomogeneousPoisson`](@ref) without a `seed` gets one from the position of its
input among those of `nb`, so the inputs are independent. Two inputs whose stimuli have the same type and were given
the same seed draw from one stream (see [`SynapticInput`](@ref)).
"""
function drive!(nb::NetworkBuilder, target::Symbol, synapse::AbstractSynapseModel, stimulus)
    stimulus = _own_seed(_check_input_stimulus(stimulus), count(s -> s isa _InputSpec, nb.projspecs))
    push!(nb.projspecs, _InputSpec(target, synapse, stimulus))
    return nb
end
export drive!

# The stimulus of the input that follows `k` others: one without a seed gets its own, as a drive of virtual sources does.
_own_seed(stimulus, k) = stimulus
_own_seed(w::WhiteNoise, k) = w.seeded ? w : WhiteNoise(w.σ, domain_seed(_drive_seed(k), DOMAIN_NOISE), true)
_own_seed(d::PoissonDrive, k) =
    d.seeded ? d : PoissonDrive(d.rate, d.weight, domain_seed(_drive_seed(k), DOMAIN_DRIVE), d.given)
_own_seed(d::InhomogeneousPoisson, k) =
    d.seeded ? d : InhomogeneousPoisson(d.rate, d.weight, domain_seed(_drive_seed(k), DOMAIN_INHOMPOISSON), d.given)

# The default `seed` of a drive that follows `k` others. Mixed by Philox: `_rng_key` folds the source index in
# with `⊻`, so simply related seeds would give some sources of one drive the spikes of another's.
function _drive_seed(k::Integer)
    seed = 0x9e3779b97f4a7c15                                         # the first drive's
    return k == 0 ? seed : first(philox((seed,), (k % UInt64, zero(UInt64)), Val(10)))
end

# A population name until build, then its range in the network.
struct _Targeted{S, R} <: AbstractStimulus
    stimulus::S
    targets::R
end
Adapt.@adapt_structure _Targeted
_stim_label(s::_Targeted) = "$(_stim_label(s.stimulus)) → $(s.targets)"
stim_point(::Type{<:_Targeted{S}}) where {S} = stim_point(S)
_given(s::_Targeted) = _given(s.stimulus)
_check_live(s::_Targeted) = _check_live(s.stimulus)
stim_upload(s::_Targeted, arch) = _Targeted(stim_upload(s.stimulus, arch), s.targets)
function stim_validate(s::_Targeted, N, nsteps, dt)
    issubset(s.targets, 1:N) || throw(ArgumentError("$(_stim_label(s)) names neurons of another network, which this one of $N does not have."))
    return stim_validate(s.stimulus, length(s.targets), nsteps, dt)
end
@inline stim_kick(s::_Targeted, x) = x.i in s.targets ? stim_kick(s.stimulus, x) : -zero(x.dt)
@inline function stim_noise(s::_Targeted, x)
    x.i in s.targets || return -zero(x.dt)
    i = x.i - first(s.targets) + 1     # local strength, network-wide random draw
    return stim_noise(s.stimulus, merge(x, (; i)), x.i)
end

# Direct inputs of one kind without a seed draw apart, and apart from those with a seed. The first keeps the draws that it
# has on its own, unless another was given its seed. The others count down, away from the inputs through synapses.
function _seed_direct(drive, stimuli)
    inputs = Any[drive, stimuli...]
    taken = Set((nameof(typeof(d)), d.seed) for d in map(_untargeted, inputs) if d isa _Random && d.seeded)
    others = Dict{Symbol, Int}()
    for (j, s) in pairs(inputs)
        d = _untargeted(s)
        _unseeded(d) || continue
        kind = nameof(typeof(d))
        k = get(others, kind, 0)
        own = k == 0 ? d : _own_seed(d, -k)
        while (kind, own.seed) in taken
            k += 1
            own = _own_seed(d, -k)
        end
        others[kind] = k + 1
        inputs[j] = s isa _Targeted ? _Targeted(own, s.targets) : own
    end
    return first(inputs), inputs[2:end]
end
const _Random = Union{WhiteNoise, PoissonDrive, InhomogeneousPoisson}
_untargeted(s) = s
_untargeted(s::_Targeted) = s.stimulus
_unseeded(s) = s isa _Random && !s.seeded
# The range of a population. A stimulus of another network has one already.
_resolve_targets(reg, s) = s
_resolve_targets(reg, s::_Targeted{<:Any, Symbol}) = _Targeted(s.stimulus, _subrange(reg, s.targets))

"""
    stimulate!(nb, stimulus) -> nb
    stimulate!(nb, target, stimulus) -> nb

Attach an external stimulus (a [`FunctionalCurrent`](@ref), [`TimedArray`](@ref),
[`InhomogeneousPoisson`](@ref), analytic shape, …) to the whole network. Repeatable; the stimuli compose
with each other and with the populations' `input`, and are folded in at [`build`](@ref).
For [`WhiteNoise`](@ref) and [`PoissonDrive`](@ref), name a population as `target` to drive
only those neurons. A vector or function of noise strengths counts from 1 in that population.
An input without a `seed` draws independently of all others of its kind.
See the [Inputs & stimuli](@ref) guide.
"""
function stimulate!(nb::NetworkBuilder, stimulus)
    push!(nb.stimuli, stimulus)
    return nb
end
function stimulate!(nb::NetworkBuilder, target::Symbol, stimulus)
    target === :all && return stimulate!(nb, stimulus)
    stimulus isa Union{WhiteNoise, PoissonDrive} || throw(
        ArgumentError("stimulate!(nb, :$target, …) takes WhiteNoise or PoissonDrive. Use :all and set other neurons' inputs to zero.")
    )
    return stimulate!(nb, _Targeted(stimulus, target))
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

# A prebuilt connectome, a custom rule or an adjuster could connect the wrong populations without going out of bounds.
function _check_connectome(conn, spec, n, description)
    call = n.external ? "drive!(…, :$(spec.dst), …)" : _project_call(spec.src => spec.dst)
    what = "$call: $description"
    conn isa AbstractConnectivity || throw(ArgumentError("$what must be an `AbstractConnectivity`. Return one from `Dewdrop.connectome`."))
    npre(conn) == n.npre && npost(conn) == n.npost || throw(
        DimensionMismatch(
            "$what is $(npre(conn)) × $(npost(conn)), but this network needs $(n.npre) × $(n.npost) (flat indices over all populations)"
        )
    )
    conn isa SparseCSR || return nothing
    nedges(conn) == 0 && return nothing
    source = n.external ? "the range of the sources" : "population :$(spec.src)"
    for (role, idx, name, rng) in (("sources", conn.src, source, n.sources), ("targets", conn.post, "population :$(spec.dst)", n.targets))
        lo, hi = extrema(idx)
        (lo in rng && hi in rng) || throw(ArgumentError("$what has $role in $lo:$hi, but $name is $rng"))
    end
    return nothing
end

# Build and adjust on the host so only the finished connectome moves to the device.
function _build_connectome(spec, neurons, arch)
    rule = spec.rule
    if rule isa AbstractConnectivity
        _check_connectome(rule, spec, neurons, "the prebuilt `connectivity`")
        conn = spec.adjust === nothing ? rule : deepcopy(rule)
    else
        if _distance_rule(rule) && neurons.positions === nothing
            throw(
                ArgumentError(
                    "$(_project_call(spec.src => spec.dst)) needs `positions` for $(nameof(typeof(rule))). " *
                        "Give them to each `population!`."
                )
            )
        end
        conn = connectome(rule, neurons; spec.kw...)
        if !(rule isa Union{FixedProbability, FixedIndegree, _DistanceRule})   # avoid a second pass over built-in draws
            _check_connectome(conn, spec, neurons, "the connectome returned by $(nameof(typeof(rule)))")
        end
    end
    if spec.adjust !== nothing
        conn isa SparseCSR || _requires_stored("adjust")
        _apply_adjust(spec.adjust, conn, neurons.sources, neurons.targets)
        _check_connectome(conn, spec, neurons, "after `adjust`, the connectome")
    end
    return on_architecture(arch, _bound_rows(conn, neurons))
end

_build_projection(spec::_InputSpec, reg::NamedTuple, positions, arch, N::Int) =
    Projection(SynapticInput(spec.synapse, spec.stimulus, _subrange(reg, spec.dst)), _empty_csr(arch, N))
function _build_projection(spec::_ConnSpec, reg::NamedTuple, positions, arch, N::Int)
    sources = _subrange(reg, spec.src)
    targets = _subrange(reg, spec.dst)
    neurons = (; npre = N, npost = N, sources, targets, positions, external = false)
    conn = _build_connectome(spec, neurons, arch)
    return Projection(spec.synapse, conn; spec.plasticity)
end

# An empty outer connectome keeps network spikes out of the drive.
function _build_projection(spec::_SourceSpec, reg::NamedTuple, positions, arch, N::Int)
    targets = _subrange(reg, spec.dst)
    neurons = (; npre = spec.n_ext, npost = N, sources = 1:spec.n_ext, targets, positions = nothing, external = true)
    extconn = _build_connectome(spec, neurons, arch)
    source = spec.firing isa AbstractMatrix ? SpikeSourceArray(spec.synapse, extconn, spec.firing) :
        PoissonSource(spec.synapse, extconn; spec.firing...)
    return Projection(source, _empty_csr(arch, N); spec.plasticity)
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
    drive, stimuli = _seed_direct(drive, stimuli)
    stimuli = map(s -> _resolve_targets(reg, s), stimuli)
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
