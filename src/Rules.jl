"""
    AbstractConnectionRule

A rule for choosing which pairs of neurons to connect. Define one method of
[`connectome`](@ref) to use a rule in [`project!`](@ref) and [`drive!`](@ref).
"""
abstract type AbstractConnectionRule end

"""
    Dewdrop.connectome(rule, neurons; weight, delay, seed, index_type) -> AbstractConnectivity

Build the connections of `rule` on the CPU. Return an [`AbstractConnectivity`](@ref) of size
`neurons.npre × neurons.npost`, with edges from `neurons.sources` to `neurons.targets`.
`index_type` is `nothing` unless the user gave one. Pass it on to `SparseCSR`.
For [`project!`](@ref), `neurons.external` is false and both ranges use indices in the
whole network. `neurons.positions` holds the positions of all neurons, or `nothing`
if none were given.

For [`drive!`](@ref), `neurons.external` is true, `npre` is the number of virtual sources,
`sources` is `1:npre`, and `positions` is `nothing`. A source and a target with the same
index are then distinct. The builder applies `adjust` to stored connections and moves the result to the device.
"""
function connectome end
public AbstractConnectionRule, connectome

"""
    FixedProbability(p; allow_self=false)

Connect each source to each target with probability `p` using [`fixed_prob`](@ref).
Set `allow_self = true` to include self-connections.
"""
struct FixedProbability{T <: Real} <: AbstractConnectionRule
    p::T
    allow_self::Bool
end
FixedProbability(p; allow_self = nothing) = FixedProbability(p, something(allow_self, false))

"""
    FixedIndegree(k; replace=false, allow_self=false)

Give each target `k` inputs using [`fixed_indegree`](@ref). Set `replace = true` to allow
repeated draws of a source and `allow_self = true` to include self-connections.
"""
struct FixedIndegree{T <: Real} <: AbstractConnectionRule
    k::T
    replace::Bool
    allow_self::Bool
end
FixedIndegree(k; replace = nothing, allow_self = nothing) =
    FixedIndegree(k, something(replace, false), something(allow_self, false))

"""
    DistanceKernel(kernel; period=nothing, allow_self=false)

Connect each pair with probability `kernel(distance)` using [`distance_prob`](@ref).
Give every population `positions`. For periodic boundaries, pass the side lengths as `period`.
A `kernel` with a cutoff, such as [`box_kernel`](@ref) or [`Cutoff`](@ref), makes large networks faster to build.
"""
struct DistanceKernel{K, P} <: AbstractConnectionRule
    kernel::K
    period::P
    allow_self::Bool
end
DistanceKernel(kernel; period = nothing, allow_self = nothing) = DistanceKernel(kernel, period, something(allow_self, false))

"""
    DistanceFixedCount(kernel, count; period=nothing, allow_self=false)

Draw `count` pairs in total without replacement, with probabilities proportional
to `kernel(distance)`, using [`distance_fixed_count`](@ref). Give positions and periodic
boundaries as for [`DistanceKernel`](@ref).
"""
struct DistanceFixedCount{K, C, P} <: AbstractConnectionRule
    kernel::K
    count::C
    period::P
    allow_self::Bool
end
DistanceFixedCount(kernel, count; period = nothing, allow_self = nothing) =
    DistanceFixedCount(kernel, count, period, something(allow_self, false))
export FixedProbability, FixedIndegree, DistanceKernel, DistanceFixedCount
const _DistanceRule = Union{DistanceKernel, DistanceFixedCount}
_distance_rule(rule) = rule isa _DistanceRule

# `by_distance(f)` uses the positions of the populations, which these two functions do not know.
_placed(x, positions) = x
_placed(x::_ByDistance, positions) = x.positions === nothing ? by_distance(x.f, positions; x.period) : x
connectome(r::FixedProbability, n; weight, delay, kw...) = fixed_prob(
    CPU(), n.npre, n.npost, r.p; weight = _placed(weight, n.positions), delay = _placed(delay, n.positions),
    n.sources, n.targets, allow_self = n.external || r.allow_self, kw...
)
connectome(r::FixedIndegree, n; weight, delay, kw...) = fixed_indegree(
    CPU(), n.npre, n.npost, r.k; weight = _placed(weight, n.positions), delay = _placed(delay, n.positions),
    n.sources, n.targets, r.replace, allow_self = n.external || r.allow_self, kw...
)
connectome(r::DistanceKernel, n; kw...) =
    distance_prob(CPU(), n.positions; n.sources, n.targets, r.kernel, r.period, r.allow_self, kw...)
connectome(r::DistanceFixedCount, n; kw...) =
    distance_fixed_count(CPU(), n.positions; n.sources, n.targets, r.kernel, r.count, r.period, r.allow_self, kw...)
