# * Per-neuron heterogeneous parameters: `Heterogeneous(base; field = array, …)` wraps a
# scalar neuron model and overrides chosen parameters with per-neuron arrays. Storage is a frozen
# array (computed once at construction, read many times), not a procedural in-kernel draw: a per-neuron
# parameter is time-constant, so recomputing it every step would be pure waste; an array is general
# (block E/I, parametric distributions, or loaded data), trivially reproducible, and Adapt-movable.
# Reproducible distributions are obtained by filling the array via the counter-based RNG (`per_neuron`).

"""
    Heterogeneous(base; field = array, …)

Wrap a scalar neuron `base` model, overriding the named parameter `field`s with per-neuron arrays
(each length `N`, the population size). Fields not overridden keep the scalar value. Use for E/I
populations with different parameters, or any per-neuron heterogeneity. Fill arrays reproducibly with
[`per_neuron`](@ref) + the counter RNG. The fused cell step resolves the parameters at each neuron.
Use the canonical schedule. With ForwardDiff, build `base` at the element type of the differentiated array.
If the constructor changes the stored fields or requires other arguments, define [`rebuild`](@ref).

As one group of a [`MultiModel`](@ref) the arrays still span the whole population (length `N`, indexed
by the flat neuron index), not just the group's range; entries outside the group are never read. In
[`population!`](@ref) they may span that population only.
"""
struct Heterogeneous{M <: AbstractNeuronModel, NT <: NamedTuple, F} <: AbstractNeuronModel
    base::M
    params::NT
    make::F
end
Heterogeneous(base::AbstractNeuronModel; kw...) = Heterogeneous(base, NamedTuple(kw))
function Heterogeneous(base::AbstractNeuronModel, nt::NamedTuple)
    isempty(nt) && throw(ArgumentError("Heterogeneous: pass at least one per-neuron parameter array"))
    nt = _plain(typeof(base), nt)
    for (k, a) in pairs(nt)
        hasfield(typeof(base), k) || throw(ArgumentError("Heterogeneous: `$k` is not a field of $(typeof(base))"))
        a isa AbstractVector || throw(ArgumentError("Heterogeneous: override `$k` must be a per-neuron vector"))
        length(a) == length(first(nt)) || throw(ArgumentError("Heterogeneous arrays must have the same length"))
        _check_derivatives(float_type(base), k, a)
    end
    _check_updates(base, nt, 1, length(first(nt)))
    return Heterogeneous(base, nt, _custom(base) ? rebuild : _stored)
end
export Heterogeneous
# The base cannot hold a dual number of another type, and would fail inside a step. A `Vector{Real}` may contain some.
function _check_derivatives(::Type{T}, k, a) where {T}
    eltype(a) <: Union{T, AbstractFloat} && return nothing
    for x in on_architecture(CPU(), a)
        promote_type(T, typeof(x)) === T || _primal(x) === x ||
            throw(ArgumentError("Heterogeneous: build the base model at the element type of `$k` ($(typeof(x))) to keep its derivatives."))
    end
    return nothing
end
_upload_model(arch, m) = on_architecture(arch, m)
_upload_model(::CPU, m) = m
_upload_model(arch::CPU, h::Heterogeneous) = Heterogeneous(h.base, on_architecture(arch, h.params), h.make)
Base.Broadcast.broadcastable(h::Heterogeneous) = Ref(h)

statevars(::Type{<:Heterogeneous{M}}) where {M} = statevars(M)
_parameter_units(::Type{<:Heterogeneous{M}}) where {M} = _parameter_units(M)
float_type(h::Heterogeneous) = float_type(h.base)
@inline _is_hetero(::Heterogeneous) = true                    # init selects the fused step
@inline _resting(h::Heterogeneous) = _resting(h.base)         # default initial V uses the base's EL

@inline _resolve(h::Heterogeneous, i) = _resolved(h.make, h.base, h.params, i, i)

# Default initial V reads each neuron's resolved model, so an overridden `EL` (or `VL`) sets that
# neuron's resting potential instead of every neuron starting at the base scalar. One fused broadcast
# (`_resolve` is the same function the fused kernel uses); an explicit `v0` takes
# the generic path.
@inline _resting_of(h::Heterogeneous, i) = _resting(_resolve(h, i))
# `offset` shifts the read into the flat population index. As a `MultiModel` group this model's `V`
# slice is a view over the group's range while its override arrays span the whole population (the
# indexing the fused kernel uses), so the slice must be read at its global position.
function _init_voltage_model!(V, h::Heterogeneous, ::Nothing, ::Type{T}, seed, offset::Int = 0) where {T}
    idx = reshape((1 + offset):(size(V, 1) + offset), :, ntuple(_ -> 1, ndims(V) - 1)...)
    V .= T.(_resting_of.(h, idx))
    return V
end
# A plain scalar model carries no override arrays to validate; the seam exists so a `MultiModel` can
# check its groups uniformly.
_check_hetero(::AbstractNeuronModel, N::Integer) = nothing
# validate the override arrays against the population size (called from init)
function _check_hetero(h::Heterogeneous, N::Integer)
    for (k, a) in pairs(h.params)
        length(a) == N || throw(ArgumentError("Heterogeneous override `$k` has length $(length(a)) but N = $N"))
    end
    return nothing
end

"""
    per_neuron(f, N) -> Vector

Materialise a per-neuron parameter array `[f(i) for i in 1:N]`. For a reproducible distribution, draw
from the counter RNG, e.g. `per_neuron(i -> μ + σ*draw_normal(Float64, seed, 0, i), N)`; for block E/I,
`vcat(fill(xE, NE), fill(xI, NI))`.
"""
per_neuron(f, N::Integer) = [f(i) for i in 1:Int(N)]
export per_neuron
