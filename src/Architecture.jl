# * Architecture seam
# A single trait selecting the execution device/memory, with one allocation
# point, so an entire simulation can be moved to a device via `Adapt`.

"""
    AbstractArchitecture

Trait selecting the execution device and memory space for a simulation. [`CPU`](@ref)
ships in the core; a `GPU` architecture is provided by the CUDA/KernelAbstractions
package extensions.
"""
abstract type AbstractArchitecture end

"""
    CPU()

Host architecture; simulation state lives in `Array`s and kernels run on CPU
threads.
"""
struct CPU <: AbstractArchitecture end
export CPU

"""
    GPU()

Device architecture; simulation state lives in GPU arrays and the same KernelAbstractions
kernels run on the device. Requires a GPU package extension; `using CUDA` enables it (the
extension maps [`array_type`](@ref)`(GPU())` to `CuArray`).
"""
struct GPU <: AbstractArchitecture end
export GPU

"""
    array_type(arch)

The backing array type used to allocate state on `arch` (`Array` for [`CPU`](@ref)).
"""
function array_type end
array_type(::CPU) = Array
public array_type

"""
    on_architecture(arch, x)

Move `x` onto `arch`'s memory. Delegates to `Adapt.adapt`, so scalars and other
non-array leaves pass through unchanged and nested structures recurse field-wise.
"""
on_architecture(arch::AbstractArchitecture, x) = adapt(array_type(arch), x)

"""
    architecture(x) -> AbstractArchitecture

The architecture that owns array `x`: the inverse of [`on_architecture`](@ref).
Recurses through Base wrapper arrays (`SubArray`, `ReshapedArray`, `PermutedDimsArray`)
to their parent; GPU array types extend this in the GPU package extension. Used by
tests and the reinit path to recover an array's device.
"""
architecture(::Array) = CPU()
architecture(a::SubArray) = architecture(parent(a))
architecture(a::Base.ReshapedArray) = architecture(parent(a))
architecture(a::Base.PermutedDimsArray) = architecture(parent(a))

"""
    allocate(arch, T, dims...)

The single allocation point: allocate an uninitialised array
of element type `T` with shape `dims` on `arch`. All core state allocation routes
through here so the architecture controls the memory space.
"""
function allocate(arch::AbstractArchitecture, ::Type{T}, dims::Integer...) where {T}
    return array_type(arch){T}(undef, dims...)
end

# Compile-time walk over a tuple, applying `f!` to each element. Every per-step phase hook is this
# same unrolled walk over the projection or monitor tuple; `::F where {F}` keeps the function
# argument specialised, so each call site still unrolls to straight-line code with no dispatch left.
# Generated, since `Base.tail`, `map` and `filter` lose the types of a tuple with more than about 30 elements.
@generated function _foreach_tuple!(f!::F, t::Union{Tuple, NamedTuple}, args...) where {F}
    return Expr(:block, Expr(:meta, :inline), (:(f!(getfield(t, $i), args...)) for i in 1:fieldcount(t))..., nothing)
end
@generated _any_tuple(f::F, t::Tuple) where {F} = Expr(:block, Expr(:meta, :inline), Expr(:||, (:(f(t[$i])) for i in 1:fieldcount(t))..., false))
@generated _rest(t::Tuple) = Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:(t[$i]) for i in 2:fieldcount(t))...))
# `map` over tuples of one length, or over named tuples with the same names.
@generated function _map_values(f::F, t, rest...) where {F}
    alike = t <: NamedTuple ? NamedTuple{fieldnames(t)} : NTuple{fieldcount(t), Any}
    for r in rest
        r <: alike || return :(_names_differ(t, $(r <: Union{Tuple, NamedTuple} ? fieldnames(r) : r)))
    end
    each = map(1:fieldcount(t)) do i
        at = t <: NamedTuple ? QuoteNode(fieldname(t, i)) : i
        :(f(getfield(t, $at), $((:(getfield(rest[$j], $at)) for j in 1:length(rest))...)))
    end
    values = Expr(:tuple, each...)
    return Expr(:block, Expr(:meta, :inline), t <: NamedTuple ? :(NamedTuple{$(fieldnames(t))}($values)) : values)
end
@noinline _names_differ(t, got) = throw(ArgumentError("a neuron has the variables $(keys(t)), in this order, but its model returned $got."))
