using Adapt

mutable struct _CountCopies{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    data::A
    copies::Int
end
_CountCopies(a) = _CountCopies(a, 0)
Adapt.adapt_storage(::Type{_CountCopies}, a::AbstractArray) = _CountCopies(a)
Base.size(a::_CountCopies) = size(a.data)
Base.getindex(a::_CountCopies, i...) = a.data[i...]
function Base.Array(a::_CountCopies)
    a.copies += 1
    return Array(a.data)
end
function Adapt.adapt_storage(::Type{Array}, a::_CountCopies)
    host = adapt(Array, a.data)
    a.copies += host !== a.data
    return host
end
