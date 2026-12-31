"""
    Dewdrop.rebuild(model, fields)
    Dewdrop.rebuild(::Type{M}, fields) -> M

Define the first form for a neuron, synapse or learning rule whose positional constructor
changes its arguments or does not accept its own fields. Dewdrop supplies a named tuple of
**all** fields in declaration order, with the new values in the units stored in the model.
Return a model of the same type. For example, if `gain` is already a fraction, keep it with

```julia
Dewdrop.rebuild(m::Scaled, fields) = Dewdrop.rebuild(typeof(m), fields)
```

For a field derived from another, update it here. A neuron method runs in the step, including
on a GPU, so it must be pure and allocation-free. Without a method, Dewdrop checks the
positional constructor before accepting changes in [`Heterogeneous`](@ref) or a sweep.

The second form stores the fields directly, without calling a constructor. Use it only
for complete, consistent fields. Dewdrop uses it for [`convertfloat`](@ref) and device moves,
which must preserve even the rounding of derived values.
"""
@generated function rebuild(::Type{M}, fields::NamedTuple{names}) where {M, names}
    isconcretetype(M) && isstructtype(M) && names === fieldnames(M) ||
        return :(throw(ArgumentError("rebuild needs a concrete struct type and all its fields in declaration order")))
    args = [:(_field($(fieldtype(M, i)), getfield(fields, $i))) for i in 1:fieldcount(M)]
    return Expr(:block, Expr(:meta, :inline), Expr(:new, M, args...))
end
public rebuild

@inline _field(::Type{T}, x) where {T} = x isa T ? x : convert(T, x)::T
@inline _stored(m, fields) = rebuild(typeof(m), fields)
@inline _fields(m::M) where {M} = NamedTuple{fieldnames(M)}(ntuple(i -> getfield(m, i), Val(fieldcount(M))))

# Match the field declarations against the moved values. Ref binds a type parameter exactly
# (a tuple alone would also admit any supertype). An abstract array matches by its supertype.
function _storage_type(M, V)
    fits(T) = V <: Tuple{fieldtypes(T)...}
    fits(M) && return M
    family = M.name.wrapper
    body = Base.unwrap_unionall(family)
    patterns, actual = Any[], Any[]
    for (declared, old, new) in zip(fieldtypes(body), fieldtypes(M), V.parameters)
        new <: old && continue
        exact = declared isa TypeVar || isconcretetype(old)
        push!(patterns, exact ? Ref{declared} : declared)
        push!(actual, exact ? Ref{new} : new)
    end
    pattern = Base.rewrap_unionall(Tuple{body, patterns...}, family)
    match = typeintersect(pattern, Tuple{Any, actual...})
    Base.unwrap_unionall(match) isa DataType || return nothing
    params = Base.unwrap_unionall(match).parameters[1].parameters
    # A parameter absent from the changed fields, such as a tag, stays as it was.
    args = map((p, old) -> p isa TypeVar ? old : p, Tuple(params), Tuple(M.parameters))
    T = try
        family{args...}
    catch e
        e isa TypeError || rethrow()
        return nothing
    end
    return isconcretetype(T) && fits(T) ? T : nothing
end

@generated function _retarget(::Type{M}, ::Type{V}, operation) where {M, V}
    T = _storage_type(M, V)
    T === nothing && return :(_storage_error(M, V, operation))
    return :($T)
end
@noinline _storage_error(M, V, operation) = throw(
    ArgumentError("cannot store $V in the fields of $M after conversion. Define a method of $operation for $(nameof(M)).")
)
@inline function _move_fields(m, fields, operation)
    fields === _fields(m) && return m
    M = _retarget(typeof(m), Base.typesof(values(fields)...), operation)
    return rebuild(M, fields)
end
