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
    family = M.name.wrapper
    body = Base.unwrap_unionall(family)
    # A field declared as `Float64` keeps that type, with its value rounded like the rest of the model.
    fixed = map((declared, new) -> declared in _FLOATS && new in _FLOATS, fieldtypes(body), Tuple(V.parameters))
    fits(T) = all(splat((fixed, new, field) -> fixed || new <: field), zip(fixed, V.parameters, fieldtypes(T)))
    fits(M) && return M
    patterns, actual = Any[], Any[]
    for (declared, old, new, fixed) in zip(fieldtypes(body), fieldtypes(M), V.parameters, fixed)
        (fixed || new <: old) && continue
        declared, old = _present(declared), _present(old)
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

const _FLOATS = (Float16, Float32, Float64)
_present(T) = T isa Union ? (T.a === Nothing ? T.b : T.b === Nothing ? T.a : T) : T      # `T` of `Union{Nothing, T}`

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

# Only overrides need conversion. Never promote an abstract field to the type of a neighbor.
# Generated: with an array among the fields, Julia 1.12 does not resolve the fields of a closure over `m`.
@generated function _replace(m::M, changes::NamedTuple{K}) where {M, K}
    values = [k in K ? :(_field($(fieldtype(M, k)), changes.$k)) : :(getfield(m, $(QuoteNode(k)))) for k in fieldnames(M)]
    return Expr(:block, Expr(:meta, :inline), :(NamedTuple{$(fieldnames(M))}(($(values...),))))
end

# A constructor may index or mutate an array. Try it on private host values, never on the model.
_host_model(m) = isbits(m) ? m : _move_fields(m, adapt(Array, _fields(m)), "Adapt.adapt_structure")
_private(host) = _stored(host, deepcopy(_fields(host)))
function _roundtrips(m)
    return try
        _keeps_fields(m)
    catch e
        e isa InterruptException && rethrow()
        false
    end
end
# A constructor that takes the fields of the base and throws for others objects to a value, so let its error through.
function _keeps_fields(m)
    host = _host_model(m)
    own = _private(host)
    return _constructs(own) && _same(own, host)
end
# Whether the constructor keeps the fields of `own`. An array that it changes in place still equals itself, so compare
# `own` with the original afterwards.
function _constructs(own)
    copy = typeof(own)(values(_fields(own))...)
    return typeof(copy) === typeof(own) && _same(copy, own)
end
_custom(m) = applicable(rebuild, m, _fields(m))
_can_update(m) = _custom(m) || _roundtrips(m)
@noinline function _update_error(m)
    name = nameof(typeof(m))
    return ArgumentError(
        "cannot rebuild $name from its fields because its constructor changes them or does not accept them. " *
            "Define Dewdrop.rebuild(m::$name, fields) or build separate networks and use mode = :multirun."
    )
end

function _setparams(m, nt::NamedTuple)
    M = typeof(m)
    for k in keys(nt)
        hasfield(M, k) ||
            throw(ArgumentError("sweep parameter `$k` is not a field of $M (its fields: $(join(fieldnames(M), ", ")))"))
    end
    fields = _replace(m, _plain(M, nt))
    fields === _fields(m) && return m
    _custom(m) && return rebuild(m, fields)::M
    new = rebuild(M, fields)
    _roundtrips(m) && _keeps_fields(new) || throw(_update_error(m))
    return new
end

@inline _column(a, i, b) = @inbounds a[b]
@inline _column(a::AbstractMatrix, i, b) = @inbounds a[i, b]
@inline _changes(params, i, b) = _map_values(a -> _column(a, i, b), params)
@inline _resolved(make, m, params, i, b) = make(m, _replace(m, _changes(params, i, b)))::typeof(m)

# Check requested values as well as the base. A constructor dividing by 100 keeps a zero.
function _check_updates(m, params, N, B, per_neuron = (;))
    _custom(m) && return nothing
    _roundtrips(m) || throw(_update_error(m))
    host = _host_model(m)
    given = adapt(Array, (params, per_neuron))
    own, (cols, cells) = _private(host), deepcopy(given)         # one copy for all neurons and members
    rows = !isempty(cells) || any(a -> a isa AbstractMatrix, cols) ? N : 1
    for b in 1:B, i in 1:rows
        base = isempty(cells) ? own : _resolved(_stored, own, cells, i, i)
        new = _resolved(_stored, base, cols, i, b)
        _constructs(new) || throw(_update_error(m))
    end
    _same(own, host) && _same((cols, cells), given) || throw(_update_error(m))
    return nothing
end
