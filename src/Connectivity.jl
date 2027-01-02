"""
    AbstractConnectivity

Define [`npre`](@ref), [`npost`](@ref), and [`for_each_post`](@ref) for a connectivity of
your own. Pass it to [`project!`](@ref) or [`Projection`](@ref). The built-in rules
return a [`SparseCSR`](@ref) unless wrapped in [`Calculated`](@ref).
"""
abstract type AbstractConnectivity end
public AbstractConnectivity, npre, npost, for_each_post

# A connectivity without stored edges carries its measured size and ring scale from init.
struct _Prepared{C, F} <: AbstractConnectivity
    conn::C
    fit::F
end
Adapt.@adapt_structure _Prepared
npre(c::_Prepared) = npre(c.conn)
npost(c::_Prepared) = npost(c.conn)
nedges(c::_Prepared) = c.fit.edges
@inline for_each_post(f::F, c::_Prepared, pre) where {F} = for_each_post(f, c.conn, pre)

"""
    SparseCSR(arch, edges; npre, npost, index_type=nothing)

Compressed-sparse-row connectivity grouped by presynaptic neuron. `edges` is a
collection of `(pre, post, weight, delay)` tuples. As everywhere in Dewdrop, a `delay` is a
number of milliseconds, whole or not, or [`steps(n)`](@ref steps) for a number of time steps; all
edges use the same unit. With `Unitful` loaded, a `weight` and a `delay` may have units. Out-edges of
presynaptic neuron `i` occupy `rowptr[i]:rowptr[i+1]-1` of the parallel `post` / `weight` /
`delay` arrays, in the order given. Arrays are allocated through `arch`.

Indices and delays in steps take 32 bits each, or 64 if the network has more neurons or connections than `Int32` can count
(about 2.1 billion). `index_type` chooses a type instead.
"""
struct SparseCSR{
        RV <: AbstractVector{<:Integer},
        PV <: AbstractVector{<:Integer},
        WV <: AbstractVector,
        DV <: AbstractVector{<:Real},   # Int = resolved steps (per step); Float = unresolved ms delays
    } <: AbstractConnectivity
    rowptr::RV   # length npre + 1, 1-based: out-edges of pre i are rowptr[i]:rowptr[i+1]-1
    post::PV     # length nedges, postsynaptic target indices
    weight::WV   # length nedges, per-synapse weights
    delay::DV    # length nedges, per-synapse conduction delays (integer time steps)
    src::PV      # length nedges, presynaptic source of each edge (the inverse of rowptr);
    # materialised so the GPU scatter can be edge-parallel (one thread per synapse) without a
    # per-edge binary search; sorted ascending (edges are grouped by source), so the idle-thread
    # `spiked[src[e]]` reads stay coalesced at sparse firing.
    maxdeg::Int  # the largest out-degree (longest row); sizes the compacted 2-level scatter launch
    npre::Int
    npost::Int
    given::WeightKind   # what the unit of the weights said they are (src/Units.jl); `Projection` checks it
end
SparseCSR(rowptr, post, weight, delay, src, maxdeg, npre, npost) =
    SparseCSR(rowptr, post, weight, delay, src, maxdeg, npre, npost, any_weight)
Adapt.@adapt_structure SparseCSR
export SparseCSR
_given(conn::SparseCSR) = conn.given

# Delay units. A synaptic delay is a physical time (ms) by default (the same units as `dt` and
# every other quantity), resolved to integer steps at the solve `dt`, so its meaning is dt-independent.
# `steps(n)` is the escape for an exact step count. The connectome stores ms as a float and steps as an integer;
# `init` resolves them via [`_resolve_delays`](@ref) once `dt` is known (the per-step
# scatter always reads the resolved integer-step connectome).
struct Steps
    n::Int
    Steps(n::Integer) = n ≥ 1 ? new(Int(n)) :
        throw(ArgumentError("steps(n) requires n ≥ 1 (the fixed-step engine cannot deliver within a step); got $n"))
end
"""
    steps(n)

An explicit synaptic delay of `n` integer time steps (units of `dt`), bypassing the default millisecond
interpretation: e.g. `delay = steps(5)`. A bare number is a delay in milliseconds. Requires `n ≥ 1`
(the fixed-step engine delivers in the next step, so it cannot represent a within-step delay). The delays of
one connectome share a unit, so a `delay` function returns `steps(n)` for every connection or for none.
"""
steps(n::Integer) = Steps(n)
export steps

@inline _ms_to_steps(ms::Real, dt::Real) = max(1, round(Int, ms / dt))   # physical ms → integer steps (≥1)
@inline _delayval(d::Steps) = d.n           # explicit steps → stored Int (resolution is the identity)
@inline _delayval(d::Real) = Float64(_check_delay(d))   # ms → stored Float (resolution converts at the solve dt)
_check_delay(d) = 0 ≤ d < Inf ? d : throw(ArgumentError("a delay must be a finite time of 0 ms or more (got $d)"))
# In a list of edges a float keeps its type: `0.75f0 / 0.1f0` rounds to 8 steps, but to 7 once widened.
@inline _edgedelay(d) = _delayval(d)
@inline _edgedelay(d::AbstractFloat) = _check_delay(d)
# A connectome holds its delays in one unit, that of the first edge: a delay in the other would be read in it.
_check_delay_unit(d, insteps::Bool) = (d isa Integer) == insteps || throw(
    ArgumentError(
        "delays mix milliseconds and `steps(n)`: got $(d isa Integer ? "steps($d)" : "$d ms") after a delay in " *
            "$(insteps ? "steps" : "milliseconds"). Give all delays of a connectome in the same unit."
    )
)

SparseCSR(arch::AbstractArchitecture, edges; kw...) = _csr(_edgedelay, arch, edges; kw...)

# `n` is the largest number to index, and `rowptr` goes to one more.
_index_type(::Type{IT}, n) where {IT <: Integer} = IT
_index_type(::Nothing, n) = n < typemax(Int32) ? Int32 : Int

# The connectome of a list of edges, where `stored(delay)` is the delay as the connectome holds it. Edges that
# Dewdrop made or took from another connectome hold such values already, and pass `identity`.
function _csr(
        stored::F, arch::AbstractArchitecture, edges; npre::Integer, npost::Integer,
        index_type::Union{Nothing, Type{<:Integer}} = nothing, given::WeightKind = any_weight, values = nothing,
    ) where {F}
    IT = _index_type(index_type, max(npre, npost, length(edges)))
    return _csr(stored, arch, edges, IT, npre, npost, given, values)
end
function _csr(stored::F, arch, edges, ::Type{IT}, npre, npost, given, values) where {F, IT}
    Tw = isempty(edges) ? Float32 : typeof(to_weight(edges[1][3]))
    nE = length(edges)

    # Validate the edge list here, once: every scatter reads `post[e]` under `@inbounds`, so an
    # out-of-range target would be an out-of-bounds write into the delay ring rather than an error.
    counts = zeros(Int, npre)
    insteps = isempty(edges) || stored(edges[1][4]) isa Integer
    for e in edges
        pre, p, d = e[1], e[2], stored(e[4])
        _check_delay_unit(d, insteps)
        given = _join_kinds(given, _weight_kind(e[3]))
        (1 ≤ pre ≤ npre) || throw(ArgumentError("SparseCSR: edge source $pre is outside 1:$npre"))
        (1 ≤ p ≤ npost) || throw(ArgumentError("SparseCSR: edge target $p is outside 1:$npost"))
        counts[pre] += 1
    end
    rowptr = Vector{IT}(undef, npre + 1)
    rowptr[1] = 1
    maxdeg = 0
    for i in 1:npre
        rowptr[i + 1] = rowptr[i] + counts[i]
        maxdeg = max(maxdeg, counts[i])
    end

    Td0 = isempty(edges) ? IT : typeof(stored(edges[1][4]))
    Td = Td0 <: Integer ? IT : Td0   # step (Int) delays → the narrow index type; ms (Float) keep precision
    post = Vector{IT}(undef, nE)
    weight = Vector{Tw}(undef, nE)
    delay = Vector{Td}(undef, nE)
    src = Vector{IT}(undef, nE)
    fillpos = Vector{Int}(rowptr)
    for e in edges
        pre, p, w, d = e
        idx = fillpos[pre]
        post[idx] = p
        weight[idx] = to_weight(w)
        delay[idx] = stored(d)
        src[idx] = pre
        fillpos[pre] += 1
    end

    if values !== nothing
        weight, delay = _pair_values(values, src, post, weight, delay)
        given = values.given
    end
    return SparseCSR(
        on_architecture(arch, rowptr),
        on_architecture(arch, post),
        on_architecture(arch, weight),
        on_architecture(arch, delay),
        on_architecture(arch, src),
        maxdeg, Int(npre), Int(npost), given,
    )
end

"""Number of sources in a connectivity, including those with no targets."""
npre(c::SparseCSR) = c.npre
"""Number of possible targets in a connectivity, including those with no inputs."""
npost(c::SparseCSR) = c.npost
nedges(c::SparseCSR) = length(c.post)

# A connectome without edges. Over the whole network, it serves projections whose contribution is not network-spike
# driven (a prescribed/streaming external drive): makes the per-step network scatter a no-op while
# satisfying the synapse-state interface (the real wiring, if any, lives inside the synapse model).
_empty_csr(arch, npre, npost = npre; index_type = nothing) =
    _csr(identity, arch, Tuple{Int, Int, Float32, Int}[]; npre, npost, index_type)

# Leave a function of both indices until the edges are in CSR order.
struct _PerPair{F}
    f::F
end
function _connection_value(x, call, name, pre, positions, period)
    (x isa Number || (name === :delay && x isa Steps)) && return x
    f = _innermost(x)                         # a composition itself takes any number of arguments
    applicable(f, pre) && return x            # preserve the calls of functions that take either form
    applicable(f, 1, 1) && return _PerPair(x)
    throw(
        ArgumentError(
            "In $call, give `$name` as a number, `f(pre)`, or `f(pre, post)` with integer indices. " *
                "For a function of distance, use `by_distance`."
        )
    )
end

# The first source sets the types of the values known at each source. A pair function leaves
# `nothing` in the edge list, so its values take space only in the final arrays.
mutable struct SourceValues{W, D, FW, FD}
    const call::Symbol
    const weight::FW
    const delay::FD
    given::WeightKind                                          # the kind of the weights so far
end
_of_source(x::Union{Number, Steps}, pre) = x
_of_source(f, pre) = f(pre)
function _source_values(weight, delay, pre)
    w = weight isa _PerPair ? nothing : _of_source(weight, pre)
    d = delay isa _PerPair ? nothing : _delayval(_of_source(delay, pre))
    return to_weight(w), d, _weight_kind(w)
end
function SourceValues(call, weight, delay, sources, positions = nothing, period = nothing)
    pre = first(sources)
    weight = _connection_value(weight, call, :weight, pre, positions, period)
    delay = _connection_value(delay, call, :delay, pre, positions, period)
    w, d, given = _source_values(weight, delay, pre)
    return SourceValues{typeof(w), typeof(d), typeof(weight), typeof(delay)}(call, weight, delay, given)
end
function (values::SourceValues{W, D})(pre) where {W, D}
    w, d, given = _source_values(values.weight, values.delay, pre)
    values.given = _join_kinds(values.given, given)
    _check_delay_unit(d, D <: Integer)
    return values.weight isa _PerPair ? nothing : W(w), d::D
end
_edge_list(::SourceValues{W, D}) where {W, D} = Tuple{Int, Int, W, D}[]

# Start with the zero-size element type Nothing. When an integer is followed by a float, for
# example, resume with a wider array so the loop stays specialized and no draw is repeated.
function _fill_pairs!(f::F, a::Vector{T}, src, post, start = 1) where {F, T}
    for e in start:length(a)
        x = f(Int(src[e]), Int(post[e]), T)
        U = T === Nothing ? typeof(x) : promote_type(T, typeof(x))
        if U !== T
            wide = copyto!(similar(a, U), 1, a, 1, e - 1)
            wide[e] = x
            return _fill_pairs!(f, wide, src, post, e + 1)
        end
        a[e] = x
    end
    return a
end

@inline _value(x, i, j) = _of_source(x, i)
@inline _value(x::_PerPair, i, j) = x.f(i, j)
_pair_value(x, i, j, call, name) = _value(x, i, j)
function _pair_values(values::SourceValues, src, post, weight, delay)
    if values.weight isa _PerPair
        weight = _fill_pairs!(weight, src, post) do i, j, _
            w = _pair_value(values.weight, i, j, values.call, :weight)
            w isa Number || throw(ArgumentError("In $(values.call), `weight($i, $j)` must return a number (got $w)."))
            values.given = _join_kinds(values.given, _weight_kind(w))
            return to_weight(w)
        end
    end
    if values.delay isa _PerPair
        delay = _fill_pairs!(delay, src, post) do i, j, T
            x = _pair_value(values.delay, i, j, values.call, :delay)
            applicable(_delayval, x) || throw(
                ArgumentError("In $(values.call), `delay($i, $j)` must return a time or `steps(n)` (got $x).")
            )
            d = _delayval(x)
            T === Nothing || _check_delay_unit(d, T <: Integer)
            return d isa Integer ? eltype(src)(d) : d
        end
    end
    return weight, delay
end

# The scatters index by the edge arrays under `@inbounds`, so a connectome of another size than the network's,
# or an index outside it, would read and write out of bounds. Called once per run, at `init`.
function _check_wiring(syn, what, conn::AbstractConnectivity, nsrc, ntgt)
    (npre(conn) == nsrc && npost(conn) == ntgt) || throw(
        ArgumentError(
            "the $what of a $(nameof(typeof(syn))) projection is $(npre(conn)) × $(npost(conn)) (sources × targets), " *
                "but this network needs $nsrc × $ntgt"
        )
    )
    conn isa SparseCSR || return nothing
    _check_indices(conn.src, nsrc, "the source indices of a projection's $what")
    _check_indices(conn.post, ntgt, "the target indices of a projection's $what")
    return nothing
end
function _check_indices(idx, n, what)
    isempty(idx) && return nothing
    lo, hi = minimum(idx), maximum(idx)
    (1 ≤ lo && hi ≤ n) || throw(ArgumentError("$what run from $lo to $hi, but must lie in 1:$n"))
    return nothing
end

"""
    _resolve_delays(conn, dt) -> SparseCSR

Resolve a connectome's delays to integer time steps at the solve `dt`. Explicit-step (Int) delays pass
through unchanged (the identity); physical (Float ms) delays convert via [`_ms_to_steps`](@ref) into the
connectome's index type. Called once at `init`, so the per-step scatter always reads integer steps.
"""
function _resolve_delays(conn::SparseCSR, dt)
    if eltype(conn.delay) <: Integer                 # explicit steps → identity (already resolved)
        minimum(conn.delay; init = 1) ≥ 1 || throw(ArgumentError("a connection has a delay of $(minimum(conn.delay)) steps, but the next step is the earliest. Use `steps(1)` or more."))
        return conn
    end
    IT = eltype(conn.src)                            # Float ms delays → Int steps (at the solve dt)
    stepd = IT.(_ms_to_steps.(conn.delay, dt))
    return SparseCSR(conn.rowptr, conn.post, conn.weight, stepd, conn.src, conn.maxdeg, conn.npre, conn.npost, conn.given)
end

"""
    for_each_post(f, conn, pre)

Call `f(post, weight, delay)` for each connection from source `pre`. A custom method
must give the same row on every call. Use indices in the whole network, a finite
weight in the unit of the synapse, and a positive integer delay in steps. Dewdrop checks
the rows at [`init`](@ref). On a GPU this method runs on the device.
"""
@inline function for_each_post(f::F, c::SparseCSR, pre::Integer) where {F}
    @inbounds for e in c.rowptr[pre]:(c.rowptr[pre + 1] - 1)
        f(c.post[e], c.weight[e], c.delay[e])
    end
    return nothing
end

"""
    correlate_weights!(conn, J; targets = 1:npost(conn), jitter = 0.05, seed, count_empty = true) -> conn

Rescale a connectome's weights in place to **in-degree-normalised** values: the standard
balanced-network `1/√k` scaling. Each edge into post-neuron `p` gets mean weight `wₘ = J_rec / √k[p]`
(with `k[p]` the in-degree of `p` over `targets`), plus a relative Gaussian jitter `N(0,1)·jitter·wₘ`
drawn reproducibly from the counter RNG keyed by edge index and `seed`. The recurrent scale is

    J_rec = J · Σ k[p] / Σ √max(k[p], 1)      (`count_empty = true`, the default: BrainPy's convention)

so a uniformly-connected target population (all `k[p] = k`) gives every weight ≈ `J`. With the default
`count_empty = true` a zero-in-degree target contributes `√1 = 1` to the denominator, exactly reproducing
BrainPy's vectorised `√max(k,1)` (it avoids a NaN and slightly shrinks every weight). With
`count_empty = false` the denominator sums `√k[p]` over **connected** targets only (`k[p] ≥ 1`), so isolated
neurons don't affect the scale: the more principled form; the two agree when every target is wired (a
dense spatial sheet). `targets` is the post sub-population the in-degrees are counted over (a contiguous
global-index range), so a projection into a sub-population normalises against that sub-population.
Reproducible from the seed. The in-degree count and per-edge weight assignment are inherently serial, so
they run on a host copy of the post indices (a no-op for a CPU connectome, a single bulk device→host copy
for a GPU one), and the result is written back in one bulk `copyto!`, so it works on a GPU connectome too.
"""
function correlate_weights!(
        conn::SparseCSR, J::Number; targets = 1:npost(conn),
        jitter::Real = 0.05, dist::Symbol = :gaussian, seed::Integer, count_empty::Bool = true
    )
    dist in (:gaussian, :lognormal) ||
        throw(ArgumentError("correlate_weights!: dist must be :gaussian or :lognormal (got :$dist)"))
    _weight_kind(J) in (any_weight, conn.given) || throw(
        ArgumentError(
            "correlate_weights!: J is in $(_unit_name(_weight_kind(J))), but the connectome was made with weights in " *
                "$(_unit_name(conn.given)). Give both the same unit, or neither."
        )
    )
    J = to_weight(J)
    lo = isempty(targets) ? 1 : first(targets)   # empty `targets`: any edge then trips the range check below
    n = length(targets)
    post = Array(conn.post)          # host copy (no scalar device indexing); bulk on GPU, no-op-ish on CPU
    # `k` is sized by `targets`, but the index comes from edge data, so it cannot be assumed in range:
    # unchecked, a `targets` narrower than the connectome's actual post set writes outside `k`.
    k = zeros(Int, n)
    for p in post
        j = Int(p) - lo + 1
        (1 ≤ j ≤ n) || throw(
            ArgumentError(
                "correlate_weights!: edge target $p lies outside `targets` = $targets. The in-degree " *
                    "normalisation is taken over `targets`, so every edge of `conn` must land in it."
            )
        )
        @inbounds k[j] += 1
    end
    sum_k = 0.0
    sum_sqrt = 0.0
    @inbounds for kk in k
        if kk > 0
            sum_k += kk
            sum_sqrt += sqrt(kk)
        elseif count_empty           # BrainPy √max(k,1): a zero-in-degree target contributes √1 = 1
            sum_sqrt += 1.0
        end                          # count_empty = false → empty targets excluded (the principled form)
    end
    J_rec = sum_sqrt > 0 ? J * sum_k / sum_sqrt : 0.0
    T = eltype(conn.weight)
    w = Vector{T}(undef, length(post))
    # Per-edge weight = wm · (unit-mean factor). Gaussian (default): 1 + jitter·z. Lognormal:
    # exp(s·z − s²/2), s = √log(1+jitter²), so E[factor] = 1 and
    # CV = jitter exactly: a heavy right tail (few strong synapses) at fixed mean, leaving the 1/√k balance
    # untouched; `jitter` is the coefficient of variation for both. z is the same reproducible counter draw.
    slog = dist === :lognormal ? sqrt(log1p(Float64(jitter)^2)) : 0.0
    wseed = domain_seed(seed, DOMAIN_WEIGHTS)   # independent of the topology draw that built `conn`
    @inbounds for e in eachindex(post)
        wm = J_rec / sqrt(k[Int(post[e]) - lo + 1])
        z = draw_normal(Float64, wseed, e, 0)
        factor = dist === :lognormal ? exp(slog * z - slog^2 / 2) : (1 + jitter * z)
        w[e] = T(wm * factor)
    end
    copyto!(conn.weight, w)          # single bulk host→device write-back
    return conn
end
export correlate_weights!

"""
    correlate_weights(J; jitter = 0.05, seed, count_empty = true) -> adjuster

Curried [`correlate_weights!`](@ref) for the builder's `adjust` hook:
`project!(…; adjust = correlate_weights(J; seed))`. The hook supplies the projection's resolved
destination range, so the in-degree normalisation is taken over the actual post sub-population.
`count_empty` selects the zero-in-degree convention (default `true` = BrainPy's `√max(k,1)`; see
[`correlate_weights!`](@ref)).
"""
correlate_weights(J::Number; jitter::Real = 0.05, dist::Symbol = :gaussian, seed::Integer, count_empty::Bool = true) =
    (conn, ctx) -> correlate_weights!(conn, J; targets = ctx.targets, jitter = jitter, dist = dist, seed = seed, count_empty = count_empty)
export correlate_weights

# A success advances by one plus a geometric gap in the local target range. The k-th gap
# is keyed by (seed, k, pre), so the seed fixes every row regardless of the order of the draws.
struct _Gaps{R}
    targets::R
    allow_self::Bool
    seed::UInt64
    invlog::Float64
end
function _probability(p)
    x = Float64(p)
    0 ≤ x ≤ 1 || throw(ArgumentError("fixed_prob: connection probability p must be in [0, 1] (got $p)"))
    return iszero(x) ? 0.0 : x   # also -0.0 gives an infinite gap
end
_gaps(p, seed, targets, allow_self) = _Gaps(targets, allow_self, domain_seed(seed, DOMAIN_FIXEDPROB), inv(log1p(-p)))

@inline _draw_log(u::Float64, ::Nothing) = log(u)
@inline function _stride(draw::_Gaps, k, pre, table)
    u = draw_uniform(Float64, draw.seed, k, pre)
    skip = u > 0 ? _draw_log(u, table) * draw.invlog : Inf
    # A smaller probability can give a gap too large even for Int.
    n = length(draw.targets)
    return (skip < n ? unsafe_trunc(Int, skip) : n) + 1
end
@inline _accept(draw::_Gaps, pre, post) = true
@inline function _visit_target(f::F, draw, pre, post) where {F}
    (draw.allow_self || pre != post) && _accept(draw, pre, post) && f(Int(post))
    return nothing
end
@inline function _foreach_target(f::F, draw::_Gaps, pre, table) where {F}
    k = pos = 0
    while pos < length(draw.targets)
        k += 1
        pos += _stride(draw, k, pre, table)
        pos > length(draw.targets) && break
        _visit_target(f, draw, pre, draw.targets[pos])
    end
    return nothing
end

@inline _ordered(draw) = true                                      # whether the targets come in the order of `draw.targets`
function _draw_edges!(edges, draw, sources, of_source)
    for pre in sources
        w, d = of_source(pre)
        row = length(edges) + 1
        _foreach_target(draw, pre, nothing) do post
            push!(edges, (Int(pre), post, w, d))
        end
        _ordered(draw) || sort!(view(edges, row:length(edges)); by = e -> e[2])
    end
    return edges
end

"""
    fixed_prob(arch, npre, npost, p; weight, delay, seed, allow_self=true, sources=1:npre, targets=1:npost,
               index_type=nothing)

Connect each ordered pair `(pre, post)` with probability `p`, reproducibly from `seed`.
`sources` and `targets` restrict the two sets of neurons, as in a projection from `:E` to
`:I`. Indices stay absolute (`1:npre` and `1:npost`). Returns a [`SparseCSR`](@ref).

Each of `weight` and `delay` takes a number, a function `f(pre)` of the source, a function
`f(pre, post)` of both neurons, or [`by_distance(f, positions)`](@ref by_distance).
A function that accepts either number of arguments gets `pre` alone. Give delays in ms
or use [`steps`](@ref) for every delay. `index_type` is the type of the indices, as in [`SparseCSR`](@ref).

All four constructors evaluate pair functions once per connection, including repeats, in
the order of `zip(conn.src, conn.post)` with `Int` indices. Pair weights come first, then
pair delays. Pair weights use the promoted type of the results. Source functions run before
both, including an initial call on the first source to determine the storage type.

!!! note "`allow_self` defaults to `true` here"
    [`fixed_indegree`](@ref), [`distance_prob`](@ref), and [`distance_fixed_count`](@ref) default to `false`
    instead, and [`project!`](@ref) passes `false` to all four unless told otherwise. So a bare `fixed_prob` call is
    the one place autapses appear by default; pass `allow_self = false` to match the others.
"""
function fixed_prob(
        arch::AbstractArchitecture, npre::Integer, npost::Integer, p::Real;
        weight::W, delay::D, seed::Integer, allow_self::Bool = true, sources = 1:npre, targets = 1:npost,
        index_type = nothing,
    ) where {W, D}
    pT = _probability(p)
    (isempty(sources) || isempty(targets)) && return _empty_csr(arch, npre, npost; index_type)
    of_source = SourceValues(:fixed_prob, weight, delay, sources)
    edges = _edge_list(of_source)
    pT > 0 || return _csr(identity, arch, edges; npre, npost, index_type, values = of_source)
    ntargets = length(targets)
    sizehint!(edges, ceil(Int, 1.1 * pT * length(sources) * ntargets))
    _draw_edges!(edges, _gaps(pT, seed, targets, allow_self), sources, of_source)
    return _csr(identity, arch, edges; npre, npost, index_type, values = of_source)
end
export fixed_prob

"""
    fixed_indegree(arch, npre, npost, k; weight, delay, seed, allow_self=false, replace=false, sources=1:npre, targets=1:npost,
                   index_type=nothing)

Random connectivity in which every target receives exactly `k` connections, from sources drawn with equal
probability. The number of targets of each source still varies. By default the `k` sources of a target all
differ. With `replace = true` they are drawn with replacement, so that a source can connect to the same target
more than once, and `k` can exceed the number of sources. The weights of such connections add up; under
[`STDP`](@ref), each of them learns on its own.

The draws of a target depend only on `seed` and the index of the target. `weight`, `delay`, `sources`,
`targets`, and `index_type` are as in [`fixed_prob`](@ref), which instead draws each connection on its own. Returns a
[`SparseCSR`](@ref).
"""
function fixed_indegree(
        arch::AbstractArchitecture, npre::Integer, npost::Integer, k::Real;
        weight::W, delay::D, seed::Integer, allow_self::Bool = false, replace::Bool = false,
        sources = 1:npre, targets = 1:npost, index_type = nothing,
    ) where {W, D}
    isinteger(k) && k ≥ 0 || throw(ArgumentError("fixed_indegree: the number of inputs k must be a whole number, 0 or more (got $k)"))
    k = Int(k)                                                 # a product such as `0.1 * 8000` is a float
    allunique(sources) && allunique(targets) ||
        throw(ArgumentError("fixed_indegree: `sources` and `targets` must each name a neuron at most once"))
    (k == 0 || isempty(targets)) && return _empty_csr(arch, npre, npost; index_type)
    n_sources = length(sources)
    possible(post) = n_sources - (!allow_self && post in sources)
    for post in targets
        n = possible(post)
        n ≥ (replace ? 1 : k) || throw(
            ArgumentError(
                "fixed_indegree: each target needs k = $k inputs, but neuron $post has only $n possible sources" *
                    (replace || n == 0 ? "" : "; lower k, or pass `replace = true`")
            )
        )
    end
    of_source = SourceValues(:fixed_indegree, weight, delay, sources)
    edges = _edge_list(of_source)
    sizehint!(edges, k * length(targets))
    drawable = map(of_source, sources)                         # a function of the source is called once for each
    dseed = domain_seed(seed, DOMAIN_INDEGREE)
    drawn = zeros(Int, n_sources)                              # the last target that drew each source
    for (j, post) in enumerate(targets)
        n = possible(post)
        self = n == n_sources ? nothing : findfirst(==(post), sources)
        # Without repeats, this is Floyd's algorithm: draw from a range that grows to `n`, and take its
        # new end in place of a source drawn before. All sets of `k` sources are equally likely.
        for i in 1:k
            top = replace ? n : n - k + i
            s = min(floor(Int, draw_uniform(Float64, dseed, i, post) * top) + 1, top)
            !replace && drawn[s] == j && (s = top)
            drawn[s] = j
            s += self !== nothing && s ≥ self                  # step over the target itself
            push!(edges, (Int(sources[s]), Int(post), drawable[s]...))
        end
    end
    return _csr(identity, arch, edges; npre, npost, index_type, values = of_source)
end
export fixed_indegree
