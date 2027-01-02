# * Spatial / structured connectivity.
# Neurons carry positions (D-dimensional coordinate tuples); `distance_prob` then connects each
# ordered pair with a probability that is a function of their separation (a connection kernel),
# optionally on a periodic box. This expresses distance-dependent, ring and grid topologies as a
# single primitive: positions + a kernel. Sampling is per-pair (the probability varies with the
# target, so the geometric skip used by `fixed_prob` does not apply) but stays seed-reproducible
# via the counter-based RNG keyed by (pre, post).

# Position layouts: a vector of `NTuple{D,Float64}` coordinates
"""
    line_positions(n; spacing=1.0)

`n` neurons evenly spaced on a line.
"""
line_positions(n::Integer; spacing = 1.0) = (s = to_length(spacing); [(s * (i - 1),) for i in 1:n])

"""
    grid_positions(nx, ny; spacing=1.0, centered=false)

`nx*ny` neurons on a rectangular grid (x varies fastest: neuron `(j-1)*nx + i` sits at
`((i-1)·spacing, (j-1)·spacing)`). With `centered=true` the points are cell-centred
(`((i-0.5)·spacing, (j-0.5)·spacing)`), tiling `[0, nx·spacing] × [0, ny·spacing]` symmetrically,
the convention for a periodic box (e.g. a spatial E/I sheet).
"""
function grid_positions(nx::Integer, ny::Integer; spacing = 1.0, centered::Bool = false)
    spacing = to_length(spacing)
    centered || return [(spacing * (i - 1), spacing * (j - 1)) for j in 1:ny for i in 1:nx]
    return [(spacing * (i - 0.5), spacing * (j - 0.5)) for j in 1:ny for i in 1:nx]
end

"""
    ring_positions(n; radius=1.0)

`n` neurons evenly placed on a circle (a ring topology; the wraparound is built into the
geometry, so no `period` is needed).
"""
function ring_positions(n::Integer; radius = 1.0)
    radius = to_length(radius)
    return [(radius * cos(2π * (i - 1) / n), radius * sin(2π * (i - 1) / n)) for i in 1:n]
end

export line_positions, grid_positions, ring_positions

# Euclidean distance, optionally on a periodic box of side lengths `period` (per dimension).
@inline function distance(a::NTuple{D}, b::NTuple{D}, period) where {D}
    s = zero(promote_type(eltype(a), eltype(b)))
    @inbounds for k in 1:D
        δ = abs(a[k] - b[k])
        # minimum-image wraparound. The `mod` first makes it correct for a separation wider than the
        # box too; without it, `period - δ` goes negative there and squares into a spurious distance.
        period !== nothing && (δ = (w = mod(δ, period[k]); min(w, period[k] - w)))
        s += δ * δ
    end
    return sqrt(s)
end

# Lengths may have units, which are stripped to μm wherever a length comes in. Plain lengths only have to agree among
# themselves. A kernel that types its distance as a quantity, as in `f(d::Unitful.Length)`, gets it in μm with its unit,
# and any other kernel gets the plain number.
function _takes_length(kernel)
    unit = _unit(Val(:μm))
    f = _innermost(kernel)
    unit === nothing || applicable(f, 1.0) || !applicable(f, 1.0 * unit) || return d -> kernel(d * unit)
    return kernel
end

struct _ByDistance{F, P, L}
    f::F
    positions::P
    period::L
end
"""
    by_distance(f)
    by_distance(f, positions; period = nothing)

Set a `weight` or `delay` from the distance `d` between the two neurons. [`distance_prob`](@ref)
and [`distance_fixed_count`](@ref) supply the positions and periodic boundaries of the kernel.
In [`project!`](@ref), every rule uses the positions of the populations. For [`fixed_prob`](@ref) and
[`fixed_indegree`](@ref) themselves, supply one vector of coordinate tuples indexed by both `pre` and
`post`. With these two, `period` is an optional tuple of box lengths.

Dewdrop calls `f(d)` once per connection in the order described in [`fixed_prob`](@ref).
The distance is a plain number, in μm for positions with units. A function that requires
`d::Unitful.Length` gets a quantity in μm.

```julia
using Dewdrop, Unitful
pos = line_positions(10; spacing = 50u"μm")
lag(d::Unitful.Length) = 1u"ms" + d / 0.3u"m/s"
conn = distance_prob(CPU(), pos; kernel = box_kernel(0.2u"mm"),
                     weight = 0.1u"mV", delay = by_distance(lag), seed = 1)
```
"""
by_distance(f, positions = nothing; period = nothing) = _ByDistance(f, positions, period)
export by_distance

function _connection_value(x::_ByDistance, call, name, pre, positions, period)
    pos, box = if positions === nothing
        x.positions === nothing && throw(
            ArgumentError("In $call, `$name = by_distance(f)` needs positions. Use `$name = by_distance(f, positions)`.")
        )
        to_length(x.positions), to_length(x.period)
    else
        x.positions === nothing && x.period === nothing ||
            throw(ArgumentError("$call supplies the positions and period. Use `$name = by_distance(f)`."))
        positions, period
    end
    return _PerPair(_ByDistance(_takes_length(x.f), pos, box))
end

@inline _separation(x::_ByDistance, i, j) = distance(x.positions[i], x.positions[j], x.period)
@inline (x::_ByDistance)(i, j) = x.f(_separation(x, i, j))

function _check_distance(x::_ByDistance, i, j, call, name)
    pos, box = x.positions, x.period
    max(i, j) ≤ length(pos) || throw(
        DimensionMismatch("In $call, give `$name = by_distance(f, positions)` a position for each neuron, including $(max(i, j)).")
    )
    a, b = pos[i], pos[j]
    applicable(distance, a, b, box) || throw(
        ArgumentError("In $call, give `$name = by_distance(f, positions)` coordinate tuples of equal length.")
    )
    box === nothing || length(box) == length(a) || throw(
        DimensionMismatch("In $call, give `$name = by_distance(f, positions; period)` one box length per coordinate.")
    )
    return _separation(x, i, j)
end
function _pair_value(x::_PerPair{<:_ByDistance}, i, j, call, name)
    d = _check_distance(x.f, i, j, call, name)
    f = x.f.f
    applicable(f, d) || throw(ArgumentError("In $call, `$name = by_distance(f)` needs a function `f(d)` of one distance."))
    return f(d)
end

# Connection kernels: distance → probability in [0, 1]
"""
    gaussian_kernel(σ; pmax=1.0)

A Gaussian connection kernel `d -> pmax·exp(-d²/2σ²)`.
"""
gaussian_kernel(σ; pmax = 1.0) = (σ = to_length(σ); d -> pmax * exp(-to_length(d)^2 / (2 * σ^2)))

"""
    exponential_kernel(λ; pmax=1.0)

An exponential connection kernel `d -> pmax·exp(-d/λ)`.
"""
exponential_kernel(λ; pmax = 1.0) = (λ = to_length(λ); d -> pmax * exp(-to_length(d) / λ))

# * Kernels with a cutoff
"""
    AbstractCutoffKernel

Supertype of the connection kernels that are 0 beyond a distance, which [`cutoff`](@ref Dewdrop.cutoff) returns. The
distance rules then test only neurons that are near each other. Without a cutoff they test every pair.

A kernel of your own is a subtype with two methods, `kernel(d)` and `Dewdrop.cutoff(kernel)`. [`Cutoff`](@ref) gives one
to any other kernel.
"""
abstract type AbstractCutoffKernel end

"""
    Dewdrop.cutoff(kernel)

The distance beyond which an [`AbstractCutoffKernel`](@ref Dewdrop.AbstractCutoffKernel) is 0.
"""
function cutoff end
public AbstractCutoffKernel, cutoff

struct BoxKernel{T, P} <: AbstractCutoffKernel
    r::T
    p::P
end
(k::BoxKernel)(d) = to_length(d) ≤ k.r ? k.p : zero(k.p)
cutoff(k::BoxKernel) = k.r

"""
    box_kernel(r; p=1.0)

A top-hat kernel: probability `p` within radius `r`, else 0 (local/neighborhood connectivity).
"""
box_kernel(r; p = 1.0) = BoxKernel(to_length(r), p)

"""
    Cutoff(kernel, r)

`kernel(d)` up to the distance `r`, and 0 beyond it. The distance rules then test only neurons within `r` of each other,
which makes large networks faster to build. A kernel that has a smaller cutoff keeps it.

The cutoff removes connections that `kernel` would draw. In two dimensions, a [`gaussian_kernel`](@ref) of width `σ`
loses 1.1% of them at `3σ`, and 0.03% at `4σ`.

```julia
DistanceKernel(Cutoff(gaussian_kernel(0.1), 0.4))
```
"""
struct Cutoff{K, T} <: AbstractCutoffKernel
    kernel::K
    r::T
    function Cutoff(kernel, r)
        kernel, r = _takes_length(kernel), to_length(r)
        r ≥ 0 || throw(ArgumentError("a cutoff is a distance of 0 or more (got $r)"))
        return new{typeof(kernel), typeof(r)}(kernel, r)
    end
end
(k::Cutoff)(d) = (x = to_length(d); x ≤ k.r ? Float64(k.kernel(x)) : 0.0)     # one type, and no call beyond the cutoff
cutoff(k::Cutoff) = k.r
cutoff(k::Cutoff{<:AbstractCutoffKernel}) = min(k.r, to_length(cutoff(k.kernel)))
Adapt.adapt_structure(to, k::Cutoff) = Cutoff(adapt(to, k.kernel), k.r)

export gaussian_kernel, exponential_kernel, box_kernel, Cutoff

# The targets in cells at least as wide as the cutoff, so a neuron connects only to those in its own cell and the cells
# around it. The targets of cell `c` are `members[start[c]:(start[c + 1] - 1)]`, in the order of their index.
struct _Grid{D, P}
    origin::NTuple{D, Float64}
    width::NTuple{D, Float64}
    dims::NTuple{D, Int}
    period::P
end
struct _Cells{G, S}
    grid::G
    start::S
    members::S
    most::Int                                                      # of the targets that one neuron can test
end
Adapt.@adapt_structure _Cells

@inline _wraps(::Nothing, k) = false
@inline _wraps(period, k) = isfinite(period[k])                    # a side of infinite length has edges
@inline _coordinate(x, period, k) = _wraps(period, k) ? mod(Float64(x), Float64(period[k])) : Float64(x)
# Coordinates of a cell, from 0. A source can lie outside the targets, and is then at most one cell away from the grid.
@inline function _cell(g::_Grid{D}, x) where {D}
    return ntuple(Val(D)) do k
        u = floor((_coordinate(x[k], g.period, k) - g.origin[k]) / g.width[k])
        unsafe_trunc(Int, ifelse(u ≥ -2, min(u, Float64(g.dims[k] + 1)), -2.0))     # NaN gives -2
    end
end
# First cell and number of cells to visit along a side. With fewer than three, periodic cells would come twice.
@inline function _span(c, n, wraps)
    wraps && return n ≥ 3 ? (min(c, n - 1) - 1, 3) : (0, n)
    lo = max(c - 1, 0)
    return (lo, max(min(c + 1, n - 1) - lo + 1, 0))
end
@inline function _around(g::_Grid{D}, x) where {D}
    at = _cell(g, x)
    return ntuple(k -> _span(at[k], g.dims[k], _wraps(g.period, k)), Val(D))
end
# The targets of the `j`-th of these cells, as a range of `members`.
@inline function _members(c::_Cells, spans::NTuple{D}, j) where {D}
    dims = c.grid.dims
    cell, stride = 1, 1
    for k in 1:D
        first, count = spans[k]
        j, digit = divrem(j, count)
        cell += stride * mod(first + digit, dims[k])
        stride *= dims[k]
    end
    return @inbounds Int(c.start[cell]), Int(c.start[cell + 1]) - 1
end
@inline _ncells(spans) = prod(last, spans)

# Number and width of the cells along a side of length `len`. Periodic cells fill the side, others start at the lowest target.
@inline function _divide(len, wide, wraps)
    n = floor(Int, min(len / wide, 2.0^40))
    return wraps ? (max(n, 1), len / max(n, 1)) : (n + 1, wide)
end

_cells(reach, positions, targets, period) = nothing                # `distance` reports such positions
function _cells(reach, positions::AbstractVector{<:Tuple{Vararg{Real, D}}}, targets, period) where {D}
    (isnan(reach) || (period !== nothing && length(period) != D)) && return nothing
    at(i) = (x = positions[i]; ntuple(k -> _coordinate(x[k], period, k), Val(D)))
    finite(a, other) = isfinite(a) ? a : other
    low = mapreduce(i -> map(a -> finite(a, Inf), at(i)), (a, b) -> min.(a, b), targets)
    high = mapreduce(i -> map(a -> finite(a, -Inf), at(i)), (a, b) -> max.(a, b), targets)
    origin = ntuple(k -> _wraps(period, k) ? 0.0 : finite(low[k], 0.0), Val(D))
    len = ntuple(k -> _wraps(period, k) ? Float64(period[k]) : max(high[k] - low[k], 0.0), Val(D))
    # Rounding in `distance`, which grows with the coordinates, can accept a pair slightly beyond the cutoff
    farthest = maximum(x -> maximum(a -> finite(abs(Float64(a)), 0.0), x), positions)
    rounding = 16 * Float64(eps(typeof(float(sum(first(positions)))))) * max(farthest, maximum(len))
    wide = max(Float64(reach) * (1 + 1.0e-6) + rounding, floatmin(Float64))
    divide(wide) = ntuple(k -> _divide(len[k], wide, _wraps(period, k)), Val(D))
    sides = divide(wide)
    while prod(n -> Float64(first(n)), sides) > 2 * length(targets) + 1      # more cells than targets only cost memory
        wide *= 2
        sides = divide(wide)
    end
    grid = _Grid(origin, map(last, sides), map(first, sides), period)
    return _fill_cells(_index_type(nothing, max(length(positions), prod(grid.dims))), grid, positions, targets)
end
function _fill_cells(::Type{IT}, grid::_Grid{D}, positions, targets) where {IT, D}
    dims = grid.dims
    homes = map(targets) do i
        at, cell, stride = _cell(grid, positions[i]), 1, 1
        for k in 1:D
            cell += stride * clamp(at[k], 0, dims[k] - 1)
            stride *= dims[k]
        end
        cell
    end
    start = zeros(IT, prod(dims) + 1)
    for c in homes
        start[c + 1] += one(IT)
    end
    most = min(Int(maximum(start)) * prod(min.(dims, 3)), length(targets))
    start[1] = 1
    cumsum!(start, start)
    members, next = Vector{IT}(undef, length(targets)), start[1:(end - 1)]
    for (i, c) in zip(targets, homes)
        members[next[c]] = i
        next[c] += one(IT)
    end
    return _Cells(grid, start, members, most)
end

struct _Pairs{R, K, P, L, C}
    targets::R
    allow_self::Bool
    seed::UInt64
    kernel::K
    positions::P
    period::L
    near::C                                                        # `_Cells`, or `nothing` to test every target
end
function _distance_pairs(seed, targets, allow_self, kernel, positions, period)
    positions, period = to_length(positions), to_length(period)
    near = kernel isa AbstractCutoffKernel && !isempty(targets) ? _cells(to_length(cutoff(kernel)), positions, targets, period) : nothing
    return _Pairs(targets, allow_self, seed, _takes_length(kernel), positions, period, near)
end

@inline _chance(draw::_Pairs, pre, post) = draw.kernel(distance(draw.positions[pre], draw.positions[post], draw.period))
@inline function _accept(draw::_Pairs, pre, post)
    p = _chance(draw, pre, post)
    return p > 0 && draw_uniform(Float64, draw.seed, pre, post) < p
end

# The targets that a source tests: how many, the `n`-th of them, and all of them in turn. Cells give them in another order.
@inline _ncandidates(draw, pre) = length(draw.targets)
@inline _candidate(draw, pre, n) = @inbounds draw.targets[n]
@inline function _ncandidates(draw::_Pairs{<:Any, <:Any, <:Any, <:Any, <:_Cells}, pre)
    spans = _around(draw.near.grid, draw.positions[pre])
    total = 0
    for j in 0:(_ncells(spans) - 1)
        lo, hi = _members(draw.near, spans, j)
        total += hi - lo + 1
    end
    return total
end
@inline function _candidate(draw::_Pairs{<:Any, <:Any, <:Any, <:Any, <:_Cells}, pre, n)
    spans = _around(draw.near.grid, draw.positions[pre])
    for j in 0:(_ncells(spans) - 1)
        lo, hi = _members(draw.near, spans, j)
        n ≤ hi - lo + 1 && return Int(@inbounds draw.near.members[lo + n - 1])
        n -= hi - lo + 1
    end
    return 0
end
@inline function _foreach_candidate(f::F, draw::_Pairs, pre) where {F}
    for post in draw.targets
        f(post)
    end
    return nothing
end
@inline function _foreach_candidate(f::F, draw::_Pairs{<:Any, <:Any, <:Any, <:Any, <:_Cells}, pre) where {F}
    spans = _around(draw.near.grid, draw.positions[pre])
    for j in 0:(_ncells(spans) - 1)
        lo, hi = _members(draw.near, spans, j)
        for m in lo:hi
            f(Int(@inbounds draw.near.members[m]))
        end
    end
    return nothing
end
@inline _ordered(draw::_Pairs) = draw.near === nothing
@inline _foreach_target(f::F, draw::_Pairs, pre, table) where {F} =
    _foreach_candidate(post -> _visit_target(f, draw, pre, post), draw, pre)

"""
    distance_prob(arch, positions; kernel, weight, delay, seed, allow_self=false, period=nothing, sources=eachindex(positions), targets=eachindex(positions),
                  index_type=nothing)

Distance-dependent random connectivity: each ordered `(pre, post)` pair (with `pre` in
`sources`, `post` in `targets`) is connected with probability
`kernel(distance(positions[pre], positions[post]))`, sampled reproducibly from the
counter-based RNG. `weight` and `delay` take numbers, `f(pre)`, or `f(pre, post)` as in
[`fixed_prob`](@ref). Use [`by_distance(f)`](@ref by_distance) for a function of the same
distance as the kernel. `period` (a tuple of box side lengths) enables periodic boundaries.
`sources` and `targets` restrict the two sets of neurons. Indices stay absolute.
`index_type` is as in [`fixed_prob`](@ref). Returns a [`SparseCSR`](@ref). Together with
[`grid_positions`](@ref)/[`ring_positions`](@ref) and the kernel helpers this expresses
distance-kernel, ring and grid topologies.

It tests every pair, or only neurons near each other if `kernel` has a cutoff (see [`Cutoff`](@ref)).
"""
function distance_prob(
        arch::AbstractArchitecture, positions; kernel, weight::W, delay::D,
        seed::Integer, allow_self::Bool = false, period = nothing,
        sources = eachindex(positions), targets = eachindex(positions), index_type = nothing
    ) where {W, D}
    draw = _distance_pairs(domain_seed(seed, DOMAIN_DISTPROB), targets, allow_self, kernel, positions, period)
    npost = length(draw.positions)
    (isempty(sources) || isempty(targets)) && return _empty_csr(arch, npost; index_type)
    of_source = SourceValues(:distance_prob, weight, delay, sources, draw.positions, draw.period)
    edges = _draw_edges!(_edge_list(of_source), draw, sources, of_source)
    return _csr(identity, arch, edges; npre = npost, npost, index_type, values = of_source)
end
export distance_prob

"""
    random_positions(N, domain; seed, sort=false) -> Vector{NTuple{D,Float64}}

`N` uniformly-random positions in the box `domain` (a tuple of per-dimension side lengths, e.g.
`(0.5, 0.5)`), drawn reproducibly from the counter-based RNG keyed by `(seed, neuron, dim)`. Pair
with [`distance_prob`](@ref)/[`distance_fixed_count`](@ref) for the random-placement populations of a
spatial network (e.g. a randomly placed inhibitory population). `sort=true` lexicographically sorts the
points.
"""
function random_positions(N::Integer, domain::Tuple; seed::Integer, sort::Bool = false)
    D, domain = length(domain), to_length(domain)
    pseed = domain_seed(seed, DOMAIN_POSITIONS)   # independent of the connectivity builders' streams
    pts = [ntuple(d -> Float64(domain[d]) * draw_uniform(Float64, pseed, i, d), D) for i in 1:Int(N)]
    sort && sort!(pts)
    return pts
end
export random_positions

# Fixed-count distance connectivity (Gumbel-max top-k)
# A bounded min-heap retaining the `K` largest-score items streamed past it: the Gumbel-max trick
# samples exactly `K` edges without replacement, weighted ∝ kernel(distance), in O(pairs) time and
# O(K) memory (the full score matrix is never materialised). The min-heap root is the smallest kept
# score, so a new higher score evicts it.
mutable struct _TopK
    sc::Vector{Float64}
    pre::Vector{Int}
    post::Vector{Int}
    K::Int
    n::Int
end
_TopK(K::Int) = _TopK(Vector{Float64}(undef, K), Vector{Int}(undef, K), Vector{Int}(undef, K), K, 0)

@inline function _swap!(h::_TopK, i, j)
    h.sc[i], h.sc[j] = h.sc[j], h.sc[i]
    h.pre[i], h.pre[j] = h.pre[j], h.pre[i]
    h.post[i], h.post[j] = h.post[j], h.post[i]
    return nothing
end
function _topk_push!(h::_TopK, score, pre, post)
    h.K == 0 && return h
    if h.n < h.K                                              # heap not full → insert + sift up
        h.n += 1
        i = h.n
        @inbounds (h.sc[i] = score; h.pre[i] = pre; h.post[i] = post)
        @inbounds while i > 1 && h.sc[i] < h.sc[i >> 1]
            _swap!(h, i, i >> 1)
            i >>= 1
        end
    elseif @inbounds(score > h.sc[1])                         # better than the smallest kept → evict root, sift down
        @inbounds (h.sc[1] = score; h.pre[1] = pre; h.post[1] = post)
        i = 1
        @inbounds while true
            l = 2i; r = 2i + 1; m = i
            (l ≤ h.n && h.sc[l] < h.sc[m]) && (m = l)
            (r ≤ h.n && h.sc[r] < h.sc[m]) && (m = r)
            m == i && break
            _swap!(h, i, m)
            i = m
        end
    end
    return h
end

# Gumbel(0,1) variate from a uniform `u` (the max-trick perturbation): `-log(-log u)`.
@inline _gumbel(u) = -log(-log(max(u, floatmin(Float64))))

"""
    distance_fixed_count(arch, positions; kernel, count, weight, delay, seed, allow_self=false, period=nothing, sources=…, targets=…, index_type=nothing)

Distance-dependent connectivity with an exact total edge `count`: samples `count` `(pre, post)` pairs
without replacement, with probability ∝ `kernel(distance(positions[pre], positions[post]))`, via the
Gumbel-max top-k trick (`score = log p + Gumbel`, keep the top `count`), reproducibly from the
counter-based RNG. Unlike per-pair Bernoulli [`distance_prob`](@ref) (random edge count), this fixes
the total exactly; the degrees of the neurons still vary. `sources`/`targets` restrict the pair set; pairs
with zero kernel probability are never selected. O(count) memory, and O(|sources|·|targets|) time, or less if `kernel` has
a cutoff (see [`Cutoff`](@ref)).

`weight`, `delay`, `period`, and `index_type` are as in [`distance_prob`](@ref). A function of the source
alone runs once on the first source and once per selected pair before sorting. Functions
of both neurons or of distance run in order of source, then target.
"""
function distance_fixed_count(
        arch::AbstractArchitecture, positions; kernel, count, weight::W, delay::D,
        seed::Integer, allow_self::Bool = false, period = nothing,
        sources = eachindex(positions), targets = eachindex(positions), index_type = nothing
    ) where {W, D}
    cnt = Int(count)
    cnt ≥ 0 || throw(ArgumentError("count must be ≥ 0 (got $cnt)"))
    # a non-zero `count` without sources or targets is caught by the exact-count check below, which says more
    (isempty(sources) || isempty(targets)) && cnt == 0 && return _empty_csr(arch, length(positions); index_type)
    # the seed is independent of positions / other builders
    draw = _distance_pairs(domain_seed(seed, DOMAIN_DISTCOUNT), targets, allow_self, kernel, positions, period)
    positions, period = draw.positions, draw.period
    h = _TopK(cnt)
    for pre in sources
        _foreach_candidate(draw, pre) do post
            (allow_self || pre != post) || return
            p = _chance(draw, pre, post)
            p > 0 || return                                   # zero-probability pairs are never selected
            _topk_push!(h, log(p) + _gumbel(draw_uniform(Float64, draw.seed, pre, post)), Int(pre), Int(post))
            return
        end
    end
    # the exact-count promise is the point of this builder, so a short heap is an error rather than a
    # quietly smaller connectome: it means the kernel and the source/target sets admit too few pairs
    h.n == cnt || throw(
        ArgumentError(
            "distance_fixed_count: only $(h.n) of the requested count = $cnt pairs have non-zero kernel " *
                "probability; widen the kernel, enlarge `sources`/`targets`, or lower `count`"
        )
    )
    of_source = SourceValues(:distance_fixed_count, weight, delay, sources, positions, period)
    edges = append!(_edge_list(of_source), ((pre, post, of_source(pre)...) for (pre, post) in zip(h.pre, h.post)))
    sort!(edges; by = e -> (e[1], e[2]))                      # CSR order (by source, then target)
    npost = length(positions)
    return _csr(identity, arch, edges; npre = npost, npost, index_type, values = of_source)
end
export distance_fixed_count
