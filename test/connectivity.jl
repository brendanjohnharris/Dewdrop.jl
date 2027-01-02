@testsnippet Connectivity begin
    using Adapt

    using JLArrays
end

# Connectivity is an interface (`for_each_post`) backed by CSR
# arrays over *source* neurons, never a dense [post x pre] matrix. Per-synapse
# weight and delay live in CSR-parallel arrays. This keeps event-driven scatter and
# (later) procedural connectivity expressible, and is Adapt-movable to a device.
@testitem "connectivity interface (CSR)" tags = [:fast] setup = [Connectivity] begin
    let
        arch = Dewdrop.CPU()
        # edges as (pre, post, weight, delay_steps); 3 -> nothing
        #   1 -> (2, 0.5, 1), (3, 0.25, 2)
        #   2 -> (3, 1.0, 1)
        edges = [(1, 2, 0.5f0, steps(1)), (1, 3, 0.25f0, steps(2)), (2, 3, 1.0f0, steps(1))]
        conn = Dewdrop.SparseCSR(arch, edges; npre = 3, npost = 3)

        @test conn isa Dewdrop.AbstractConnectivity
        @test Dewdrop.npre(conn) == 3
        @test Dewdrop.npost(conn) == 3
        @test Dewdrop.nedges(conn) == 3

        # for_each_post iterates a presynaptic neuron's out-edges, in CSR order
        got = Tuple{Int, Float32, Int}[]
        Dewdrop.for_each_post(conn, 1) do post, w, d
            push!(got, (post, w, d))
        end
        @test got == [(2, 0.5f0, 1), (3, 0.25f0, 2)]

        # a source neuron with no out-edges iterates zero times
        n3 = Ref(0)
        Dewdrop.for_each_post(conn, 3) do post, w, d
            n3[] += 1
        end
        @test n3[] == 0

        # total weight delivered by pre 1 == 0.75
        acc = Ref(0.0f0)
        Dewdrop.for_each_post(conn, 1) do post, w, d
            acc[] += w
        end
        @test acc[] == 0.75f0

        # Adapt-movable: CSR-parallel arrays become device arrays
        gconn = adapt(JLArray, conn)
        @test gconn.post isa JLArray
        @test gconn.weight isa JLArray{Float32}
        @test gconn.delay isa JLArray
        @test Dewdrop.npre(gconn) == 3
    end
end

@testitem "empty connectivity" tags = [:fast] setup = [Connectivity] begin
    let
        arch = Dewdrop.CPU()
        conn = Dewdrop.SparseCSR(arch, Tuple{Int, Int, Float32, Int}[]; npre = 4, npost = 4)
        @test Dewdrop.nedges(conn) == 0
        @test eltype(conn.weight) == Float32        # default weight type when no edges
        @test all(==(1), conn.rowptr)               # 1-based CSR, every row empty
        seen = Ref(0)
        for i in 1:4
            Dewdrop.for_each_post(conn, i) do post, w, d
                seen[] += 1
            end
        end
        @test seen[] == 0
    end
end

@testitem "edge-source array and the type of the indices" tags = [:fast] setup = [Connectivity] begin
    arch = Dewdrop.CPU()
    edges = [(1, 2, 0.5f0, steps(1)), (1, 3, 0.25f0, steps(2)), (2, 3, 1.0f0, steps(1))]
    conn = Dewdrop.SparseCSR(arch, edges; npre = 3, npost = 3)
    # `src` is the inverse of rowptr: src[e] is the presynaptic neuron owning edge e (parallel to post)
    @test conn.src == [1, 1, 2]
    @test all(conn.rowptr[conn.src[e]] ≤ e < conn.rowptr[conn.src[e] + 1] for e in 1:Dewdrop.nedges(conn))

    # 32 bits unless the network is too large for them, or another type is given
    @test Dewdrop._index_type(nothing, typemax(Int32) - 1) === Int32        # `rowptr` ends at the number of edges + 1
    @test Dewdrop._index_type(nothing, Int(typemax(Int32))) === Int64
    @test Dewdrop._index_type(Int64, 3) === Int64
    types(c) = map(eltype, (c.rowptr, c.post, c.src, c.delay))
    options = (; weight = 0.5, delay = steps(3), seed = 9)
    place = [(i / 60, mod(7i, 60) / 60) for i in 1:60]
    for build in (
            kw -> Dewdrop.SparseCSR(arch, edges; npre = 3, npost = 3, kw...),
            kw -> fixed_prob(arch, 200, 200, 0.1; options..., kw...), kw -> fixed_prob(arch, 20, 20, 0.0; options..., kw...),
            kw -> fixed_indegree(arch, 60, 60, 5; options..., kw...),
            kw -> distance_prob(arch, place; kernel = gaussian_kernel(0.3), options..., kw...),
            kw -> distance_fixed_count(arch, place; kernel = gaussian_kernel(0.3), count = 50, options..., kw...),
        )
        narrow, wide = build((;)), build((; index_type = Int64))
        @test types(narrow) == ntuple(_ -> Int32, 4) && types(wide) == ntuple(_ -> Int64, 4)
        @test all(getfield(narrow, f) == getfield(wide, f) for f in (:rowptr, :post, :src, :delay, :weight, :maxdeg))
        @test eltype(narrow.weight) === eltype(wide.weight)
    end
    @test eltype(fixed_prob(arch, 20, 20, 0.5; weight = 0.5, delay = 1.5, seed = 9).delay) === Float64      # ms, until the run
end

@testitem "both types of indices give the same run" setup = [Connectivity] begin
    lif = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    learn = STDP(; Aplus = 0.02, Aminus = 0.01, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 8.0)
    function net(index_type; plasticity = nothing)
        nb = network(lif, 80, 20; tspan = (0.0, 50.0))
        project!(nb, :E => :all, CurrentSynapse(; τ = 5.0), FixedProbability(0.2); weight = 4.0, delay = 1.5, seed = 1, index_type, plasticity)
        project!(nb, :I => :E, CurrentSynapse(; τ = 5.0), FixedIndegree(4); weight = -6.0, delay = (i, j) -> steps(1 + mod(i + j, 7)), seed = 2, index_type)
        return build(nb; input = 30.0)
    end
    cpu(net) = solve(net, FixedStep(0.1); backend = Fused())
    device(net) = solve!(adapt(JLArray, init(net, FixedStep(0.1); scatter = :compacted)))
    for (run, kw) in ((cpu, (; plasticity = learn)), (device, (;)))
        narrow, wide = run(net(nothing; kw...)), run(net(Int64; kw...))
        @test Array(narrow.spike_count) == Array(wide.spike_count) && Array(narrow.state.state.V) == Array(wide.state.state.V)
        @test length(unique(Array(narrow.spike_count))) > 2                     # the connections matter
    end
    # a stacked batch chooses again, for the size of the stack
    stacked(T) = Dewdrop._block_diagonal([net(T), net(T)])
    @test all(p -> eltype(p.conn.post) === eltype(p.conn.src) === Int32, (stacked(nothing).projections..., stacked(Int64).projections...))
end

# correlate_weights!: in-degree-normalised (1/√k) weights with relative Gaussian jitter, reproducible from
# the seed: the generic primitive spatial E/I models consume. See networkspec.jl for the curried
# `correlate_weights` used through the builder's `adjust` hook.
@testitem "correlate_weights! (in-degree normalisation)" tags = [:fast] setup = [Connectivity] begin
    arch = Dewdrop.CPU()
    _mean(x) = sum(x) / length(x)
    mk() = fixed_prob(arch, 30, 30, 0.5; weight = 1.0, delay = steps(1), seed = UInt64(1))
    c = mk()
    correlate_weights!(c, 0.1; seed = UInt64(7))
    k = zeros(Int, 30)
    for p in c.post
        k[p] += 1
    end
    sum_k = sum(kk for kk in k if kk > 0)
    sum_sqrt = sum(sqrt(kk) for kk in k if kk > 0)
    J_rec = 0.1 * sum_k / sum_sqrt
    for p in unique(c.post)                              # mean weight into target p ≈ J_rec/√k[p]
        @test isapprox(_mean(c.weight[c.post .== p]), J_rec / sqrt(k[p]); rtol = 0.2)
    end
    c2 = mk()
    correlate_weights!(c2, 0.1; seed = UInt64(7))
    @test c.weight == c2.weight                          # reproducible from the seed

    # zero-in-degree convention. c3 has an isolated target (3); c2 is the same wiring with no empty target.
    mkc3() = Dewdrop.SparseCSR(arch, [(1, 1, 1.0, steps(1)), (1, 2, 1.0, steps(1))]; npre = 1, npost = 3)  # target 3 unwired
    mkc2() = Dewdrop.SparseCSR(arch, [(1, 1, 1.0, steps(1)), (1, 2, 1.0, steps(1))]; npre = 1, npost = 2)  # no empty target
    # default count_empty=true (BrainPy √max(k,1)): the empty target adds √1=1 to the denominator, so
    # Σ√max(k,1) = √1+√1+√1 = 3 vs √1+√1 = 2 → J_rec (and every weight) scales by 2/3.
    c3b = mkc3(); correlate_weights!(c3b, 0.2; targets = 1:3, seed = UInt64(3))
    c2b = mkc2(); correlate_weights!(c2b, 0.2; targets = 1:2, seed = UInt64(3))
    @test c3b.weight ≈ c2b.weight .* (2 / 3)
    # count_empty=false (principled): the empty target is irrelevant to the scale
    c3p = mkc3(); correlate_weights!(c3p, 0.2; targets = 1:3, seed = UInt64(3), count_empty = false)
    c2p = mkc2(); correlate_weights!(c2p, 0.2; targets = 1:2, seed = UInt64(3), count_empty = false)
    @test c3p.weight == c2p.weight
    @test c2b.weight == c2p.weight                        # no empty target → the two conventions agree
end

# correlate_weights! on a DEVICE connectome (GPU build path): the in-degree count + per-edge weight
# assignment are serial, so they run on a host copy of `post` with a single bulk write-back, never
# scalar-indexing the device array. A JLArray connectome (which bans scalar indexing, like CUDA) exercises
# this; the result must be identical to the host path.
@testitem "correlate_weights! on a device connectome (no scalar indexing)" tags = [:fast] setup = [Connectivity] begin
    c = fixed_prob(Dewdrop.CPU(), 64, 64, 0.3; weight = 1.0, delay = steps(1), seed = UInt64(11))
    cdev = adapt(JLArray, c)
    correlate_weights!(cdev, 0.1; seed = UInt64(7))      # would scalar-index a device array if not host-staged
    correlate_weights!(c, 0.1; seed = UInt64(7))         # host reference (same edges + seed)
    @test cdev.weight isa JLArray
    @test Array(cdev.weight) == c.weight                 # bit-identical to the host path
    # sub-population target range on device, too
    cs = fixed_prob(Dewdrop.CPU(), 64, 64, 0.3; weight = 1.0, delay = steps(1), seed = UInt64(12), targets = 10:40)
    csdev = adapt(JLArray, cs)
    correlate_weights!(csdev, 0.2; targets = 10:40, seed = UInt64(8))
    correlate_weights!(cs, 0.2; targets = 10:40, seed = UInt64(8))
    @test Array(csdev.weight) == cs.weight
end

# Every scatter reads `post[e]` under `@inbounds`, so an out-of-range edge is an out-of-bounds write
# into the delay ring, not an error; and a 0-step delay deposits into the slot the deliver phase has
# just cleared, so it arrives a whole ring length later instead of next step.
@testitem "SparseCSR validates its edge list" tags = [:fast] setup = [Connectivity] begin
    ok = [(1, 2, 1.0, steps(1)), (2, 3, 1.0, steps(2))]
    @test Dewdrop.nedges(SparseCSR(Dewdrop.CPU(), ok; npre = 3, npost = 3)) == 2
    @test_throws ArgumentError SparseCSR(Dewdrop.CPU(), [(1, 9, 1.0, steps(1))]; npre = 3, npost = 3)   # target out of range
    @test_throws ArgumentError SparseCSR(Dewdrop.CPU(), [(9, 1, 1.0, steps(1))]; npre = 3, npost = 3)   # source out of range
    @test_throws "requires n ≥ 1" Dewdrop.Steps(0)                                                       # 0-step delay
    # the delays are stored in one unit, so 2 ms after a step count would be read as 2 steps
    for (d1, d2) in ((steps(2), 2.0), (2.0, steps(2)), (steps(2), 2), (2, steps(2)))
        @test_throws "delays mix milliseconds and `steps(n)`" SparseCSR(Dewdrop.CPU(), [(1, 2, 1.0, d1), (2, 3, 1.0, d2)]; npre = 3, npost = 3)
    end
    @test SparseCSR(Dewdrop.CPU(), [(1, 2, 1.0, steps(2)), (2, 3, 1.0, steps(3))]; npre = 3, npost = 3).delay == [2, 3]
    @test SparseCSR(Dewdrop.CPU(), [(1, 2, 1.0, 2.0), (2, 3, 1.0, 0.5f0)]; npre = 3, npost = 3).delay == [2.0, 0.5]
end

# A bare number in a list of edges used to be a count of steps if it was whole, and ms otherwise.
@testitem "a delay means the same in every function that connects neurons" tags = [:fast] setup = [Connectivity] begin
    pos = line_positions(12)
    common = (; weight = 1.0, seed = UInt64(1))
    connect = (
        delay -> SparseCSR(Dewdrop.CPU(), [(1, 2, 1.0, delay), (2, 3, 1.0, delay)]; npre = 12, npost = 12),
        delay -> fixed_prob(Dewdrop.CPU(), 12, 12, 0.5; delay, common...),
        delay -> fixed_indegree(Dewdrop.CPU(), 12, 12, 3; delay, common...),
        delay -> distance_prob(Dewdrop.CPU(), pos; kernel = box_kernel(5.0), delay, common...),
        delay -> distance_fixed_count(Dewdrop.CPU(), pos; kernel = box_kernel(5.0), count = 40, delay, common...),
    )
    for f in connect, dt in (0.1, 0.5)
        taken(delay) = only(unique(Dewdrop._resolve_delays(f(delay), dt).delay))
        @test taken(2) == taken(2.0) == taken(2 // 1) == taken(0x02) == taken(2.0f0) == round(Int, 2 / dt)
        @test taken(steps(2)) == 2
        @test taken(0) == taken(0.0) == 1                                     # the next step is the earliest
        for bad in (-1, -0.5, NaN, Inf)
            @test_throws "a delay must be a finite time" f(bad)
        end
    end
    # a half step between two floats of one type is rounded in that type
    @test Dewdrop._resolve_delays(SparseCSR(Dewdrop.CPU(), [(1, 2, 1.0f0, 0.75f0)]; npre = 2, npost = 2), 0.1f0).delay == [8]
    # whole and fractional times share a list
    @test SparseCSR(Dewdrop.CPU(), [(1, 2, 1.0, 1), (2, 3, 1.0, 1.5)]; npre = 3, npost = 3).delay == [1.0, 1.5]
end

# The rules call a function of the source in the order they always have: once for the types, then once per source, or per
# edge for `distance_fixed_count`. A function that draws random numbers depends on it.
@testitem "the connection rules call weight and delay as before" tags = [:fast] setup = [Connectivity] begin
    pos, near = line_positions(8), box_kernel(1.5)
    calls(connect; kw...) = (n = Ref(0); next = _ -> (n[] += 1); (connect(next; kw...).weight, n[]))
    @test calls(w -> fixed_prob(Dewdrop.CPU(), 3, 3, 1.0; weight = w, delay = 1.0, seed = 1)) == (repeat(2:4; inner = 3), 4)
    @test calls(w -> fixed_prob(Dewdrop.CPU(), 3, 3, 0.0; weight = w, delay = 1.0, seed = 1)) == ([], 1)
    @test calls(w -> distance_prob(Dewdrop.CPU(), pos[1:2]; kernel = near, weight = w, delay = 1.0, seed = 1)) == ([2, 3], 3)
    count3(w; kw...) = distance_fixed_count(Dewdrop.CPU(), pos[1:3]; kernel = d -> 1.0, sources = [1], targets = [2, 3], count = 2, weight = w, delay = 1.0, seed = 1)
    @test sort(first(calls(count3))) == [2, 3]
    @test last(calls(w -> fixed_indegree(Dewdrop.CPU(), 5, 4, 3; weight = w, delay = 1.0, seed = 1))) == 6
    # sources that cannot be indexed still do for the older rules
    any_sources = (i for i in 1:2)
    @test distance_fixed_count(Dewdrop.CPU(), pos; kernel = near, sources = any_sources, targets = 3:3, count = 1, weight = 1.0, delay = 1.0, seed = 1).src == [2]
end

@testitem "weights and delays are drawn once per connection in CSR order" tags = [:fast] begin
    using Random
    pos = line_positions(12)
    common = (; sources = [7, 2, 5], targets = 6:11, seed = 1, index_type = Int32)
    rules = (
        (w, d) -> fixed_prob(CPU(), 12, 12, 0.7; weight = w, delay = d, common...),
        (w, d) -> fixed_indegree(CPU(), 12, 12, 5; replace = true, weight = w, delay = d, common...),
        (w, d) -> distance_prob(CPU(), pos; kernel = box_kernel(4.0), weight = w, delay = d, common...),
        (w, d) -> distance_fixed_count(CPU(), pos; kernel = box_kernel(4.0), count = 6, weight = w, delay = d, common...),
    )
    for connect in rules
        rng = Xoshiro(4)
        calls = Tuple{Int, Int}[]
        w(i::Int, j::Int) = i - j + rand(rng, Float32)
        d(i, j) = (push!(calls, (i, j)); steps(i + j + rand(rng, 1:10)))
        c = connect(w, d)
        base = connect(1, 1)
        @test calls == collect(zip(base.src, base.post)) == collect(zip(c.src, c.post))
        @test eltype(c.weight) === Float32 && eltype(c.delay) === Int32
        expected = Xoshiro(4)
        @test c.weight == [i - j + rand(expected, Float32) for (i, j) in calls]
        @test c.delay == [i + j + rand(expected, 1:10) for (i, j) in calls]
        @test rand(rng) == rand(expected)
        a = connect(i -> 2i, (i, j) -> i / j)
        b = connect((i, j) -> i / j, i -> steps(i))
        @test a.delay == b.weight == c.src ./ c.post
        @test a.weight == 2 .* c.src && b.delay == c.src
    end
    never(i, j) = error("no connection")
    kw = (; weight = never, delay = never, seed = 1)
    @test isempty(fixed_prob(CPU(), 2, 3, 0.0; kw...).post)
    @test isempty(fixed_indegree(CPU(), 0, 3, 0; kw...).post)
    @test isempty(distance_prob(CPU(), pos; kernel = box_kernel(0.0), kw...).post)
    @test isempty(distance_fixed_count(CPU(), pos; kernel = box_kernel(1.0), count = 0, kw...).post)
end

@testitem "the signature of a weight or delay decides which indices it gets" tags = [:fast] begin
    struct Scale
        factor::Float32
    end
    (s::Scale)(i) = i * s.factor
    (s::Scale)(i, j) = error("the source method comes first")
    struct Lag end
    (::Lag)(i, j) = abs(i - j)
    wire(w, d) = fixed_prob(CPU(), 2, 3, 1.0; weight = w, delay = d, seed = 1)
    c = wire(Scale(2.0f0), steps ∘ ((i, j) -> i + j))
    @test c.weight == 2 .* c.src && c.delay == c.src .+ c.post
    v = wire((args...) -> length(args), Lag())
    @test v.delay == abs.(c.src .- c.post) && all(==(1), v.weight)
    mixed(i, j) = j == 1 ? 2 : 0.25f0
    m = wire(mixed, mixed)
    @test m.weight == m.delay == [2, 0.25, 0.25, 2, 0.25, 0.25]
    @test eltype(m.weight) === Float32 && eltype(m.delay) === Float64
    @test_throws r"fixed_prob.*weight.*f\(pre, post\)" wire((i, j, k) -> 1, 1.0)
    @test_throws r"fixed_prob.*weight.*f\(pre\)" wire([1, 2], 1.0)
    @test_throws r"fixed_prob.*delay.*f\(pre, post\)" wire(1.0, () -> 1)
    @test_throws r"fixed_prob.*weight.*number" wire((i, j) -> nothing, 1.0)
    @test_throws r"fixed_prob.*delay.*steps" wire(1.0, (i, j) -> nothing)
    for (a, b) in ((steps(2), 1), (1, steps(2)))
        @test_throws "delays mix milliseconds and `steps(n)`" wire(1, (i, j) -> j == 1 ? a : b)
    end
    for bad in (-1, Inf, NaN)
        @test_throws "a delay must be a finite time" wire(1, (i, j) -> j == 1 ? 1 : bad)
    end
end

@testitem "allocations for 40,000 connections with mixed weight types" tags = [:fast] begin
    make(n) = fixed_prob(CPU(), n, n, 1.0; weight = (i, j) -> j == 1 ? 1 : 0.5f0, delay = (i, j) -> i / j, seed = 1)
    make(10)
    @test (@allocations make(200)) < 200
end

@testitem "pair functions get population and virtual source indices" tags = [:fast] begin
    lif = LIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 5.0)
    nb = network(lif, 2, 3; tspan = (0.0, 2.0))
    kw = (; p = 1.0, weight = (i, j) -> 10i + j, delay = (i, j) -> steps(i + j), seed = 1)
    project!(nb, :E => :I, DeltaSynapse(); kw...)
    drive!(nb, :I, DeltaSynapse(); rate = 1.0, n_ext = 2, kw...)
    projection, drive = build(nb).projections
    for c in (projection.conn, drive.synapse.extconn)
        @test c.weight == [13, 14, 15, 23, 24, 25]
        @test c.delay == [4, 5, 6, 5, 6, 7]
    end
    placed = by_distance(identity, line_positions(5))
    @test_throws r"drive!.*by_distance.*no positions" drive!(nb, :I, DeltaSynapse(); rate = 1.0, n_ext = 2, p = 1.0, delay = placed)
end

@testitem "a fixed number of inputs per neuron" tags = [:fast] setup = [Connectivity] begin
    connect(k; npre = 40, npost = 30, weight = 1.0, delay = 1.5, seed = 1, kw...) =
        fixed_indegree(Dewdrop.CPU(), npre, npost, k; weight, delay, seed, kw...)
    inputs(c, post) = c.src[c.post .== post]
    for k in (0, 1, 7, 39, 40), repeats in (false, true)
        c = connect(k; allow_self = true, replace = repeats)
        @test all(p -> length(inputs(c, p)) == k, 1:30)
        @test repeats || all(p -> allunique(inputs(c, p)), 1:30)
        @test issorted(zip(c.src, c.post)) && extrema(c.src; init = (1, 1)) ⊆ 1:40
    end
    # `k` may be the float of a product, but not a fraction of a connection
    @test connect(0.1 * 40).src == connect(4).src
    @test_throws "whole number" connect(4.5)
    @test_throws "whole number" connect(-1)

    # a neuron skips itself unless told otherwise, and still gets all its inputs
    for repeats in (false, true)
        c = connect(39; npost = 40, replace = repeats)
        @test !any(c.src .== c.post) && all(p -> length(inputs(c, p)) == 39, 1:40)
    end
    @test all(p -> sort(inputs(connect(39; npost = 40), p)) == setdiff(1:40, p), 1:40)
    @test any(c -> any(c.src .== c.post), (connect(20; npost = 40, allow_self = true),))
    @test_throws "only 39 possible sources" connect(40; npost = 40)
    @test_throws "replace = true" connect(41)
    @test all(p -> length(inputs(connect(100; replace = true), p)) == 100, 1:30)
    @test_throws "has only 0 possible sources" connect(1; sources = Int[])
    @test_throws r"only 0 possible sources$" connect(1; sources = [7], targets = 7:7, replace = true)
    @test_throws "only 39 possible sources" connect(typemax(Int))                     # before any memory is set aside
    @test Dewdrop.nedges(connect(1; targets = Int[])) == Dewdrop.nedges(connect(0; sources = Int[])) == 0
    for twice in ((; sources = [3, 3]), (; targets = [5, 5]))
        @test_throws "a neuron at most once" connect(1; twice...)
    end

    # the same seed gives the same connections, whatever the other targets are
    a, b = connect(5), connect(5; targets = 11:20)
    @test a.src == connect(5).src && a.src != connect(5; seed = 2).src
    @test all(p -> inputs(a, p) == inputs(b, p), 11:20) && isempty(inputs(b, 21))
    # sets of neurons, in ranges or lists
    for sources in (21:30, [3, 9, 27, 28, 33, 34])
        c = connect(4; sources, targets = 5:9, npost = 40)
        @test issubset(c.src, sources) && sort(unique(c.post)) == 5:9 && !any(c.src .== c.post)
    end
    # weights and delays follow the source, and indices can be narrow
    c = connect(6; weight = pre -> pre ≤ 20 ? 0.5f0 : -2.0f0, delay = pre -> steps(pre), index_type = Int32)
    @test c.weight == [s ≤ 20 ? 0.5f0 : -2.0f0 for s in c.src] && c.delay == c.src
    @test eltype(c.weight) === Float32 && eltype(c.post) === eltype(c.delay) === Int32

    # each source is drawn equally often: 20,000 draws of 40 sources, within 5 standard deviations
    for repeats in (false, true)
        n = connect(10; npost = 2000, seed = 3, allow_self = true, replace = repeats)
        times = [count(==(s), n.src) for s in 1:40]
        @test all(x -> abs(x - 500) < 5 * sqrt(500), times)
        # with repeats, a pair of draws agrees with probability 1/40
        same = sum(p -> 10 - length(unique(inputs(n, p))), 1:2000)
        @test repeats ? 1800 < same < 2400 : same == 0
    end
end

@testitem "correlate_weights! rejects edges outside `targets`" tags = [:fast] setup = [Connectivity] begin
    conn = fixed_prob(Dewdrop.CPU(), 40, 40, 0.3; weight = 1.0, delay = 1.0, seed = UInt64(1))
    @test correlate_weights!(conn, 1.0; seed = UInt64(2)) === conn          # the default covers every post
    # a narrower `targets` used to index `k` out of bounds under `@inbounds` and return silently
    @test_throws ArgumentError correlate_weights!(conn, 1.0; targets = 21:40, seed = UInt64(2))
end

# The delay function is probed once for the unit of all delays, so every value has to be in that unit.
@testitem "a delay function that mixes milliseconds and steps is refused" tags = [:fast] setup = [Connectivity] begin
    let
        pos = line_positions(12)
        build = (
            delay -> fixed_prob(Dewdrop.CPU(), 12, 12, 0.5; weight = 1.0, delay, seed = UInt64(1)),
            delay -> fixed_indegree(Dewdrop.CPU(), 12, 12, 5; weight = 1.0, delay, seed = UInt64(1)),
            delay -> distance_prob(Dewdrop.CPU(), pos; kernel = box_kernel(5.0), weight = 1.0, delay, seed = UInt64(1)),
            delay -> distance_fixed_count(Dewdrop.CPU(), pos; kernel = box_kernel(5.0), count = 40, weight = 1.0, delay, seed = UInt64(1)),
        )
        for f in build
            @test_throws "delays mix milliseconds and `steps(n)`" f(i -> i > 6 ? 2.0 : steps(2))
            @test_throws "delays mix milliseconds and `steps(n)`" f(i -> i > 6 ? steps(2) : 2.0)
            @test eltype(f(i -> i > 6 ? 2.0 : 1.5f0).delay) <: AbstractFloat
            @test Set(f(i -> i > 6 ? steps(2) : steps(3)).delay) == Set([2, 3])
        end
    end
end

# An empty `sources`/`targets` admits no edges, but also leaves no real index to probe the weight and
# delay types against: `first` on it used to escape as a `BoundsError` from inside the builder.
@testitem "connectivity builders accept an empty source/target set" tags = [:fast] setup = [Connectivity] begin
    pos = random_positions(12, (1.0, 1.0); seed = UInt64(1))
    k = d -> exp(-d / 0.2)
    empties = (
        fixed_prob(Dewdrop.CPU(), 12, 12, 0.5; weight = 1.0, delay = steps(1), seed = UInt64(1), sources = Int[]),
        fixed_prob(Dewdrop.CPU(), 12, 12, 0.5; weight = 1.0, delay = steps(1), seed = UInt64(1), targets = Int[]),
        distance_prob(Dewdrop.CPU(), pos; kernel = k, weight = 1.0, delay = steps(1), seed = UInt64(1), sources = Int[]),
        distance_fixed_count(Dewdrop.CPU(), pos; kernel = k, count = 0, weight = 1.0, delay = steps(1), seed = UInt64(1), sources = Int[]),
    )
    for conn in empties
        @test Dewdrop.nedges(conn) == 0
        @test Dewdrop.npre(conn) == Dewdrop.npost(conn) == 12
    end
    # the weight/delay callbacks are never invoked: there is no valid index to pass them
    @test Dewdrop.nedges(
        fixed_prob(
            Dewdrop.CPU(), 12, 12, 0.5;
            weight = _ -> error("probed an empty source set"), delay = steps(1), seed = UInt64(1), sources = Int[]
        )
    ) == 0
    # an empty `targets` normalises nothing, but an edge outside it still reports the clear error
    conn = fixed_prob(Dewdrop.CPU(), 12, 12, 0.3; weight = 1.0, delay = 1.0, seed = UInt64(3))
    @test_throws ArgumentError correlate_weights!(conn, 1.0; targets = Int[], seed = UInt64(4))
end
