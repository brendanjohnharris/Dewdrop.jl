@testsnippet Spatial begin
    using Statistics
end

# Spatial / structured connectivity: positions + a distance kernel build distance-
# dependent, ring and grid topologies (with optional periodic boundaries) on the same SparseCSR
# the engine consumes.
@testitem "spatial / structured connectivity" tags = [:fast] setup = [Spatial] begin
    let
        @testset "position layouts + distance" begin
            @test length(line_positions(10)) == 10
            @test grid_positions(3, 2) == [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, 1.0)]
            @test length(ring_positions(8)) == 8
            @test Dewdrop.distance((0.0, 0.0), (3.0, 4.0), nothing) ≈ 5.0
            @test Dewdrop.distance((0.0,), (9.0,), (10.0,)) ≈ 1.0     # minimum-image wraparound
            @test Dewdrop.distance((0.0,), (9.0,), nothing) ≈ 9.0     # no wrap
            @test box_kernel(2.0)(1.0) == 1.0 && box_kernel(2.0)(3.0) == 0.0
            @test gaussian_kernel(1.0)(0.0) == 1.0 && exponential_kernel(1.0)(0.0) == 1.0
        end

        pos = line_positions(50; spacing = 1.0)

        @testset "distance-dependent connectivity (box kernel = local lattice)" begin
            conn = distance_prob(Dewdrop.CPU(), pos; kernel = box_kernel(3.0), weight = 1.0, delay = steps(1), seed = UInt64(1))
            @test conn isa SparseCSR && Dewdrop.nedges(conn) > 0
            maxd = Ref(0.0)
            self = Ref(0)
            for pre in 1:50
                Dewdrop.for_each_post(conn, pre) do post, w, d
                    maxd[] = max(maxd[], abs(pos[pre][1] - pos[post][1]))
                    post == pre && (self[] += 1)
                end
            end
            @test maxd[] ≤ 3.0          # all edges within the kernel radius
            @test self[] == 0           # no autapses
            # reproducible
            conn2 = distance_prob(Dewdrop.CPU(), pos; kernel = box_kernel(3.0), weight = 1.0, delay = steps(1), seed = UInt64(1))
            @test conn.post == conn2.post && conn.rowptr == conn2.rowptr
        end

        @testset "targets restricts the postsynaptic set" begin
            # E(1:25) → I(26:50) spatial projection: every edge lands in the target range
            conn = distance_prob(
                Dewdrop.CPU(), pos; kernel = box_kernel(10.0), weight = 1.0, delay = steps(1),
                seed = UInt64(1), sources = 1:25, targets = 26:50
            )
            posts = Int[]
            srcs = Int[]
            for pre in 1:50
                Dewdrop.for_each_post(conn, pre) do post, w, d
                    push!(posts, post)
                    push!(srcs, pre)
                end
            end
            @test !isempty(posts)
            @test all(in(26:50), posts)     # targets honoured
            @test all(in(1:25), srcs)       # sources honoured
        end

        @testset "periodic boundary wraps the seam" begin
            connp = distance_prob(
                Dewdrop.CPU(), pos; kernel = box_kernel(3.0), weight = 1.0,
                delay = steps(1), seed = UInt64(1), period = (50.0,)
            )
            wrapped = Ref(false)
            Dewdrop.for_each_post(connp, 1) do post, w, d   # neuron 1 (x=0) reaches x≈49 across the seam
                post ≥ 48 && (wrapped[] = true)
            end
            @test wrapped[]
        end

        @testset "random positions (uniform in a box, reproducible)" begin
            pos = random_positions(200, (1.0, 2.0); seed = UInt64(1))
            @test length(pos) == 200
            @test all(p -> 0 ≤ p[1] < 1.0 && 0 ≤ p[2] < 2.0, pos)       # within the domain
            @test eltype(pos) == NTuple{2, Float64}
            @test pos == random_positions(200, (1.0, 2.0); seed = UInt64(1))   # reproducible
            @test pos != random_positions(200, (1.0, 2.0); seed = UInt64(2))   # seed-dependent
        end

        @testset "fixed-count distance connectivity (Gumbel-max top-k)" begin
            pos = line_positions(100; spacing = 1.0)
            conn = distance_fixed_count(
                Dewdrop.CPU(), pos; kernel = exponential_kernel(3.0), count = 500,
                weight = 1.0, delay = steps(1), seed = UInt64(1)
            )
            @test conn isa SparseCSR
            @test Dewdrop.nedges(conn) == 500                           # EXACTLY count edges (the point)
            # reproducible: same seed → identical realised connectome
            c2 = distance_fixed_count(
                Dewdrop.CPU(), pos; kernel = exponential_kernel(3.0), count = 500,
                weight = 1.0, delay = steps(1), seed = UInt64(1)
            )
            @test c2.post == conn.post && c2.rowptr == conn.rowptr
            # localised: the exponential kernel concentrates edges on nearby pairs
            dists = Float64[]
            for pre in 1:100
                Dewdrop.for_each_post(conn, pre) do post, w, d
                    push!(dists, abs(pos[pre][1] - pos[post][1]))
                end
            end
            @test mean(dists) < 20.0                                    # σ=3 localises (uniform ≈ 33 on a 100-line)

            # box kernel → a hard connection radius
            cb = distance_fixed_count(
                Dewdrop.CPU(), pos; kernel = box_kernel(5.0), count = 300,
                weight = 1.0, delay = steps(1), seed = UInt64(2)
            )
            @test Dewdrop.nedges(cb) == 300
            maxd = 0.0
            for pre in 1:100
                Dewdrop.for_each_post(cb, pre) do post, w, d
                    maxd = max(maxd, abs(pos[pre][1] - pos[post][1]))
                end
            end
            @test maxd ≤ 5.0                                            # never connects beyond the kernel support

            # sources / targets restrict the sampled pairs (E → I projection)
            ct = distance_fixed_count(
                Dewdrop.CPU(), pos; kernel = exponential_kernel(5.0), count = 200,
                weight = 1.0, delay = steps(1), seed = UInt64(3), sources = 1:50, targets = 51:100
            )
            @test Dewdrop.nedges(ct) == 200
            pairs = Tuple{Int, Int}[]
            for pre in 1:100
                Dewdrop.for_each_post(ct, pre) do post, w, d
                    push!(pairs, (pre, post))
                end
            end
            @test all(pr -> pr[1] in 1:50 && pr[2] in 51:100, pairs)
        end

        @testset "Gaussian kernel → local connectivity + runs end-to-end" begin
            pos = line_positions(50; spacing = 1.0)                     # the testsets above assign other positions
            cg = distance_prob(Dewdrop.CPU(), pos; kernel = gaussian_kernel(2.0), weight = 1.0, delay = steps(1), seed = UInt64(7))
            dists = Float64[]
            for pre in 1:50
                Dewdrop.for_each_post(cg, pre) do post, w, d
                    push!(dists, abs(pos[pre][1] - pos[post][1]))
                end
            end
            @test mean(dists) < 5.0     # localised, not uniform (~16 for a 50-line)

            m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
            sol = solve(
                DewdropNetwork(
                    m, 50; input = 1.5, tspan = (0.0, 50.0),
                    projection = Projection(CurrentSynapse(τ = 5.0), cg)
                ), FixedStep(0.1)
            )
            # subthreshold drive (asymptote EL + R·I = 1.5 < Vθ): no spikes, V on the analytic trajectory
            @test sum(sol.spike_count) == 0
            @test all(v -> isapprox(v, 1.5 * (1 - exp(-50 / 20)); atol = 1.0e-8), sol.state.state.V)
        end
    end
end

# The minimum image is only `min(δ, period - δ)` while both points are inside the box; outside it,
# `period - δ` goes negative and squares into a spurious distance instead of wrapping.
@testitem "periodic distance wraps for points outside the box" tags = [:fast] setup = [Spatial] begin
    d(a, b; period) = Dewdrop.distance(a, b, period)
    @test d((1.0,), (9.0,); period = (10.0,)) ≈ 2.0        # inside the box: unchanged
    @test d((1.0,), (19.0,); period = (10.0,)) ≈ 2.0       # 19 ≡ 9 (mod 10)
    @test d((-4.0,), (4.0,); period = (10.0,)) ≈ 2.0
    @test d((1.0,), (9.0,); period = nothing) ≈ 8.0        # no wrap requested
    @test d((0.0, 0.0), (9.0, 9.0); period = (10.0, 10.0)) ≈ sqrt(2)
end

@testitem "weights and conduction delays use the distance of the kernel" tags = [:fast] begin
    pos = [(0.0f0, 0.0f0), (3.0f0, 4.0f0), (19.0f0, 0.0f0)]
    weight(d) = 0.5f0 * exp(-d / 3.0f0)
    delay(d) = 1.0 + d / 0.3
    for (period, distances) in ((nothing, (5.0f0, 19.0f0)), ((10.0f0, 10.0f0), (5.0f0, 1.0f0)))
        edges = [(1, j, weight(d), delay(d)) for (j, d) in zip(2:3, distances)]
        expected = SparseCSR(CPU(), edges; npre = 3, npost = 3)
        kw = (; sources = 1:1, targets = 2:3, seed = 1)
        spatial = (; kw..., kernel = box_kernel(20.0), period, weight = by_distance(weight), delay = by_distance(delay))
        fixed = (; kw..., weight = by_distance(weight, pos; period), delay = by_distance(delay, pos; period))
        for c in (
                distance_prob(CPU(), pos; spatial...),
                distance_fixed_count(CPU(), pos; count = 2, spatial...),
                fixed_prob(CPU(), 3, 3, 1.0; fixed...),
                fixed_indegree(CPU(), 3, 3, 1; fixed...),
            )
            @test c.src == expected.src && c.post == expected.post
            @test c.weight == expected.weight && eltype(c.weight) === Float32
            @test c.delay == expected.delay
        end
    end
    fixed_weight(w) = fixed_prob(CPU(), 3, 3, 1; weight = w, delay = 1, seed = 1)
    @test_throws r"fixed_prob.*weight.*by_distance\(f, positions\)" fixed_weight(by_distance(weight))
    @test_throws r"fixed_prob.*weight.*position for each neuron" fixed_weight(by_distance(weight, pos[1:2]))
    @test_throws r"fixed_prob.*weight.*coordinate tuples" fixed_weight(by_distance(weight, [0, 1, 2]))
    @test_throws r"fixed_prob.*weight.*one box length" fixed_weight(by_distance(weight, pos; period = (10,)))
    wire(d) = distance_prob(CPU(), pos; kernel = box_kernel(20.0), weight = 1, delay = d, seed = 1)
    @test_throws r"distance_prob.*delay = by_distance\(f\)" wire(by_distance(delay, pos))
    @test_throws r"distance_prob.*delay.*f\(d\)" wire(by_distance((i, j) -> 1))
end

# `distance_fixed_count` promises an exact total edge count, so a request the kernel and the
# source/target sets cannot meet is an error rather than a quietly smaller connectome.
@testitem "fixed-count connectivity refuses an unreachable count" tags = [:fast] setup = [Spatial] begin
    pos = line_positions(10; spacing = 1.0)
    k = box_kernel(1.5)                       # only near-neighbour pairs have p > 0
    @test_throws ArgumentError distance_fixed_count(
        Dewdrop.CPU(), pos; kernel = k, count = 10_000, weight = 1.0,
        delay = steps(1), seed = UInt64(1)
    )
    c = distance_fixed_count(
        Dewdrop.CPU(), pos; kernel = k, count = 8, weight = 1.0,
        delay = steps(1), seed = UInt64(1)
    )
    @test Dewdrop.nedges(c) == 8              # a reachable count is still delivered exactly
end

@testitem "a kernel with a cutoff draws the same connections as one that tests every pair" begin
    using Random
    rng = Xoshiro(1)
    fields(c) = (c.rowptr, c.post, c.weight, c.delay)
    drawn = Ref(0)
    for D in 1:3, lattice in (true, false), sides in ((8.0, 5.0, 4.0), (8.0, 1.0, 2.5)), edges in (:open, :periodic, :mixed), T in (Float64, Float32)
        box = ntuple(k -> sides[k], D)
        place = lattice ? _ -> ntuple(k -> T(rand(rng, 0:(2 * Int(ceil(box[k])))) / 2), D) : _ -> ntuple(k -> T(box[k] * (1.5 * rand(rng) - 0.25)), D)
        positions = map(place, 1:150)
        period = edges === :open ? nothing : edges === :periodic ? box : (Inf, Base.tail(box)...)
        # a cutoff on the lattice, near the size of the box, beyond it, and none
        for r in (0.0, 0.5, 1.0, 2.4, 4.0, 20.0, Inf), kernel in (box_kernel(r; p = 0.7), Cutoff(gaussian_kernel(1.5), r))
            kw = (; period, seed = 3, weight = (i, j) -> i + j / 1000, delay = 1.0, sources = 1:120, targets = 20:150)
            every = distance_prob(CPU(), positions; kernel = d -> kernel(d), kw...)
            @assert fields(distance_prob(CPU(), positions; kernel, kw...)) == fields(every)
            count = length(every.post) ÷ 2
            @assert fields(distance_fixed_count(CPU(), positions; kernel, count, kw...)) ==
                fields(distance_fixed_count(CPU(), positions; kernel = d -> kernel(d), count, kw...))
            drawn[] += length(every.post)
        end
    end
    @test drawn[] > 100_000
end

@testitem "the pairs that are tested grow with the neurons, not with their square" tags = [:fast] begin
    struct Counting <: Dewdrop.AbstractCutoffKernel
        calls::Base.RefValue{Int}
    end
    (k::Counting)(d) = (k.calls[] += 1; d ≤ 1 ? 1.0 : 0.0)
    Dewdrop.cutoff(::Counting) = 1.0
    function calls(side, build)
        kernel = Counting(Ref(0))
        connections = build(grid_positions(side, side), kernel, (side, side))
        @test length(connections.post) == 4 * side^2
        return kernel.calls[] / side^2
    end
    prob(x, kernel, period) = distance_prob(CPU(), x; kernel, period, weight = 1.0, delay = 1.0, seed = 1)
    fixed(x, kernel, period) = distance_fixed_count(CPU(), x; kernel, period, weight = 1.0, delay = 1.0, seed = 1, count = 4 * length(x))
    for build in (prob, fixed)
        @test calls(20, build) < 20
        @test calls(60, build) < 20
    end
end

@testitem "Cutoff gives any kernel a cutoff, and keeps a smaller one" tags = [:fast] begin
    using Unitful
    far = Cutoff(exponential_kernel(1.0), 2.0)
    @test far(2.0) == exp(-2.0) && far(nextfloat(2.0)) == 0
    @test Dewdrop.cutoff(far) == 2 && far isa Dewdrop.AbstractCutoffKernel
    @test Dewdrop.cutoff(Cutoff(box_kernel(1.0), 2.0)) == 1
    @test Dewdrop.cutoff(Cutoff(box_kernel(3.0), 2.0)) == 2
    @test Cutoff(d -> d > 1 ? error("called beyond the cutoff") : 0.5f0, 1.0)(5.0) === 0.0
    # lengths with units, also for a kernel that takes only these
    for kernel in (Cutoff(gaussian_kernel(0.1u"mm"), 0.2u"mm"), Cutoff((d::Unitful.Length) -> exp(-(d / 0.1u"mm")^2 / 2), 200u"μm"))
        @test kernel(100.0) ≈ exp(-0.5) && kernel(100u"μm") ≈ exp(-0.5)
        @test kernel(0.21u"mm") == 0 && Dewdrop.cutoff(kernel) == 200
        positions = [(50.0i * u"μm",) for i in 0:20]
        conn = distance_prob(CPU(), positions; kernel, weight = 1.0, delay = 1.0, seed = 1)
        plain = distance_prob(CPU(), positions; kernel = d -> kernel(d), weight = 1.0, delay = 1.0, seed = 1)
        @test conn.post == plain.post && !isempty(conn.post)
    end
    @test_throws ArgumentError Cutoff(gaussian_kernel(1.0), -1.0)
    @test_throws ArgumentError Cutoff(gaussian_kernel(1.0), NaN)
end
