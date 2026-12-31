# Robustness guards: an empty projection must be a no-op
# rather than crash; the clock-driven engine cannot deliver a same-step (delay 0) synapse; and
# the Poisson drive must reject a per-step mean λ = rate*dt past the sampler's underflow cliff
# (the units trap that 1000×-overdrove the canonical Brunel AI drive).
@testitem "edge cases + correctness guards" tags = [:fast] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)

    @testset "empty projection is a no-op (no crash)" begin
        empty_conn = fixed_prob(Dewdrop.CPU(), 50, 50, 0.0; weight = 1.0, delay = steps(1), seed = UInt64(1))
        @test Dewdrop.nedges(empty_conn) == 0
        se = solve(
            DewdropNetwork(
                m, 50; input = 2.0, tspan = (0.0, 5.0),
                projection = Projection(CurrentSynapse(τ = 5.0), empty_conn)
            ), FixedStep(0.1)
        )
        s0 = solve(DewdropNetwork(m, 50; input = 2.0, tspan = (0.0, 5.0)), FixedStep(0.1))
        @test se.spike_count == s0.spike_count
    end

    @testset "delay must be ≥ 1 step" begin
        @test_throws ArgumentError fixed_prob(Dewdrop.CPU(), 10, 10, 0.5; weight = 1.0, delay = steps(0), seed = UInt64(1))
        @test fixed_prob(Dewdrop.CPU(), 10, 10, 0.5; weight = 1.0, delay = steps(1), seed = UInt64(1)) isa SparseCSR
    end

    @testset "Poisson drive λ underflow guard" begin
        bad = DewdropNetwork(
            m, 10; input = 0.0, tspan = (0.0, 1.0),
            drive = PoissonDrive(rate = 20000.0, weight = 0.1, seed = UInt64(1))
        )   # rate*dt = 2000
        @test_throws ArgumentError init(bad, FixedStep(0.1))
        ok = DewdropNetwork(
            m, 10; input = 0.0, tspan = (0.0, 1.0),
            drive = PoissonDrive(rate = 20.0, weight = 0.1, seed = UInt64(1))
        )       # rate*dt = 2
        @test init(ok, FixedStep(0.1)) isa Dewdrop.DewdropIntegrator
    end
end

# Each solve path reads a different subset of the keywords. Accepting one on the wrong path and doing
# nothing with it is a silent misconfiguration: `solve(...; input = x)` without `batch` ignored `x`
# entirely, and `batch = B` with `backend = ...` ran the megakernel regardless.
@testitem "keywords that do not apply to a path are refused" tags = [:fast] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    p = DewdropNetwork(m, 8; input = 5.0, tspan = (0.0, 20.0))
    @test_throws ArgumentError init(p, FixedStep(0.1); input = 40.0)              # batched-only data
    @test_throws ArgumentError init(p, FixedStep(0.1); streams = 0:7)
    @test_throws ArgumentError init(p, FixedStep(0.1); model_overrides = (; R = [1.0, 2.0]))
    @test_throws ArgumentError init(p, FixedStep(0.1); syn_overrides = Dict(1 => (; τ = [1.0])))
    @test_throws ArgumentError init(p, FixedStep(0.1); batch = 2, backend = Serial())  # scalar-only choice
    @test_throws ArgumentError init(p, FixedStep(0.1); batch = 2, step = :fused)
    # the supported combinations still work
    @test init(p, FixedStep(0.1); backend = Serial()) isa Dewdrop.DewdropIntegrator
    @test init(p, FixedStep(0.1); batch = 2, input = repeat([1.0 2.0], 8)) isa Dewdrop.BatchedIntegrator
end

@testitem "fixed_prob checks its probability" tags = [:fast] begin
    @test_throws ArgumentError fixed_prob(Dewdrop.CPU(), 8, 8, 1.5; weight = 1.0, delay = 1.0, seed = UInt64(1))
    @test_throws ArgumentError fixed_prob(Dewdrop.CPU(), 8, 8, -0.1; weight = 1.0, delay = 1.0, seed = UInt64(1))
    @test Dewdrop.nedges(fixed_prob(Dewdrop.CPU(), 8, 8, 1.0; weight = 1.0, delay = 1.0, seed = UInt64(1))) == 64
    @test Dewdrop.nedges(fixed_prob(Dewdrop.CPU(), 8, 8, 0.0; weight = 1.0, delay = 1.0, seed = UInt64(1))) == 0
end

# The scatters index the state and the delay ring by the connectome without bounds checks, so its size and
# its indices have to fit the network before the first step. Only `init` is called: a run could crash.
@testitem "a connectome has to fit the network" begin
    N = 50
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    conn(npre, npost) = fixed_prob(Dewdrop.CPU(), npre, npost, 0.2; weight = 1.0, delay = steps(1), seed = UInt64(1))
    none = Dewdrop._empty_csr(Dewdrop.CPU(), N)
    cuba(c) = Projection(CurrentSynapse(τ = 5.0), c)
    poisson(ext) = Projection(PoissonSource(DeltaSynapse(), ext; rate = 20.0), none)
    replay(ext) = Projection(SpikeSourceArray(DeltaSynapse(), ext, trues(Dewdrop.npre(ext), 50)), none)
    # one edge in a connectome of the right size: the positional constructor takes any index
    edge(src, post) = SparseCSR([1; fill(2, N)], [post], [1.0], [1], [src], 1, N, N)
    @testset "$name" for (name, kw) in (("scalar", (;)), ("batched", (; batch = 2)))
        start(projections...) =
            init(DewdropNetwork(m, N; input = 25.0, tspan = (0.0, 5.0), projections), FixedStep(0.1); kw...)
        for (npre, npost) in ((40, 40), (60, 60), (40, 50), (50, 60), (60, 50), (50, 40))     # the last two hold valid indices alone
            @test_throws "is $npre × $npost (sources × targets), but this network needs 50 × 50" start(cuba(conn(npre, npost)))
            @test_throws ArgumentError start(cuba(conn(N, N)), cuba(conn(npre, npost)))     # any of the projections
        end
        for drive in (poisson, replay), npost in (40, 60)
            @test_throws "is 7 × $npost (sources × targets), but this network needs 7 × 50" start(drive(conn(7, npost)))
        end
        for (src, post) in ((1, 0), (1, 51), (0, 1), (51, 1))
            @test_throws "must lie in 1:50" start(cuba(edge(src, post)))
        end
        for drive in (poisson, replay)                       # the network's own spikes would reach the drive's synapse
            @test_throws "must be empty" start(Projection(drive(conn(7, N)).synapse, conn(N, N)))
            nested = PoissonSource(drive(conn(7, N)).synapse, conn(7, N); rate = 20.0)       # the inner source would not run
            @test_throws "cannot wrap" start(Projection(nested, none))
        end
        @test start(cuba(conn(N, N)), cuba(edge(50, 50)), poisson(conn(7, N)), replay(conn(7, N))).n == 0
    end
end
