# A chained builder for E/I networks: one population of NE+NI neurons with named
# :E (1:NE) and :I (NE+1:end) subpopulations, projections added by `connect!`, an external
# drive by `drive!`, assembled with `build`. Removes the manual fixed_prob / sources /
# Projection boilerplate that Brunel and Vogels-Abbott otherwise need.
@testitem "network builder API" tags = [:fast] begin
    let
        m = LIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 5.0)

        nb = network(m, 80, 20; arch = Dewdrop.CPU(), tspan = (0.0, 200.0))
        @test nb isa Dewdrop.NetworkBuilder
        project!(nb, :E, ConductanceSynapse(τ = 5.0, Erev = 0.0); p = 0.1, weight = 0.6, delay = steps(1), seed = UInt64(1))
        project!(nb, :I, ConductanceSynapse(τ = 10.0, Erev = -80.0); p = 0.1, weight = 6.7, delay = steps(1), seed = UInt64(2))
        drive!(nb, PoissonDrive(; rate = 6.0, weight = 0.1, seed = UInt64(7)))
        prob = build(nb)

        @test prob isa DewdropNetwork
        @test prob.n == 100                         # NE + NI
        @test length(prob.projections) == 2
        @test prob.drive !== nothing

        # the :E projection draws only from excitatory neurons (1..80): I neurons emit no E-edges
        e_conn = prob.projections[1].conn
        n_i_out = 0
        for pre in 81:100
            Dewdrop.for_each_post(e_conn, pre) do post, w, d
                n_i_out += 1
            end
        end
        @test n_i_out == 0

        # the assembled problem runs (and the hot loop is concrete: the builder boundary is the
        # only dynamic point), producing some activity
        sol = solve(prob, FixedStep(0.1); record = (spikes = Spikes(),))
        @test sol.nsteps == 2000
        @test sum(sol.spike_count) > 0

        # :all sources span the whole population
        nb2 = network(m, 80, 20; arch = Dewdrop.CPU(), tspan = (0.0, 50.0))
        project!(nb2, :all, CurrentSynapse(τ = 5.0); p = 0.05, weight = 1.0, delay = steps(1), seed = UInt64(3))
        @test length(build(nb2).projections) == 1

        # the 2-arg builder now registers the :E / :I subpops on the problem (for the reference API)
        @test build(nb2).subpops.E == 1:80
        @test build(nb2).subpops.I == 81:100
    end
end

# Chained multi-population builder: `network(; tspan)` accumulates named populations via
# `population!`, projections via `project!(src => dst, …)`, an external drive by `drive!`, assembled
# by `build` into a flat DewdropNetwork with a subpop registry. Same-type groups with differing
# parameters are merged into one `Heterogeneous` model (block per-neuron arrays).
@testitem "chained multi-population builder" begin
    @testset "named populations → registry + runs" begin
        nb = network(; arch = Dewdrop.CPU(), tspan = (0.0, 200.0))
        mE = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
        mI = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
        population!(nb, :E, mE, 80; input = 30.0)
        population!(nb, :I, mI, 20; input = 30.0)
        project!(nb, :E => :I, CurrentSynapse(τ = 5.0); p = 0.1, weight = 1.0, delay = steps(1), seed = UInt64(1))
        drive!(nb, PoissonDrive(; rate = 1.0, weight = 0.1, seed = UInt64(9)))
        prob = build(nb)
        @test prob isa DewdropNetwork
        @test prob.n == 100
        @test prob.subpops.E == 1:80
        @test prob.subpops.I == 81:100
        sol = solve(prob, FixedStep(0.1))
        @test sum(sol.spike_count) > 0
        @test firing_rate(sol, :E) == firing_rate(sol)[1:80]
    end

    @testset "src => dst projection wires only E → I" begin
        nb = network(; arch = Dewdrop.CPU(), tspan = (0.0, 50.0))
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
        population!(nb, :E, m, 50)
        population!(nb, :I, m, 50)
        project!(nb, :E => :I, CurrentSynapse(τ = 5.0); p = 0.3, weight = 1.0, delay = steps(1), seed = UInt64(2))
        prob = build(nb)
        conn = prob.projections[1].conn
        pairs = Tuple{Int, Int}[]
        for pre in 1:100
            Dewdrop.for_each_post(conn, pre) do post, w, d
                push!(pairs, (pre, post))
            end
        end
        @test !isempty(pairs)
        @test all(pr -> pr[1] in 1:50 && pr[2] in 51:100, pairs)   # only E(1:50) → I(51:100)
    end

    @testset "same-type groups with differing params → Heterogeneous" begin
        # E adapts (b = 1.0), I does not (b = 0.0): one AdaptLIF type, block per-neuron `b`
        base = (; τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -65.0, R = 1.0, tref = 2.0, a = 0.0, τw = 150.0)
        nb = network(; arch = Dewdrop.CPU(), tspan = (0.0, 1000.0))
        population!(nb, :E, AdaptLIF(; base..., b = 1.0), 50; input = 20.0)
        population!(nb, :I, AdaptLIF(; base..., b = 0.0), 50; input = 20.0)
        prob = build(nb)
        @test prob.model isa Heterogeneous
        sol = solve(prob, FixedStep(0.1))
        # the non-adapting I half fires more than the adapting E half (spike-frequency adaptation)
        @test sum(sol.spike_count[1:50]) < sum(sol.spike_count[51:100])
    end

    @testset "populations with per-neuron parameters" begin
        lif(; τ = 20.0, Vθ = -50.0) = LIF(; τ, EL = -70.0, Vθ, Vr = -60.0, R = 100.0, tref = 2.0)
        function mk(E, I; input = 0.3)
            nb = network(; tspan = (0.0, 200.0))
            population!(nb, :E, E, 3; input = 0.3)
            population!(nb, :I, I, 2; input)
            return build(nb)
        end
        counts(net) = solve(net, FixedStep(0.1); progress = false).spike_count
        alone(model, n; input = 0.3) = counts(DewdropNetwork(model, n; input, tspan = (0.0, 200.0)))
        E = Heterogeneous(lif(); Vθ = [-50.0, -52.0, -54.0])
        I = Heterogeneous(lif(; τ = 10.0); Vθ = Float32[-56, -58])       # another float type than the model's
        E32 = Heterogeneous(lif(); Vθ = Float32[-50, -52, -54])
        @test eltype(mk(E32, I).model.params.Vθ) === Float64
        for (e, i) in ((E, I), (E, lif()), (lif(), I))
            net = mk(e, i)
            @test net.model isa Heterogeneous{LIF{Float64}}              # one group, so one launch
            @test counts(net) == [alone(e, 3); alone(i, 2)]
        end

        # arrays over the whole network are read at the population's range
        @test counts(mk(Heterogeneous(lif(); Vθ = [-50.0, -52.0, -54.0, 0.0, 0.0]), I)) == counts(mk(E, I))
        @test_throws ArgumentError mk(Heterogeneous(lif(); Vθ = [-50.0, -52.0]), lif())

        adex = AdEx(; C = 281.0, gL = 30.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -60.0, Vpeak = -40.0, a = 4.0, b = 80.0, τw = 144.0, tref = 2.0)
        mixed = mk(E, Heterogeneous(adex; b = [0.0, 80.0]); input = 800.0)
        @test mixed.model isa MultiModel
        @test counts(mixed) == [alone(E, 3); alone(Heterogeneous(adex; b = [0.0, 80.0]), 2; input = 800.0)]
    end

    @testset "different model TYPES → MultiModel (AdEx-E + LIF-I)" begin
        nb = network(; arch = Dewdrop.CPU(), tspan = (0.0, 300.0))
        population!(
            nb, :E, AdEx(;
                C = 200.0, gL = 10.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -58.0,
                Vpeak = 0.0, a = 2.0, b = 60.0, τw = 120.0, tref = 2.0
            ), 40; input = 700.0
        )
        population!(
            nb, :I, LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0), 40;
            input = 400.0
        )
        prob = build(nb)
        @test prob.model isa MultiModel
        @test prob.subpops.E == 1:40
        @test prob.subpops.I == 41:80
        sol = solve(prob, FixedStep(0.05))
        @test sum(firing_rate(sol, :E)) > 0          # AdEx excitatory group fires
        @test sum(firing_rate(sol, :I)) > 0          # LIF inhibitory group fires
    end
end

# `_build_projection` reads the keywords it knows by name, so a misspelling was silently dropped and
# the projection was built with that setting's default.
@testitem "project! rejects unknown keywords" tags = [:fast] begin
    nb() = (b = network(; tspan = (0.0, 20.0)); population!(b, :E, LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0), 8; input = 0.3); b)
    good = nb()
    @test project!(good, :E => :E, DeltaSynapse(); p = 0.3, weight = 0.2, delay = steps(1), seed = UInt64(1), allow_self = true) === good
    @test_throws ArgumentError project!(
        nb(), :E => :E, DeltaSynapse(); p = 0.3, weight = 0.2, delay = steps(1), seed = UInt64(1), allowself = true
    )
    @test_throws ArgumentError project!(
        nb(), :E => :E, DeltaSynapse(); p = 0.3, weight = 0.2, delay = steps(1), seed = UInt64(1), wieght = 3.0
    )
end

@testitem "project! gives each neuron the same number of inputs" tags = [:fast] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    start() = network(m, 40, 10; tspan = (0.0, 20.0))
    common = (; weight = 0.2, delay = 1.5, seed = 3)
    wire(pair; kw...) = only(build(project!(start(), pair, DeltaSynapse(); common..., kw...)).projections).conn
    inputs(c) = [count(==(p), c.post) for p in 1:50]
    EI = wire(:E => :I; indegree = 8)
    @test inputs(EI) == [fill(0, 40); fill(8, 10)] && issubset(EI.src, 1:40)
    @test EI.src == fixed_indegree(CPU(), 50, 50, 8; common..., sources = 1:40, targets = 41:50).src
    all = wire(:I => :all; indegree = 9)
    @test inputs(all) == fill(9, 50) && !any(all.src .== all.post)                     # no self-connections by default
    @test_throws "only 9 possible sources" wire(:I => :all; indegree = 10)
    @test inputs(wire(:I => :all; indegree = 25, allow_repeats = true)) == fill(25, 50)
    @test inputs(wire(:I => :all; indegree = 10, allow_self = true)) == fill(10, 50)

    # each way to choose the connections excludes the others; `nothing` stands for a keyword left out
    @test inputs(wire(:E => :I; indegree = 8, p = nothing, kernel = nothing, count = nothing)) == inputs(EI)
    @test_throws "got `indegree` and `p`" wire(:E => :I; indegree = 8, p = 0.1)
    @test_throws "got `indegree` and `kernel` and `count`" wire(:E => :I; indegree = 8, kernel = box_kernel(1.0), count = 4)
    @test_throws "got `indegree` and `connectivity`" wire(:E => :I; indegree = 8, connectivity = EI)
    @test_throws "only `indegree` can connect a pair more than once" wire(:E => :I; p = 0.1, allow_repeats = true)
    @test_throws "only `indegree` can connect a pair more than once" wire(:E => :I; connectivity = EI, allow_repeats = true)
    @test wire(:E => :I; indegree = 8, allow_repeats = nothing).src == EI.src
    @test_throws "is missing `p`" wire(:E => :I; p = nothing, indegree = nothing)
    @test_throws "is missing `seed`" project!(start(), :E => :I, DeltaSynapse(); indegree = 8, weight = 0.2, delay = 1.5)
    shown = repr(MIME("text/plain"), project!(start(), :E => :I, DeltaSynapse(); indegree = 8, common...))
    @test occursin("indegree=8", shown)
end

# A prebuilt connectome holds flat indices: made for other populations, it ran without an error and drove
# the wrong neurons.
@testitem "a prebuilt connectome must fit its projection" tags = [:fast] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    csr(edges, npre = 4, npost = npre) =
        Dewdrop.SparseCSR(Dewdrop.CPU(), [(e..., 1.0, steps(1)) for e in edges]; npre, npost)
    function wire(pair, conn)                             # :E is 1:2, :I is 3:4
        nb = network(m, 2, 2; tspan = (0.0, 10.0))
        project!(nb, pair, DeltaSynapse(); connectivity = conn)
        return only(build(nb).projections).conn
    end
    EI = csr([(1, 3), (2, 4)])
    @test wire(:E => :I, EI).post == wire(:all => :all, EI).post == wire(:E => :all, EI).post == EI.post
    @test Dewdrop.nedges(wire(:E => :I, Dewdrop._empty_csr(Dewdrop.CPU(), 4))) == 0

    @test_throws ArgumentError wire(:I => :E, EI)
    @test_throws "project!(:I => :I, …): the prebuilt `connectivity` has sources in 1:2, but population :I is 3:4" wire(:I => :I, EI)
    @test_throws "project!(:E => :E, …): the prebuilt `connectivity` has targets in 3:4, but population :E is 1:2" wire(:E => :E, EI)
    @test_throws ArgumentError wire(:E => :I, csr([(1, 3), (2, 2)]))      # one edge astray is enough
    for conn in (csr([(1, 2)], 2), csr([(1, 3)], 8), csr([(1, 3)], 2, 4), csr([(1, 2)], 4, 2))
        @test_throws DimensionMismatch wire(:E => :I, conn)
    end
    @test_throws "is 2 × 4, but this network needs 4 × 4" wire(:E => :I, csr([(1, 3)], 2, 4))
end
