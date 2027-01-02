@testsnippet Poissonsource begin
    # Generic streaming Poisson drive (src/PoissonSource.jl): `PoissonSource{S}` decorates ANY synapse model `S`
    # with a once-per-step Poisson event generator, scattering events through the SAME `scatter!` + delay-buffer
    # + `_deliver!` pipeline the network uses for real spikes; so the postsynaptic kinetics are exactly `S`'s.
    # Attachment to a postsynaptic population = the extconn's post indices fall in that population's global range.
    # The generic streaming external drive (replacing bespoke per-model drive synapses), plus the targeted
    # `drive!` builder verb.

    _lif() = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)

    if Threads.nthreads() > 1
        @testset "a drive scatters without starting tasks when the batch fills the threads" begin
            n = 32 * ceil(Int, sqrt(Threads.nthreads()))
            ext = fixed_prob(Dewdrop.CPU(), n, n, 1.0; weight = 1.0, delay = steps(1), seed = 1)
            function step_bytes(g)
                step!(g)
                return @allocated step!(g)
            end
            for projection in (
                    PoissonSource(DeltaSynapse(), ext; rate = 1000.0),
                    SpikeSourceArray(DeltaSynapse(), ext, fill(true, n, 2)),
                )
                net = DewdropNetwork(_lif(), n; input = 0.0, tspan = (0.0, 2.0), projection)
                g = Dewdrop._init(net, FixedStep(1.0), false)
                @test step_bytes(g) == 0
                @test all(==(1), g.spike_count)              # every source fires and its first spike arrives
            end
        end
    end
end

@testitem "PoissonSource: core decorator + attachment" tags = [:fast] setup = [Poissonsource] begin
    arch = Dewdrop.CPU()
    N = 4
    # one virtual Poisson source wired to ONLY neuron 1; a big delta kick → each delivered event = a spike
    extconn = Dewdrop.SparseCSR(arch, [(1, 1, 25.0, steps(1))]; npre = 1, npost = N)
    mknet(rate; seed = UInt64(1)) = DewdropNetwork(
        _lif(), N; input = 0.0, tspan = (0.0, 200.0), arch = arch,
        projections = (
            Projection(
                PoissonSource(DeltaSynapse(), extconn; rate = rate, seed = seed),
                # a signed seed is accepted (it is coerced, not dispatched on)

                Dewdrop._empty_csr(arch, N)
            ),
        )
    )
    sol = solve(mknet(300.0), FixedStep(0.1); progress = false)
    @test sol.spike_count[1] > 0                       # neuron 1 is driven → fires
    @test all(==(0), sol.spike_count[2:4])             # neurons 2-4 unwired → silent (ATTACHMENT)
    @test solve(mknet(300.0), FixedStep(0.1); progress = false).spike_count == sol.spike_count   # reproducible
    @test all(==(0), solve(mknet(0.0), FixedStep(0.1); progress = false).spike_count)            # rate 0 → silent
    @test solve(mknet(300.0; seed = UInt64(2)), FixedStep(0.1); progress = false).spike_count != sol.spike_count
end

@testitem "PoissonSource is generic over the inner synapse family" tags = [:fast] setup = [Poissonsource] begin
    arch = Dewdrop.CPU()
    extconn = Dewdrop.SparseCSR(arch, [(1, 1, 30.0, steps(1))]; npre = 1, npost = 1)   # 1 source → 1 neuron, strong
    fires(syn) = solve(
        DewdropNetwork(
            _lif(), 1; input = 0.0, tspan = (0.0, 200.0), arch = arch,
            projections = (
                Projection(
                    PoissonSource(syn, extconn; rate = 200.0, seed = UInt64(1)),
                    Dewdrop._empty_csr(arch, 1)
                ),
            )
        ),
        FixedStep(0.1); progress = false
    ).spike_count[1]
    @test fires(DeltaSynapse()) > 0                                     # delivered to V directly
    @test fires(CurrentSynapse(; τ = 5.0)) > 0                          # CUBA current
    @test fires(ConductanceSynapse(; τ = 5.0, Erev = 0.0)) > 0          # COBA conductance (Erev)
    @test fires(DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0)) > 0   # dual-exp COBA
end

# With a drive as the only input, `:itot`/`:gtot` is what its synapse holds before the step's decay, and
# `Trace(...; projection)` what is left after it.
@testitem "Trace reads the synapse that a drive wraps" setup = [Poissonsource] begin
    let
        N, nsteps, dt = 4, 200, 0.1
        ext = fixed_prob(Dewdrop.CPU(), 6, N, 0.6; weight = 0.3, delay = steps(2), seed = UInt64(5))
        before(x, τ) = x.data .* exp(dt / τ)
        a = Dewdrop._dualexp_a(1.0, 5.0)
        cases = (
            (CurrentSynapse(; τ = 5.0), (:Isyn,), :itot, r -> before(r.Isyn, 5.0)),
            (ConductanceSynapse(; τ = 5.0, Erev = 0.0), (:g,), :gtot, r -> before(r.g, 5.0)),
            (
                DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0), (:g_rise, :g_decay), :gtot,
                r -> a .* (before(r.g_decay, 5.0) .- before(r.g_rise, 1.0)),
            ),
        )
        for (syn, vars, total, held) in cases, drive in (
                    PoissonSource(syn, ext; rate = 500.0, seed = 1),
                    Dewdrop.SpikeSourceArray(syn, ext, [isodd((i * n) ÷ 3) for i in 1:6, n in 1:nsteps]),
                )
            prob = DewdropNetwork(
                _lif(), N; input = 0.0, tspan = (0.0, nsteps * dt),
                projection = Projection(drive, Dewdrop._empty_csr(Dewdrop.CPU(), N))
            )
            rec = (; total = Trace(total), (v => Trace(v; projection = 1) for v in vars)...)
            r = solve(prob, FixedStep(dt); record = rec).record
            @test maximum(r.total.data) > 0
            @test held(r) ≈ r.total.data
            b = solve(prob, FixedStep(dt); batch = 2, record = rec).record
            @test all(b[v].data[:, c, :] ≈ r[v].data for v in vars, c in 1:2)
        end
    end
end

@testitem "a source decays a unit event in the precision of the neurons" setup = [Poissonsource] begin
    ext = SparseCSR(Dewdrop.CPU(), [(1, 1, 1.0f0, steps(1))]; npre = 1, npost = 1)
    lif = convertfloat(Float32, _lif())
    decay = exp(-1.0f0 / 0.03f0)                          # rounding the time constant after division changes the decay
    for (syn, var) in ((CurrentSynapse(0.03), :Isyn), (ConductanceSynapse(0.03, 0.0), :g))
        record = (; held = Trace(var; projection = 1))
        for projection in (PoissonSource(syn, ext; rate = 1000), SpikeSourceArray(syn, ext, trues(1, 2)))
            net = DewdropNetwork(lif, 1; input = 0.0f0, tspan = (0, 2), projection)
            for batch in (nothing, 2)
                held = solve(net, FixedStep(1.0f0); batch, record, progress = false).record.held.data
                @test vec(held) ≈ repeat([0.0f0, decay]; inner = something(batch, 1)) rtol = 4eps(Float32)
            end
        end
    end
end

@testitem "drive! verb attaches a Poisson source to a population" tags = [:fast] setup = [Poissonsource] begin
    nb = network(; tspan = (0.0, 200.0))
    population!(nb, :E, _lif(), 5; input = 0.0)
    population!(nb, :I, _lif(), 5; input = 0.0)
    drive!(
        nb, :E, ConductanceSynapse(; τ = 5.0, Erev = 0.0);
        rate = 300.0, n_ext = 20, p = 0.6, weight = 2.0, delay = 1.0, seed = UInt64(1)
    )
    net = build(nb)
    @test length(net.projections) == 1                       # one drive projection appended
    sol = solve(net, FixedStep(0.1); progress = false)
    @test all(>(0), sol.spike_count[net.subpops[:E]])        # :E driven → fires
    @test all(==(0), sol.spike_count[net.subpops[:I]])       # :I untouched → silent (attachment)
    @test solve(build(nb), FixedStep(0.1); progress = false).spike_count == sol.spike_count   # reproducible
end

# One default seed for every drive gave them all the same external spikes and the same fan-out.
@testitem "drive! without a seed: each drive has its own wiring and spikes" setup = [Poissonsource] begin
    function driven(seeds...; assemble = build)           # one drive onto :E per NamedTuple of seeds
        nb = network(; tspan = (0.0, 20.0))
        population!(nb, :E, _lif(), 50)
        for s in seeds
            drive!(nb, :E, CurrentSynapse(; τ = 5.0); rate = 2000.0, n_ext = 100, p = 0.2, s...)
        end
        return assemble(nb)
    end
    frozen(nb) = materialize(freeze(nb), FixedStep(0.1))
    wiring(net) = [p.synapse.extconn.post for p in net.projections]
    function trains(net)                                  # the spike train of every source, per drive
        integ = init(net, FixedStep(0.1))
        fired = [falses(length(s.spiked), 200) for s in integ.syns]
        for n in 1:200
            step!(integ)
            foreach((f, s) -> f[:, n] .= s.spiked, fired, integ.syns)
        end
        return [collect.(eachrow(f)) for f in fired]
    end

    lone = driven((;))
    given = driven((; seed = 0x9e3779b97f4a7c15))         # the default of the first drive
    @test wiring(lone) == wiring(given) && trains(lone) == trains(given)

    @testset "$assemble" for assemble in (build, frozen)
        net = driven((;), (;), (;); assemble)
        @test wiring(net)[1] == wiring(lone)[1] && trains(net)[1] == trains(lone)[1]
        @test allunique(wiring(net))
        @test allunique(reduce(vcat, trains(net)))        # no source repeats another, in any drive

        # given seeds are used as they are, and do not shift the seeds of later drives
        mixed = driven((;), (; seed = 7), (;); assemble)
        only7 = driven((; seed = 7); assemble)
        @test wiring(mixed)[2] == wiring(only7)[1] && trains(mixed)[2] == trains(only7)[1]
        @test wiring(mixed)[3] == wiring(net)[3] && trains(mixed)[3] == trains(net)[3]

        shared = driven((; fire_seed = 3), (; fire_seed = 3); assemble)
        @test trains(shared)[1] == trains(shared)[2]      # a common-mode source...
        @test wiring(shared)[1] != wiring(shared)[2]      # ...with its own fan-out in each drive
    end
end

@testitem "PoissonSource renders cleanly (no CSR dump)" tags = [:fast] setup = [Poissonsource] begin
    arch = Dewdrop.CPU()
    extconn = Dewdrop.SparseCSR(arch, [(1, 1, 1.0, steps(1)), (2, 1, 1.0, steps(1))]; npre = 3, npost = 2)
    ps = PoissonSource(ConductanceSynapse(; τ = 5.0, Erev = 0.0), extconn; rate = 12.0)
    s = sprint(show, MIME"text/plain"(), ps)
    @test occursin("PoissonSource", s)
    @test occursin("ConductanceSynapse", s)              # the wrapped synapse is named
    @test occursin("12", s)                              # the rate
    @test occursin("n_ext", s) && occursin("3", s)       # source count from extconn.npre
    @test !occursin("SparseCSR", s)                      # NOT a raw CSR field dump
    @test occursin("PoissonSource(", sprint(show, ps))   # compact form
end

# `_synprestep!` replays column `n + 1` every step, so a pattern shorter than the run was a BoundsError
# deep in the loop rather than a shape error at init (as `TimedArray` already gives).
@testitem "SpikeSourceArray pattern length is checked at init" tags = [:fast] setup = [Poissonsource] begin
    N, next, nsteps = 6, 4, 200
    ext = Dewdrop.SparseCSR(
        Dewdrop.CPU(), [(i, j, 0.5, steps(1)) for i in 1:next for j in 1:N]; npre = next, npost = N
    )
    mk(nrows) = DewdropNetwork(
        LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0), N;
        input = 0.0, tspan = (0.0, 20.0),
        projection = Projection(
            Dewdrop.SpikeSourceArray(CurrentSynapse(; τ = 5.0), ext, rand(Bool, next, nrows)),
            Dewdrop._empty_csr(Dewdrop.CPU(), N)
        )
    )
    @test init(mk(nsteps), FixedStep(0.1)) isa Dewdrop.DewdropIntegrator
    @test_throws ArgumentError init(mk(nsteps - 1), FixedStep(0.1))
end

# `domain_seed` narrowed the seed type at one point, turning a signed seed into a MethodError on a
# public constructor; every other seeded entry point coerces rather than dispatches.
@testitem "PoissonSource accepts a signed seed" tags = [:fast] setup = [Poissonsource] begin
    ec = fixed_prob(Dewdrop.CPU(), 4, 4, 0.5; weight = 0.5, delay = steps(1), seed = UInt64(1))
    @test PoissonSource(DeltaSynapse(), ec; rate = 20.0, seed = 3) isa PoissonSource
    @test PoissonSource(DeltaSynapse(), ec; rate = 20.0, seed = 3).seed ==
        PoissonSource(DeltaSynapse(), ec; rate = 20.0, seed = UInt64(3)).seed
end

@testitem "SpikeSourceArray needs one row per source" tags = [:fast] setup = [Poissonsource] begin
    N, next, nsteps = 6, 4, 10
    ext = Dewdrop.SparseCSR(
        Dewdrop.CPU(), [(i, j, 0.5, steps(1)) for i in 1:next for j in 1:N]; npre = next, npost = N
    )
    start(rows; kw...) = init(
        DewdropNetwork(
            _lif(), N; input = 0.0, tspan = (0.0, 1.0),
            projection = Projection(
                SpikeSourceArray(CurrentSynapse(; τ = 5.0), ext, trues(rows, nsteps)), Dewdrop._empty_csr(Dewdrop.CPU(), N)
            )
        ), FixedStep(0.1); kw...
    )
    for kw in ((;), (; batch = 2))
        for rows in (1, 3, 5)                              # a single row would drive all four sources
            @test_throws "has $rows rows but `extconn` has 4 sources" start(rows; kw...)
        end
        @test start(next; kw...).n == 0
    end
end

@testitem "SpikeSourceArray refuses values that are not spikes" tags = [:fast] setup = [Poissonsource] begin
    ext = SparseCSR(Dewdrop.CPU(), [(1, 1, 0.5, steps(1))]; npre = 1, npost = 1)
    start(spikes) = init(DewdropNetwork(_lif(), 1; input = 0.0, tspan = (0.0, 3.0), projection = SpikeSourceArray(DeltaSynapse(), ext, spikes)), FixedStep(1.0))
    for spikes in ([0 1 2], trues(1, 3, 2), [0.0 0.5 1.0])
        @test_throws "Boolean `spikes`" start(spikes)
    end
    @test solve!(start([0 1 1])).spike_count == solve!(start(Bool[0 1 1])).spike_count
end

@testitem "a network shows the connections and the rule of a source" tags = [:fast] setup = [Poissonsource] begin
    nb = network(; tspan = (0.0, 3.0))
    population!(nb, :out, _lif(), 2)
    drive!(nb, :out, DeltaSynapse(); p = 1.0, rate = 10.0, n_ext = 3, plasticity = STD())
    drive!(nb, :out, DeltaSynapse(); p = 1.0, rate = 10.0, n_ext = 5)
    shown = sprint(show, MIME"text/plain"(), build(nb))
    @test occursin("6 edges", shown) && occursin("10 edges", shown) && !occursin(" 0 edges", shown)
    @test occursin("plasticity  STD", shown) && !occursin("plasticity =", shown)
end

@testitem "drive! distinguishes Poisson and replayed sources" tags = [:fast] setup = [Poissonsource] begin
    nb = network(; tspan = (0.0, 2.0))
    population!(nb, :out, _lif(), 2)
    add(; kw...) = drive!(nb, :out, DeltaSynapse(); p = 1.0, kw...)
    spikes = trues(3, 2)
    @test_throws "rate" add(; spikes, rate = 15.0)
    @test_throws "fire_seed" add(; spikes, fire_seed = 3)
    @test_throws DimensionMismatch add(; spikes, n_ext = 2)
    @test_throws "Boolean matrix" add(; spikes = trues(3))
    @test_throws "n_ext" add(; rate = 15.0)
    @test_throws "rate" add(; n_ext = 3)
    @test_throws r"STD.*connection rule.*plasticity" drive!(nb, :out, DeltaSynapse(), STD(); spikes)
    @test_throws r"FixedIndegree for `plasticity`.*fourth argument" add(; spikes, plasticity = FixedIndegree(1))
    @test_throws r"FixedIndegree for `plasticity`.*fourth argument" drive!(nb, :out, DeltaSynapse(); spikes, plasticity = FixedIndegree(1))
    @test_throws r"FixedIndegree for `plasticity`" project!(nb, :out => :out, DeltaSynapse(), FixedIndegree(1); weight = 1.0, delay = 1.0, seed = 1, plasticity = FixedIndegree(1))
    @test_throws r"needs connections.*`p`" drive!(nb, :out, DeltaSynapse(); spikes)
    @test isempty(build(nb).projections)
    add(; spikes, plasticity = STD(), weight = 10.0, delay = steps(1))
    net = materialize(freeze(nb), FixedStep(1.0))
    @test net.projlabels == (:replay => :out,)
    @test solve(net, FixedStep(1.0)).spike_count == [1, 1]
end

@testitem "each member learns on its own external connections" setup = [Poissonsource] begin
    alg = FixedStep(1.0)
    ext = SparseCSR(CPU(), [(1, 2, 8.0, steps(1))]; npre = 1, npost = 3)
    rule = STDP(; Aplus = 2.0, Aminus = 1.5, τplus = 10.0, τminus = 8.0, wmin = 0.0, wmax = 30.0)
    source = PoissonSource(DeltaSynapse(), ext; rate = 300, seed = 1)
    net(projection, input = 0.0) = DewdropNetwork(_lif(), 3; input, tspan = (0.0, 200.0), projection)
    none = Dewdrop._empty_csr(CPU(), 3)
    learned = PoissonSource(DeltaSynapse(), ext; rate = 300, seed = 1, plasticity = rule)
    nets = [net(learned, i) for i in (0.0, 0.3)]
    recorded = (; pre = Probe(g -> g.syns[1].spiked; n = 1))
    spikes = solve(net(source), alg; record = recorded).record.pre.data
    g = init(first(nets), alg)
    step!(g)
    @test @allocated(step!(g)) == 0
    solve!(g)
    @test g.syns[1].weight != ext.weight
    for projection in (Projection(source, none; plasticity = rule), SpikeSourceArray(DeltaSynapse(), ext, Bool.(spikes); plasticity = rule))
        other = init(net(projection), alg)
        solve!(other)
        @test other.spike_count == g.spike_count
        @test other.syns[1].weight == g.syns[1].weight
        @test other.syns[1].x_pre == g.syns[1].x_pre
    end
    @test_throws "twice" net(Projection(learned, none; plasticity = STD()))
    @test_throws r"FixedProbability.*plasticity.*STDP" net(Projection(source, none; plasticity = FixedProbability(0.5)))
    @test_throws "Differentiable" init(first(nets), alg; backend = Differentiable())
    @test_throws "scatter = :edge" init(first(nets), alg; scatter = :compacted)
    @test_throws r"STDP.*batch = B.*:block" init(first(nets), alg; batch = 2)
    for mode in (:shared, :fused)
        @test_throws r"STDP.*:shared.*:fused.*:multirun" solve(batch(nets), alg; mode)
    end
    counts = [solve(n, alg).spike_count for n in nets]
    for mode in (:auto, :block, :multirun)
        b = solve(batch(nets), alg; mode)
        @test [b[1], b[2]] == counts
    end
end

@testitem "the units of STDP on a source follow its synapse" tags = [:fast] begin
    using Unitful

    m = LIF(; τ = 10.0, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1.0, tref = 0.0)
    rule = STDP(; Aplus = 100u"pS", Aminus = 0.2u"nS", τplus = 20u"ms", τminus = 10u"ms", wmin = 0u"nS", wmax = 1u"nS")
    nb = network(; tspan = (0u"ms", 2u"ms"))
    population!(nb, :out, m, 1)
    drive!(
        nb, :out, ConductanceSynapse(; τ = 5u"ms", Erev = 50u"mV"); p = 1.0,
        rate = 1u"kHz", n_ext = 2, weight = 0.5u"nS", delay = 1u"ms", plasticity = rule
    )
    g = init(build(nb), FixedStep(1u"ms"))
    solve!(g)
    @test g.syns[1].weight ≈ fill(0.5 + 0.1 * exp(-1 / 20), 2)
    ext = only(build(nb).projections).synapse.extconn
    bad = STDP(; Aplus = 1u"pA", Aminus = 1u"pA", τplus = 20, τminus = 20)
    projection = SpikeSourceArray(ConductanceSynapse(; τ = 5, Erev = 0), ext, trues(2, 2); plasticity = bad)
    @test_throws "a STDP gives them in pA" DewdropNetwork(m, 1; input = 0, tspan = (0, 2), projection)
end
