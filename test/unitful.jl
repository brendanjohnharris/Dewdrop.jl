# The Unitful boundary extension. Physical-unit inputs are converted + stripped to Dewdrop's
# coherent canonical float system (ms, mV, nS, pA, pF, GΩ, kHz) at construction, so the engine
# state stays plain isbits floats (the GPU requirement) while the API accepts real units.
@testitem "Unitful boundary extension" begin
    using Unitful

    @testset "neuron + synapse construction strips to canonical floats" begin
        mu = LIF(; τ = 20u"ms", EL = -60u"mV", Vθ = -50u"mV", Vr = -60u"mV", R = 0.1u"GΩ", tref = 5u"ms")
        mb = LIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 5.0)
        @test mu isa LIF{Float64}
        @test (mu.τ, mu.EL, mu.Vθ, mu.Vr, mu.R, mu.tref) == (mb.τ, mb.EL, mb.Vθ, mb.Vr, mb.R, mb.tref)
        # unit CONVERSION, not just stripping: seconds → ms, MΩ → GΩ
        m2 = LIF(; τ = 0.02u"s", EL = -60u"mV", Vθ = -50u"mV", Vr = -60u"mV", R = 100u"MΩ", tref = 5u"ms")
        @test m2.τ ≈ 20.0 && m2.R ≈ 0.1
        # synapses
        su = ConductanceSynapse(; τ = 5u"ms", Erev = 0u"mV")
        @test su isa ConductanceSynapse{Float64} && su.τ == 5.0 && su.Erev == 0.0
        @test CurrentSynapse(; τ = 5u"ms").τ == 5.0
    end

    @testset "wrong dimension is rejected at the boundary" begin
        @test_throws Exception LIF(; τ = 20u"mV", EL = -60u"mV", Vθ = -50u"mV", Vr = -60u"mV", R = 0.1u"GΩ", tref = 5u"ms")
        @test_throws Exception ConductanceSynapse(; τ = 5u"ms", Erev = 0u"ms")
        @test_throws Exception PoissonDrive(; rate = 20u"mV", weight = 0.1u"mV", seed = 1)
    end

    @testset "drive / step / network / weights" begin
        # the per-ms-vs-Hz units trap is now impossible: the rate carries its unit and converts
        d1 = PoissonDrive(; rate = 20u"kHz", weight = 0.1u"mV", seed = 1)
        d2 = PoissonDrive(; rate = 20000u"Hz", weight = 0.1u"mV", seed = 1)
        @test d1.rate ≈ 20.0 && d2.rate ≈ 20.0 && d1.weight == 0.1
        @test FixedStep(0.1u"ms").dt == 0.1
        m = LIF(; τ = 20u"ms", EL = 0u"mV", Vθ = 20u"mV", Vr = 10u"mV", R = 1u"GΩ", tref = 2u"ms")
        prob = DewdropNetwork(m, 10; input = 0.5u"pA", tspan = (0u"ms", 50u"ms"))
        @test prob.tspan == (0.0, 50.0) && prob.input == 0.5
        # a ConstantCurrent in `stimuli =` converts like `input =`: 0.5 pA + 700 fA = 1.2 pA
        V(input, stimuli) = solve(DewdropNetwork(m, 3; input, stimuli, tspan = (0u"ms", 50u"ms")), FixedStep(0.1)).state.state.V
        for I in (700u"fA", fill(700u"fA", 3))
            @test V(0.5u"pA", ConstantCurrent(I)) ≈ V(1.2, nothing)
        end
        # connectivity weights stripped by their OWN dimension (delta→mV, COBA→nS, CUBA→pA)
        @test all(≈(0.1), fixed_prob(Dewdrop.CPU(), 10, 10, 0.5; weight = 0.1u"mV", delay = steps(1), seed = UInt64(1)).weight)
        @test all(≈(6.0), fixed_prob(Dewdrop.CPU(), 10, 10, 0.5; weight = 6u"nS", delay = steps(1), seed = UInt64(1)).weight)
    end

    @testset "synaptic delays convert to ms" begin
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
        nb() = population!(network(; tspan = (0.0, 10.0)), :E, m, 10; positions = line_positions(10))
        projected(; kw...) =
            only(build(project!(nb(), :E => :E, DeltaSynapse(); weight = 1.0, seed = 0x01, kw...)).projections).conn.delay
        driven(; kw...) =
            only(build(drive!(nb(), :E, DeltaSynapse(); rate = 10.0, n_ext = 10, p = 0.5, kw...)).projections).synapse.extconn.delay
        kernel = exponential_kernel(3.0)
        for rule in ((; p = 0.5), (; kernel), (; kernel, count = 20))
            plain = projected(; rule..., delay = 1.5)
            @test all(==(1.5), plain) && !isempty(plain)
            @test projected(; rule..., delay = 1.5u"ms") == projected(; rule..., delay = 1500u"μs") == plain
            @test projected(; rule..., delay = pre -> pre * 100u"μs") ≈ projected(; rule..., delay = pre -> pre * 0.1)
        end
        @test driven(; delay = 1500u"μs") == driven(; delay = 1.5)
        edge(delay) = SparseCSR(Dewdrop.CPU(), [(1, 2, 1.0, delay)]; npre = 2, npost = 2).delay
        @test edge(1.5u"ms") == edge(1500u"μs") == edge(1.5) == [1.5] && edge(2u"ms") == edge(2) == [2.0]
        @test_throws Unitful.DimensionError edge(1.5u"mV")
        @test_throws Unitful.DimensionError projected(; p = 0.5, delay = 1.5u"mV")
    end

    @testset "convertfloat keeps units" begin
        @test convertfloat(Float32, 1.5u"ms") === 1.5f0u"ms"
        @test convertfloat(Float32, 2u"ms") === 2u"ms"
        nb = network(; tspan = (0.0, 20.0))
        population!(nb, :E, LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0), 4; input = 25.0u"pA")
        project!(nb, :E => :E, DeltaSynapse(); p = 0.5, weight = 0.5u"mV", delay = 1.5u"ms", seed = 1)
        counts = solve(build(nb), FixedStep(0.1); progress = false).spike_count
        for net in (build(convertfloat(Float32, nb)), convertfloat(Float32, freeze(nb)))
            sol = solve(net, FixedStep(0.1); progress = false)
            @test eltype(sol.state.state.V) === Float32 && sol.spike_count == counts
        end
    end

    @testset "end-to-end: unitful network == bare-canonical network" begin
        function buildnet(unitful)
            m = unitful ? LIF(; τ = 20u"ms", EL = 0u"mV", Vθ = 20u"mV", Vr = 10u"mV", R = 1u"GΩ", tref = 2u"ms") :
                LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
            nb = network(m, 80, 20; arch = Dewdrop.CPU(), tspan = unitful ? (0u"ms", 200u"ms") : (0.0, 200.0))
            project!(nb, :E, DeltaSynapse(); p = 0.1, weight = unitful ? 0.5u"mV" : 0.5, delay = steps(1), seed = UInt64(1))
            drive!(nb, PoissonDrive(; rate = unitful ? 0.3u"kHz" : 0.3, weight = unitful ? 0.5u"mV" : 0.5, seed = UInt64(2)))
            return build(nb)
        end
        su = solve(buildnet(true), FixedStep(0.1u"ms"); record = (spikes = Spikes(),))
        sb = solve(buildnet(false), FixedStep(0.1); record = (spikes = Spikes(),))
        @test su.spike_count == sb.spike_count
    end

    @testset "dimensional-soundness GUARANTEE (engine code run on units)" begin
        # _coba_step IS the voltage-coupled core dynamics. Running the ACTUAL engine function on
        # canonical-unit Quantities certifies (a) it is dimensionally consistent (no DimensionError)
        # and yields a VOLTAGE, and (b) the canonical system is coherent: the stripped-float result,
        # re-attached as mV, equals the units-typed result. A dimensional bug (e.g. a dropped R)
        # would throw here; a scale/coherence error would fail the ≈.
        Vu = Dewdrop._coba_step(-55u"mV", -60u"mV", 0.1u"GΩ", 20u"ms", 6u"nS", 100u"pA", 0.1u"ms")
        @test dimension(Vu) == dimension(u"mV")
        Vs = Dewdrop._coba_step(-55.0, -60.0, 0.1, 20.0, 6.0, 100.0, 0.1)
        @test ustrip(u"mV", Vu) ≈ Vs
        # the pure LIF asymptote EL + R·I is coherent in the same system
        @test ustrip(u"mV", -60u"mV" + 0.1u"GΩ" * 100u"pA") ≈ -60.0 + 0.1 * 100.0
    end
end

# Every input in four ways. A quantity in Dewdrop's own unit gives the bits of the plain number, one in another unit
# gives the same run up to rounding, and a wrong dimension is refused before the run, or by the first step that calls a
# function of time. An input that takes units belongs in this table.
@testmodule UnitInputs begin
    using Dewdrop, Unitful

    const N, ALG = 12, FixedStep(0.1)
    const LIFS = (; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)
    lif(; kw...) = LIF(; LIFS..., kw...)
    drawn(net; kw...) = (s = solve(net, ALG; record = (V = Trace(:V),), progress = false, kw...); (s.record.V.data, s.spike_count))
    # `input` is above threshold, so that the neurons fire
    run(model = lif(); input = 260.0, tspan = (0.0, 60.0), solver = (;), kw...) =
        drawn(DewdropNetwork(model, N; input, tspan, kw...); solver...)
    stimulus(s) = run(; input = 190.0, stimuli = s)
    wire(; weight = 0.5, delay = 1.5) = fixed_prob(CPU(), N, N, 0.4; weight, delay, seed = 1)
    # different inputs, or the neurons fire together and a spike arrives while its target is refractory
    through(synapse, conn; kw...) = run(; input = collect(range(220.0, 290.0, N)), projection = Projection(synapse, conn; kw...))
    edges(w, d) = SparseCSR(CPU(), [(1, 2, w, d), (3, 2, w, d)]; npre = N, npost = N)
    # a rule that changes weights which matter
    stdp(; A = 0.2, τ = 20.0, w = 4.0) = through(
        DeltaSynapse(), wire(); plasticity = STDP(; Aplus = A, Aminus = A, τplus = τ, τminus = τ, wmin = zero(w), wmax = w)
    )
    function builder(f; positions = nothing, kw...)
        nb = network(; tspan = (0.0, 60.0))
        population!(nb, :E, lif(), N; input = 190.0, positions)
        f(nb)
        return drawn(build(nb))
    end
    sheet(positions, kernel; period = nothing) = builder(; positions) do nb
        project!(nb, :E => :E, DeltaSynapse(); kernel, period, weight = 1.5, delay = 1.5, seed = 2)
        drive!(nb, PoissonDrive(; rate = 1.0, weight = 1.0, seed = 3))
    end
    poisson(rate) = builder(nb -> drive!(nb, :E, CurrentSynapse(; τ = 5.0); rate, n_ext = 40, p = 0.5, weight = 30.0))
    synaptic(s, stimulus) = builder(nb -> drive!(nb, :E, s, stimulus))
    members(sweep; kw...) = solve(batch(DewdropNetwork(lif(), N; input = 260.0, tspan = (0.0, 60.0)); sweep...), ALG; kw...).spike_counts
    adex(; C = 281.0, gL = 30.0, EL = -70.6, ΔT = 2.0, a = 4.0, b = 80.5, τw = 144.0) =
        AdEx(; C, gL, EL, VT = -50.4, ΔT, Vr = -70.6, Vpeak = 20.0, a, b, τw, tref = 2.0)
    adapt(; a = 0.5, b = 10.0, τw = 100.0) = AdaptLIF(; LIFS..., a, b, τw)

    @neuron Plain begin
        @parameters   τ = 20.0 EL = -70.0 Vθ = -50.0 R = 0.1 tref
        @state        V refrac
        @asymptote    EL + R * I
        @resistance   R
        @timeconstant τ
        @threshold    V ≥ Vθ
        @reset        EL + 10
        @refractory   tref
    end
    @neuron WithUnits begin
        @parameters   τ = 20.0u"ms" EL = -0.07u"V" Vθ = EL + 20.0u"mV" R = 100.0u"MΩ" tref
        @state        V refrac
        @asymptote    EL + R * I
        @resistance   R
        @timeconstant τ
        @threshold    V ≥ Vθ
        @reset        EL + 10
        @refractory   tref
    end

    # name, run with a value, the plain value, the same with its unit, in other units, and of a wrong dimension
    const TABLE = [
        ("τ of a LIF", x -> run(lif(; τ = x)), 20.0, 20.0u"ms", (20_000.0u"μs", 1 // 50 * u"s"), 20.0u"mV"),
        ("EL", x -> run(lif(; EL = x)), -70.0, -70.0u"mV", (-0.07u"V",), -70.0u"pA"),
        ("R", x -> run(lif(; R = x)), 0.1, 0.1u"GΩ", (100.0u"MΩ",), 0.1u"nS"),
        ("tref", x -> run(lif(; tref = x)), 2.0, 2.0u"ms", (2000u"μs",), 2.0u"Hz"),
        ("C of an AdEx", x -> run(adex(; C = x); input = 900.0), 281.0, 281.0u"pF", (0.281u"nF",), 281.0u"pA"),
        ("gL of an AdEx", x -> run(adex(; gL = x); input = 900.0), 30.0, 30.0u"nS", (0.03u"μS",), 30.0u"mV"),
        ("b of an AdEx", x -> run(adex(; b = x); input = 900.0), 80.5, 80.5u"pA", (0.0805u"nA",), 80.5u"nS"),
        ("a of an AdaptLIF", x -> run(adapt(; a = x)), 0.5, 0.5u"nS", (500.0u"pS",), 0.5u"pA"),
        ("ΔgK of an FNSNeuron", x -> run(FNSNeuron(; ΔgK = x); input = 0.6), 0.01, 0.01u"nS", (10.0u"pS",), 0.01u"pA"),
        ("a parameter of @neuron", x -> run(Plain(; τ = x, tref = 2.0)), 20.0, 20.0u"ms", (20_000.0u"μs",), nothing),
        ("one whose default has a unit", x -> run(WithUnits(; τ = x, tref = 2.0)), 20.0, 20.0u"ms", (20_000.0u"μs",), 20.0u"mV"),
        ("one value per neuron", x -> run(Heterogeneous(lif(); Vθ = x)), collect(range(-52.0, -49.0, N)), collect(range(-52.0, -49.0, N)) .* u"mV", (collect(range(-52.0, -49.0, N)) ./ 1000 .* u"V",), fill(1.0u"ms", N)),
        ("one value per neuron of @neuron", x -> run(Heterogeneous(WithUnits(; tref = 2.0); R = x)), fill(0.11, N), fill(0.11u"GΩ", N), (fill(110.0u"MΩ", N),), fill(1.0u"ms", N)),
        ("a constant input", x -> run(; input = x), 260.0, 260.0u"pA", (0.26u"nA",), 260.0u"mV"),
        ("inputs per neuron", x -> run(; input = x), collect(250.0 .+ (1:N)), collect(250.0 .+ (1:N)) .* u"pA", (collect(250.0 .+ (1:N)) ./ 1000 .* u"nA",), fill(1.0u"mV", N)),
        ("tspan", x -> run(; tspan = (zero(x), x)), 60.0, 60.0u"ms", (0.06u"s",), 60.0u"mV"),
        ("dt", x -> solve(DewdropNetwork(lif(), N; input = 260.0, tspan = (0.0, 60.0)), FixedStep(x)).state.state.V, 0.1, 0.1u"ms", (100.0u"μs",), 0.1u"mV"),
        ("v0, one value", x -> run(; solver = (; v0 = x)), -65.0, -65.0u"mV", (-0.065u"V",), -65.0u"ms"),
        ("v0, an interval", x -> run(; solver = (; v0 = x)), (-65.0, -55.0), (-65.0u"mV", -55.0u"mV"), ((-0.065u"V", -55.0u"mV"),), (1.0u"ms", 2.0u"ms")),
        ("v0, one value per neuron", x -> run(; solver = (; v0 = x)), collect(range(-69.0, -51.0, N)), collect(range(-69.0, -51.0, N)) .* u"mV", (), fill(1.0u"ms", N)),

        ("ConstantCurrent", x -> stimulus(ConstantCurrent(x)), 70.0, 70.0u"pA", (0.07u"nA",), 70.0u"mV"),
        ("rate of a PoissonDrive", x -> stimulus(PoissonDrive(; rate = x, weight = 1.0, seed = 1)), 1.5, 1.5u"kHz", (1500.0u"Hz", 1.5u"ms^-1"), 1.5u"ms"),
        ("weight of a PoissonDrive", x -> stimulus(PoissonDrive(; rate = 1.5, weight = x, seed = 1)), 1.0, 1.0u"mV", (1000.0u"μV",), 1.0u"pA"),
        ("rate of an InhomogeneousPoisson", x -> stimulus(InhomogeneousPoisson(x; weight = 1.0, seed = 1)), 1.5, 1.5u"kHz", (1500.0u"Hz",), 1.5u"mV"),
        ("its rates per neuron and step", x -> stimulus(InhomogeneousPoisson(x; weight = 1.0, seed = 1)), fill(1.5, N, 600), fill(1.5u"kHz", N, 600), (fill(1500.0u"Hz", N, 600),), fill(1.5u"mV", N, 600)),
        ("its rate as a function", x -> stimulus(InhomogeneousPoisson(t -> t > 20 ? x : zero(x); weight = 1.0, seed = 1)), 1.5, 1.5u"kHz", (1500.0u"Hz",), 1.5u"mV"),
        ("its weight", x -> stimulus(InhomogeneousPoisson(1.5; weight = x, seed = 1)), 1.0, 1.0u"mV", (1000.0u"μV",), 1.0u"nS"),
        ("WhiteNoise", x -> stimulus(WhiteNoise(x; seed = 1)), 2.0, 2.0u"mV/ms^(1//2)", (2.0e-3u"V/ms^(1//2)",), 2.0u"mV"),
        ("FunctionalCurrent", x -> stimulus(FunctionalCurrent(t -> t > 20 ? x : zero(x))), 70.0, 70.0u"pA", (0.07u"nA",), 70.0u"mV"),
        ("FunctionalCurrent per neuron", x -> stimulus(FunctionalCurrent((i, t) -> i * x)), 7.0, 7.0u"pA", (0.007u"nA",), 7.0u"mV"),
        ("FunctionalKick", x -> stimulus(FunctionalKick(t -> x)), 0.2, 0.2u"mV", (200.0u"μV",), 0.2u"pA"),
        ("FunctionalConductance", x -> stimulus(FunctionalConductance(t -> x; Erev = 0.0)), 1.0, 1.0u"nS", (1000.0u"pS",), 1.0u"pA"),
        ("its reversal potential", x -> stimulus(FunctionalConductance(t -> 1.0; Erev = x)), 10.0, 10.0u"mV", (0.01u"V",), 10.0u"pA"),
        ("a table of currents", x -> stimulus(TimedArray(x)), fill(70.0, 600), fill(70.0u"pA", 600), (fill(0.07u"nA", 600),), fill(70.0u"mV", 600)),
        ("a table of kicks", x -> stimulus(TimedArray(x; as = :kick)), fill(0.2, N, 600), fill(0.2u"mV", N, 600), (fill(200.0u"μV", N, 600),), fill(0.2u"pA", N, 600)),
        ("amplitude of a step", x -> stimulus(step_input(; amplitude = x, t0 = 20.0)), 70.0, 70.0u"pA", (0.07u"nA",), 70.0u"mV"),
        ("time of a step", x -> stimulus(step_input(; amplitude = 70.0, t0 = x)), 20.0, 20.0u"ms", (0.02u"s",), 20.0u"pA"),
        ("end of a ramp", x -> stimulus(ramp(; t1 = x, to = 90.0)), 40.0, 40.0u"ms", (0.04u"s",), 40.0u"pA"),
        ("height of a ramp", x -> stimulus(ramp(; t1 = 40.0, to = x)), 90.0, 90.0u"pA", (0.09u"nA",), 90.0u"mV"),
        ("frequency of a sinusoid", x -> stimulus(sinusoid(; amplitude = 90.0, freq = x)), 0.02, 0.02u"kHz", (20.0u"Hz",), 0.02u"ms"),
        ("phase of a sinusoid", x -> stimulus(sinusoid(; amplitude = 90.0, freq = 0.02, phase = x)), π / 2, (π / 2)u"rad", (90.0u"°",), 1.0u"ms"),
        ("period of pulses", x -> stimulus(pulses(; amplitude = 90.0, period = x, width = 10.0)), 25.0, 25.0u"ms", (0.025u"s",), 25.0u"mV"),

        ("τ of a CurrentSynapse", x -> through(CurrentSynapse(; τ = x), wire(; weight = 50.0)), 5.0, 5.0u"ms", (5000.0u"μs",), 5.0u"mV"),
        ("weight of a CurrentSynapse", x -> through(CurrentSynapse(; τ = 5.0), wire(; weight = x)), 50.0, 50.0u"pA", (0.05u"nA",), 50.0u"nS"),
        ("weight of a DeltaSynapse", x -> through(DeltaSynapse(), wire(; weight = x)), 0.5, 0.5u"mV", (500.0u"μV",), 0.5u"pA"),
        ("weight of a ConductanceSynapse", x -> through(ConductanceSynapse(; τ = 5.0, Erev = 0.0), wire(; weight = x)), 1.0, 1.0u"nS", (1000.0u"pS",), 1.0u"mV"),
        ("Erev of a ConductanceSynapse", x -> through(ConductanceSynapse(; τ = 5.0, Erev = x), wire()), 10.0, 10.0u"mV", (0.01u"V",), 10.0u"pA"),
        ("weight of a DualExpSynapse", x -> through(DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0), wire(; weight = x)), 1.0, 1.0u"nS", (1000.0u"pS",), 1.0u"pA"),
        ("τr of a FrozenDualExpSynapse", x -> through(FrozenDualExpSynapse(; τr = x, τd = 5.0, Erev = 0.0), wire()), 1.0, 1.0u"ms", (1000.0u"μs",), 1.0u"pA"),
        ("weight by source", x -> through(DeltaSynapse(), wire(; weight = pre -> pre * x)), 0.1, 0.1u"mV", (100.0u"μV",), 0.1u"nS"),
        ("delay", x -> through(DeltaSynapse(), wire(; delay = x)), 1.5, 1.5u"ms", (1500.0u"μs",), 1.5u"mV"),
        ("weight of an edge", x -> through(DeltaSynapse(), edges(x, 1.5)), 2.0, 2.0u"mV", (2000.0u"μV",), 2.0u"pA"),
        ("delay of an edge", x -> through(DeltaSynapse(), edges(2.0, x)), 1.5, 1.5u"ms", (1500.0u"μs",), 1.5u"mV"),
        ("amplitudes and limits of STDP", x -> stdp(; A = 0.2x, w = 4x), 1.0, 1.0u"mV", (1000.0u"μV",), 1.0u"pA"),
        ("time constants of STDP", x -> stdp(; τ = x), 20.0, 20.0u"ms", (0.02u"s",), 20.0u"mV"),
        ("τD of STD", x -> through(DeltaSynapse(), wire(); plasticity = STD(; U = 0.5, τD = x)), 100.0, 100.0u"ms", (0.1u"s",), 100.0u"mV"),
        ("U of STD", x -> through(DeltaSynapse(), wire(); plasticity = STD(; U = x, τD = 100.0)), 0.5, 0.5 * Unitful.NoUnits, (50.0u"percent",), 0.5u"ms"),

        ("rate of virtual sources (Hz)", poisson, 40.0, 40.0u"Hz", (0.04u"kHz",), 40.0u"mV"),
        ("a Poisson input through a current", x -> synaptic(CurrentSynapse(; τ = 5.0), PoissonDrive(; rate = 1.0, weight = x)), 30.0, 30.0u"pA", (0.03u"nA",), 30.0u"mV"),
        ("through a conductance", x -> synaptic(ConductanceSynapse(; τ = 5.0, Erev = 0.0), InhomogeneousPoisson(1.0; weight = x)), 0.5, 0.5u"nS", (500.0u"pS",), 0.5u"mV"),
        ("a function through a current", x -> synaptic(CurrentSynapse(; τ = 5.0), FunctionalKick(t -> x)), 2.0, 2.0u"pA", (0.002u"nA",), 2.0u"mV"),
        ("a table through a jump", x -> synaptic(DeltaSynapse(), TimedArray(x; as = :kick)), fill(0.2, 600), fill(0.2u"mV", 600), (fill(200.0u"μV", 600),), fill(0.2u"pA", 600)),

        ("spacing of neurons", x -> sheet(line_positions(N; spacing = x), exponential_kernel(30.0)), 10.0, 10.0u"μm", (0.01u"mm",), 10.0u"ms"),
        ("width of a kernel", x -> sheet(line_positions(N; spacing = 10.0), gaussian_kernel(x)), 30.0, 30.0u"μm", (0.03u"mm",), 30.0u"ms"),
        ("radius of a kernel", x -> sheet(ring_positions(N; radius = 50.0), box_kernel(x)), 60.0, 60.0u"μm", (0.06u"mm",), 60.0u"ms"),
        ("positions", x -> sheet([(i * x, 2i * x) for i in 1:N], gaussian_kernel(30.0)), 7.0, 7.0u"μm", (0.007u"mm",), 7.0u"ms"),
        ("size of a box", x -> sheet(random_positions(N, (x, x); seed = 4), gaussian_kernel(30.0)), 90.0, 90.0u"μm", (0.09u"mm",), 90.0u"ms"),
        ("a periodic box", x -> sheet(grid_positions(4, 3; spacing = 10.0), gaussian_kernel(15.0); period = (x, x)), 40.0, 40.0u"μm", (0.04u"mm",), 40.0u"ms"),

        ("a sweep over τ", x -> members((; τ = x)), [15.0, 20.0], [15.0u"ms", 20.0u"ms"], ([0.015u"s", 0.02u"s"],), [1.0u"mV", 2.0u"mV"]),
        ("a sweep over the input", x -> members((; input = x)), [250.0, 270.0], [250.0u"pA", 270.0u"pA"], ([0.25u"nA", 0.27u"nA"],), [1.0u"mV", 2.0u"mV"]),
        ("v0 of a batch", x -> members((; τ = [15.0, 20.0]); v0 = x), (-65.0, -55.0), (-65.0u"mV", -55.0u"mV"), (), (1.0u"ms", 2.0u"ms")),
    ]
end

@testitem "every input takes units" setup = [UnitInputs] begin
    using Unitful
    near(a::AbstractArray{<:AbstractFloat}, b) = isapprox(a, b; rtol = 1.0e-9)
    near(a::AbstractArray{<:Integer}, b) = a == b
    near(a, b) = all(splat(near), zip(a, b))
    for (name, f, plain, own, others, wrong) in UnitInputs.TABLE
        @testset "$name" begin
            expected = f(plain)
            @test !isequal(f(1.3 .* plain), expected)                    # the value matters
            @test isequal(f(own), expected)
            @test all(x -> near(f(x), expected), others)
            wrong === nothing || @test_throws Union{Unitful.DimensionError, ArgumentError} f(wrong)
        end
    end
end

# The value of a function is stripped inside the step, so every path that evaluates one has to do it.
@testitem "a function of time may return units on every path" setup = [UnitInputs] begin
    using Unitful, Adapt, JLArrays, LoopVectorization
    (; N, ALG, lif) = UnitInputs
    at(x, t) = ifelse(t > 20, x, zero(x))
    function net(::Type{T}, q) where {T}                     # `q(x, u)` is `x`, or `x` with the unit `u`
        pA, mV, nS, kHz = (T(70), u"pA"), (T(0.1), u"mV"), (T(0.5), u"nS"), (T(1), u"kHz")
        stimuli = let pA = q(pA...), mV = q(mV...), nS = q(nS...), kHz = q(kHz...)
            (
                FunctionalCurrent(t -> at(pA, t)), FunctionalKick((i, t) -> i * mV), FunctionalConductance(t -> at(nS, t); Erev = q(0, u"mV")),
                InhomogeneousPoisson(t -> at(kHz, t); weight = mV, seed = 5),
            )
        end
        through = let pA = q(pA...)
            SynapticInput(CurrentSynapse(; τ = T(5)), FunctionalKick(t -> at(pA, t) / 10), 2:5)
        end
        return DewdropNetwork(convertfloat(T, lif()), N; input = T(150), tspan = (T(0), T(60)), stimuli, projection = through)
    end
    plain, units = (x, u) -> x, (x, u) -> x * u
    result(s) = (Array(s.record.V.data), Array(s.spike_count))
    go(n; kw...) = result(solve(n, ALG; record = (V = Trace(:V),), progress = false, kw...))
    for T in (Float64, Float32)
        a, b = net(T, plain), net(T, units)
        for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 2))
            @test eltype(first(go(b; kw...))) === T
            @test isequal(go(b; kw...), go(a; kw...))
        end
        @test sum(last(go(a; backend = Serial()))) > 0
        device(n) = (ig = adapt(JLArray, init(n, ALG; record = (V = Trace(:V),), scatter = :edge)); solve!(ig); result(DewdropSolution(ig)))
        @test isequal(device(b), device(a))
        runs(n) = solve(batch([n, n]), ALG; mode = :multirun).spike_counts
        @test runs(b) == runs(a)
    end
    turbo(q) = go(DewdropNetwork(lif(), N; input = 190.0, tspan = (0.0, 60.0), stimuli = FunctionalCurrent(t -> at(q(70.0, u"pA"), t))); backend = Turbo())
    @test isequal(turbo(units), turbo(plain))
end

@testitem "the signature of a function decides whether its time has a unit" setup = [UnitInputs] begin
    using Unitful, Adapt, JLArrays
    (; N, ALG, lif, run, stimulus) = UnitInputs
    s, ms, pA, mV = u"s", u"ms", u"pA", u"mV"
    current(t::Unitful.Time) = t > 0.02s ? 70.0pA : 0.0pA
    plain = stimulus(FunctionalCurrent(t -> t > 20 ? 70.0 : 0.0))
    @test isequal(stimulus(FunctionalCurrent(current)), plain)
    @test isequal(stimulus(FunctionalCurrent((t::Unitful.Time) -> t > 20ms ? 70.0 : 0.0)), plain)        # the value may be plain
    @test isequal(stimulus(FunctionalCurrent((i, t::Unitful.Time) -> i * current(t) / 10)), stimulus(FunctionalCurrent((i, t) -> i * (t > 20 ? 70.0 : 0.0) / 10)))
    @test isequal(stimulus(FunctionalCurrent(ustrip ∘ current)), plain)                                  # by the inner function
    @test isequal(stimulus(FunctionalKick((t::Unitful.Time) -> 0.01mV * t / 1ms)), stimulus(FunctionalKick(t -> 0.01 * t)))
    conductance(f) = stimulus(FunctionalConductance(f; Erev = 0.0))
    @test isequal(conductance((t::Unitful.Time) -> 1.0u"nS" * exp(-t / 20ms)), conductance(t -> exp(-t / 20.0)))
    rate(f) = stimulus(InhomogeneousPoisson(f; weight = 1.0, seed = 1))
    @test isequal(rate((t::Unitful.Time) -> t < 30ms ? 1.5u"kHz" : 0.0u"Hz"), rate(t -> t < 30 ? 1.5 : 0.0))
    # a plain number comes first where a function takes both
    both(t::Real) = 70.0
    both(t::Unitful.Time) = error("not this method")
    @test isequal(stimulus(FunctionalCurrent(both)), stimulus(FunctionalCurrent(t -> 70.0)))

    # a callable struct that holds data, in another number type, per member of a batch, and in a device kernel
    struct Table{A}
        x::A
    end
    Adapt.@adapt_structure Table
    (f::Table)(i, t::Unitful.Time, b) = b * (t > 20ms ? f.x[i] : zero(eltype(f.x))) * u"pA"
    values = collect(40.0 .+ (1:N))
    net(stimuli) = DewdropNetwork(lif(), N; input = 190.0, tspan = (0.0, 60.0), stimuli)
    own, same = net(FunctionalCurrent(Table(values))), net(FunctionalCurrent((i, t, b) -> b * (t > 20 ? values[i] : 0.0)))
    volts(n; kw...) = solve(n, ALG; progress = false, kw...).state.state.V
    @test volts(own) == volts(same) && volts(own; batch = 3) == volts(same; batch = 3) && !allequal(eachcol(volts(own; batch = 3)))
    own32 = convertfloat(Float32, own)
    @test eltype(volts(own32)) === Float32
    @test volts(own32) ≈ volts(own) rtol = 1.0e-4
    device = adapt(JLArray, init(own, ALG))
    solve!(device)
    @test Array(device.state.state.V) == volts(own)
    narrow(f) = volts(convertfloat(Float32, net(FunctionalCurrent(f))))                                  # a method for `Float32` alone
    @test isequal(narrow((t::Quantity{Float32}) -> 70.0f0pA), narrow(t -> 70.0f0))

    # an untyped time is a plain number, so this cannot work, and the message says what to write
    for stim in (
            FunctionalCurrent(t -> t > 20u"ms" ? 70.0u"pA" : 0.0u"pA"), FunctionalKick((i, t) -> t > 20u"ms" ? 0.1u"mV" : 0.0u"mV"),
            FunctionalKick((i, t, b) -> t > 20u"ms" ? 0.1 * b : 0.0), InhomogeneousPoisson(t -> t > 20u"ms" ? 1.5 : 0.0; weight = 1.0),
        )
        @test_throws r"plain number of ms.*t::Unitful\.Time"s net(stim)
    end
    @test_throws "t::Unitful.Time" SynapticInput(CurrentSynapse(; τ = 5.0), FunctionalKick(t -> t > 20u"ms" ? 1.0u"pA" : 0.0u"pA"), 1:2)
    # where the compiler cannot tell, as for a unit in a variable that is not constant, the run raises the error of Unitful
    hidden = net(FunctionalCurrent(t -> t > 20ms ? 70.0 : 0.0))
    @test_throws Unitful.DimensionError solve(hidden, ALG; progress = false)
    @test net(FunctionalCurrent(t -> t > 0 ? 1 / t : error("only after the start"))) isa DewdropNetwork      # left to the run
    # which is found without a call: a function runs once for each neuron and step, and not before
    calls = Ref(0)
    counted = net(FunctionalCurrent((i, t::Unitful.Time) -> (calls[] += 1; 0.0pA)))
    untyped = net(FunctionalCurrent((i, t) -> (calls[] += 1; 0.0)))
    @test calls[] == 0
    foreach(n -> solve(n, ALG; progress = false), (counted, untyped))
    @test calls[] == 2 * N * 600
end

@testitem "connection rules pass lengths, weights and delays to the connectome" tags = [:fast] setup = [UnitInputs] begin
    using Unitful
    nb = network(; tspan = (0.0, 10.0))
    population!(nb, :E, UnitInputs.lif(), 4; positions = line_positions(4; spacing = 10u"μm"))
    kernel(d::Unitful.Length) = d ≤ 10u"μm" ? 1.0 : 0.0
    args = (; weight = 500u"μV", delay = 1500u"μs", seed = 1)
    project!(nb, :E, DeltaSynapse(), DistanceKernel(kernel; period = (0.04u"mm",)); args...)
    drive!(nb, :E, DeltaSynapse(), FixedIndegree(2); rate = 0.02u"kHz", n_ext = 2, args...)
    p, d = build(nb).projections
    @test p.conn.post == [2, 4, 1, 3, 2, 4, 1, 3]
    @test d.synapse.rate == 20
    for c in (p.conn, d.synapse.extconn)
        @test c.weight == fill(0.5, 8) && c.delay == fill(1.5, 8)
    end
end

@testitem "results with units" begin
    using Unitful, TimeseriesBase
    ms, mV, pA, nS = u"ms", u"mV", u"pA", u"nS"
    lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)
    nb = network(lif, 8, 4; tspan = (0.0, 100.0))
    drive!(nb, PoissonDrive(; rate = 2.0, weight = 1.3, seed = 1))
    project!(nb, :E, ConductanceSynapse(; τ = 5.0, Erev = 0.0); p = 0.5, weight = 1.0, delay = 1.5, seed = 1)
    project!(nb, :I, CurrentSynapse(; τ = 5.0); p = 0.5, weight = -20.0, delay = 1.5, seed = 2)
    record = (
        V = Trace(:V), rest = Trace(:refrac), g = Trace(:g; projection = 1), I = Trace(:Isyn; projection = 2), gtot = Trace(:gtot),
        itot = Trace(:itot), mean = Aggregate(Trace(:V), :mean), spikes = Spikes(), count = Aggregate(Spikes(), sum),
        rate = SpikeRate(), displaced = MADev(:V; lags = [1, 5]), power = Welch(:V; f_min = 50u"Hz"), fano = Fano(; taus = [5ms, 0.01u"s"]),
        probe = Probe(integ -> integ.state.state.V; n = 12),
    )
    plain = solve(build(nb; input = 150.0), FixedStep(0.1); record)
    sol = with_units(plain)
    @test with_units(sol) === sol && !(plain.dt isa Quantity)
    @test sol.dt === 0.1ms && sol.tspan === (0.0ms, 100.0ms) && Dewdrop.duration(sol) ≈ 100ms
    for (name, u) in (
            :V => mV, :rest => ms, :g => nS, :I => pA, :gtot => nS, :itot => pA, :mean => mV, :displaced => mV, :rate => ms^-1, :power => mV^2 * ms,
            :spikes => NoUnits, :count => NoUnits, :fano => NoUnits, :probe => NoUnits,
        )
        data = sol.record[name].data
        @test unit(eltype(data)) === u
        @test isequal(ustrip.(data), plain.record[name].data)
    end
    @test sol.state.state.V == plain.state.state.V .* mV && sol.state.state.refrac == plain.state.state.refrac .* ms
    @test sol.spike_count === plain.spike_count

    # the functions that read a solution pass the units on
    @test firing_rate(sol) == firing_rate(plain) .* ms^-1 && firing_rate(sol, :E) == firing_rate(sol)[1:8]
    @test uconvert.(u"Hz", firing_rate(sol[:I])) ≈ 1000 .* firing_rate(plain)[9:12] .* u"Hz"
    t, ids = raster(sol)
    @test (; times = ustrip.(ms, t), ids) == raster(plain) && !isempty(t) && eltype(t) === typeof(1.0ms)
    @test cv_isi(sol) ≈ cv_isi(plain) && cv_isi(sol) isa Float64
    @test mua(sol; bin = 5ms) == mua(sol; bin = 5.0) == mua(plain; bin = 5000u"μs") == mua(plain; bin = 5.0)
    @test susceptibility(sol; bin = 5ms) == susceptibility(plain; bin = 5.0)
    @test_throws Unitful.DimensionError mua(sol; bin = 5mV)
    @test temporal_average(sol) ≈ temporal_average(plain) .* mV
    for name in (:V, :spikes)
        (p, f), (p0, f0) = power_spectrum(sol; name), power_spectrum(plain; name)
        @test f == f0 .* ms^-1 && p == p0 .* oneunit(eltype(sol.record[name].data))^2
    end
    counts, centers = grand_distribution(sol.record.V.data, 10)
    @test (counts, centers) == (first(grand_distribution(plain.record.V.data, 10)), last(grand_distribution(plain.record.V.data, 10)) .* mV)
    ts = Timeseries(sol, :V)
    @test first(times(ts)) == 0.1ms && samplingperiod(ts) ≈ 0.1ms && ts[3, 2] == sol.record.V.data[2, 3]
    @test repr(MIME("text/plain"), sol) == repr(MIME("text/plain"), plain) && repr(sol) == repr(plain)

    # other solutions
    for (name, r) in pairs(sol.record)
        @test r.times === nothing ? plain.record[name].times === nothing : ustrip.(ms, r.times) == plain.record[name].times
    end
    @test mua(sol.record.spikes; bin = 1ms) == mua(plain.record.spikes; bin = 1) && raster(sol[:I]) == raster(sol; of = :I)
    b = solve(build(nb; input = 150.0), FixedStep(0.1); batch = 3, record = (; V = Trace(:V)))
    @test with_units(b).record.V.data == b.record.V.data .* mV && firing_rate(with_units(b), :E) == firing_rate(b, :E) .* ms^-1
    @test repr(MIME("text/plain"), with_units(b)) == repr(MIME("text/plain"), b)
    net = DewdropNetwork(lif, 4; input = 260.0, tspan = (0.0, 50.0))
    for mode in (:fused, :multirun, :block)
        bs = solve(batch(net; τ = [15.0, 20.0]), FixedStep(0.1); mode, record = (; V = Trace(:V)))
        @test firing_rate(with_units(bs), 2) == firing_rate(bs, 2) .* ms^-1 && with_units(with_units(bs)) isa BatchSolution
        raw = with_units(bs).raw
        @test (raw isa Vector ? first(raw) : raw).record.V.data isa Array{<:Quantity}
        @test repr(MIME("text/plain"), with_units(bs)) == repr(MIME("text/plain"), bs)
    end

    # the `w` of an AdEx is a current, and that of an FNSNeuron a conductance
    adex = AdEx(; C = 281.0, gL = 30.0, EL = -70.6, VT = -50.4, ΔT = 2.0, Vr = -70.6, Vpeak = 20.0, a = 4.0, b = 80.5, τw = 144.0)
    w(model) = with_units(solve(DewdropNetwork(model, 4; input = 1.0, tspan = (0.0, 1.0)), FixedStep(0.1); record = (; w = Trace(:w)))).record.w.data
    @test unit(eltype(w(adex))) === pA && unit(eltype(w(Heterogeneous(adex; b = fill(60.0, 4))))) === pA
    @test unit(eltype(w(FNSNeuron()))) === nS
    @test unit(eltype(w(MultiModel([adex, FNSNeuron()], [2, 2])))) === NoUnits
    @test_throws "takes the solution of a run" with_units(1.0)
end

@testitem "weights are checked against what takes them" tags = [:fast] begin
    using Unitful
    conn(weight) = fixed_prob(CPU(), 6, 6, 0.5; weight, delay = 1.5, seed = 1)
    jump, current, conductance = DeltaSynapse(), CurrentSynapse(; τ = 5.0), ConductanceSynapse(; τ = 5.0, Erev = 0.0)
    weights = (1.0u"mV", 1.0u"pA", 1.0u"nS")
    for (i, s) in enumerate((jump, current, conductance)), (j, w) in enumerate(weights)
        if i == j
            @test Projection(s, conn(w)).conn.weight == conn(1.0).weight
        else
            @test_throws "a $(nameof(typeof(s))) takes weights in $(unit(weights[i])), but a SparseCSR gives them in $(unit(w))" Projection(s, conn(w))
            @test_throws "takes weights in" Projection(s, conn(w), nothing)                 # without the keyword
            @test_throws "takes weights in" Projection(PoissonSource(s, conn(w); rate = 5.0), Dewdrop._empty_csr(CPU(), 6))
            @test_throws "takes weights in" Projection(SpikeSourceArray(s, conn(w), falses(6, 10)), Dewdrop._empty_csr(CPU(), 6))
        end
        rule = STDP(; Aplus = 0.1w, Aminus = 0.1w, τplus = 20.0, τminus = 20.0)
        i == j ? (@test Projection(s, conn(1.0); plasticity = rule).plasticity.Aplus == 0.1) :
            @test_throws "a STDP gives them in" Projection(s, conn(1.0); plasticity = rule)
    end
    # a plain number fits every synapse, alone or beside one with a unit, but two dimensions do not mix
    @test all(s -> Projection(s, conn(1.0)) isa Projection, (jump, current, conductance))
    @test conn(pre -> pre > 3 ? 1.0u"mV" : 2.0).weight == conn(pre -> pre > 3 ? 1.0 : 2.0).weight
    @test_throws "a CurrentSynapse takes weights in pA" Projection(current, conn(pre -> pre > 3 ? 1.0u"mV" : 2.0))
    @test_throws "weights mix pA and mV" conn(pre -> pre > 3 ? 1.0u"mV" : 2.0u"pA")
    @test_throws "weights mix mV and nS" STDP(; Aplus = 1u"mV", Aminus = 1u"mV", τplus = 20.0, τminus = 20.0, wmax = 1u"nS")
    @test_throws "synaptic weight has dimension" conn(1.0u"ms")
    # the kind follows a connectome to another number type or device
    using Adapt, JLArrays
    @test_throws "gives them in nS" Projection(current, convertfloat(Float32, conn(1.0u"nS")))
    @test_throws "gives them in nS" Projection(current, adapt(JLArray, conn(1.0u"nS")))
    # and into a stack of networks, where members count as equal with or without a unit
    net(w; kw...) = DewdropNetwork(
        LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0), 6; input = 260.0, tspan = (0.0, 20.0),
        projection = Projection(conductance, conn(w)), kw...
    )
    @test Dewdrop._given(Dewdrop._block_diagonal([net(1.0u"nS"), net(1.0)]).projections[1].conn) === Dewdrop.conductance_weight
    drives = [net(1.0; drive = PoissonDrive(; rate = 1.0, weight = w, seed = 1)) for w in (0.5, 0.5u"mV")]
    for mode in (:auto, :multirun, :block)
        a, b = solve(batch(drives), FixedStep(0.1); mode, streams = [0, 0]).spike_counts
        @test a == b
    end
    @test allequal(solve(batch([net(1.0u"nS"), net(1.0)]), FixedStep(0.1); mode = :shared, streams = [0, 0]).spike_counts)
    # `correlate_weights` replaces the weights, so its strength has to be of their kind
    strength(J, w) = correlate_weights!(conn(w), J; seed = 2).weight
    @test strength(0.002u"μS", 1.0u"nS") == strength(2.0u"nS", 1.0u"nS") == strength(2.0, 1.0u"nS") == strength(2.0, 1.0)
    @test_throws "J is in pA, but the connectome was made with weights in nS" strength(2.0u"pA", 1.0u"nS")
    @test_throws "made with weights in plain numbers" strength(2.0u"pA", 1.0)
    # a parameter of a model is checked wherever it is given
    lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)
    @test_throws Unitful.DimensionError Heterogeneous(lif; τ = fill(1.0u"mV", 3))
    @test Heterogeneous(lif; τ = [0.02u"s", 20u"ms"]).params.τ == [20.0, 20.0]
    # the unit of any dimension follows from mV, ms, and pA
    for (x, y) in (1u"nS" => 1, 1u"MΩ" => 1.0e-3, 1u"pF" => 1, 1u"Hz" => 1.0e-3, 3u"mV/ms^(1//2)" => 3, 2u"V" => 2000, 1u"fC" => 1, 5u"mm" => 5000)
        @test Dewdrop.to_canonical(x) ≈ y
    end
    @test_throws "no unit for a quantity of dimension" Dewdrop.to_canonical(1u"K")
end

@testitem "weights and delays by pair or distance take units" tags = [:fast] begin
    using Unitful
    pos = [(0u"μm",), (0.09u"mm",), (50u"μm",)]
    w(d::Unitful.Length) = 0.002u"V" * exp(-d / 10u"μm")
    lag(d::Unitful.Length) = 500u"μs" + d / 0.1u"m/s"
    period = (0.1u"mm",)
    kw = (; sources = 1:1, targets = 2:3, seed = 1)
    spatial = distance_prob(CPU(), pos; kernel = box_kernel(60u"μm"), period, weight = by_distance(w), delay = by_distance(lag), kw...)
    fixed = fixed_indegree(CPU(), 3, 3, 1; weight = by_distance(identity ∘ w, pos; period), delay = by_distance(lag, pos; period), kw...)
    wire(weight, delay) = fixed_prob(CPU(), 3, 3, 1.0; weight, delay, kw...)
    pair = wire((i, j) -> 2u"mV" * exp(-(j == 2 ? 1 : 5)), (i, j) -> (j == 2 ? 600 : 1000) * u"μs")
    for c in (spatial, fixed, pair)
        @test c.weight ≈ 2 .* exp.([-1, -5])
        @test c.delay ≈ [0.6, 1.0]
        @test_throws "takes weights in pA" Projection(CurrentSynapse(; τ = 1.0), c)
    end
    @test_throws "weights mix mV and nS" wire((i, j) -> j == 2 ? 1u"mV" : 1u"nS", 1)
    @test_throws Unitful.DimensionError wire(1, (i, j) -> j == 2 ? 1u"ms" : 1u"mV")
end

@testitem "units in less common places" setup = [UnitInputs] begin
    using Unitful
    (; N, ALG, lif, run, stimulus, WithUnits, Plain) = UnitInputs
    # a default that builds on one with a unit has its dimension; of one without, only the value counts
    @test WithUnits(; tref = 2.0).Vθ == -50.0 && WithUnits(; tref = 2.0, EL = -60u"mV").Vθ == -40.0
    @test_throws Unitful.DimensionError WithUnits(; tref = 2.0, Vθ = 1u"s")
    @test_throws Unitful.DimensionError Heterogeneous(WithUnits(; tref = 2.0); Vθ = fill(1u"s", N))
    @test_throws Unitful.DimensionError batch(DewdropNetwork(WithUnits(; tref = 2.0), N; input = 260.0, tspan = (0.0, 1.0)); Vθ = [1u"s", 2u"s"])
    @test Plain(; tref = 2u"ms", Vθ = -49u"mV").Vθ == -49.0
    # a default without a unit is evaluated when a model is made, not before
    @eval module Defaults
    using Dewdrop: @neuron
    const drawn = [10.0, 20.0]
    @neuron Drawn begin
        @parameters   τ = popfirst!(drawn) R = later()
        @state        V refrac
        @asymptote    R * I
        @resistance   R
        @timeconstant τ
        @threshold    V ≥ 1.0
        @reset        0.0
        @refractory   0.0
    end
    later() = 1.0
    using Unitful: @u_str
    const rest = -70.0u"mV"
    @neuron Aliased begin
        @parameters   τ = 20.0 EL = rest Vr = EL
        @state        V refrac
        @asymptote    EL + I
        @resistance   1.0
        @timeconstant τ
        @threshold    V ≥ -50.0
        @reset        Vr
        @refractory   0.0
    end
    end
    @test (@invokelatest Defaults.Drawn()).τ == 10.0
    # the value of a default counts, not how it is written
    aliased(; kw...) = @invokelatest Defaults.Aliased(; kw...)
    @test aliased().Vr == -70.0 && aliased(; EL = -60u"mV").Vr == -60.0 && aliased(; τ = 10u"ms").τ == 10.0
    for wrong in ((; EL = 9u"ms"), (; Vr = 9u"ms"))
        @test_throws Unitful.DimensionError aliased(; wrong...)
    end

    # arrays that mix quantities and plain numbers
    mixed = Any[isodd(i) ? -0.06u"V" : -65.0 for i in 1:N]
    @test isequal(run(; solver = (; v0 = mixed)), run(; solver = (; v0 = [isodd(i) ? -60.0 : -65.0 for i in 1:N])))
    table = Any[isodd(n) ? 0.2u"mV" : 0.1 for n in 1:600]
    @test isequal(stimulus(TimedArray(table; as = :kick)), stimulus(TimedArray([isodd(n) ? 0.2 : 0.1 for n in 1:600]; as = :kick)))
    @test_throws "takes weights in mV" stimulus(TimedArray(Any[isodd(n) ? 0.2u"pA" : 0.1 for n in 1:600]; as = :kick))
    plain = rand(3)
    @test Dewdrop.to_voltage(plain) === plain                                                       # not copied

    # positions of a network without a builder, and of a population that is refused
    net(positions) = DewdropNetwork(lif(), 2; input = 0.0, tspan = (0.0, 1.0), positions)
    @test net([(0.01u"mm",), (20u"μm",)]).positions == [(10.0,), (20.0,)]
    @test_throws Unitful.DimensionError net([(1u"ms",), (2u"ms",)])
    nb = network(; tspan = (0.0, 1.0))
    @test_throws Unitful.DimensionError population!(nb, :E, lif(), 1; positions = [(1u"ms",)])
    @test population!(nb, :E, lif(), 1; positions = [(1u"μm",)]) === nb && length(build(nb).positions) == 1
    # a kernel that types its distance gets it with a unit, as a function of time does
    pos = line_positions(12; spacing = 10u"μm")
    rules = ((kernel; kw...) -> distance_prob(CPU(), pos; kernel, kw...), (kernel; kw...) -> distance_fixed_count(CPU(), pos; kernel, count = 20, kw...))
    wires(kernel) = map(rule -> rule(kernel; weight = 1.0, delay = 1.0, seed = 1).post, rules)
    @test wires((d::Unitful.Length) -> exp(-d / 0.03u"mm")) == wires(d -> exp(-d / 30)) == wires(exponential_kernel(30u"μm"))
    # an edge with a unit keeps the number type of its delay, which decides how half a step is rounded
    edge(d) = Dewdrop._resolve_delays(SparseCSR(CPU(), [(1, 1, 1.0f0, d)]; npre = 1, npost = 1), 0.1f0).delay
    @test edge(0.75f0u"ms") == edge(0.75f0) == [8]
    for kernel in (gaussian_kernel, exponential_kernel, box_kernel)
        @test kernel(1u"mm")(0.5u"mm") == kernel(1000.0)(500.0) == kernel(1u"mm")(500.0)
    end

    # the steepness of a smoothed spike, and the sampling interval of a spectrum
    @test Differentiable(; β = 10u"mV^-1") === Differentiable(; β = 10.0) === Differentiable(; β = 10_000u"V^-1")
    @test_throws Unitful.DimensionError Differentiable(; β = 10u"mV")
    S = [1.0 2.0 4.0 3.0]
    @test last(power_spectrum(S; dt = 2u"ms")) == last(power_spectrum(S; dt = 2.0)) .* u"ms^-1"
    @test eltype(last(power_spectrum(S; dt = 2.0f0))) === Float64
    @test_throws Unitful.DimensionError power_spectrum(S; dt = 1u"mV")

    # a unit belongs to the source of a record, not to its name
    @neuron Named begin
        @parameters   τ = 20.0 R = 0.1
        @state        V refrac g
        @step         g = g
        @asymptote    R * I
        @resistance   R
        @timeconstant τ
        @threshold    V ≥ 1.0
        @reset        0.0
        @refractory   0.0
    end
    conn = fixed_prob(CPU(), 4, 4, 1.0; weight = 1.0, delay = 1.0, seed = 1)
    named = DewdropNetwork(@invokelatest(Named()), 4; input = 20.0, tspan = (0.0, 5.0), projection = Projection(ConductanceSynapse(; τ = 5.0, Erev = 0.0), conn))
    sol = with_units(solve(named, ALG; record = (own = Trace(:g), synaptic = Trace(:g; projection = 1))))
    @test unit(eltype(sol.record.own.data)) === NoUnits && unit(eltype(sol.record.synaptic.data)) === u"nS"
    @test unit(eltype(sol.state.state.g)) === NoUnits && unit(eltype(sol.state.state.V)) === u"mV"
    adex = AdEx(; C = 281.0, gL = 30.0, EL = -70.6, VT = -50.4, ΔT = 2.0, Vr = -70.6, Vpeak = 20.0, a = 4.0, b = 80.5, τw = 144.0)
    groups = DewdropNetwork(MultiModel([adex, FNSNeuron()], [2, 2]), 4; input = 1.0, tspan = (0.0, 1.0), subpops = (A = 1:2, B = 3:4))
    w(of) = unit(eltype(with_units(solve(groups, ALG; record = (; w = Trace(:w; of)))).record.w.data))
    @test w(:A) === w([1]) === u"pA" && w(:B) === w([4]) === u"nS" && w(:all) === w([1, 3]) === NoUnits
    sub = solve(groups, ALG)[:B]
    @test with_units(sub).state.state.V == sub.state.state.V .* u"mV" && firing_rate(with_units(sub)) == firing_rate(sub) .* u"ms^-1"
end
