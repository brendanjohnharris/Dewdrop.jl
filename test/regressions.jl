@testsnippet Regressions begin
    # Behavior that a change once broke, tested across the whole package: the spikes of whole networks however they are run,
    # the forms that a call may take, the number types of parameters, and costs. A test here that fails means that networks
    # which ran before now fail, give other results, or cost more. The tests of a single part are in the file of that part.

    _rlif(T = Float64; kw...) =
        LIF(; map(T, (; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0))..., kw...)

    _radex() = AdEx(; C = 200.0, gL = 10.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -58.0, Vpeak = 0.0, a = 2.0, b = 40.0, τw = 100.0, tref = 2.0)

    _radapt() = AdaptLIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0, a = 0.1, b = 1.0, τw = 80.0)

    _rmixed() = Heterogeneous(_rlif(); τ = collect(range(15.0, 25.0; length = 40)), Vθ = collect(range(-52.0, -49.0; length = 40)))

    @neuron _RNeuron begin
        @parameters τ = 20.0 EL = -60.0 Vθ = -50.0 Vr = -60.0 R = 1.0 tref = 2.0
        @state V refrac
        @asymptote EL + R * I
        @resistance R
        @timeconstant τ
        @threshold V ≥ Vθ
        @reset Vr
        @refractory tref
    end

    _rcuba() = CurrentSynapse(; τ = 5.0)

    _rcoba() = ConductanceSynapse(; τ = 5.0, Erev = 0.0)

    _rdual(Erev; τd = 5.0) = DualExpSynapse(; τr = 1.0, τd, Erev)

    _rstdp() = STDP(; Aplus = 0.5, Aminus = 0.55, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 9.0)

    # 32 excitatory and 8 inhibitory neurons
    _rwire(we, wi = we; seed = 7) =
        fixed_prob(Dewdrop.CPU(), 40, 40, 0.2; weight = i -> i ≤ 32 ? we : wi, delay = i -> 0.5 + i % 4, seed = UInt64(seed))

    _rnone() = Dewdrop._empty_csr(Dewdrop.CPU(), 40)

    _rnet(model, projections...; input = 12.0, kw...) = DewdropNetwork(model, 40; input, tspan = (0.0, 200.0), projections, kw...)

    function _rbuilt(connect!)
        nb = network(; tspan = (0.0, 200.0))
        population!(nb, :E, _radex(), 32; input = 420.0)
        population!(nb, :I, _rlif(), 8; input = 11.0)
        connect!(nb)
        project!(nb, :E => :I, _rcoba(); p = 0.3, weight = 0.03, delay = steps(9), seed = UInt64(1))
        return build(nb)
    end

    # Networks that together use every part of the package: the name, the spikes (their number, and the sum over all spikes of
    # the index of the neuron), the ways of running that refuse the network, and the network. The spikes are those of v0.1.0,
    # except for `SynapticInput`, which is newer. The starting voltages have to change by 1e-5 of their value to change them,
    # so rounding cannot. If a change to the package does, it changes results: say so in the changelog.
    const _RNETWORKS = (
        ("LIF, DeltaSynapse", (220, 4429), (), () -> _rnet(_rlif(), Projection(DeltaSynapse(), _rwire(0.4, -1.5)))),
        (
            "LIF, CurrentSynapse, PoissonDrive", (198, 3913), (),
            () -> _rnet(_rlif(), Projection(_rcuba(), _rwire(3.0, -9.0)); input = 7.0, drive = PoissonDrive(; rate = 2.0, weight = 0.1, seed = 3)),
        ),
        (
            "LIF, ConductanceSynapse, WhiteNoise", (335, 6704), (),
            () -> _rnet(_rlif(), Projection(_rcoba(), _rwire(0.04)); input = 9.0, noise = WhiteNoise(1.5; seed = 4)),
        ),
        (
            "LIF, DualExpSynapse, ramp, sinusoid", (220, 4437), (), () -> _rnet(
                _rlif(), Projection(_rdual(0.0), _rwire(0.04)); input = 6.0,
                stimuli = (ramp(; t0 = 20.0, t1 = 150.0, to = 6.0), sinusoid(; amplitude = 4.0, freq = 0.02))
            ),
        ),
        (
            "LIF, FrozenDualExpSynapse, pulses, step_input", (263, 5440), (), () -> _rnet(
                _rlif(), Projection(FrozenDualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0), _rwire(0.03)); input = 6.0,
                stimuli = (pulses(; amplitude = 8.0, period = 40.0, width = 15.0), step_input(; amplitude = 3.0, t0 = 100.0))
            ),
        ),
        (
            "LIF, inputs that differ between neurons and steps", (375, 10384), (), () -> _rnet(
                _rlif(), Projection(DeltaSynapse(), _rwire(0.4, -1.5)); input = range(6.0, 9.0; length = 40), stimuli = (
                    InhomogeneousPoisson([0.05 * i for i in 1:40]; weight = 0.4, seed = 5),
                    TimedArray([0.1 * i * (n > 900) for i in 1:40, n in 1:2000]), FunctionalConductance((i, t) -> 0.002 * i; Erev = 0.0),
                )
            ),
        ),
        (
            "LIF, STDP", (391, 7884), ("batch = 2", "shared", "fused"),
            () -> _rnet(_rlif(), Projection(_rcuba(), _rwire(3.0); plasticity = _rstdp()); input = 11.0),
        ),
        ("LIF, STD", (412, 8363), (), () -> _rnet(_rlif(), Projection(_rcuba(), _rwire(6.0); plasticity = STD(; U = 0.3, τD = 100.0)); input = 11.0)),
        (
            "AdaptLIF, two projections", (398, 8175), (),
            () -> _rnet(_radapt(), Projection(_rdual(0.0), _rwire(0.05)), Projection(_rdual(-80.0), _rwire(0.05; seed = 8)); input = 16.0),
        ),
        ("AdEx, ConductanceSynapse", (500, 10173), (), () -> _rnet(_radex(), Projection(_rcoba(), _rwire(1.0)); input = 420.0)),
        ("FNSNeuron, DualExpSynapse", (527, 10774), (), () -> _rnet(FNSNeuron(; Vr = -70.0, ΔgK = 0.002), Projection(_rdual(0.0), _rwire(0.001)); input = 0.6)),
        ("Heterogeneous LIF", (381, 6188), ("Serial", "fused"), () -> _rnet(_rmixed(), Projection(_rcuba(), _rwire(3.0, -9.0)))),
        ("@neuron, CurrentSynapse", (245, 4789), (), () -> _rnet(_RNeuron(), Projection(_rcuba(), _rwire(3.0, -9.0)))),
        (
            "AdEx and LIF, built", (274, 5629), ("Serial",),
            () -> _rbuilt(nb -> project!(nb, :I => :E, _rdual(-80.0; τd = 8.0); p = 0.3, weight = 2.0, delay = steps(12), seed = UInt64(2))),
        ),
        (
            "AdEx and LIF, PoissonSource", (442, 8844), ("Serial",),
            () -> _rbuilt(nb -> drive!(nb, :E, _rcoba(); rate = 50.0, n_ext = 20, p = 0.5, weight = 0.8, delay = steps(3), seed = UInt64(7))),
        ),
        (
            "LIF, SpikeSourceArray", (528, 11025), (), () -> _rnet(
                _rlif(), Projection(
                    SpikeSourceArray(
                        _rcuba(), fixed_prob(Dewdrop.CPU(), 5, 40, 0.5; weight = 9.0, delay = 1.0, seed = UInt64(9)), [(7k + n) % 90 == 0 for k in 1:5, n in 1:2000]
                    ), _rnone()
                ); input = 9.0
            ),
        ),
        (
            "LIF, SynapticInput", (123, 2553), (),
            () -> _rnet(_rlif(), Projection(SynapticInput(_rcoba(), PoissonDrive(; rate = 1.0, weight = 0.01, seed = 3), 1:40), _rnone()); input = 8.0),
        ),
    )

    # Calls beside others that mean the same: v0.1.0 accepted them all, except for integer and unsigned parameters of `LIF`
    const _RFORMS = let N = 6, alg = FixedStep(0.1), I = [10.5, 11.0, 12.0, 13.0, 14.5, 16.0]
        conn = fixed_prob(Dewdrop.CPU(), N, N, 0.5; weight = 2.0, delay = 1.5, seed = UInt64(7))
        csr(edges) = SparseCSR(Dewdrop.CPU(), edges; npre = N, npost = N)
        net(; model = _rlif(), input = I, tspan = (0.0, 100.0), synapse = _rcuba(), wiring = conn, kw...) =
            DewdropNetwork(model, N; input, tspan, projection = Projection(synapse, wiring), kw...)
        run(n = net(); kw...) = solve(n, alg; progress = false, kw...).spike_count
        with(stimuli) = run(net(; input = 0.0, stimuli))
        poisson(rate) = with(InhomogeneousPoisson(rate; weight = 1.5, seed = 9))
        rates(after) = [fill(2.0, N, 1000) fill(after, N)]
        drive(rate, weight, seed) = run(net(; drive = PoissonDrive(; rate, weight, seed)))
        members(b; kw...) = solve(b, alg; progress = false, kw...).spike_counts
        more = net(; input = I .+ 1)
        pair() = [run(), run(more)]
        sweep(; kw...) = members(batch(net(); τ = [20.0, 25.0]); kw...)
        volts(; kw...) = solve(net(), alg; record = (; v = Trace(:V; kw...)), progress = false).record.v.data
        arrival(n; of = :all, kw...) = solve(n, alg; record = (; i = Trace(:Isyn; of, projection = 1)), progress = false, kw...)
        sol = solve(net(), alg; record = (s = Spikes(), p = Probe(i -> i.spiked; n = N), a = Aggregate(Spikes(), :sum), v = Trace(:V)), progress = false)
        statistics(name) = (mua(sol; name), susceptibility(sol; name), power_spectrum(sol; name))
        step(; kw...) = with(step_input(; kw...))
        column = ConstantCurrent(reshape(I, N, 1))
        (
            # inputs
            ("input, a range", () -> run(net(; input = 11:16)), () -> run(net(; input = collect(11.0:16.0)))),
            ("input, integers", () -> run(net(; input = collect(11:16))), () -> run(net(; input = collect(11.0:16.0)))),
            ("input, a view", () -> run(net(; input = view([0.0; I], 2:7))), run),
            ("input, a row", () -> run(net(; input = I')), run),
            ("input, 1 × N", () -> run(net(; input = reshape(I, 1, N))), run),
            ("input, N × 1", () -> run(net(; input = reshape(I, N, 1))), run),
            ("ConstantCurrent", () -> with(ConstantCurrent(I)), run),
            ("ConstantCurrent, N × 1", () -> with(column), run),
            ("ConstantCurrent, N × 1, in a batch", () -> members(batch(fill(net(; input = 0.0, stimuli = column), 2)); mode = :multirun), () -> [run(), run()]),
            ("FunctionalCurrent", () -> with(FunctionalCurrent((i, t) -> I[i])), run),
            ("TimedArray", () -> with(TimedArray(repeat(I, 1, 1000))), run),
            ("TimedArray, longer than the run", () -> with(TimedArray(repeat(I, 1, 1500))), run),
            ("stimuli, a vector", () -> with([ConstantCurrent(I), sinusoid(; amplitude = 1.0, freq = 0.02)]), () -> run(net(; stimuli = sinusoid(; amplitude = 1.0, freq = 0.02)))),
            ("step_input, integers", () -> step(; amplitude = 15, t0 = 10), () -> step(; amplitude = 15.0, t0 = 10.0)),
            ("step_input, unsigned beside negative", () -> step(; amplitude = UInt(15), base = -1), () -> step(; amplitude = 15.0, base = -1.0)),
            ("ramp of no width", () -> with(ramp(; t0 = 5, t1 = 5, to = 15)), () -> step(; amplitude = 15.0, t0 = 5.0)),
            # rates
            ("rate, an integer", () -> poisson(2), () -> poisson(2.0)),
            ("rate per neuron", () -> poisson(fill(2, N)), () -> poisson(2.0)),
            ("rate per neuron and step", () -> poisson(fill(2.0, N, 1000)), () -> poisson(2.0)),
            ("rate of the time", () -> poisson(t -> 2.0), () -> poisson(2.0)),
            ("rate of the neuron and the time", () -> poisson((i, t) -> 2.0), () -> poisson(2.0)),
            ("rate, NaN after the run", () -> poisson(rates(NaN)), () -> poisson(2.0)),
            ("rate, missing after the run", () -> poisson(rates(missing)), () -> poisson(2.0)),
            ("PoissonDrive, integers", () -> drive(2, 1, 3), () -> drive(2.0, 1.0, UInt64(3))),
            # neurons, synapses and times
            ("LIF, integers", () -> run(net(; model = _rlif(Int))), run),
            ("LIF, unsigned beside negative", () -> run(net(; model = _rlif(Int; τ = UInt(20), R = UInt(1), tref = UInt(2)))), run),
            ("synapse, integers", () -> run(net(; synapse = CurrentSynapse(; τ = 5))), run),
            ("weights, integers", () -> run(net(; wiring = csr([(1, 2, 3, steps(5)), (6, 3, -2, steps(1))]))), () -> run(net(; wiring = csr([(1, 2, 3.0, steps(5)), (6, 3, -2.0, steps(1))])))),
            ("projections, a vector", () -> run(DewdropNetwork(_rlif(), N; input = I, tspan = (0.0, 100.0), projections = [Projection(_rcuba(), conn)])), run),
            ("tspan, integers", () -> run(net(; tspan = (0, 100))), run),
            ("tspan, another start", () -> run(net(; tspan = (50.0, 150.0))), run),
            ("tspan, no whole number of steps", () -> run(net(; tspan = (0.0, 99.96))), run),
            ("v0, an integer", () -> run(; v0 = -55), () -> run(; v0 = fill(-55.0, N))),
            ("v0, a range", () -> run(; v0 = -60:-55), () -> run(; v0 = collect(-60.0:-55.0))),
            ("v0, integer bounds", () -> run(; v0 = (-60, -50)), () -> run(; v0 = (-60.0, -50.0))),
            # records
            ("of, a range", () -> volts(; of = 2:4), () -> volts()[2:4, :]),
            ("of, Int32", () -> volts(; of = Int32[1, 5]), () -> volts()[[1, 5], :]),
            ("of, a neuron twice", () -> volts(; of = [3, 3]), () -> volts()[[3, 3], :]),
            ("of, no neuron", () -> volts(; of = Int[]), () -> volts()[Int[], :]),
            ("statistics of a Probe", () -> statistics(:p), () -> statistics(:s)),
            ("mua of an Aggregate", () -> mua(sol; name = :a), () -> mua(sol; name = :s)),
            ("power_spectrum of a Trace", () -> power_spectrum(sol; name = :v), () -> power_spectrum(sol.record.v.data; dt = sol.dt)),
            ("power_spectrum of an Aggregate", () -> power_spectrum(sol; name = :a), () -> power_spectrum(sol.record.a.data; dt = sol.dt)),
            # batches
            ("batch of inputs", () -> members(batch(net(); input = [I, I .+ 1])), pair),
            ("batch of a function", () -> members(batch((x, i) -> net(; input = x .+ (i - 1)), I; n = 2)), pair),
            ("batch, input N × B", () -> collect.(eachcol(run(; batch = 2, input = [I I .+ 1]))), pair),
            ("batch, keywords that are nothing", () -> members(batch([net(), more]); mode = :multirun, input = nothing, model_overrides = nothing, syn_overrides = nothing), pair),
            ("batch, v0 of all members", () -> members(batch([net(), net()]); mode = :block, v0 = repeat([-55.0, -52.0]; inner = N)), () -> [run(; v0 = -55.0), run(; v0 = -52.0)]),
            ("batch, a member's projection", () -> arrival(batch([net(), net(; synapse = CurrentSynapse(; τ = 6.0))]); mode = :block, of = :member1).raw.record.i.data, () -> arrival(net()).record.i.data),
            ("sweep, integers", () -> members(batch(net(); τ = [20, 25])), sweep),
            ("sweep, a backend", () -> sweep(; mode = :multirun, backend = Serial()), sweep),
            ("sweep, input N × B", () -> sweep(; mode = :fused, input = [I I .+ 1]), () -> [run(), run(net(; model = _rlif(; τ = 25.0), input = I .+ 1))]),
        )
    end

    _between(synapse) = Projection(synapse, fixed_prob(Dewdrop.CPU(), 40, 40, 0.3; weight = 0.4f0, delay = 1.5f0, seed = UInt64(7)))
end

@testitem "a network gives its spikes, however it is run" setup = [Regressions] begin
    let
        @testset "a network gives its spikes, however it is run ($name)" for (name, spikes, refused, make) in _RNETWORKS
            alg, kw = FixedStep(0.1), (; v0 = collect(range(-60.0, -50.5; length = 40)), progress = false)
            net = make()
            counts = solve(net, alg; kw...).spike_count
            @test (sum(counts), sum(counts .* (1:40))) == spikes

            function by_hand()
                integ = init(net, alg; kw..., backend = Fused())
                foreach(_ -> step!(integ), 1:700)
                @test @allocated(step!(integ)) == 0
                return solve!(integ).spike_count
            end
            members(; kws...) = solve(batch([net, net]), alg; kw..., kws...).spike_counts[1]     # the first draws as the network does
            for (way, run) in (
                    "Serial" => () -> solve(net, alg; kw..., backend = Serial()).spike_count,
                    "by hand" => by_hand,
                    "batch = 2" => () -> solve(net, alg; kw..., batch = 2).spike_count[:, 1],
                    "shared" => () -> members(; mode = :shared),
                    "fused" => () -> members(; mode = :fused),
                    "multirun" => () -> members(; mode = :multirun, threads = false),
                    "multirun, threads" => () -> members(; mode = :multirun, threads = true),
                    "block" => () -> members(; mode = :block),
                )
                way in refused ? (@test_throws Union{ArgumentError, ErrorException} run()) : (@test (way, run()) == (way, counts))
            end
        end
    end
end

@testitem "another form of a call means the same" setup = [Regressions] begin
    @testset "another form of a call means the same ($name)" for (name, form, plain) in _RFORMS
        @test form() == plain()
    end
end

@testitem "a parameter counts by its value, whatever its number type" setup = [Regressions] begin
    @testset "a parameter counts by its value, whatever its number type ($name)" for (name, parts) in (
            "CurrentSynapse" => n -> (; projection = _between(CurrentSynapse(; τ = n(2)))),
            "ConductanceSynapse" => n -> (; projection = _between(ConductanceSynapse(; τ = n(2), Erev = n(0)))),
            "PoissonDrive" => n -> (; drive = PoissonDrive(; rate = n(2), weight = n(1), seed = 3)),
            "WhiteNoise" => n -> (; noise = WhiteNoise(n(3); seed = 3)),
            "InhomogeneousPoisson" => n -> (; stimuli = InhomogeneousPoisson(n(2); weight = n(1), seed = 3)),
            "InhomogeneousPoisson, a rate per neuron" => n -> (; stimuli = InhomogeneousPoisson(n.(1:40); weight = n(1), seed = 3)),
            "FunctionalConductance" => n -> (; stimuli = FunctionalConductance((i, t) -> i * t / 1024; Erev = n(-45))),
            "FunctionalCurrent" => n -> (; stimuli = FunctionalCurrent((i, t) -> n(i) / 8)),
            "FunctionalKick" => n -> (; stimuli = FunctionalKick((i, t) -> n(i) / 64)),
            "currents that nearly cancel" => n -> (; stimuli = (ConstantCurrent(n(-2^24)), FunctionalCurrent(t -> n(2^24 + 1)))),     # to 0 in `Float32`
            "TimedArray, a current" => n -> (; stimuli = TimedArray(n.(mod.(1:500, 7)))),
            "TimedArray, a kick" => n -> (; stimuli = TimedArray(n.(mod.(1:500, 2)); as = :kick)),
            "step_input" => n -> (; stimuli = step_input(; amplitude = n(3), t0 = n(10))),
            "PoissonDrive through a synapse" => n -> (;
                projection = SynapticInput(CurrentSynapse(; τ = n(2)), PoissonDrive(; rate = n(2), weight = n(1), seed = 3), 1:40),
            ),
        )
        # the step of a `Float32` network computes in `Float32`: with `Float64` in it, `V` differed in the last digits
        net(number) = DewdropNetwork(
            _rlif(Float32), 40; input = 11.0f0, tspan = (0.0f0, 50.0f0), projection = _between(DeltaSynapse()), parts(number)...
        )
        run(number; kw...) = solve(net(number), FixedStep(0.1f0); record = (v = Trace(:V),), v0 = (-60.0f0, -50.0f0), progress = false, kw...)
        ref = run(Float32)
        @test sum(ref.spike_count) > 0
        for number in (Float64, Int)
            @test run(number).record.v.data == ref.record.v.data
            @test run(number; batch = 2, streams = [0, 0]).record.v.data[:, 2, :] == ref.record.v.data
            @test solve!(init(net(number), FixedStep(0.1); backend = Serial(), v0 = (-60.0f0, -50.0f0))).state.state.V == ref.record.v.data[:, end]
        end
    end
end

@testitem "the mean of a Poisson draw counts by its value, whatever the number type of the rate" setup = [Regressions] begin
    # the uniform number of this draw lies between `exp(-2 * 0.1f0)` computed in `Float32` and in `Float64`
    seed, same = 95260821, 95260821 ⊻ Dewdrop.DOMAIN_DRIVE ⊻ Dewdrop.DOMAIN_INHOMPOISSON
    net(; kw...) = DewdropNetwork(LIF(1.0f0, 0.0f0, 0.5f0, 0.0f0, 1.0f0, 0.0f0), 1; input = 0.0f0, tspan = (0.0f0, 0.1f0), kw...)
    count(; inputs...) = only(solve(net(; inputs...), FixedStep(0.1f0); progress = false).spike_count)
    expected = count(; drive = PoissonDrive(; rate = 2.0f0, weight = 1.0f0, seed))      # 0, or 1 where `exp` rounds down, without FMA
    for number in (Float32, Float64, Int), kw in (
                (; drive = PoissonDrive(; rate = number(2), weight = 1, seed)),
                (; stimuli = InhomogeneousPoisson(number(2); weight = 1, seed = same)),
                (; stimuli = InhomogeneousPoisson([number(2)]; weight = 1, seed = same)),
                (; stimuli = InhomogeneousPoisson(fill(number(2), 1, 1); weight = 1, seed = same)),
                (; stimuli = InhomogeneousPoisson(t -> number(2); weight = 1, seed = same)),
            )
        @test count(; kw...) == expected
    end
    for stim in (PoissonDrive(; rate = 2.0, weight = 1, seed), InhomogeneousPoisson(2.0; weight = 1, seed = same))
        @test count(; projection = SynapticInput(DeltaSynapse(), stim, 1:1)) == expected
        pair = batch(fill(net(; stimuli = stim), 2))
        @test solve(pair, FixedStep(0.1f0); mode = :block, streams = [0, 0], progress = false).spike_counts == [[expected], [expected]]
    end
end

@testitem "a swept parameter of a synapse counts as in a run of its own" setup = [Regressions] begin
    @testset "a swept parameter of a synapse counts as in a run of its own ($(nameof(S)))" for (S, key, others) in (
            (CurrentSynapse, :τ, (;)), (ConductanceSynapse, :τ, (; Erev = 0.7)), (DualExpSynapse, :τd, (; τr = 1.1, Erev = 0.7)),
        )
        run(τ; kw...) = solve(                                        # `Float64` parameters in a `Float32` network
            DewdropNetwork(_rlif(Float32), 40; input = 11.0f0, tspan = (0.0f0, 50.0f0), projection = _between(S(; key => τ, others...))),
            FixedStep(0.1f0); record = (v = Trace(:V),), v0 = (-60.0f0, -50.0f0), progress = false, kw...
        ).record.v.data
        swept = run(5.3; batch = 2, streams = [0, 0], syn_overrides = ((; key => [4.7, 6.1]),))
        @test swept[:, 1, :] == run(4.7) != run(6.1) == swept[:, 2, :]
    end
end

@testitem "costs" setup = [Regressions] begin
    let
        @testset "costs" begin                                            # in bytes, which every computer counts alike
            alg = FixedStep(0.1)
            bytes(f) = (f(); f(); minimum(_ -> (@allocated f()), 1:3))

            n = 26 * ceil(Int, sqrt(Threads.nthreads()))
            all_to_all = fixed_prob(Dewdrop.CPU(), n, n, 1.0; weight = 0.001, delay = steps(1), seed = UInt64(5))
            @testset "members that fill the threads start none of their own ($name)" for (name, make) in (            # as each would alone
                    "for its neurons" => kw -> DewdropNetwork(_radex(), 500 * (10 + Threads.nthreads()); input = 400.0, kw...),
                    "for its synapses" => kw -> DewdropNetwork(_rlif(; tref = 0.0), n; input = 1.0e6, projection = Projection(_rcuba(), all_to_all), kw...),
                )
                cost(tspan) = (nets = fill(make((; tspan)), Threads.nthreads()); bytes(() -> solve(batch(nets), alg; mode = :multirun, threads = true, progress = false)))
                @test cost((0.0, 3.0)) - cost((0.0, 1.0)) < 20 * 100      # 20 steps more: their tasks would take 8000 bytes a step on 4 threads
            end

            @testset "`init` copies the weights that a rule changes, and nothing else of a connectome" begin
                conn = fixed_prob(Dewdrop.CPU(), 1024, 1024, 0.1; weight = 0.5, delay = steps(1), seed = UInt64(1))
                for (plasticity, per_synapse) in (nothing => 0, _rstdp() => 8, STD(; U = 0.3, τD = 100.0) => 8)
                    net = DewdropNetwork(_rlif(), 1024; input = 0.0, tspan = (0.0, 1.0), projection = Projection(_rcuba(), conn; plasticity))
                    @test bytes(() -> init(net, alg)) < (per_synapse + 2) * Dewdrop.nedges(conn)
                end
            end

            @testset "`Fano` copies the counters that its result changes" begin
                fano = Dewdrop.StreamingFano(Dewdrop.CPU(), Float64, 256, 8, [7.0, 10.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0], 0.1, 1000)     # one window ends with the run
                @test bytes(() -> Dewdrop.result(fano, 1000)) < 3.5 * sizeof(fano.sumc)
            end

            @testset "a stimulus function is a plain wrapper" begin
                for make in (() -> FunctionalCurrent(sin), () -> FunctionalCurrent(+), () -> step_input(; amplitude = 1.0), () -> ramp(; t1 = 1.0, to = 1.0))
                    @test bytes(make) == 0
                end
            end

            @testset "the types of `init` and `solve` are inferred" begin
                net = DewdropNetwork(_rlif(), 4; input = 12.0, tspan = (0.0, 10.0))
                @test all(f -> isconcretetype(only(Base.return_types(f, typeof((net, alg))))), (init, solve))
            end

            @testset "a batched step allocates the same for every size" begin
                cost(N, B) = (g = init(DewdropNetwork(_rlif(), N; input = 12.0, tspan = (0.0, 10.0)), alg; batch = B); bytes(() -> step!(g)))
                @test cost(40, 4) == cost(40, 2) < 1000
                @test cost(4000, 4) < 1000 * (1 + Threads.nthreads())
            end
        end
    end
end
