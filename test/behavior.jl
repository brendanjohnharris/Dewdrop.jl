# Engine behaviours not covered by the subthreshold / f-I tests: the CommonSolve verb
# interface, solution metadata, the exact refractory branch semantics, custom schedules,
# float-type propagation.
@testitem "engine behaviour" begin
    @neuron StepRefracLIF begin
        @parameters τ = 20.0 EL = 0.0 Vθ = 20.0 Vr = 0.0 R = 1.0 tref = 2.0
        @state V refrac
        @asymptote EL + R * I
        @resistance R
        @timeconstant τ
        @threshold V ≥ Vθ
        @reset Vr
        @refractory tref
    end

    @neuron WideRefracLIF begin
        @parameters τ = 1.0f0
        @state V refrac
        @asymptote I
        @resistance 1
        @timeconstant τ
        @threshold V ≥ 1
        @reset 0.0f0
        @refractory 1000.0
    end

    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)

    @testset "CommonSolve verb interface" begin
        prob = DewdropNetwork(m, 4; input = 0.5, tspan = (0.0, 100.0))
        # step! returns the integrator (CommonSolve interface)
        integ0 = init(prob, FixedStep(0.1))
        @test step!(integ0) === integ0
        # solve! consumes a pre-built integrator and equals the solve convenience
        sol_a = solve!(init(prob, FixedStep(0.1)))
        sol_b = solve(prob, FixedStep(0.1))
        @test sol_a isa DewdropSolution
        @test sol_a.nsteps == sol_b.nsteps
        @test sol_a.spike_count == sol_b.spike_count
    end

    @testset "solution metadata" begin
        dt, tend = 0.1, 50.0
        sol = solve(DewdropNetwork(m, 3; input = 0.5, tspan = (0.0, tend)), FixedStep(dt))
        @test sol.nsteps == round(Int, tend / dt)
        @test Dewdrop.duration(sol) ≈ sol.nsteps * dt
        @test sol.tspan[2] ≈ tend
        @test sol.tspan[1] ≈ 0.0 atol = 1.0e-9
    end

    @testset "refractory branch semantics (direct)" begin
        dt = 0.1
        # very strong drive → spikes on the first step
        integ = init(DewdropNetwork(m, 1; input = 50.0, tspan = (0.0, 100.0)), FixedStep(dt))
        step!(integ)
        @test integ.spike_count[1] == 1
        @test integ.state.state.V[1] == m.Vr            # reset to Vr
        @test integ.state.state.refrac[1] == m.tref     # refractory armed
        # next step: clamped at Vr, refrac decremented by dt, cannot spike again
        step!(integ)
        @test integ.state.state.V[1] == m.Vr
        @test integ.state.state.refrac[1] ≈ m.tref - dt
        @test integ.spike_count[1] == 1
    end

    @testset "refractory period lasts ceil(tref / dt) steps ($T, dt = $dt)" for T in (Float64, Float32), dt in (0.05, 0.1, 0.25, 0.5, 1.0)
        trefs = 0.5:0.5:20.0
        expected = [[ceil(Int, rationalize(t) / rationalize(dt))] for t in trefs]     # exact arithmetic
        lif(tref) = LIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(0), R = T(1), tref = T(tref))
        alif(tref) = AdaptLIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(0), R = T(1), tref = T(tref), a = T(0), b = T(0), τw = T(100))
        custom(tref) = StepRefracLIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(0), R = T(1), tref = T(tref))
        het = Heterogeneous(lif(2); tref = T.(trefs))
        nsteps = 3 * (only(last(expected)) + 1)
        net(model, N = 1) = DewdropNetwork(model, N; input = T(1.0e6), tspan = (T(0), T(nsteps * dt)))
        # A neuron driven this strongly fires on its first free step, so the steps between two spikes
        # are the clamped ones. Every distinct number is returned, for each neuron (and batch member).
        function clamped(prob; kw...)
            integ = init(prob, FixedStep(T(dt)); kw...)
            fired = stack([(step!(integ); copy(vec(integ.spiked))) for _ in 1:nsteps])
            return [unique(diff(findall(row))) .- 1 for row in eachrow(fired)]
        end
        @testset "$(nameof(typeof(backend)))" for backend in (Serial(), Fused())
            @test [only(clamped(net(lif(t)); backend)) for t in trefs] == expected
            @test [only(clamped(net(custom(t)); backend)) for t in trefs] == expected
        end
        @test clamped(net(het, length(trefs))) == expected
        @test [clamped(net(Dewdrop.MultiModel([lif(t), alif(t)], [1, 1]), 2)) for t in trefs] == [[e, e] for e in expected]
        @test clamped(net(lif(2)); batch = length(trefs), model_overrides = (; tref = T.(trefs))) == expected
        @test clamped(net(het, length(trefs)); batch = 2) == [expected; expected]
        @test clamped(Dewdrop._block_diagonal([net(lif(t)) for t in trefs])) == expected
    end

    @testset "the refractory timer counts whole steps, however many ($T)" for T in (Float64, Float32, Float16)
        function held(tref, dt)
            r, n = Dewdrop._refrac_arm(T(tref), T(dt)), 0
            while r > 0 && n < 2_000_000
                r = Dewdrop._refrac_tick(r, T(dt))
                n += 1
            end
            return n
        end
        dts = (1 // 1000, 1 // 500, 1 // 200, 1 // 100, 1 // 50, 1 // 40, 1 // 20, 1 // 10, 1 // 8, 1 // 5, 1 // 4, 1 // 2, 1 // 1)
        whole = T === Float16 ? (10, 50, 100, 200) : (5_000, 12_000, 100_000, 1_000_000)
        @test all(held(n * dt, dt) == n for n in whole, dt in dts)
        @test held(1 // 100_000, 1 // 10) == 1                         # a positive period is one step at least
        many = T === Float16 ? (1:1024) : T === Float32 ? ((2^20):9973:(2^23)) : ((2^20):99_991:(2^30))
        @test all(Dewdrop._refrac_tick(T(k * dt), T(dt)) < T(k * dt) for k in many, dt in dts)      # it never stands still
        T === Float16 && @test held(256, 1 // 8) == 2048 && held(512, 1) == 512
        positive = reinterpret.(Float16, 0x0001:0x7bff)
        T === Float16 && @test all(Dewdrop._refrac_tick(r, T(dt)) < r for r in positive, dt in dts if r - T(dt) < r)
        T === Float16 && continue                                      # it cannot tell a fraction of a step from its rounding
        @test all(held(k // 20, dt) == ceil(k // 20 / dt) for k in 1:400, dt in dts)      # exact arithmetic
    end

    @testset "long, tiny and undefined refractory periods in a run ($T)" for T in (Float64, Float32)
        dt = T(0.01)
        lif(tref) = LIF(; τ = T(1), EL = T(0), Vθ = T(1), Vr = T(0), R = T(1), tref = T(tref))
        function fired(tref; kw...)                                  # the neuron fires on its first free step
            net = DewdropNetwork(lif(tref), 1; input = T(1.0e4), tspan = (0, 125))
            return findall(vec(solve(net, FixedStep(dt); record = (s = Spikes(),), progress = false, kw...).record.s.data))
        end
        for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 1))
            @test fired(120; kw...) == [1, 12_002]
            @test unique(diff(fired(1.0e-7; kw...))) == [2]
            @test fired(Inf; kw...) == fired(NaN; kw...) == [1]       # held for good
        end
    end

    @testset "refractory period next to a whole number of steps" begin
        @test Dewdrop._refrac_arm(2.0005, 1.0) == 2.0 && Dewdrop._refrac_arm(2.0015, 1.0) == 3.0
        @test Dewdrop._refrac_arm(1.9995, 1.0) == 2.0 && Dewdrop._refrac_arm(Inf, 0.1) == Inf
        @test Dewdrop._refrac_arm(0.0, 0.1) === 0.0
        @test Dewdrop._refrac_arm(2, 0.1f0) isa Float32                # a hook may return any number type
        @test Dewdrop._refrac_arm(Dewdrop.refractory(WideRefracLIF()), 0.01f0) isa Float32
        for (tref, dt, held) in (                                      # each quotient is exact, and above what rounding can add
                (64.0000152587890625f0, 1 / 128.0f0, 8193), (131072.03125f0, 1.0f0, 131_073),
                (Float16(256.5), Float16(1), 257), (Float16(4.008), Float16(1 / 32), 129), (Float16(1.0e-7), Float16(8), 1),
            )
            @test Dewdrop._refrac_arm(tref, dt) == held * dt
        end
    end

    @testset "a spike sets a whole number of steps and the timer counts down" begin
        lif(tref) = LIF(; τ = 1, EL = 0, Vθ = 1, Vr = 0, R = 1, tref)
        for (model, dt, held) in (
                (lif(Float16(142.56)), Float16(0.297), 480),
                (lif(Float16(0.6)), Float16(0.2), 3),
                (lif(2051.1f0), 0.129f0, 15_900),
                (WideRefracLIF(), 0.01f0, 100_000),
                (lif(-2.0), 1.0, 0),
                (lif(419430.71875f0), 0.025f0, 16_777_228),
            )
            net = DewdropNetwork(model, 1; input = oftype(dt, 1000), tspan = (0, 2dt))
            integ = init(net, FixedStep(dt))
            step!(integ)
            @test only(integ.spiked)
            @test only(integ.state.state.refrac) == held * dt
            step!(integ)
            @test only(integ.spiked) == (held == 0)
            held > 0 && @test 0 < only(integ.state.state.refrac) < held * dt
        end
    end

    @testset "an idle Float16 timer stays at zero and an undefined one keeps the neuron silent" begin
        lif = LIF(; τ = 1, EL = 0, Vθ = 1, Vr = 0, R = 1, tref = Float16(NaN))
        net = DewdropNetwork(lif, 2; input = Float16[0, 3], tspan = (0, 2))
        sol = solve(net, FixedStep(Float16(1)))
        @test sol.spike_count == [0, 1]
        @test iszero(sol.state.state.refrac[1])
        @test isnan(sol.state.state.refrac[2])
    end

    @testset "the refractory timer keeps its number type, and the soft one snaps to whole steps" begin
        @test Dewdrop._refrac_arm(2.0, 0.1f0) isa Float32
        @test Dewdrop._soft_tick(16384.00390625f0, 1.0f0) == 16383               # rounding grows with the time that is left
        @test Dewdrop._soft_tick(Float16(255.5), Float16(1)) == 254
    end

    @testset "a long refractory period ends in `Float16` too" begin
        lif = LIF(; map(Float16, (; τ = 0.001, EL = 0, Vθ = 1, Vr = 0, R = 1, tref = 2.098))...)      # 2097 steps
        net = DewdropNetwork(lif, 1; input = Float16(3), tspan = (0.0, 5.0))
        for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 1))
            @test only(solve(net, FixedStep(Float16(0.001)); progress = false, kw...).spike_count) == 3
        end
    end

    @testset "custom schedule (arbitrary order/subset honoured)" begin
        dt, tend = 0.1, 500.0
        # omitting the no-op synapse phases reproduces the default schedule exactly
        minimal = Schedule(:integrate, :threshold, :reset, :record)
        sol_min = solve(DewdropNetwork(m, 1; input = 0.5, tspan = (0.0, tend), schedule = minimal), FixedStep(dt))
        sol_def = solve(DewdropNetwork(m, 1; input = 0.5, tspan = (0.0, tend)), FixedStep(dt))
        @test only(sol_min.spike_count) == only(sol_def.spike_count)
        @test only(sol_def.spike_count) > 0
        # dropping :reset → a supra-threshold unit never resets and fires (nearly) every
        # step after crossing → far more spikes. Pins that the unroll honours the subset.
        noreset = Schedule(:integrate, :threshold, :record)
        sol_nr = solve(DewdropNetwork(m, 1; input = 0.5, tspan = (0.0, tend), schedule = noreset), FixedStep(dt))
        @test only(sol_nr.spike_count) > 10 * only(sol_def.spike_count)
    end

    @testset "float-type propagation (Float32 end-to-end)" begin
        m32 = LIF(; τ = 20.0f0, EL = -70.0f0, Vθ = -50.0f0, Vr = -60.0f0, R = 100.0f0, tref = 2.0f0)
        # integer tspan is coerced to the model's float type
        prob = DewdropNetwork(m32, 4; input = 0.1f0, tspan = (0, 50))
        @test prob.tspan isa Tuple{Float32, Float32}
        sol = solve(prob, FixedStep(0.1f0))
        @test eltype(sol.state.state.V) === Float32
        V∞ = Dewdrop.asymptote(m32, 0.1f0)
        @test V∞ isa Float32
        Vfinal = V∞ + (-70.0f0 - V∞) * exp(-50.0f0 / m32.τ)
        @test all(v -> isapprox(v, Vfinal; atol = 1.0f-2), sol.state.state.V)
    end
end
