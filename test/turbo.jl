@testitem "Turbo backend (LoopVectorization extension)" begin
    using LoopVectorization        # activates DewdropLoopVectorizationExt → registers the Turbo kernels

    # The `Turbo` backend (SIMD via LoopVectorization): the dense membrane/threshold/reset is replaced by
    # a `@turbo`-vectorised kernel chosen per model (`turbo_kernel`), the rest of the step stays scalar.
    # Spike-IDENTICAL to `Serial` (V differs only at the SIMD-exp ULP level), CPU-only, opt-in. NOTE: this
    # file `using LoopVectorization`, so it must come AFTER test/backends.jl (which assumes no ext).

    # the kernel that the guide gives as an example, as it is written there
    module TurboGuide
    using Dewdrop
    @neuron MyLIF begin
        @parameters τ = 20.0f0 EL = 0.0f0 Vθ = 20.0f0 Vr = 5.0f0 R = 1.0f0 tref = 2.0f0
        @state V refrac
        @asymptote EL + R * I
        @resistance R
        @timeconstant τ
        @threshold V ≥ Vθ
        @reset Vr
        @refractory tref
    end
    for code in eachmatch(r"```julia\r?\n(.*?)```"s, read(joinpath(pkgdir(Dewdrop), "docs", "src", "guide", "turbo.md"), String))
        occursin("_turbo_mylif!", code[1]) && include_string(@__MODULE__, code[1])
    end
    end

    @test Dewdrop._turbo_available()                 # the extension loaded
    @test Dewdrop.supports_turbo(AdEx) && Dewdrop.supports_turbo(LIF)
    @test Dewdrop.turbo_kernel(AdEx) !== nothing && Dewdrop.turbo_kernel(LIF) !== nothing

    # spike-identical to Serial, for the built-in supported families
    function check(model, name; T = 300.0, dt = 0.1f0, N = 2000)
        conn = fixed_prob(Dewdrop.CPU(), N, N, 0.05f0; weight = 0.05f0, delay = steps(2), seed = UInt64(1))
        prob = DewdropNetwork(
            model, N; input = 400.0f0, tspan = (0.0f0, Float32(T)),
            projection = Projection(CurrentSynapse(τ = 5.0f0), conn)
        )
        ss = solve(prob, FixedStep(dt); backend = Serial(), v0 = (-70.0f0, -50.0f0))
        st = solve(prob, FixedStep(dt); backend = Turbo(), v0 = (-70.0f0, -50.0f0))
        @testset "$name: Turbo ≡ Serial (spike-identical)" begin
            @test sum(ss.spike_count) > 0
            @test st.spike_count == ss.spike_count                       # identical spike trains
            @test maximum(abs.(st.state.state.V .- ss.state.state.V)) < 0.5f0   # V close (SIMD-exp ULP)
        end
    end
    check(
        AdEx(;
            C = 200.0f0, gL = 10.0f0, EL = -70.0f0, VT = -50.0f0, ΔT = 2.0f0, Vr = -58.0f0,
            Vpeak = -40.0f0, a = 0.0f0, b = 40.0f0, τw = 100.0f0, tref = 0.0f0
        ), "AdEx"
    )
    check(LIF(; τ = 20.0f0, EL = -70.0f0, Vθ = -50.0f0, Vr = -60.0f0, R = 0.1f0, tref = 2.0f0), "LIF")

    @testset "the kernel in the guide gives the spikes of Serial (tref = $tref)" for tref in (0.0f0, 2.0f0, 120.0f0, NaN32)
        net = DewdropNetwork(TurboGuide.MyLIF(; tref), 20; input = collect(range(15.0f0, 900.0f0; length = 20)), tspan = (0, 125))
        fired(backend) = solve(net, FixedStep(0.01f0); backend, record = (s = Spikes(),), progress = false).record.s.data
        @test fired(Turbo()) == fired(Serial()) && any(fired(Turbo()))
    end

    @testset "refractory period lasts ceil(tref / dt) steps ($T, dt = $dt)" for T in (Float64, Float32), dt in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
        trefs = 0.5:0.5:20.0
        lif(tref) = LIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(0), R = T(1), tref = T(tref))
        adex(tref) = AdEx(; C = T(200), gL = T(10), EL = T(-70), VT = T(-50), ΔT = T(2), Vr = T(-58), Vpeak = T(-40), a = T(0), b = T(0), τw = T(100), tref = T(tref))
        function clamped(model)            # refires on its first free step, so an interval is the clamped steps plus one
            net = DewdropNetwork(model, 9; input = T(1.0e7), tspan = (T(0), T(3 * (20 + dt))))
            fired = solve(net, FixedStep(T(dt)); backend = Turbo(), record = (spikes = Spikes(),)).record.spikes.data
            return unique(reduce(vcat, [diff(findall(row)) for row in eachrow(fired)])) .- 1
        end
        expected = [[ceil(Int, rationalize(t) / rationalize(dt))] for t in trefs]
        @test clamped.(lif.(trefs)) == expected
        @test clamped.(adex.(trefs)) == expected
        for model in (lif, adex), (tref, steps) in (12_000 * dt => [1, 12_002], NaN => [1])       # a long period; held for good
            net = DewdropNetwork(model(tref), 9; input = T(1.0e7), tspan = (0, 12_500 * dt))
            fired = solve(net, FixedStep(T(dt)); backend = Turbo(), record = (spikes = Spikes(),), progress = false).record.spikes.data
            @test all(row -> findall(row) == steps, eachrow(fired))
        end

        @testset "a long timer decreases while an idle timer stays at zero" begin
            tref = T(2^26 * dt)                              # one step is smaller than the spacing in Float32
            for model in (lif, adex)
                net = DewdropNetwork(model(tref), 2; input = T[0, 1.0e7], tspan = (0, 2dt))
                integ = init(net, FixedStep(T(dt)); backend = Turbo())
                step!(integ)
                @test integ.state.state.refrac == T[0, tref]
                step!(integ)
                @test iszero(integ.state.state.refrac[1])
                @test 0 < integ.state.state.refrac[2] < tref
            end
        end
    end

    # COBA is handled too (the kernel reads gtot)
    @testset "a long refractory period ends in `Float16` too" begin
        half(M; kw...) = M(; map(Float16, values(kw))...)            # 2097 steps
        lif = half(LIF; τ = 0.001, EL = 0, Vθ = 1, Vr = 0, R = 1, tref = 2.098)
        adex = half(AdEx; C = 0.001, gL = 1, EL = 0, VT = 1, ΔT = 1, Vr = 0, Vpeak = 2, a = 0, b = 0, τw = 1, tref = 2.098)
        for model in (lif, adex)
            net = DewdropNetwork(model, 1; input = Float16(9), tspan = (0.0, 5.0))
            count(backend) = only(solve(net, FixedStep(Float16(0.001)); backend, progress = false).spike_count)
            @test count(Turbo()) == count(Serial()) == 3
        end
    end

    @testset "Turbo with COBA conductance synapses" begin
        m = LIF(; τ = 20.0f0, EL = -60.0f0, Vθ = -50.0f0, Vr = -60.0f0, R = 1.0f0, tref = 5.0f0)
        conn = fixed_prob(Dewdrop.CPU(), 1000, 1000, 0.05f0; weight = 0.6f0, delay = steps(1), seed = UInt64(2))
        ampa = ConductanceSynapse(τ = 5.0f0, Erev = 0.0f0)
        input(syn, weight) = Projection(
            SynapticInput(syn, PoissonDrive(; rate = 0.5f0, weight, seed = 3), 1:500), Dewdrop._empty_csr(Dewdrop.CPU(), 1000)
        )
        # the network's own spikes; and an input through a synapse with accumulators, and through one without
        fired = map(((), (input(ampa, 0.1f0),), (input(DeltaSynapse(), 2.0f0),))) do more
            prob = DewdropNetwork(m, 1000; input = 0.0f0, tspan = (0.0f0, 150.0f0), projections = (Projection(ampa, conn), more...))
            ss = solve(prob, FixedStep(0.1f0); backend = Serial(), v0 = (-60.0f0, -50.0f0))
            st = solve(prob, FixedStep(0.1f0); backend = Turbo(), v0 = (-60.0f0, -50.0f0))
            @test st.spike_count == ss.spike_count
            return sum(ss.spike_count)
        end
        @test allunique(fired)                           # the inputs arrive
    end

    @testset "Turbo adds currents and conductances in Float32" begin
        a, x = Float32(2^24), 2.0^24 + 1
        m = LIF(1.0f0, 0.0f0, 2.0f0, 0.0f0, 1.0f0, 0.0f0)
        stimuli = (
            ConstantCurrent(x), FunctionalConductance(t -> 1.0; Erev = x), FunctionalConductance(t -> x; Erev = 0.0),
        )
        net = DewdropNetwork(m, 1; input = -2a, tspan = (0, 1), stimuli)
        record = (; i = Trace(:itot), g = Trace(:gtot))
        r = solve(net, FixedStep(1.0f0); backend = Turbo(), record, progress = false).record
        @test only(r.i.data) == 0                         # both the constant and the reversal current round to a
        @test only(r.g.data) == a
    end

    @testset "Turbo rounds a kick before adding it to a Float32 voltage" begin
        m = LIF(; τ = 1.0f0, EL = 0.0f0, Vθ = 2.0f0, Vr = 0.0f0, R = 1.0f0, tref = 0.0f0)
        kick = FunctionalKick(t -> 2.0^24 + 1)             # rounds to 2^24 in Float32
        net = DewdropNetwork(m, 1; input = 0.0f0, tspan = (0, 1), stimuli = kick)
        sol = solve(net, FixedStep(1.0f0); backend = Turbo(), v0 = -2.0f0^24, progress = false)
        @test only(sol.state.state.V) == 0
    end

    @testset "Turbo with an input from the first step on" begin
        prob = DewdropNetwork(
            LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0), 1;
            input = 0.0, tspan = (0.0, 0.3), stimuli = step_input(; amplitude = 2.0)
        )
        sol = solve(prob, FixedStep(0.1); backend = Turbo(), record = (i = Trace(:itot),))
        @test vec(sol.record.i.data) == [2.0, 2.0, 2.0]
        @test sol.tspan == (0.0, 0.3)
        late = DewdropNetwork(prob.model, 1; input = 0.0, tspan = (0.69, 3.19), stimuli = step_input(; amplitude = 2.0, t0 = 1.59))
        i = solve(late, FixedStep(0.1); backend = Turbo(), record = (i = Trace(:itot),)).record.i.data
        @test findfirst(>(0), vec(i)) == 10                      # step 10 starts at 1.59, up to rounding
    end

    @testset "with-extension error paths" begin
        m = AdEx(;
            C = 200.0f0, gL = 10.0f0, EL = -70.0f0, VT = -50.0f0, ΔT = 2.0f0, Vr = -58.0f0,
            Vpeak = -40.0f0, a = 0.0f0, b = 40.0f0, τw = 100.0f0, tref = 0.0f0
        )
        # unsupported model → clear error
        fns = FNSNeuron()
        pf = DewdropNetwork(fns, 32; input = 0.5, tspan = (0.0, 10.0))
        @test_throws Exception init(pf, FixedStep(0.1); backend = Turbo())
        # a :noise stimulus → unsupported under Turbo, by either route (the step has no `_apply_noises!`,
        # so a guard that only tested the `noise` field let the `stimuli =` route through silently)
        pn = DewdropNetwork(m, 32; input = 400.0f0, tspan = (0.0f0, 10.0f0), noise = WhiteNoise(1.0f0))
        @test_throws Exception init(pn, FixedStep(0.1f0); backend = Turbo())
        ps = DewdropNetwork(m, 32; input = 400.0f0, tspan = (0.0f0, 10.0f0), stimuli = (WhiteNoise(1.0f0),))
        @test_throws Exception init(ps, FixedStep(0.1f0); backend = Turbo())
        # a non-noise stimulus stays supported
        pc = DewdropNetwork(m, 32; input = 400.0f0, tspan = (0.0f0, 10.0f0), stimuli = (TimedArray(fill(1.0f0, 101)),))
        @test init(pc, FixedStep(0.1f0); backend = Turbo()) isa Dewdrop.DewdropIntegrator
        # deprecated step alias also reaches Turbo
        @test sum(
            solve(
                DewdropNetwork(m, 64; input = 400.0f0, tspan = (0.0f0, 30.0f0)),
                FixedStep(0.1f0); step = :turbo, v0 = (-70.0f0, -50.0f0)
            ).spike_count
        ) ≥ 0
    end
end
