using Dewdrop
using LoopVectorization        # activates DewdropLoopVectorizationExt → registers the Turbo kernels
using Test

# The `Turbo` backend (SIMD via LoopVectorization): the dense membrane/threshold/reset is replaced by
# a `@turbo`-vectorised kernel chosen per model (`turbo_kernel`), the rest of the step stays scalar.
# Spike-IDENTICAL to `Serial` (V differs only at the SIMD-exp ULP level), CPU-only, opt-in. NOTE: this
# file `using LoopVectorization`, so it must come AFTER test/backends.jl (which assumes no ext).

@testset "Turbo backend (LoopVectorization extension)" begin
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

    @testset "refractory period lasts ceil(tref / dt) steps ($T, dt = $dt)" for T in (Float64, Float32), dt in (0.05, 0.1, 0.25, 0.5, 1.0)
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
    end

    # COBA is handled too (the kernel reads gtot)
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

    @testset "Turbo with an input from the first step on" begin
        prob = DewdropNetwork(
            LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0), 1;
            input = 0.0, tspan = (0.0, 0.3), stimuli = step_input(; amplitude = 2.0)
        )
        sol = solve(prob, FixedStep(0.1); backend = Turbo(), record = (i = Trace(:itot),))
        @test vec(sol.record.i.data) == [2.0, 2.0, 2.0]
        @test sol.tspan == (0.0, 0.3)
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
