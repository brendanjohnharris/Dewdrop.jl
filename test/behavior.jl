using Dewdrop
using Test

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

# Engine behaviours not covered by the subthreshold / f-I tests: the CommonSolve verb
# interface, solution metadata, the exact refractory branch semantics, custom schedules,
# float-type propagation.
@testset "engine behaviour" begin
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

    @testset "refractory period next to a whole number of steps" begin
        @test Dewdrop._refrac_arm(2.0005, 1.0) == 2.0 && Dewdrop._refrac_arm(2.0015, 1.0) == 3.0
        @test Dewdrop._refrac_arm(1.9995, 1.0) == 2.0 && Dewdrop._refrac_arm(Inf, 0.1) == Inf
        @test Dewdrop._refrac_arm(0.0, 0.1) === 0.0
        @test Dewdrop._refrac_arm(2, 0.1f0) isa Float32                # a hook may return any number type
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
