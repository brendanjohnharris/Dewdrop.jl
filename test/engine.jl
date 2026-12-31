# The fixed-step engine behind the CommonSolve verbs (init/step!/solve!/
# solve), driving a single LIF population. Validated in the SUBTHRESHOLD regime: with
# constant sub-rheobase input the engine must reproduce the exact analytic trajectory
# and never spike.
@testitem "CommonSolve engine (subthreshold)" tags = [:fast] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    N = 5
    I = 0.1            # sub-rheobase: V∞ = -60 < Vθ = -50  → no spikes
    dt = 0.1
    tend = 50.0
    V∞ = Dewdrop.asymptote(m, I)

    prob = DewdropNetwork(m, N; input = I, tspan = (0.0, tend))
    integ = init(prob, FixedStep(dt))

    # initial conditions: V = EL, refrac = 0, t = 0, n = 0
    @test all(==(-70.0), integ.state.state.V)
    @test all(==(0.0), integ.state.state.refrac)
    @test integ.t == 0.0
    @test integ.n == 0

    # one step advances (n, t) and integrates V via the exact propagator
    step!(integ)
    @test integ.n == 1
    @test integ.t ≈ dt
    @test all(v -> v ≈ V∞ + (-70.0 - V∞) * exp(-dt / m.τ), integ.state.state.V)

    # `solve` runs a fresh integrator to tend; below rheobase → no spikes; the final V
    # matches the exact analytic value.
    sol = solve(prob, FixedStep(dt))
    @test sol.nsteps == round(Int, tend / dt)
    @test all(iszero, sol.spike_count)
    Vfinal = V∞ + (-70.0 - V∞) * exp(-tend / m.τ)
    @test all(v -> isapprox(v, Vfinal; atol = 1.0e-6), sol.state.state.V)

    # the schedule is the public, inspectable guarantee the engine executes
    @test Dewdrop.phases(prob.schedule) == (:deliver, :integrate, :threshold, :reset, :propagate, :record)
end

# The fixed-step loop runs millions of times, so the step must be allocation-free:
# this also pins that the Val-dispatched schedule unrolls and the phases stay type-stable.
@testitem "step! is allocation-free" tags = [:fast] begin
    let
        m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
        integ = init(DewdropNetwork(m, 64; input = 0.5, tspan = (0.0, 10.0)), FixedStep(0.1))
        step!(integ)            # warm
        step!(integ)
        @test @allocated(step!(integ)) == 0

        # and with a projection: a small connected network must not pay the scatter's `@threads`
        # dispatch (see `_SCATTER_MIN_PER_THREAD`), which an unconnected network never exercises
        conn = fixed_prob(Dewdrop.CPU(), 64, 64, 0.1; weight = 0.5, delay = steps(3), seed = UInt64(1))
        ci = init(
            DewdropNetwork(
                m, 64; input = 0.5, tspan = (0.0, 10.0),
                projections = (Projection(CurrentSynapse(τ = 5.0), conn),)
            ), FixedStep(0.1)
        )
        for _ in 1:5
            step!(ci)
        end
        @test @allocated(step!(ci)) == 0
    end
end

# Step `n` begins at `tspan[1] + n*dt`; a window that is not a whole number of steps is rounded at its end.
@testitem "a run starts at tspan[1] and ends with a step" begin
    lif(T) = LIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(10), R = T(1), tref = T(2))
    solved(tspan, dt; kw...) = solve(DewdropNetwork(lif(typeof(dt)), 2; input = 0, tspan), FixedStep(dt); kw...)
    for kw in ((;), (; batch = 2))
        @test solved((0.0, 10.04), 0.1; kw...).tspan == (0.0, 100 * 0.1)
        @test solved((0.0, 9.96), 0.1; kw...).tspan == (0.0, 100 * 0.1)
        @test solved((5.0, 15.04), 0.1; kw...).tspan == (5.0, 5.0 + 100 * 0.1)
        for tspan in ((0.0, 0.3), (0.1, 0.7), (100.0, 200.0), (-50.0, 50.0))         # whole numbers of steps
            @test solved(tspan, 0.1; kw...).tspan == tspan
            @test solved(Float32.(tspan), 0.1f0; kw...).tspan == Float32.(tspan)
        end
    end
    # a run stopped early covers the steps it took
    integ = init(DewdropNetwork(lif(Float64), 2; input = 0, tspan = (5.0, 15.0)), FixedStep(0.1))
    foreach(_ -> step!(integ), 1:30)
    @test integ.t ≈ 8.0
    @test DewdropSolution(integ).tspan == (5.0, integ.t)
end
