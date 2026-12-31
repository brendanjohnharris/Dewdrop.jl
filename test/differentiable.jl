# The `Differentiable` backend swaps the discontinuous spike for a smooth fast-sigmoid surrogate + soft
# reset + real-valued count, so a scalar loss is back-propagatable to the model parameters through the
# whole time loop (surrogate-gradient training / gradient-based fitting). It is a SEPARATE step path; the
# default backends stay bit-identical (covered by backends.jl `Serial ≡ Fused`).

@testitem "differentiable backend (surrogate-gradient training)" begin
    using Dewdrop: Differentiable, duration

    using ForwardDiff

    # an unconnected LIF population driven above threshold; tref = 0 (conventional for surrogate training).
    build(R) = DewdropNetwork(
        LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = R, tref = 0.0),
        8; input = 30.0, tspan = (0.0, 300.0)
    )
    rate(R; β = 25.0) = let s = solve(build(R), FixedStep(0.1); backend = Differentiable(β = β))
        sum(s.spike_count) / (8 * duration(s))
    end

    @testset "an input function may serve dual numbers alone" begin
        both(i, t::ForwardDiff.Dual) = 2 + t
        both(i, t, b) = 9 + t
        member(i, t::ForwardDiff.Dual, b) = 2b + t
        net(f, R) = DewdropNetwork(LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R, tref = 0.0), 1; input = 1.0, tspan = (0.0, 1.0), stimuli = FunctionalCurrent(f))
        V(f) = ForwardDiff.derivative(R -> sum(solve(net(f, R), FixedStep(0.1); backend = Differentiable(β = 0.05)).spike_count), 1.0)
        @test V(both) == V(member) == V((i, t) -> 2 + t)
    end

    @testset "default eltype is unchanged (the bit-identical guarantee)" begin
        s = solve(build(1.0), FixedStep(0.1))                  # default (Auto) backend
        @test eltype(s.spike_count) == Int                     # Bool/Int preserved for every non-Differentiable run
    end

    @testset "runs with a real-valued surrogate count" begin
        s = solve(build(1.0), FixedStep(0.1); backend = Differentiable())
        @test eltype(s.spike_count) <: AbstractFloat           # surrogate count is real-valued (not Int)
        @test all(isfinite, s.spike_count)
        @test rate(1.0) > 0                                    # the population actually fires (surrogate)
    end

    @testset "surrogate rate is monotone in R" begin
        @test rate(0.9) < rate(1.0) < rate(1.2)                # higher R → higher V∞ → higher rate
    end

    @testset "ForwardDiff gradient matches finite differences (through the real solve)" begin
        R0 = 1.0
        g_ad = ForwardDiff.derivative(rate, R0)
        h = 1.0e-4
        g_fd = (rate(R0 + h) - rate(R0 - h)) / (2h)
        @test isfinite(g_ad) && g_ad > 0
        @test g_ad ≈ g_fd rtol = 1.0e-5
    end

    @testset "gradient descent reduces a fit-to-rate loss" begin
        target = 0.6 * rate(1.0)                               # a reachable target
        loss(R) = (rate(R) - target)^2
        R = 1.0
        l0 = loss(R)
        for _ in 1:20
            R -= 6.0 * ForwardDiff.derivative(loss, R)
        end
        @test loss(R) < l0 / 5                                 # ≥5× loss reduction
    end

    @testset "refractory period lasts ceil(tref / dt) steps (dt = $dt)" for dt in (0.05, 0.1, 0.25, 0.5, 1.0)
        # β this large saturates the surrogate at exactly 0 and 1; anything in between would re-arm the timer
        function clamped(R::T, tref) where {T}
            m = LIF(; τ = T(20.0), EL = T(0.0), Vθ = T(20.0), Vr = T(0.0), R = R, tref = T(tref))
            net = DewdropNetwork(m, 1; input = T(1.0e6), tspan = (0.0, 3 * (tref + 2dt)))     # refires on its first free step
            integ = init(net, FixedStep(dt); backend = Differentiable(; β = 200.0))
            spikes = [(step!(integ); ForwardDiff.value(only(integ.spiked))) for _ in 1:integ.nsteps]
            return unique(diff(findall(==(1), spikes))) .- 1
        end
        trefs = 0.5:0.5:20.0
        expected = [[ceil(Int, rationalize(t) / rationalize(dt))] for t in trefs]
        for R in (1.0, 1.0f0, ForwardDiff.Dual(1.0, 1.0))
            @test clamped.(R, trefs) == expected
        end
    end

    @testset "a rate may be a dual number, although a Poisson draw has no gradient" begin
        function spikes(rate, T = Float64)
            m = LIF(; map(T, (; τ = 1, EL = 0, Vθ = 1, Vr = 0, R = 1, tref = 0))...)
            net = DewdropNetwork(m, 1; input = T(0), tspan = (0, 1), stimuli = InhomogeneousPoisson(rate; weight = 0.1))
            return only(solve(net, FixedStep(T(0.125)); backend = Differentiable(; β = T(1))).spike_count)
        end
        for form in (identity, r -> fill(r, 1, 8), r -> (t -> r))
            @test spikes(form(2.0)) > 0 && ForwardDiff.derivative(spikes ∘ form, 2.0) == 0
        end
        @test spikes(t -> ForwardDiff.Dual(2.0, 1.0), Float32) == spikes(t -> 2.0, Float32)
    end

    @testset "a refractory period is a whole number of steps, which has no gradient" begin
        function timer(tref::T) where {T}                      # 9 steps after the spike of the first step
            m = LIF(; τ = T(20.0), EL = T(0.0), Vθ = T(20.0), Vr = T(0.0), R = T(1.0), tref)
            net = DewdropNetwork(m, 1; input = 1.0e6, tspan = (0.0, 1.0))
            return only(solve(net, FixedStep(0.1); backend = Differentiable(; β = 30.0)).state.state.refrac)
        end
        @test timer(2.05) == timer(2.1) ≈ 1.2 && timer(2.15) ≈ 1.3
        @test ForwardDiff.derivative(timer, 2.05) == 0
        @test timer(ForwardDiff.Dual(0.0, 1.0)) == timer(0.0) == 0
    end

    @testset "a partial spike arms the refractory timer in part, with a gradient" begin
        function timers(R)                                     # the first of three steps spikes in part
            m = LIF(; τ = 1.0, EL = 0.0, Vθ = 0.0, Vr = -1.0, R, tref = 5.0)
            integ = init(DewdropNetwork(m, 1; input = 1.0, tspan = (0.0, 3.0)), FixedStep(1.0); backend = Differentiable(; β = 1.0))
            return [(step!(integ); only(integ.state.state.refrac)) for _ in 1:3]
        end
        spike(R) = 1 / (1 + exp(-R * (1 - exp(-1))))
        @test timers(1.0) ≈ 5 * spike(1.0) .- (0:2)
        @test ForwardDiff.derivative(timers, 1.0) ≈ fill(5 * ForwardDiff.derivative(spike, 1.0), 3)
    end

    @testset "a partial spike keeps fractions of a step beyond rounding" begin
        for (tref, armed, remaining) in (
                (2, 1.75, 0.75), (2, 1.0005, 0.0), (2, 1.0015, 0.0015),
                (32_768, 16384.00390625f0, 16383.0f0),
                (32_768, 16384.005859375f0, 16383.005859375f0),
                (10_000, 5000.00146484375f0, 4999.0f0),
                (511, Float16(255.5), Float16(254)),
            )
            T = typeof(armed)
            p = Float64(armed) / tref
            EL = T(log(p / (1 - p)))                         # a spike of size p at rest
            m = LIF(; τ = 1, EL, Vθ = 0, Vr = 0, R = 1, tref)
            net = DewdropNetwork(m, 1; input = zero(T), tspan = (0, 2))
            integ = init(net, FixedStep(one(T)); backend = Differentiable(; β = 1.0))
            step!(integ)
            @test only(integ.state.state.refrac) ≈ armed rtol = 1.0e-12
            step!(integ)
            spike = iszero(remaining) ? 0.5 : 0.0             # reset is at threshold
            @test only(integ.spiked) == spike
            @test only(integ.state.state.refrac) ≈ remaining + spike * tref rtol = 1.0e-12
        end
    end

    @testset "a spike holds the neuron until the refractory time is over" begin
        function spikes(T; tref, dt = 1, β = 200, nsteps = 5)
            m = LIF(; map(T, (; τ = 1, EL = 0, Vθ = 1, Vr = 0, R = 1, tref))...)
            integ = init(DewdropNetwork(m, 1; input = T(1.0e3), tspan = (0, nsteps * dt)), FixedStep(T(dt)); backend = Differentiable(; β = T(β)))
            return [(step!(integ); Float64(only(integ.spiked))) for _ in 1:nsteps]
        end
        for T in (Float64, Float32)
            @test spikes(T; tref = 2, β = 0.0005)[1:2] ≈ [1 / (1 + exp(-0.0005 * (1.0e3 * (1 - exp(-1)) - 1))), 0]     # 1.15 of 2 steps
            @test spikes(T; tref = NaN) ≈ spikes(T; tref = Inf) ≈ [1, 0, 0, 0, 0]
            for (tref, dt) in ((5, 1 // 10), (2, 1 // 10), (3, 1 // 100), (1 // 4, 1 // 10), (100, 1 // 100))
                held = ceil(Int, tref / dt)                          # from the end of the last on, it spikes in part, as at any potential
                @test findall(>(0), spikes(T; tref, dt, β = 20, nsteps = held + 1)) == [1, held + 1]
            end
        end
    end

    @testset "connected surrogate-gradient training (trainable weights)" begin
        # a recurrent CUBA net at surrogate-training params. The whole net is built at eltype T so a
        # ForwardDiff `Dual` flows through the state, the synapse accumulators, the delay ring, and the
        # surrogate-WEIGHTED scatter: gradients reach the synaptic weights.
        function netspikes(; R, w, N = 12, β = 25.0)
            T = promote_type(typeof(R), typeof(w))
            m = LIF(; τ = T(20.0), EL = T(0.0), Vθ = T(20.0), Vr = T(0.0), R = T(R), tref = T(0.0))
            conn = fixed_prob(Dewdrop.CPU(), N, N, 0.3; weight = T(w), delay = steps(1), seed = UInt64(1), allow_self = false)
            prob = DewdropNetwork(
                m, N; input = T(30.0), tspan = (0.0, 150.0),
                projections = (Projection(CurrentSynapse(; τ = T(5.0)), conn),)
            )
            return sum(solve(prob, FixedStep(0.1); backend = Differentiable(; β = β)).spike_count)
        end
        @test netspikes(; R = 1.0, w = 0.3) > 0                              # the connected net fires
        # gradient w.r.t. a synaptic WEIGHT flows through the surrogate-weighted scatter; matches finite diff
        gw = ForwardDiff.derivative(w -> netspikes(; R = 1.0, w = w), 0.3)
        h = 1.0e-4
        gw_fd = (netspikes(; R = 1.0, w = 0.3 + h) - netspikes(; R = 1.0, w = 0.3 - h)) / (2h)
        @test isfinite(gw)
        @test abs(gw) > 0
        @test gw ≈ gw_fd rtol = 1.0e-4
        # gradient w.r.t. a neuron parameter through the connected path
        gR = ForwardDiff.derivative(R -> netspikes(; R = R, w = 0.3), 1.0)
        @test isfinite(gR) && gR > 0
    end

    @testset "streaming drives fire on the surrogate path too" begin
        # A `PoissonSource` generates its events in the once-per-step `_synprestep!` hook. The surrogate
        # step is written from `_fused_unit!`, so omitting that hook leaves the drive silent and the
        # network trains against an input that is not there.
        N, next = 12, 16
        ext = Dewdrop.SparseCSR(
            Dewdrop.CPU(), [(i, j, 1.5, 1) for i in 1:next for j in 1:N]; npre = next, npost = N
        )
        driven(rate, bk) = sum(
            solve(
                DewdropNetwork(
                    LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 0.0),
                    N; input = 0.0, tspan = (0.0, 200.0),
                    projection = Projection(
                        Dewdrop.PoissonSource(CurrentSynapse(; τ = 5.0), ext; rate = rate, seed = UInt64(3)),
                        Dewdrop._empty_csr(Dewdrop.CPU(), N)
                    )
                ), FixedStep(0.1); backend = bk, progress = false
            ).spike_count
        )
        @test driven(200.0, Fused()) > 0                        # the drive alone makes the net fire
        @test driven(200.0, Differentiable()) > 0               # ...and it is not silently dropped here
        # the surrogate sums fractional spikes, so it does not match the hard count; what must hold is
        # that the drive actually reaches the membrane, i.e. more drive gives more surrogate spiking.
        @test driven(300.0, Differentiable()) > driven(200.0, Differentiable())
    end

    @testset "an input from the start of the run includes the first step" begin
        function trace(; kw...)
            prob = DewdropNetwork(LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 0.0), 2; tspan = (0.0, 0.3), kw...)
            return solve(prob, FixedStep(0.1); backend = Differentiable(), record = (V = Trace(:V),)).record.V.data
        end
        @test trace(; input = 0.0, stimuli = step_input(; amplitude = 30.0)) == trace(; input = 30.0)
        drive = PoissonDrive(; rate = 20.0, weight = 0.5, seed = 3)                    # as itself, and through a synapse
        through = Projection(SynapticInput(DeltaSynapse(), drive, 1:2), Dewdrop._empty_csr(Dewdrop.CPU(), 2))
        @test trace(; input = 0.0, projection = through) == trace(; input = 0.0, drive) != trace(; input = 0.0)
    end

    @testset "gradient with respect to the weight of an input through a synapse" begin
        function count(weight::T) where {T}
            stim = InhomogeneousPoisson([0.1, 0.4]; weight, seed = 4)
            net = DewdropNetwork(
                LIF(; τ = T(20.0), EL = T(0.0), Vθ = T(20.0), Vr = T(0.0), R = T(1.0), tref = T(0.0)), 2;
                input = 12.0, tspan = (0.0, 100.0),
                projection = Projection(SynapticInput(ConductanceSynapse(; τ = 5.0, Erev = 60.0), stim, 1:2), Dewdrop._empty_csr(Dewdrop.CPU(), 2))
            )
            return sum(solve(net, FixedStep(0.1); backend = Differentiable(; β = 0.5), progress = false).spike_count)
        end
        h = 1.0e-6
        @test ForwardDiff.derivative(count, 0.1) ≈ (count(0.1 + h) - count(0.1 - h)) / 2h rtol = 1.0e-5
        @test count(0.2) > count(0.1)
    end

    @testset "error paths (CPU-only, no plastic projections, canonical for now)" begin
        conn = fixed_prob(Dewdrop.CPU(), 8, 8, 0.2; weight = 0.5, delay = steps(1), seed = UInt64(1))
        plastic = DewdropNetwork(
            LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 0.0),
            8; input = 30.0, tspan = (0.0, 10.0),
            projection = Projection(DeltaSynapse(), conn; plasticity = STDP(; Aplus = 0.01, Aminus = 0.01, τplus = 20.0, τminus = 20.0))
        )
        @test_throws Exception init(plastic, FixedStep(0.1); backend = Differentiable())  # plastic scatter is a separate path
    end
end

@testitem "training refuses a number type without a derivative rule" tags = [:fast] begin
    struct Tracked <: Real end
    @test_throws "no derivative rule" Dewdrop._with_gradient(1.0, Tracked())
    @test Dewdrop._with_gradient(1.0, 2.0) === 1.0
end
