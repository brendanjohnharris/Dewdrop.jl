@testitem "differentiable backend (surrogate-gradient training)" begin
    using Dewdrop: Differentiable, duration

    using ForwardDiff

    # an unconnected LIF population driven above threshold; tref = 0 (conventional for surrogate training).
    build(R) = DewdropNetwork(
        LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = R, tref = 0.0),
        8; input = 30.0, tspan = (0.0, 300.0)
    )
    rate(R; β = 25.0) = let s = solve(build(R), FixedStep(0.1); backend = Differentiable(; β, smooth = true))
        sum(s.spike_count) / (8 * duration(s))
    end

    @testset "an input function gets the time as a plain number" begin
        net(f, R) = DewdropNetwork(LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R, tref = 0.0), 1; input = 1.0, tspan = (0.0, 1.0), stimuli = FunctionalCurrent(f))
        V(f) = ForwardDiff.derivative(R -> sum(solve(net(f, R), FixedStep(0.1); backend = Differentiable(β = 0.05)).spike_count), 1.0)
        @test V((t::Float64) -> 2 + t) == V((i, t, b) -> 2 + t) == V((i, t) -> 2 + t) > 0
    end

    @testset "default eltype is unchanged (the bit-identical guarantee)" begin
        s = solve(build(1.0), FixedStep(0.1))                  # default (Auto) backend
        @test eltype(s.spike_count) == Int                     # Bool/Int preserved for every non-Differentiable run
    end

    @testset "runs with a real-valued surrogate count" begin
        s = solve(build(1.0), FixedStep(0.1); backend = Differentiable(; smooth = true))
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
            integ = init(net, FixedStep(dt); backend = Differentiable(; smooth = true, β = 200.0))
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
            return only(solve(net, FixedStep(T(0.125)); backend = Differentiable(; smooth = true, β = T(1))).spike_count)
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
            integ = init(DewdropNetwork(m, 1; input = 1.0, tspan = (0.0, 3.0)), FixedStep(1.0); backend = Differentiable(; smooth = true, β = 1.0))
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
            integ = init(net, FixedStep(one(T)); backend = Differentiable(; smooth = true, β = 1.0))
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
            integ = init(DewdropNetwork(m, 1; input = T(1.0e3), tspan = (0, nsteps * dt)), FixedStep(T(dt)); backend = Differentiable(; smooth = true, β = T(β)))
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
            return sum(solve(prob, FixedStep(0.1); backend = Differentiable(; β, smooth = true)).spike_count)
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
        # The source must fire before the cells take their steps.
        N, next = 12, 16
        ext = Dewdrop.SparseCSR(
            Dewdrop.CPU(), [(i, j, 1.5, steps(1)) for i in 1:next for j in 1:N]; npre = next, npost = N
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
        @test driven(200.0, Differentiable()) == driven(200.0, Serial())
        @test driven(300.0, Differentiable(; smooth = true)) > driven(200.0, Differentiable(; smooth = true))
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
            return sum(solve(net, FixedStep(0.1); backend = Differentiable(; smooth = true, β = 0.5), progress = false).spike_count)
        end
        h = 1.0e-6
        @test ForwardDiff.derivative(count, 0.1) ≈ (count(0.1 + h) - count(0.1 - h)) / 2h rtol = 1.0e-5
        @test count(0.2) > count(0.1)
    end

    @testset "error paths (CPU-only, no plastic projections, canonical for now)" begin
        conn = fixed_prob(Dewdrop.CPU(), 8, 8, 0.2; weight = 0.5, delay = steps(1), seed = UInt64(1))
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 0.0)
        for plasticity in (STDP(; Aplus = 0.01, Aminus = 0.01, τplus = 20.0, τminus = 20.0), STD(; U = 0.2, τD = 400.0))
            projection = Projection(DeltaSynapse(), conn; plasticity)
            plastic = DewdropNetwork(m, 8; input = 30.0, tspan = (0.0, 10.0), projection)
            @test_throws "plastic projections" init(plastic, FixedStep(0.1); backend = Differentiable())
        end
        other = Schedule(:deliver, :integrate, :threshold, :propagate, :record)
        net = DewdropNetwork(Heterogeneous(m; τ = [15.0]), 1; input = 0, tspan = (0, 1), schedule = other)
        @test_throws "canonical schedule" init(net, FixedStep(0.1); backend = Differentiable())
        for β in (0, -1, NaN, Inf)
            @test_throws "positive and finite" Differentiable(; β)
            @test_throws "positive and finite" Differentiable(float(β))
        end
    end
end

@testitem "training has one integrator type for every supported scatter" tags = [:fast] begin
    m = LIF(; τ = 20, EL = 0, Vθ = 20, Vr = 0, R = 1, tref = 0)
    c = fixed_prob(CPU(), 8, 8, 0.3; weight = 0.25, delay = steps(1), seed = 1)
    net = DewdropNetwork(m, 8; input = 22, tspan = (0, 10), projection = Projection(DeltaSynapse(), c))
    alg = FixedStep(0.1)
    for backend in (Differentiable(), Differentiable(; smooth = true))
        for scatter in (:auto, :edge)
            @test (@inferred init(net, alg; backend, scatter)).compaction === nothing
        end
        @test_throws "scatter = :compacted" init(net, alg; backend, scatter = :compacted)
    end
end

@testitem "training gives the spikes and state of Serial or Fused at every step" begin
    using ForwardDiff

    @neuron StrictLIF begin
        @parameters τ EL cutoff Vr R tref
        @state V refrac
        @asymptote EL + R * I
        @resistance R
        @timeconstant τ
        @threshold V > cutoff
        @reset Vr
        @refractory tref
    end

    function models(R::T, tref) where {T}
        p = (; τ = T(4), EL = T(-65), Vθ = T(-50), Vr = T(-62.3), R, tref = T(tref))
        a = (; a = T(0.05), b = T(0.4), τw = T(20))
        return (
            LIF(; p...), AdaptLIF(; p..., a...),
            AdEx(; C = p.τ, gL = T(1), EL = p.EL, VT = T(-52), ΔT = T(1.5), Vr = p.Vr, Vpeak = p.Vθ, tref = p.tref, a...),
            StrictLIF(p.τ, p.EL, p.Vθ, p.Vr, R, p.tref),
        )
    end

    function trajectory(m, syn, backend)
        T = Dewdrop.float_type(m)
        c = SparseCSR(CPU(), [(1, 2, T(0.15), steps(1)), (2, 3, T(0.12), steps(3)), (3, 1, T(0.06), steps(2))]; npre = 3, npost = 3)
        net = DewdropNetwork(m, 3; input = T[21, 24, 26], tspan = (0, 20), projection = Projection(syn, c))
        g = init(net, FixedStep(0.1); backend)
        st = g.state.state
        w = hasproperty(st, :w) ? st.w : zeros(T, 3)
        data = [Matrix{T}(undef, 3, g.nsteps) for _ in 1:5]
        for n in 1:g.nsteps
            step!(g)
            for (a, x) in zip(data, (g.spiked, g.spike_count, st.V, w, st.refrac))
                a[:, n] .= x
            end
        end
        return data
    end

    function check(m, d, syn, reference)
        T = Dewdrop.float_type(m)
        ref = trajectory(m, syn, reference)
        @test all(>(0), ref[2][:, end])
        @test isequal(trajectory(m, syn, Differentiable()), ref)
        actual = trajectory(d, syn, Differentiable(; β = T(0.3)))
        @test all(iszero, ForwardDiff.partials.(actual[5], 1))
        @test isequal([ForwardDiff.value.(x) for x in actual], ref)     # one incoming edge per cell
    end

    @testset "$T, tref = $tref" for T in (Float32, Float64), tref in (0, 2)
        dual = ForwardDiff.Dual(one(T), one(T))
        for (m, d) in zip(models(one(T), tref), models(dual, tref)), syn in (
                    CurrentSynapse(; τ = T(3)), ConductanceSynapse(; τ = T(3), Erev = T(-20)),
                    DualExpSynapse(; τr = T(1), τd = T(3), Erev = T(-20)),
                    FrozenDualExpSynapse(; τr = T(1), τd = T(3), Erev = T(-20)), DeltaSynapse(),
                )
            @testset "$(nameof(typeof(m))) with $(nameof(typeof(syn)))" begin
                check(m, d, syn, Serial())
            end
        end
    end

    function groups(R::T) where {T}
        lif, _, adex, strict = models(R, 1)
        fns = FNSNeuron(T(4), R, T(-65), T(-80), T(-50), T(-62.3), T(1), T(12), T(0.02))
        varied = Heterogeneous(lif; τ = T[3, 4, 5], Vθ = T[-50, -51, -52], tref = [R - 1, R, 2R])
        return (varied, MultiModel((adex, strict), (2, 1)), MultiModel((fns, varied), (1, 2)))
    end
    for (m, d) in zip(groups(1.0), groups(ForwardDiff.Dual(1.0, 1.0)))
        check(m, d, DeltaSynapse(), Fused())
    end

    # On a tie the predicate of the model decides, even when the derivatives would break the tie.
    for d in (-1.0, 1.0)
        θ = ForwardDiff.Dual(0.0, d)
        for (m, expected) in (
                (LIF(; τ = 1, EL = 0, Vθ = θ, Vr = -1, R = 1, tref = 0), 1),
                (StrictLIF(; τ = 1, EL = 0, cutoff = θ, Vr = -1, R = 1, tref = 0), 0),
            )
            net = DewdropNetwork(m, 1; input = 0.0, tspan = (0, 1))
            s = only(solve(net, FixedStep(1); backend = Differentiable()).spike_count)
            @test ForwardDiff.value(s) == expected
            @test ForwardDiff.partials(s, 1) == -2.5d
        end
    end
end

@testitem "training preserves the order of jumps, streaming inputs and noise" begin
    using ForwardDiff

    function driven(R::T, backend) where {T}
        m = AdaptLIF(; τ = T(5), EL = T(-65), Vθ = T(-50), Vr = T(-61), R, tref = T(1.3), a = T(0.01), b = T(0.2), τw = T(25))
        c = SparseCSR(CPU(), [(1, 2, T(0.2), 0.3), (2, 1, T(0.1), 0.7)]; npre = 2, npost = 2)
        replay = SpikeSourceArray(DeltaSynapse(), c, trues(2, 500))
        input = SynapticInput(DeltaSynapse(), FunctionalKick(t -> T(-0.13)), 1:2)
        stream = PoissonSource(CurrentSynapse(; τ = T(1)), c; rate = 400, seed = 5)
        stimuli = (
            FunctionalKick(t -> T(0.07)), WhiteNoise(T(0.1); seed = 3), FunctionalKick(t -> T(-0.03)),
            FunctionalConductance(t -> T(0.003); Erev = T(-4)),
        )
        net = DewdropNetwork(
            m, 2; input = T(21), tspan = (0, 50), stimuli, noise = WhiteNoise(T(0.3); seed = 8),
            projections = (Projection(DeltaSynapse(), c), replay, input, stream)
        )
        record = (; s = Spikes(), b = Spikes(; bin = 10), a = Aggregate(Spikes(), sum), v = Trace(:V), w = Trace(:w))
        g = init(net, FixedStep(0.1); backend, record, v0 = (-63, -51))
        step!(g)
        bytes = @allocated step!(g)
        @test bytes == 0
        return solve!(g).record
    end
    for T in (Float32, Float64)
        ref = driven(one(T), Serial())
        @test any(ref.s.data)
        for R in (one(T), ForwardDiff.Dual(one(T), one(T)))
            r = driven(R, Differentiable(; β = T(0.3)))
            for name in keys(ref)
                @test isequal(ForwardDiff.value.(r[name].data), ref[name].data)
            end
            R isa ForwardDiff.Dual && @test any(!iszero, ForwardDiff.partials.(r.a.data, 1))
        end
    end
end

@testitem "one spike differentiates the input, threshold, weight, reset and adaptation" begin
    using ForwardDiff

    # One step with a synaptic voltage jump. The initial voltage is at rest and w starts at zero.
    function step(p)
        I, θ, weight, R, Vr, b = p
        m = AdaptLIF(; τ = 1, EL = 0, Vθ = θ, Vr, R, tref = 2, a = 0, b, τw = 10)
        syn = SynapticInput(DeltaSynapse(), FunctionalKick(t -> weight), 1:1)
        net = DewdropNetwork(m, 1; input = I, tspan = (0, 1), projection = syn)
        sol = solve(net, FixedStep(1); backend = Differentiable(; β = 2))
        st = sol.state.state
        return [only(sol.spike_count), only(st.V), only(st.w), only(st.refrac)]
    end
    for θ in (0.5, 1.5)
        p = [1.0, θ, 0.5, 1.25, -0.1, 0.3]
        I, _, weight, R, Vr, b = p
        decay = exp(-1)
        v = weight * decay + R * I * (1 - decay)
        s = v ≥ θ
        y = inv(1 + exp(-2 * (v - θ)))
        dv = [R * (1 - decay), 0, decay, I * (1 - decay), 0, 0]
        ds = 2y * (1 - y) * (dv - [0, 1, 0, 0, 0, 0])
        jac = ForwardDiff.jacobian(step, p)
        @test step(p) ≈ [s, s ? Vr : v, s * b, 2s]
        @test jac[1, :] ≈ ds
        @test jac[2, :] ≈ (1 - s) * dv - (v - Vr) * ds + [0, 0, 0, 0, s, 0]
        @test jac[3, :] ≈ b * ds + [0, 0, 0, 0, 0, s]
        @test iszero(jac[4, :])
        @test ForwardDiff.hessian(first ∘ step, p)[2, 2] ≈ 4y * (1 - y) * (1 - 2y)
    end

    function adex(p)
        I, peak = p
        m = AdEx(; C = 1, gL = 1, EL = 0, VT = 2, ΔT = 1, Vr = 0, Vpeak = peak, a = 0, b = 1, τw = 10)
        net = DewdropNetwork(m, 1; input = I, tspan = (0, 1))
        return only(solve(net, FixedStep(1); backend = Differentiable()).spike_count)
    end
    @test adex([2.0, 1.0]) == 1
    @test ForwardDiff.gradient(adex, [2.0, 1.0]) ≈ 2.5 .* [1 - exp(-1), -1]
end

@testitem "a silent presynaptic neuron passes its derivative through a delayed edge" begin
    using ForwardDiff

    function lastspike(p)
        u, weight = p
        T = eltype(p)
        m = LIF(T(1), T(0), T(1), T(0), T(1), T(0))
        conn = SparseCSR(CPU(), [(1, 2, weight, steps(2))]; npre = 2, npost = 2)
        net = DewdropNetwork(m, 2; input = T(0), tspan = (0, 3), projection = Projection(DeltaSynapse(), conn))
        g = init(net, FixedStep(1); backend = Differentiable(; β = 2), v0 = [u, zero(u)])
        for _ in 1:3
            step!(g)
        end
        return g.spiked[2]
    end
    slope(v) = (e = exp(-2 * (v - 1)); 2e / (1 + e)^2)
    for u in (2.5, 3.0)
        decay = exp(-1)
        fired = u * decay ≥ 1
        p = [u, 0.75]
        post = slope(fired * p[2] * decay) * decay
        @test lastspike(p) == 0
        @test ForwardDiff.gradient(lastspike, p) ≈ post * [p[2] * slope(u * decay) * decay, fired]
    end
end

@testitem "Float32 spike gradients stay finite on both sides of threshold" begin
    using ForwardDiff

    function spike(v::T, β, smooth) where {T}
        m = LIF(T(1), v, T(0), T(0), T(1), T(0))
        net = DewdropNetwork(m, 1; input = T(0), tspan = (0, 1))
        return only(solve(net, FixedStep(1); backend = Differentiable(; β, smooth)).spike_count)
    end
    for smooth in (false, true), x in (-1.0f6, -100, -90, -60, -10, 0, 10, 60, 90, 100, 1.0f6)
        v = Float32(x) / 10
        s = spike(ForwardDiff.Dual(v, 1.0f0), 10.0f0, smooth)
        y = ForwardDiff.value(s)
        e = exp(-abs(Float64(x)))
        @test isfinite(y) && 0 ≤ y ≤ 1
        @test smooth ? y ≈ Float32(inv(1 + exp(-Float64(x)))) : y == (v ≥ 0)
        if smooth && x ≥ -60
            @test y ≈ inv(1.0f0 + exp(-10.0f0 * v)) rtol = 4 * eps(Float32)
        end
        @test ForwardDiff.partials(s, 1) ≈ Float32(10e / (1 + e)^2) atol = 10eps(0.0f0) rtol = 1.0e-5
    end

    function count(R::T, smooth) where {T}
        m = LIF(T(20), T(-70), T(-50), T(-70), R, T(0))
        net = DewdropNetwork(m, 1; input = T(30), tspan = (0, 100))
        return only(solve(net, FixedStep(0.1); backend = Differentiable(; β = T(10), smooth)).spike_count)
    end
    for smooth in (false, true)
        g(T) = ForwardDiff.derivative(R -> count(R, smooth), one(T))
        @test isfinite(g(Float32))
        @test g(Float32) ≈ g(Float64) rtol = (smooth ? 1.0e-5 : 0.01)
    end
end

@testitem "mixed inputs round as in Serial for real spikes and keep their original precision for smooth spikes" begin
    using ForwardDiff

    function first_step(R::T, backend, stimulus, dt, v0) where {T}
        m = LIF(T(1), T(0), T(0.25), T(0), R, T(0))
        c = SparseCSR(CPU(), [(1, 1, T(1), steps(1))]; npre = 1, npost = 1)
        p = Projection(CurrentSynapse(; τ = 3.14), c)
        net = DewdropNetwork(m, 1; input = T(0), stimuli = stimulus, projection = p, tspan = (0, 1))
        g = init(net, FixedStep(dt); backend, v0)
        step!(g)
        return ForwardDiff.value(only(g.spiked)), ForwardDiff.value(only(g.syns).coeffs.decay)
    end
    real = Differentiable(; β = 1.0f0)
    soft = Differentiable(; β = 1.0f0, smooth = true)
    R = ForwardDiff.Dual(1.0f0, 1.0f0)
    kick = FunctionalKick(t -> 2.0^24 + 1)
    args = (kick, 1, -2.0f0^24)
    @test first_step(R, real, args...) == first_step(1.0f0, Serial(), args...) == (0, exp(-1.0f0 / 3.14f0))
    @test all(first_step(R, soft, args...) .≈ first_step(1.0f0, soft, args...))

    # This draw lies between the probabilities computed in Float32 and Float64.
    drive = PoissonDrive(; rate = 2.0, weight = 1.0, seed = 95260821)
    @test first_step(R, real, drive, 0.1, 0) == first_step(1.0f0, Serial(), drive, 0.1, 0)
end

@testitem "gradient descent on recurrent weights reaches the target rate under Serial" begin
    using ForwardDiff

    function rate(w::T, backend = Differentiable(; β = 0.3)) where {T}
        m = LIF(T(20), T(0), T(20), T(0), T(1), T(0))
        c = fixed_prob(CPU(), 40, 40, 0.3; weight = w, delay = steps(1), seed = 1, allow_self = false)
        net = DewdropNetwork(m, 40; input = T(22), tspan = (0, 250), projection = Projection(DeltaSynapse(), c))
        sol = solve(net, FixedStep(0.1); backend)
        return 1000 * sum(sol.spike_count) / (40 * Dewdrop.duration(sol))
    end
    let w = 0.5
        @test rate(w, Serial()) == 24
        for _ in 1:6
            w -= 5.0e-5 * ForwardDiff.derivative(x -> (rate(x) - 28)^2, w)
        end
        @test rate(w, Serial()) == rate(w) == 28
    end
end

@testitem "training refuses a number type without a derivative rule" tags = [:fast] begin
    struct Tracked <: Real end
    @test_throws "no derivative rule" Dewdrop._with_gradient(1.0, Tracked())
    @test Dewdrop._with_gradient(1.0, 2.0) === 1.0
end

@testitem "training takes a model whose reset is a whole number" begin
    using ForwardDiff
    import Dewdrop as D
    struct Resets{T, R} <: D.AbstractNeuronModel
        τ::T
        Vθ::T
        Vr::R
    end
    D.float_type(::Resets{T}) where {T} = T
    D.statevars(::Type{<:Resets}) = (:V, :refrac)
    D.threshold(m::Resets, V) = V ≥ m.Vθ
    D.threshold_voltage(m::Resets) = m.Vθ
    D.reset_value(m::Resets) = m.Vr
    D.refractory(m::Resets) = zero(m.τ)
    D.membrane_step(m::Resets, V, g, i, dt) = V + (i - V) * dt / m.τ
    count(τ, Vr, backend) = sum(solve(DewdropNetwork(Resets(τ, one(τ), Vr), 1; input = 2.0, tspan = (0, 50)), FixedStep(0.1); backend).spike_count)
    @test count(10.0, 0, Differentiable()) == count(10.0, 0, Serial()) > 0
    @test ForwardDiff.derivative(τ -> count(τ, 0, Differentiable()), 10.0) ==
        ForwardDiff.derivative(τ -> count(τ, 0.0, Differentiable()), 10.0) != 0
end

@testitem "only a ring of counts takes deposits from several threads" begin
    using ForwardDiff: Dual, value, partials
    import Dewdrop as D
    c = fixed_prob(CPU(), 400, 400, 0.5; weight = 0.1, delay = steps(1), seed = 1)      # enough deposits for threads
    conn = D.SparseCSR(c.rowptr, c.post, Dual.(c.weight, 1.0), c.delay, c.src, c.maxdeg, c.npre, c.npost)
    buf = D.DelayBuffer(CPU(), eltype(conn.weight), 400, 1)
    D.scatter!(buf, conn, trues(400), 0)
    @test !D._adds_in_parallel(buf) && D._adds_in_parallel(D.DelayBuffer(CPU(), Float64, 400, 1))
    due = vec(sum(D.slotvalues(buf); dims = 2))
    @test partials.(due, 1) == [Base.count(==(i), c.post) for i in 1:400]
    @test value.(due) ≈ 0.1 .* partials.(due, 1)
end

@testitem "smooth training refuses a raster of whole spikes" tags = [:fast] begin
    prob = DewdropNetwork(LIF(20.0, 0.0, 20.0, 0.0, 1.0, 0.0), 2; input = 30.0, tspan = (0, 50))
    run(record; kw...) = solve(prob, FixedStep(0.1); backend = Differentiable(; kw...), record = (; r = record))
    for spikes in (Spikes(), Spikes(; bin = 10))
        @test_throws "Aggregate(Spikes(), sum)" run(spikes; smooth = true)
        @test sum(run(spikes).record.r.data) == sum(run(spikes).spike_count) > 0
    end
    sol = run(Aggregate(Spikes(), sum); smooth = true)
    @test sum(sol.record.r.data) ≈ sum(sol.spike_count)
end

@testitem "training adds the sum of the kicks to the voltage" tags = [:fast] begin
    # Adding the first kick to V would leave the second one large enough to fire.
    a = Float32(2^24)
    m = LIF(1.0f0, 0.0f0, 0.1f0, 0.0f0, 1.0f0, 0.0f0)
    stimuli = (FunctionalKick(t -> -a), FunctionalKick(t -> 0.5f0))
    net = DewdropNetwork(m, 1; input = 0.0f0, tspan = (0, 1), stimuli)
    count(backend) = only(solve(net, FixedStep(1); v0 = a, backend).spike_count)
    @test count(Differentiable()) == count(Fused()) == 0
    @test count(Differentiable(; β = 1.0f0, smooth = true)) ≈ inv(1 + exp(0.1f0))
end

@testitem "each neuron and group contributes its own gradient through every synapse" begin
    using ForwardDiff

    # One delayed edge per cell. Each projection sees the same spikes.
    synapses = (
        DeltaSynapse(), CurrentSynapse(; τ = 2), ConductanceSynapse(; τ = 2, Erev = -40),
        DualExpSynapse(; τr = 1, τd = 3, Erev = -40), FrozenDualExpSynapse(; τr = 1, τd = 3, Erev = -40),
    )
    wired(weights) = map(synapses, weights) do s, w
        Projection(s, SparseCSR(CPU(), [(1, 2, w, steps(1)), (2, 1, w, steps(2))]; npre = 2, npost = 2))
    end
    weights = ntuple(_ -> 0.005, 5)
    function count(m, projections = wired(weights))
        net = DewdropNetwork(m, 2; input = [24, 26], tspan = (0, 12), projections, noise = WhiteNoise(0.2; seed = 4))
        backend = Differentiable(; β = 0.4, smooth = true)
        return sum(solve(net, FixedStep(0.25); backend).spike_count)
    end
    function check(model, p)
        f(x) = count(model(x))
        for j in eachindex(weights)                          # each projection has an effect
            @test count(model(p), wired(Base.setindex(weights, 0.0, j))) != f(p)
        end
        g = ForwardDiff.gradient(f, p)
        @test all(!iszero, g)
        for i in eachindex(p)
            h = 1.0e-5
            δ = zeros(size(p))
            δ[i] = h
            @test g[i] ≈ (f(p + δ) - f(p - δ)) / (2h) rtol = 1.0e-5
        end
    end

    function varied(p)
        m = AdaptLIF(; τ = 4, EL = -65, Vθ = -50, Vr = -60, R = one(eltype(p)), tref = 0, a = 0.1, b = 0.2, τw = 10)
        return Heterogeneous(
            m; τ = p[:, 1], EL = p[:, 2], Vθ = p[:, 3], Vr = p[:, 4],
            R = p[:, 5], a = p[:, 6], b = p[:, 7], τw = p[:, 8]
        )
    end
    check(varied, [4 -65 -50 -62 1.0 0.05 0.4 12; 5 -66 -51 -60 1.1 0.07 0.5 14])

    function mixed(p)
        C, gL, EL, VT, ΔT, Vr, Vpeak, a, b, τw, τ, rest, θ, reset, R = p
        exc = AdEx(; C, gL, EL, VT, ΔT, Vr, Vpeak, a, b, τw)
        inh = LIF(; τ, EL = rest, Vθ = θ, Vr = reset, R, tref = 0)
        return MultiModel((exc, inh), (1, 1))
    end
    check(mixed, [4, 1, -65, -52, 2, -62, -49, 0.05, 0.4, 12, 5, -66, -51, -60, 1.1])

    function combined(p)
        C, gL, VL, VK, Vθ, Vr, τK, ΔgK, τ, rest, θ, reset, R = p
        exc = FNSNeuron(; C, gL, VL, VK, Vθ, Vr, τK, ΔgK, tref = 0)
        inh = LIF(; τ, EL = -70, Vθ = -50, Vr = reset, R, tref = 0)
        return MultiModel((exc, Heterogeneous(inh; EL = [VL, rest], Vθ = [Vθ, θ])), (1, 1))
    end
    check(combined, [4, 1, -65, -80, -50, -62, 12, 0.03, 5, -66, -51, -60, 1.1])
end

@testitem "sharing a threshold sums the derivatives of the individual thresholds" begin
    using ForwardDiff
    lif(θ) = LIF(; τ = 5, EL = 0, Vθ = θ, Vr = 1, R = 1, tref = 0)
    function counts(m)
        net = DewdropNetwork(m, 3; input = [20, 23, 26], tspan = (0, 30))
        g = @inferred init(net, FixedStep(0.1); backend = Differentiable(; β = 0.3))
        @inferred step!(g)
        @test (@allocated step!(g)) == 0
        return solve!(g).spike_count
    end
    varied(p) = counts(Heterogeneous(lif(zero(eltype(p))); Vθ = p))
    θ = ForwardDiff.Dual(15.0, 1.0)
    m = lif(θ)
    ref = counts(m)
    @test varied(fill(θ, 3)) == ref
    @test counts(@inferred MultiModel((m, m), (1, 2))) == ref
    @test counts(MultiModel((m, Heterogeneous(m; Vθ = fill(θ, 3))), (1, 2))) == ref
    g = ForwardDiff.gradient(sum ∘ varied, fill(15.0, 3))
    @test g ≈ ForwardDiff.partials.(ref, 1)
    @test sum(g) ≈ ForwardDiff.partials(sum(ref), 1) != 0
end

@testitem "distributed derivatives need a base and groups of the differentiated type" tags = [:fast] begin
    using ForwardDiff
    lif(T) = LIF(T(5), T(0), T(15), T(1), T(1), T(0))
    θ = [ForwardDiff.Dual(15.0, 1.0)]
    for Vθ in (θ, Real[15.0, only(θ)])
        @test_throws "build the base model at the element type of `Vθ`" Heterogeneous(lif(Float64); Vθ)
    end
    second(x) = ForwardDiff.derivative(1.0) do y                    # a base of nested dual numbers holds the inner ones
        return y * Dewdrop._resolve(Heterogeneous(lif(typeof(x * y)); Vθ = [x]), 1).Vθ
    end
    @test ForwardDiff.derivative(second, 15.0) == 1
    @test_throws "build every group" MultiModel([lif(Float64), lif(eltype(θ))], [1, 1])
    h = Heterogeneous(lif(Float32); Vθ = [15.1])
    @test Dewdrop._resolve(h, 1).Vθ === 15.1f0
end
