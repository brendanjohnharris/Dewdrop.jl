@testsnippet Plasticity begin
    using Adapt

    using JLArrays

    include(joinpath(@__DIR__, "host_copies.jl"))

    # Event-driven pair-based STDP. A plastic projection carries its OWN mutable per-edge
    # weights (CSR-parallel, leaving the shared SparseCSR immutable) plus pre/post eligibility traces.
    # The weight update rides the existing edge-parallel scatter (per-edge, no atomics on the weight);
    # trace decay folds into :integrate and the bump into :propagate, so no new schedule phase is
    # needed and the decay→update→bump order falls out of the phase order. Plasticity uses ACTUAL
    # spike times (the conduction delay is transmission-only).

    # Minimal STDP setup: a single edge pre→post, spikes driven by hand at controlled steps, running
    # only the trace decay (:integrate's _decay_all!) and the plastic :propagate (scatter + bump). This
    # isolates the weight rule, so Δw vs Δt is analytically exact.
    function stdp_pair_dw(rule, Δt_steps; w0 = 5.0, d = 1, dt = 1.0, pre = 1, post = 2)
        m = LIF(; τ = 20.0, EL = -65.0, Vθ = 1.0e6, Vr = -65.0, R = 1.0, tref = 0.0)  # never self-fires
        conn = Dewdrop.SparseCSR(Dewdrop.CPU(), [(pre, post, w0, steps(d))]; npre = 2, npost = 2)
        proj = Dewdrop.Projection(DeltaSynapse(), conn; plasticity = rule)
        integ = init(DewdropNetwork(m, 2; input = 0.0, tspan = (0.0, 100.0), projection = proj), FixedStep(dt))
        s0 = 40
        n_pre, n_post = s0, s0 + Δt_steps
        w_before = Array(integ.syns[1].weight)[1]
        for n in 0:(s0 + abs(Δt_steps) + 5)
            Dewdrop._decay_all!(integ.syns)               # decay traces (base too, harmless)
            integ.spiked .= false
            n == n_pre && (integ.spiked[pre] = true)
            n == n_post && (integ.spiked[post] = true)
            Dewdrop.run_phase!(Val(:propagate), integ)    # plastic scatter (weight update) + trace bump
            integ.n += 1
        end
        return Array(integ.syns[1].weight)[1] - w_before, integ
    end
end

@testitem "STDP: analytic exponential window (Δw vs Δt)" tags = [:fast] setup = [Plasticity] begin
    let
        rule = Dewdrop.STDP(; Aplus = 0.1, Aminus = 0.12, τplus = 20.0, τminus = 25.0, wmin = 0.0, wmax = 100.0)
        dt = 1.0
        for Δ in (1, 3, 5, 10, 20, 40)
            dw, _ = stdp_pair_dw(rule, Δ; dt = dt)
            @test dw ≈ rule.Aplus * exp(-Δ * dt / rule.τplus) rtol = 1.0e-5     # pre→post potentiates
        end
        for Δ in (-1, -3, -5, -10, -20)
            dw, _ = stdp_pair_dw(rule, Δ; dt = dt)
            @test dw ≈ -rule.Aminus * exp(Δ * dt / rule.τminus) rtol = 1.0e-5    # post→pre depresses
        end
        # exact coincidence Δt = 0: both endpoints spike the same step -> potentiation reads the
        # not-yet-bumped pre trace (0) and depression the not-yet-bumped post trace (0) -> no change
        dw0, _ = stdp_pair_dw(rule, 0; dt = dt)
        @test dw0 ≈ 0.0 atol = 1.0e-12
    end
end

@testitem "STDP: delays are transmission-only (Δw independent of delay)" tags = [:fast] setup = [Plasticity] begin
    rule = Dewdrop.STDP(; Aplus = 0.1, Aminus = 0.1, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 100.0)
    dw1, _ = stdp_pair_dw(rule, 10; d = 1)
    dw5, _ = stdp_pair_dw(rule, 10; d = 7)
    @test dw1 ≈ dw5 rtol = 1.0e-12       # plasticity uses actual spike times, not delivery time
end

@testitem "STDP pairs external spikes at emission with the spike of the target" tags = [:fast] setup = [Plasticity] begin
    using GPUArrays
    using LoopVectorization

    # Three sources fire before, with, and after the neuron. The first spike arrives after the neuron fires.
    rule = STDP(; Aplus = 0.1, Aminus = 0.12, τplus = 2.0, τminus = 3.0, wmin = 0.0, wmax = 1.0)
    spikes = [n == t for t in (5, 15, 35), n in 1:40]
    m = LIF(; τ = 10.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 0.0)
    nb = network(; tspan = (0.0, 4.0))
    population!(nb, :out, m, 1)
    drive!(nb, :out, DeltaSynapse(), FixedProbability(1.0); spikes, delay = 2.0, weight = 0.5, plasticity = rule)
    stimulate!(nb, TimedArray(30.0 .* (1:40 .== 15); as = :kick))
    net = build(nb)
    expected = [0.5 + rule.Aplus * exp(-1 / rule.τplus), 0.5, 0.5 - rule.Aminus * exp(-2 / rule.τminus)]
    record = (; w = Probe(g -> g.syns[1].weight; n = 3), s = Spikes())
    start(backend) = init(net, FixedStep(0.1); backend, record)
    GPUArrays.allowscalar(false)
    for g in (start(Serial()), start(Fused()), start(Turbo()), adapt(JLArray, start(Fused())))
        r = solve!(g).record
        s = only(g.syns)
        @test findall(vec(r.s.data)) == [15]
        @test length(s.x_pre) == 3 && length(s.x_post) == 1
        @test Array(s.weight) ≈ expected
        @test r.w.data[:, 14] == fill(0.5, 3)
        @test r.w.data[:, 15] ≈ [expected[1], 0.5, 0.5]
        @test r.w.data[:, 35] == Array(s.weight)
    end
end

@testitem "STDP: convergence + clamp to [wmin, wmax]" tags = [:fast] setup = [Plasticity] begin
    # repeated potentiating pairs drive w up to wmax; repeated depressing pairs down to wmin
    pot = Dewdrop.STDP(; Aplus = 0.5, Aminus = 0.5, τplus = 20.0, τminus = 20.0, wmin = 1.0, wmax = 6.0)
    m = LIF(; τ = 20.0, EL = -65.0, Vθ = 1.0e6, Vr = -65.0, R = 1.0, tref = 0.0)
    conn = Dewdrop.SparseCSR(Dewdrop.CPU(), [(1, 2, 3.0, steps(1))]; npre = 2, npost = 2)
    integ = init(
        DewdropNetwork(
            m, 2; input = 0.0, tspan = (0.0, 10.0),
            projection = Dewdrop.Projection(DeltaSynapse(), conn; plasticity = pot)
        ), FixedStep(1.0)
    )
    # drive many pre(t)→post(t+2) pairs
    for rep in 1:200
        for (k, sp) in ((0, 1), (2, 2))
            Dewdrop._decay_all!(integ.syns)
            integ.spiked .= false
            integ.spiked[sp] = true
            Dewdrop.run_phase!(Val(:propagate), integ)
            integ.n += 1
        end
    end
    @test Array(integ.syns[1].weight)[1] ≈ 6.0      # clamped at wmax
    @test Array(integ.syns[1].weight)[1] ≤ 6.0
end

@testitem "Poisson inputs learn the same weights as neurons relaying their spikes" setup = [Plasticity] begin
    N, nsteps, dt = 8, 2000, 0.1f0
    tspan, alg = (0.0f0, nsteps * dt), FixedStep(dt)
    m = LIF(; τ = 10.0f0, EL = 0.0f0, Vθ = 1.0f0, Vr = 0.0f0, R = 1.0f0, tref = 0.0f0)
    syn = ConductanceSynapse(; τ = 5.0f0, Erev = 10.0f0)
    rule = STDP(; Aplus = 0.002f0, Aminus = 0.003f0, τplus = 5.0f0, τminus = 6.0f0, wmin = 0.01f0, wmax = 0.1f0)
    function driven(plasticity)
        nb = network(; tspan)
        population!(nb, :other, m, 1)
        population!(nb, :out, Heterogeneous(m; Vθ = Float32[1, 2]), 2)
        drive!(
            nb, :out, syn; rate = 300, n_ext = N, p = 1.0, seed = 9, fire_seed = 4,
            weight = i -> 0.01f0 * i, delay = i -> steps(mod1(i, 3)), plasticity
        )
        return build(nb)
    end
    # Give the relays the spike trains from the same drive with fixed weights.
    source = Probe(g -> g.syns[1].spiked; n = N)
    spikes = solve(driven(nothing), alg; record = (; source)).record.source.data
    net = driven(rule)
    c = only(net.projections).synapse.extconn
    edges = [(c.src[e], N + c.post[e], c.weight[e], steps(c.delay[e])) for e in eachindex(c.weight)]
    relay = network(; tspan)
    population!(relay, :in, m, N)
    population!(relay, :out, net.model, 3)
    stimulate!(relay, TimedArray([2 .* spikes; zeros(Float32, 3, nsteps)]; as = :kick))
    project!(relay, :in => :out, syn, SparseCSR(CPU(), edges; npre = N + 3, npost = N + 3); plasticity = rule)

    record = (; s = Spikes(), g = Trace(:g; projection = 1), w = Probe(g -> g.syns[1].weight; n = length(edges)))
    expected = solve(build(relay), alg; record).record
    actual = solve(net, alg; record).record
    @test expected.s.data[1:N, :] == spikes
    @test actual.s.data == expected.s.data[(N + 1):end, :] && any(actual.s.data)
    @test actual.g.data == expected.g.data[(N + 1):end, :]
    @test actual.w.data == expected.w.data
    @test eltype(actual.w.data) == Float32
    @test all(rule.wmin .≤ actual.w.data .≤ rule.wmax)
    @test actual.w.data[:, end] != c.weight
    @test c.weight == 0.01f0 .* c.src
end

@testitem "STDP: mutable weight is separate; shared CSR immutable" tags = [:fast] setup = [Plasticity] begin
    rule = Dewdrop.STDP(; Aplus = 0.1, Aminus = 0.1, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 100.0)
    conn = Dewdrop.SparseCSR(Dewdrop.CPU(), [(1, 2, 5.0, steps(1))]; npre = 2, npost = 2)
    dw, integ = stdp_pair_dw(rule, 10)
    @test dw != 0.0
    # the learned change landed in the plastic state's weight, NOT the shared connectivity array
    @test conn.weight[1] == 5.0
    @test Array(integ.syns[1].weight)[1] != 5.0
end

@testitem "STDP: CPU broadcast ≡ JLArray fused (learned weights + spikes)" tags = [:fast] setup = [Plasticity] begin
    let
        # a small recurrent net that actually fires, with plastic synapses; the fused megakernel decays
        # the traces in-kernel and the plastic scatter updates the weights; both must match the CPU
        # broadcast path bit-for-bit (exactly-representable weights -> order-independent atomic deposit).
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
        rule = Dewdrop.STDP(; Aplus = 0.5, Aminus = 0.25, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 64.0)
        edges = [(i, mod(i, 8) + 1, 4.0, steps(1)) for i in 1:8]      # ring of 8, exact weights
        conn = Dewdrop.SparseCSR(Dewdrop.CPU(), edges; npre = 8, npost = 8)
        proj = Dewdrop.Projection(DeltaSynapse(), conn; plasticity = rule)
        prob = DewdropNetwork(m, 8; input = 30.0, tspan = (0.0, 300.0), projection = proj)   # supra-threshold
        cpu = init(prob, FixedStep(0.1))
        gpu = adapt(JLArray, init(prob, FixedStep(0.1)))
        for _ in 1:3000
            step!(cpu); step!(gpu)
        end
        @test sum(cpu.spike_count) > 0
        @test Array(gpu.spike_count) == cpu.spike_count
        @test Array(gpu.syns[1].weight) ≈ Array(cpu.syns[1].weight)
        @test Array(cpu.syns[1].weight) != conn.weight        # weights actually moved

        # allocation-free plastic step
        warm = init(prob, FixedStep(0.1)); step!(warm)
        @test @allocated(step!(warm)) == 0
    end
end

@testitem "STDP downloads the targets just once to size the delay ring" tags = [:fast] setup = [Plasticity] begin
    rule = STDP(; Aplus = 0.1, Aminus = 0.1, τplus = 20.0, τminus = 20.0)
    post = _CountCopies(adapt(JLArray, [1]))
    @test Dewdrop._fit_ring(rule, post, [0.5], 1) == Dewdrop._fit_ring(rule, [1], [0.5], 1)
    @test post.copies == 1
end

# Learned weights can exceed the initial ones by orders of magnitude, while the range of the delay ring is fixed at `init`.
@testitem "STDP: the delay ring holds the largest weights" setup = [Plasticity] begin
    @testset "STDP: the delay ring holds the largest weights ($T, rule in $R, wmin = $lo, wmax = $hi)" for (T, R) in
            ((Float32, Float32), (Float64, Float64), (Float64, Float16)),
            (lo, hi) in ((0.0, 5.0), (-5.0, 2.0), (-Inf, Inf), (0.0, Inf), (0.0, 1.0e30))

        N, d = 30, 5
        m = LIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(0), R = T(1), tref = T(2))
        rule = STDP(; Aplus = R(0.1), Aminus = R(0.12), τplus = R(20), τminus = R(20), wmin = R(lo), wmax = R(hi))
        for w₀ in (0.0, 1.0e-4, 1.0e-3, 1.0)
            conn = Dewdrop.fixed_prob(Dewdrop.CPU(), N, N, 1.0; weight = T(w₀), delay = steps(d), seed = UInt64(1), allow_self = false)
            prob = DewdropNetwork(m, N; input = T(0), tspan = (T(0), T(1)), projection = Projection(CurrentSynapse(; τ = T(5)), conn; plasticity = rule))
            syn = init(prob, FixedStep(T(0.1))).syns[1]
            for bound in (syn.rule.wmin, syn.rule.wmax)
                abs(bound) > 5 && @test min(2.0^19 * rule.Aminus, floatmax(R)) ≤ abs(bound) < Inf       # what the ring can hold
                syn.weight .= bound                                                      # on every synapse, and all neurons spike at once
                Dewdrop.plastic_scatter!(syn, trues(N), 0)
                @test Dewdrop.collect_due!(syn.base.buf, d) ≈ fill((N - 1) * T(bound), N)
            end
            (isfinite(hi) && hi < 1.0e30) && @test (syn.rule.wmin, syn.rule.wmax) === (R(lo), R(hi))
        end
    end
end

@testitem "STDP: the limit of the delay ring stays above the starting weights" tags = [:fast] setup = [Plasticity] begin
    # one neuron with 2000 synapses, all but one silent, and no plasticity that would make room for more
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
    conn = Dewdrop.SparseCSR(Dewdrop.CPU(), [(i, 1, i == 2 ? 1.0 : 0.0, steps(1)) for i in 1:2000]; npre = 2000, npost = 2000)
    for (wmax, kept) in ((1.0, 1.0), (Inf, 2.0^9), (1.0e30, 2.0^9))
        plasticity = STDP(; Aplus = 0.0, Aminus = 0.0, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax)
        prob = DewdropNetwork(m, 2000; input = 0.0, tspan = (0.0, 1.0), projection = Projection(CurrentSynapse(; τ = 5.0), conn; plasticity))
        syn = init(prob, FixedStep(0.1)).syns[1]
        @test kept ≤ syn.rule.wmax < Inf
        Dewdrop.plastic_scatter!(syn, trues(2000), 0)
        @test syn.weight == conn.weight
        @test Dewdrop.collect_due!(syn.base.buf, 1)[1] == 1.0
    end
end

@testitem "the STDP limits leave room for updates and starting weights" tags = [:fast] setup = [Plasticity] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
    silent = (2, 1, 0.0, steps(1))
    weak = [(2, 1, 2.0^-10, steps(1))]
    for (edges, Aplus, Aminus, room) in (
            (fill(silent, 3), 1.25, 0.0, 1.25 * 2^19),
            (weak, 1.0, 0.0, 2^19),
            (weak, 0.0, 1.0, 2^19),
            ([fill(silent, 2049); (1, 2, 1.25, steps(1))], 0.0, 0.0, 1.25 * 2^9),
        )
        plasticity = STDP(; Aplus, Aminus, τplus = 20.0, τminus = 20.0)
        conn = SparseCSR(Dewdrop.CPU(), edges; npre = 2, npost = 2)
        projection = Projection(CurrentSynapse(; τ = 5.0), conn; plasticity)
        net = DewdropNetwork(m, 2; input = 0.0, tspan = (0.0, 1.0), projection)
        rule = only(init(net, FixedStep(1.0)).syns).rule
        @test -Inf < rule.wmin ≤ -room
        @test room ≤ rule.wmax < Inf
    end
end

@testitem "STDP: a rule may hold whole numbers" setup = [Plasticity] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
    conn = fixed_prob(Dewdrop.CPU(), 20, 20, 0.5; weight = 3.0, delay = steps(2), seed = UInt64(1))
    function learnt(plasticity)
        prob = DewdropNetwork(m, 20; input = range(25.0, 40.0; length = 20), tspan = (0.0, 100.0), projection = Projection(CurrentSynapse(; τ = 5.0), conn; plasticity))
        integ = init(prob, FixedStep(0.1))
        return solve!(integ).spike_count, integ.syns[1].weight
    end
    @test learnt(STDP(1, 1, 20, 20, 0, 5)) == learnt(STDP(1.0, 1.0, 20.0, 20.0, 0.0, 5.0))
end

@testitem "STDP: a weak synapse arrives beside many strong ones" tags = [:fast] setup = [Plasticity] begin
    @testset "STDP: a weak synapse arrives beside many strong ones ($T, wmax = $wmax)" for T in (Float32, Float64), wmax in (Inf, 2.0)
        # 1025 synapses onto one neuron, all of weight 1 but the first, which alone transmits
        K = 1025
        m = LIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(0), R = T(1), tref = T(2))
        rule = STDP(; Aplus = T(0.01), Aminus = T(0.01), τplus = T(20), τminus = T(20), wmin = T(-wmax), wmax = T(wmax))
        for (w, rtol) in ((1.0e-3, 1.0e-6), (1.0e-6, 1.0e-3), (1.0e-8, 0.05))
            conn = Dewdrop.SparseCSR(Dewdrop.CPU(), [(j, K + 1, T(j == 1 ? w : 1), steps(1)) for j in 1:K]; npre = K + 1, npost = K + 1)
            prob = DewdropNetwork(m, K + 1; input = T(0), tspan = (T(0), T(1)), projection = Projection(CurrentSynapse(; τ = T(5)), conn; plasticity = rule))
            syn = init(prob, FixedStep(T(0.1))).syns[1]
            Dewdrop.plastic_scatter!(syn, (1:(K + 1)) .== 1, 0)
            @test Dewdrop.collect_due!(syn.base.buf, 1)[K + 1] ≈ w rtol = rtol
        end
    end
end

@testitem "STDP: synapses grown from small weights act like strong ones" setup = [Plasticity] begin
    @testset "STDP: synapses grown from $w₀ act like strong ones" for w₀ in (1.0, 1.0e-3, 1.0e-4)
        # 30 identical neurons spike in synchrony and strengthen every synapse to `wmax`
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
        function start(weight, plasticity; backend = Serial())
            conn = Dewdrop.fixed_prob(Dewdrop.CPU(), 30, 30, 1.0; weight, delay = steps(5), seed = UInt64(1), allow_self = false)
            projection = Projection(CurrentSynapse(; τ = 5.0), conn; plasticity)
            return init(DewdropNetwork(m, 30; input = 30.0, tspan = (0.0, 400.0), projection), FixedStep(0.1); backend)
        end
        function extremes!(integ, Isyn)                         # the lowest current of the run and the highest at its end
            lowest = highest = 0.0
            for n in 1:4000
                step!(integ)
                lowest = min(lowest, minimum(Isyn))
                n > 3500 && (highest = max(highest, maximum(Isyn)))
            end
            return lowest, highest
        end

        strong = start(5.0, nothing)
        expected = extremes!(strong, strong.syns[1].acc.Isyn)
        rule = STDP(; Aplus = 1.0, Aminus = 0.0, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 5.0)
        for integ in (start(w₀, rule), start(w₀, rule; backend = Fused()), adapt(JLArray, start(w₀, rule)))
            @test all(extremes!(integ, integ.syns[1].base.acc.Isyn) .≈ expected)
            @test all(==(5.0), Array(integ.syns[1].weight))
        end
    end
end

# Short-term depression. A presynaptic spike transmits `w·x` and then depletes `x ← (1 - U)·x`, which recovers as
# `ẋ = (1 - x)/τD`. Neuron 1 fires every `tref + dt` (its input crosses threshold in one step), and neuron 2 has no
# input, so `V₂` is a sum of decaying kicks whose sizes follow from that recursion alone.
@testitem "STD: closed-form depression of a regular spike train" setup = [Plasticity] begin
    let
        U, τD, τ, w, d, dt, nsteps = 0.4, 50.0, 20.0, 2.0, 3, 1.0, 400
        m = LIF(; τ, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 9.0)
        conn = Dewdrop.SparseCSR(Dewdrop.CPU(), [(1, 2, w, steps(d))]; npre = 2, npost = 2)
        prob = DewdropNetwork(
            m, 2; input = [1.0e6, 0.0], tspan = (0.0, nsteps * dt),
            projection = Projection(DeltaSynapse(), conn; plasticity = STD(; U, τD))
        )
        rec = (spikes = Spikes(), V = Trace(:V))

        Δ = 10                                                                    # steps between spikes
        fired = 1:Δ:nsteps
        x = accumulate((x, _) -> 1 - (1 - (1 - U) * x) * exp(-Δ * dt / τD), fired[2:end]; init = 1.0)
        pushfirst!(x, 1.0)                                                        # the resource each spike finds
        V₂ = [sum(w * x[j] * exp(-(k - (s + d) + 1) * dt / τ) for (j, s) in pairs(fired) if s + d ≤ k; init = 0.0) for k in 1:nsteps]

        for backend in (Serial(), Fused())
            sol = solve(prob, FixedStep(dt); record = rec, backend)
            @test findall(sol.record.spikes.data[1, :]) == fired
            @test maximum(abs, sol.record.V.data[2, :] .- V₂) < 1.0e-9
            # periodic steady state: x* = (1 - e)/(1 - (1 - U)·e) with e = exp(-Δ/τD)
            e = exp(-Δ * dt / τD)
            peak = w * (1 - e) / (1 - (1 - U) * e) * exp(-dt / τ) / (1 - exp(-Δ * dt / τ))
            @test maximum(sol.record.V.data[2, (end - Δ + 1):end]) ≈ peak rtol = 1.0e-6
        end

        # batched: the resource is per member (neuron 1 of the second member never fires)
        b = solve(prob, FixedStep(dt); record = rec, batch = 2, input = [1.0e6 0.0; 0.0 0.0])
        @test maximum(abs, b.record.V.data[2, 1, :] .- V₂) < 1.0e-9
        @test all(iszero, b.record.V.data[:, 2, :])

        # device scatter; the weights are never written, only the resource
        gpu = adapt(JLArray, init(prob, FixedStep(dt); record = rec))
        @test maximum(abs, solve!(gpu).record.V.data[2, :] .- V₂) < 1.0e-9
        @test Array(gpu.syns[1].weight) == [w]
    end
end

@testitem "STD: refuses what it cannot run" tags = [:fast] setup = [Plasticity] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
    net(npre) = DewdropNetwork(
        m, 2; input = 0.0, tspan = (0.0, 1.0),
        projection = Projection(DeltaSynapse(), Dewdrop.SparseCSR(Dewdrop.CPU(), [(1, 2, 1.0, steps(1))]; npre, npost = 2); plasticity = STD())
    )
    @test_throws ArgumentError init(net(1), FixedStep(0.1))                      # the resource is per neuron: npre == npost
    @test_throws ArgumentError init(net(2), FixedStep(0.1); scatter = :compacted)
    @test_throws ArgumentError init(net(2), FixedStep(0.1); scatter = :compacted, batch = 2)
end

@testitem "STD depletes a virtual source once for all its targets" setup = [Plasticity] begin
    using GPUArrays

    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 0.0)
    ext = SparseCSR(CPU(), [(1, 1, 2.0, steps(1)), (1, 3, 3.0, steps(1))]; npre = 1, npost = 3)
    plasticity = STD(; U = 0.4, τD = 5.0)
    # Both sources fire on every step. The first two kicks arrive on steps 2 and 3.
    d = exp(-1 / m.τ)
    x = 1 - plasticity.U * exp(-1 / plasticity.τD)
    expected = [2.0, 0.0, 3.0] * [0.0 d d * (d + x)]
    GPUArrays.allowscalar(false)
    for projection in (
            PoissonSource(DeltaSynapse(), ext; rate = 1000, plasticity),
            SpikeSourceArray(DeltaSynapse(), ext, fill(true, 1, 3); plasticity),
        )
        net = DewdropNetwork(m, 3; input = 0.0, tspan = (0.0, 3.0), projection)
        start(; kw...) = init(net, FixedStep(1.0); record = (; V = Trace(:V)), kw...)
        for g in (start(; backend = Serial()), start(), adapt(JLArray, start()))
            @test solve!(g).record.V.data ≈ expected
            @test Array(only(g.syns).weight) == ext.weight
        end
        for g in (start(; batch = 2), adapt(JLArray, start(; batch = 2)))
            v = solve!(g).record.V.data
            @test v[:, 1, :] ≈ v[:, 2, :] ≈ expected
        end
    end
end

@testitem "a replay that learns ends with its spikes" tags = [:fast] setup = [Plasticity] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 0.0)
    ext = SparseCSR(CPU(), [(1, 1, 2.0, steps(1))]; npre = 1, npost = 1)
    rule = STDP(; Aplus = 0.1, Aminus = 0.1, τplus = 20.0, τminus = 20.0)
    # without monitors, which end with the run too
    function further(projection; kw...)
        g = init(DewdropNetwork(m, 1; input = 0.0, tspan = (0.0, 3.0), projection), FixedStep(1.0); kw...)
        solve!(g)
        return step!(g).n
    end
    for (plasticity, kw) in ((rule, (;)), (STD(), (;)), (STD(), (; batch = 2)))
        @test_throws r"State\) covers only 3" further(SpikeSourceArray(DeltaSynapse(), ext, trues(1, 3); plasticity); kw...)
        @test further(SpikeSourceArray(DeltaSynapse(), ext, trues(1, 4); plasticity); kw...) == 4
        @test further(PoissonSource(DeltaSynapse(), ext; rate = 1000, plasticity); kw...) == 4
    end
end

@testitem "a source learns only if it fires after the neurons" tags = [:fast] setup = [Plasticity] begin
    m = LIF(; τ = 10.0, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1.0, tref = 0.0)
    rule = STDP(; Aplus = 0.1, Aminus = 0.2, τplus = 2.0, τminus = 3.0, wmin = 0.0, wmax = 2.0)
    function start(plasticity, phases...; kw...)
        nb = network(; tspan = (0.0, 3.0))
        population!(nb, :x, m, 1)
        drive!(nb, :x, DeltaSynapse(); p = 1.0, spikes = Bool[1 0 0], weight = 1.2, plasticity)
        return init(build(nb; schedule = Schedule(phases...)), FixedStep(1.0); kw...)
    end
    default = Dewdrop.DEFAULT_PHASES
    g = start(rule, default...)
    solve!(g)
    @test only(g.syns).weight ≈ [1.2 + 0.1 * exp(-1 / 2)]
    for plasticity in (rule, STD()), phases in (
                (:propagate, :deliver, :integrate, :threshold, :reset, :record),
                (:deliver, :integrate, :threshold, :reset, :record),
                (:deliver, :integrate, :threshold, :propagate, :propagate, :reset, :record),
            )
        @test_throws r"SpikeSourceArray with plasticity.*`:propagate`.*after `:threshold`" start(plasticity, phases...)
    end
    @test solve!(start(nothing, :deliver, :integrate, :threshold, :reset, :record)).spike_count == [1]    # without a rule it fires by itself
    @test_throws r"compacted.*\(STD\)" start(STD(), default...; scatter = :compacted)
end

@testitem "integer parameters of a plasticity rule become floats" tags = [:fast] setup = [Plasticity] begin
    p = (; Aplus = 1, Aminus = 2, τplus = 20, τminus = 30)
    @test STDP(; p...) === STDP(; map(Float64, p)...)
    @test STDP(; p..., wmin = 0, wmax = 5) === STDP(; p..., wmin = 0.0, wmax = 5.0)
    @test STDP(; map(Float32, p)...) isa STDP{Float32}         # the default bounds are no `Float64`
    @test STDP(; p..., Aplus = 1.0f0, wmin = 0, wmax = 5) isa STDP{Float32}
    @test STDP(; p..., wmax = 5.0f0) isa STDP{Float32}
    @test STD(; U = 1, τD = 100) === STD(; U = 1.0, τD = 100.0)
    @test STD(; U = 0.5f0) isa STD{Float32}
    @test STD(; τD = 100.0f0) === STD(; U = 0.2f0, τD = 100.0f0)    # both defaults take the type of the other
    @test STD() isa STD{Float64}
end

@testitem "STDP: a network without neurons runs" tags = [:fast] setup = [Plasticity] begin
    rule = STDP(; Aplus = 0.01, Aminus = 0.01, τplus = 20.0, τminus = 20.0)
    none = SparseCSR(Dewdrop.CPU(), Tuple{Int, Int, Float64, Int}[]; npre = 0, npost = 0)
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1.0, tref = 0.0)
    net = DewdropNetwork(m, 0; input = 0.0, tspan = (0.0, 1.0), projection = Projection(DeltaSynapse(), none; plasticity = rule))
    @test isempty(solve(net, FixedStep(1.0)).spike_count)
end
