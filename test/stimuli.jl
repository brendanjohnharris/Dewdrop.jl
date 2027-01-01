@testsnippet Stimuli begin
    using JLArrays

    using GPUArrays

    using Statistics

    using Adapt: Adapt, adapt

    # Unified stimulus seam (src/Stimuli.jl): every external input is an `AbstractStimulus` applied at a compile-time
    # point (:current / :conductance / :kick / :noise). This file covers the families BEYOND the three legacy inputs
    # (input / drive / noise, which the whole suite already exercises byte-identically): FunctionalCurrent/Kick (live
    # f(t) / f(i,t)), TimedArray (tabulated, indexed by step), the analytic shapes, InhomogeneousPoisson, and
    # SpikeSourceArray. The oracle is BACKEND AGREEMENT (Serial == Fused == batched-column-0, stream 0), plus
    # JLArrays under `allowscalar(false)` to prove the device megakernel path never scalar-indexes.

    _slif() = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)

    const SARCH = Dewdrop.CPU()

    # A custom stimulus that reads the parameters of its neuron. Merged and swept models hand it their wrapper otherwise.
    struct LeakPull{P} <: Dewdrop.AbstractStimulus end

    Dewdrop.stim_point(::Type{LeakPull{P}}) where {P} = Val(P)

    Dewdrop.stim_current(::LeakPull, x) = 0.5 * (x.m.EL - x.v)

    Dewdrop.stim_kick(::LeakPull, x) = 0.01 * (x.m.EL - x.v)

    Dewdrop.stim_conductance(::LeakPull, x) = (0.5, 0.5 * x.m.EL)

    # A stand-in for a device: arrays placed on it are `JLArray`s.
    struct StimDevice <: Dewdrop.AbstractArchitecture end

    Dewdrop.array_type(::StimDevice) = JLArray

    both(i, t) = 1.0 * i                                   # a function with a method for either call

    both(i, t, b) = error("called with the member")

    # The call that a function takes is settled once, from the methods it has when the stimulus is made.
    narrow(i, t::Float32) = 2.0f0                          # serves networks in Float32 alone

    narrow(i, t, b) = 3.0f0

    narrowmember(i, t::Float32, b) = 5.0f0 * b

    struct Growing end

    (::Growing)(i, t::Float32) = 4.0f0

    const GROWING = (FunctionalCurrent(Growing()), FunctionalKick(Growing()))

    (::Growing)(t) = 9.0f0                                 # comes too late to change them

    mixedform(t) = 9.0f0

    mixedform(i, t::Float32) = 2.0f0 * i

    struct Gain{T}                                         # its form depends on its float type
        a::T
    end

    (g::Gain)(t::Float32) = g.a + t

    (g::Gain{Float32})(i, t::Float32) = i * g.a + t

    struct Stored{A}                                       # its form depends on where its array is
        values::A
    end

    Adapt.@adapt_structure Stored

    (f::Stored{<:Array})(i, t) = f.values[1]

    (f::Stored)(t) = f.values[1]

    # A stimulus of one's own may return numbers of any type, and a conductance its two values in any container.
    struct _Given{P, V} <: AbstractStimulus
        value::V
    end

    _Given(point, value) = _Given{point, typeof(value)}(value)

    Dewdrop.stim_point(::Type{<:_Given{P}}) where {P} = Val(P)

    Dewdrop.stim_conductance(s::_Given, x) = s.value

    Dewdrop.stim_noise(s::_Given, x) = s.value

    struct _TwoValues                                      # has no `length`
        g::Float64
        i::Float64
    end

    Base.iterate(s::_TwoValues, k = 1) = k == 1 ? (s.g, 2) : k == 2 ? (s.i, 3) : nothing

    struct _Whole{T} <: Dewdrop.AbstractNeuronModel        # its voltage advances to a whole number
        EL::T
        Vθ::Float64
    end

    Dewdrop.float_type(::_Whole{T}) where {T} = T

    Dewdrop.statevars(::Type{<:_Whole}) = (:V, :refrac)

    Dewdrop.membrane_step(::_Whole, V, gtot, itot, dt) = round(Int, Float64(V) + dt * itot)

    Dewdrop.threshold(m::_Whole, V) = V ≥ m.Vθ

    Dewdrop.threshold_voltage(m::_Whole) = m.Vθ

    Dewdrop.reset_value(m::_Whole) = zero(m.EL)

    Dewdrop.refractory(m::_Whole) = zero(m.EL)
end

@testitem "unified stimulus seam" setup = [Stimuli] begin

    @testset "FunctionalCurrent: f(t) and f(i, t), Serial ≡ Fused" begin
        N = 30; dt = 0.1; tspan = (0.0, 100.0)
        # f(t): a suprathreshold sinusoid → spikes; both backends agree bit-for-bit
        p = DewdropNetwork(
            _slif(), N; input = 0.0, tspan = tspan,
            stimuli = sinusoid(amplitude = 10.0, freq = 0.05, offset = 22.0)
        )
        cs = solve(p, FixedStep(dt); backend = Serial()).spike_count
        cf = solve(p, FixedStep(dt); backend = Fused()).spike_count
        @test cs == cf
        @test sum(cf) > 0
        # f(i, t): a per-neuron gradient of constant inputs → monotone rate across neurons
        p2 = DewdropNetwork(
            _slif(), N; input = 0.0, tspan = tspan,
            stimuli = FunctionalCurrent((i, t) -> 15.0 + 0.5 * i)
        )
        c2s = solve(p2, FixedStep(dt); backend = Serial()).spike_count
        c2f = solve(p2, FixedStep(dt); backend = Fused()).spike_count
        @test c2s == c2f
        @test issorted(c2f)                              # higher i → higher input → ≥ rate
    end

    @testset "TimedArray ≡ matching FunctionalCurrent (drift-free step indexing)" begin
        N = 20; dt = 0.1; tspan = (0.0, 80.0); nsteps = 800
        data = [22.0 + 8.0 * sin(0.05 * k) for k in 0:(nsteps - 1)]   # value at step k (0-based)
        ta = DewdropNetwork(_slif(), N; input = 0.0, tspan = tspan, stimuli = TimedArray(data))
        fc = DewdropNetwork(
            _slif(), N; input = 0.0, tspan = tspan,
            stimuli = FunctionalCurrent(t -> 22.0 + 8.0 * sin(0.05 * round(Int, t / dt)))
        )
        cta = solve(ta, FixedStep(dt); backend = Fused()).spike_count
        cfc = solve(fc, FixedStep(dt); backend = Fused()).spike_count
        @test cta == cfc                                 # TimedArray[k] == f(t = k·dt): the step index lines up
        @test solve(ta, FixedStep(dt); backend = Serial()).spike_count == cta
        # per-neuron matrix form (N × nsteps)
        mat = repeat(reshape(data, 1, :), N, 1)
        tam = DewdropNetwork(_slif(), N; input = 0.0, tspan = tspan, stimuli = TimedArray(mat))
        @test solve(tam, FixedStep(dt); backend = Fused()).spike_count == cta
    end

    @testset "TimedArray shape validation" begin
        N = 5; dt = 0.1; tspan = (0.0, 10.0)             # nsteps = 100
        @test_throws ArgumentError solve(
            DewdropNetwork(_slif(), N; input = 0.0, tspan = tspan, stimuli = TimedArray(zeros(50))), FixedStep(dt)
        )
        @test_throws ArgumentError solve(
            DewdropNetwork(_slif(), N; input = 0.0, tspan = tspan, stimuli = TimedArray(zeros(3, 100))), FixedStep(dt)
        )
    end

    @testset "analytic input shapes evaluate correctly" begin
        r = ramp(t1 = 10.0, to = 5.0)                    # 0 at t=0, 5 at t=10, flat after
        @test r.f(1, 0.0) ≈ 0.0
        @test r.f(1, 5.0) ≈ 2.5
        @test r.f(1, 20.0) ≈ 5.0
        jump = ramp(; t0 = 1, t1 = 1, from = -2, to = 1)
        @test jump.f(1, prevfloat(1.0)) == -2
        @test jump.f(1, 1.0) == 1
        s = step_input(amplitude = 3.0, t0 = 4.0)
        @test s.f(1, 3.9) == 0.0 && s.f(1, 4.1) == 3.0
        sn = sinusoid(amplitude = 2.0, freq = 0.25, offset = 1.0)
        @test sn.f(1, 0.0) ≈ 1.0 && sn.f(1, 1.0) ≈ 3.0   # sin(2π·0.25·1) = sin(π/2) = 1
        pl = pulses(amplitude = 1.0, period = 10.0, width = 2.0)
        @test pl.f(1, 1.0) == 1.0 && pl.f(1, 5.0) == 0.0 && pl.f(1, 11.0) == 1.0
    end

    @testset "InhomogeneousPoisson: targeting, f(t) rate, batched col0 ≡ scalar" begin
        N = 6; dt = 0.1; tspan = (0.0, 200.0)
        rate = [400.0, 0.0, 0.0, 0.0, 0.0, 0.0]          # only neuron 1 driven (targeting via a zero rate)
        p = DewdropNetwork(
            _slif(), N; input = 0.0, tspan = tspan,
            stimuli = InhomogeneousPoisson(rate; weight = 25.0, seed = UInt64(7))
        )
        cs = solve(p, FixedStep(dt); backend = Serial()).spike_count
        cf = solve(p, FixedStep(dt); backend = Fused()).spike_count
        @test cs == cf
        @test cf[1] > 0 && all(==(0), cf[2:end])
        @test solve(p, FixedStep(dt)).spike_count == cf                  # reproducible (counter RNG)
        b = solve(p, FixedStep(dt); batch = 3, streams = fill(0, 3))     # stream 0 → scalar reference
        @test b.spike_count[:, 1] == cf
        @test b.spike_count[:, 2] == cf                                  # identical streams → identical columns
        # time-varying rate function; Serial ≡ Fused (relies on the drift-free `t`)
        pf = DewdropNetwork(
            _slif(), N; input = 15.0, tspan = tspan,
            stimuli = InhomogeneousPoisson(t -> 50.0 + t; weight = 1.0, seed = UInt64(9))
        )
        @test solve(pf, FixedStep(dt); backend = Serial()).spike_count ==
            solve(pf, FixedStep(dt); backend = Fused()).spike_count
    end

    @testset "a Poisson mean of 700 events per step is refused (batch = $batch)" for batch in (nothing, 2)
        start(s) = init(DewdropNetwork(_slif(), 3; input = 0.0, tspan = (0.0, 1.0), stimuli = (s,)), FixedStep(0.1); batch)
        for stimulus in (
                r -> PoissonDrive(; rate = r, weight = 0.1),
                r -> InhomogeneousPoisson(r; weight = 0.1),
                r -> InhomogeneousPoisson([0.0, 0.0, r]; weight = 0.1),
                r -> InhomogeneousPoisson([zeros(3, 9) fill(r, 3)]; weight = 0.1),
            )
            @test_throws ArgumentError start(stimulus(7000.0))
            @test start(stimulus(6999.0)).nsteps == 10
        end
        @test start(InhomogeneousPoisson(Any[1, 2.0, 3.0f0]; weight = 0.1)).nsteps == 10
    end

    @testset "a Poisson input checks only the rates needed for the run and each extra step" begin
        function start(rates, nsteps)
            stimuli = InhomogeneousPoisson(rates; weight = 1.0)
            net = DewdropNetwork(_slif(), size(rates, 1); input = 0.0, tspan = (0, nsteps), stimuli)
            return init(net, FixedStep(1.0))
        end
        @test start(Float64[], 1).nsteps == 1
        @test start(Any[1 2.0], 2).nsteps == 2
        @test start([700.0 0.0], 0).nsteps == 0
        @test_throws ArgumentError start([700.0 0.0], 1)

        rates = zeros(1, 2)
        integ = start(rates, 1)
        step!(integ)
        rates[1, 1] = NaN                                  # the first column is spent
        @test step!(integ).n == 2
    end

    @testset "a rate table may hold anything after the run (last rate = $last)" for last in (7000.0, NaN, missing)
        table = InhomogeneousPoisson([0.0 200.0 last]; weight = 2.0, seed = 42)              # rates of three steps
        through = Projection(SynapticInput(DeltaSynapse(), table, 1:1), Dewdrop._empty_csr(SARCH, 1))
        net(nsteps; kw...) = DewdropNetwork(_slif(), 1; input = 0.0, tspan = (0.0, 0.1 * nsteps), kw...)
        for input in ((; stimuli = table), (; projection = through)), kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 2))
            for stack in (identity, n -> Dewdrop._block_diagonal([n, n]))
                haskey(kw, :batch) && stack !== identity && continue
                integ = init(stack(net(2; input...)), FixedStep(0.1); kw...)
                step!(integ)
                @test all(==(0), integ.spike_count)
                step!(integ)
                @test all(==(1), integ.spike_count)
                @test_throws "is too large" step!(integ)       # refused before anything is drawn
                @test integ.n == 2
            end
            @test_throws "is too large" init(net(3; input...), FixedStep(0.1); kw...)
        end
        for mode in (:shared, :multirun, :block)
            @test solve(batch([net(2; stimuli = table), net(2; stimuli = table)]), FixedStep(0.1); mode, progress = false).spike_counts == [[1], [1]]
        end
    end

    @testset "SpikeSourceArray: replay, deterministic, generic synapse, batched" begin
        N = 4; dt = 0.1; tspan = (0.0, 200.0); nsteps = 2000
        extconn = Dewdrop.SparseCSR(SARCH, [(1, 1, 25.0, steps(1))]; npre = 1, npost = N)   # 1 source → neuron 1
        spikes = fill(false, 1, nsteps); spikes[1, 10:10:end] .= true                # one spike every 1 ms
        mk(syn) = DewdropNetwork(
            _slif(), N; input = 0.0, tspan = tspan,
            projections = (Projection(SpikeSourceArray(syn, extconn, spikes), Dewdrop._empty_csr(SARCH, N)),)
        )
        cs = solve(mk(DeltaSynapse()), FixedStep(dt); backend = Serial()).spike_count
        cf = solve(mk(DeltaSynapse()), FixedStep(dt); backend = Fused()).spike_count
        @test cs == cf
        @test cf[1] > 0 && all(==(0), cf[2:end])                        # targeting: only neuron 1
        @test solve(mk(DeltaSynapse()), FixedStep(dt)).spike_count == cf   # deterministic (no RNG)
        @test solve(mk(CurrentSynapse(τ = 5.0)), FixedStep(dt)).spike_count[1] > 0   # generic over synapse
        b = solve(mk(DeltaSynapse()), FixedStep(dt); batch = 2, streams = fill(0, 2))
        @test b.spike_count[:, 1] == cf && b.spike_count[:, 2] == cf     # replay shared across columns
    end

    @testset "combining stimuli (input + drive + functional + timed), all backends" begin
        N = 15; dt = 0.1; tspan = (0.0, 100.0); nsteps = 1000
        p = DewdropNetwork(
            _slif(), N; input = fill(10.0, N), tspan = tspan,
            drive = PoissonDrive(rate = 30.0, weight = 0.5, seed = UInt64(3)),
            stimuli = (ramp(t1 = 80.0, to = 8.0), TimedArray(fill(4.0, nsteps)))
        )
        cs = solve(p, FixedStep(dt); backend = Serial()).spike_count
        cf = solve(p, FixedStep(dt); backend = Fused()).spike_count
        @test cs == cf && sum(cf) > 0
        b = solve(p, FixedStep(dt); batch = 2, streams = fill(0, 2))
        @test b.spike_count[:, 1] == cf
    end

    @testset "builder: stimulate! and freeze round-trip" begin
        N = 20; dt = 0.1; tspan = (0.0, 100.0)
        nb = network(; tspan = tspan)
        population!(nb, :E, _slif(), N; input = 0.0)
        stimulate!(nb, sinusoid(amplitude = 10.0, freq = 0.05, offset = 22.0))
        stimulate!(nb, TimedArray(fill(2.0, 1000)))
        prob = build(nb)
        @test length(prob.stimuli) == 2
        cs = solve(prob, FixedStep(dt); backend = Serial()).spike_count
        cf = solve(prob, FixedStep(dt); backend = Fused()).spike_count
        @test cs == cf && sum(cf) > 0
        fb = freeze(nb)                                          # the spec carries the stimuli
        probf = Dewdrop.materialize(fb, FixedStep(dt))
        @test length(probf.stimuli) == 2
        @test solve(probf, FixedStep(dt)).spike_count == cf
    end

    @testset "GPU-readiness: new stimuli under JLArray + allowscalar(false)" begin
        GPUArrays.allowscalar(false)
        N = 40; dt = 0.1; tspan = (0.0, 60.0); nsteps = 600
        data = [22.0 + 6.0 * sin(0.05 * k) for k in 0:(nsteps - 1)]
        rate = fill(200.0, N)
        extconn = Dewdrop.SparseCSR(SARCH, [(1, 3, 25.0, steps(1))]; npre = 1, npost = N)
        spikes = fill(false, 1, nsteps); spikes[1, 50:50:end] .= true
        p = DewdropNetwork(
            _slif(), N; input = fill(5.0, N), tspan = tspan,
            drive = PoissonDrive(rate = 20.0, weight = 0.4, seed = UInt64(1)),
            noise = WhiteNoise(0.5; seed = UInt64(2)),
            stimuli = (
                FunctionalCurrent(t -> 3.0), TimedArray(data),
                InhomogeneousPoisson(rate; weight = 0.3, seed = UInt64(5)),
            ),
            projections = (Projection(SpikeSourceArray(DeltaSynapse(), extconn, spikes), Dewdrop._empty_csr(SARCH, N)),)
        )
        cpu = init(p, FixedStep(dt); backend = Fused())
        gpu = adapt(JLArray, init(p, FixedStep(dt); backend = Fused()))
        @test gpu.state.state.V isa JLArray
        for _ in 1:nsteps
            step!(cpu); step!(gpu)
        end
        @test Array(gpu.spike_count) == cpu.spike_count   # device megakernel path ≡ CPU fused, no scalar indexing
        GPUArrays.allowscalar(true)
    end
end

# `WhiteNoise` and `PoissonDrive` have keywords of their own, but are stimuli like any other. Passing either through
# `stimuli =` was a MethodError.
@testitem "WhiteNoise / PoissonDrive compose through `stimuli =`" tags = [:fast] setup = [Stimuli] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    mk(; kw...) = DewdropNetwork(m, 32; input = 15.0, tspan = (0.0, 200.0), kw...)
    run(p) = sum(solve(p, FixedStep(0.1); progress = false).spike_count)

    wn = WhiteNoise(3.0; seed = UInt64(7))
    @test run(mk(stimuli = (wn,))) == run(mk(noise = wn))            # same physics either route
    pd = PoissonDrive(; rate = 0.5, weight = 0.4)
    @test run(mk(stimuli = (pd,))) == run(mk(drive = pd))
    @test run(mk(stimuli = wn)) == run(mk(stimuli = [wn])) == run(mk(noise = wn)) > 0   # alone or in any collection
    @test run(mk(stimuli = pd)) == run(mk(drive = pd))

    # a non-stimulus says so, at construction
    @test_throws ArgumentError mk(stimuli = (1.0,))
    @test_throws ArgumentError mk(stimuli = m)
end

@testitem "a stimulus of any kind sees the model of its own neuron" setup = [Stimuli] begin
    @testset "a :$P stimulus sees the model of its own neuron" for P in (:current, :kick, :conductance)
        N = 5; EL = collect(range(-68.0, -60.0; length = N)); alg = FixedStep(0.1)
        model(; τ = 20.0, EL = -65.0) = LIF(; τ, EL, Vθ = -50.0, Vr = -65.0, R = 1.0, tref = 2.0)
        mk(m) = DewdropNetwork(m, N; input = 40.0, tspan = (0.0, 100.0), stimuli = LeakPull{P}())
        run(m; kw...) = solve(mk(m), alg; v0 = -65.0, record = (; V = Trace(:V)), progress = false, kw...)
        V = run(Heterogeneous(model(); EL)).record.V.data
        @test all(i -> V[i, :] == run(model(; EL = EL[i])).record.V.data[i, :], 1:N)
        τs = [10.0, 20.0]
        own = [run(model(; τ)).spike_count for τ in τs]
        @test own[1] != own[2]
        for mode in (:fused, :multirun, :block)
            bs = solve(batch([mk(model(; τ)) for τ in τs]), alg; mode, v0 = -65.0, progress = false)
            @test bs[1] == own[1] && bs[2] == own[2]
        end
    end
end

@testitem "TimedArray `as` is validated" tags = [:fast] setup = [Stimuli] begin
    d = fill(30.0, 2001)
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    driven = sum(
        solve(
            DewdropNetwork(m, 8; input = 0.0, tspan = (0.0, 200.0), stimuli = (TimedArray(d; as = :current),)),
            FixedStep(0.1); progress = false
        ).spike_count
    )
    @test driven > 0
    # a misspelling used to become a type parameter matching no application point: a silent no-op
    @test_throws ArgumentError TimedArray(d; as = :currrent)
    @test_throws ArgumentError TimedArray(d; as = :noise)
end

@testitem "Turbo refuses a :noise stimulus by point, not by field" tags = [:fast] setup = [Stimuli] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    wn = WhiteNoise(3.0; seed = UInt64(7))
    # `_turbo_step!` has no `_apply_noises!`, so BOTH routes must be refused, not just the `noise =` field
    @test_throws ArgumentError init(
        DewdropNetwork(m, 8; input = 15.0, tspan = (0.0, 20.0), noise = wn), FixedStep(0.1); backend = Turbo()
    )
    @test_throws ArgumentError init(
        DewdropNetwork(m, 8; input = 15.0, tspan = (0.0, 20.0), stimuli = (wn,)), FixedStep(0.1); backend = Turbo()
    )
end

@testitem "a Serial step with every kind of stimulus allocates nothing" setup = [Stimuli] begin
    let
        stimuli = (
            ConstantCurrent(ones(64)), FunctionalCurrent(t -> t), FunctionalKick((i, t) -> 0.01 * i),
            FunctionalConductance((i, t) -> 0.002 * i; Erev = 60.0), WhiteNoise(0.1),
            TimedArray(ones(10)), TimedArray(ones(64, 10); as = :kick),
            PoissonDrive(; rate = 1.0, weight = 0.1), InhomogeneousPoisson(t -> 1 + t; weight = 0.1),
            FunctionalConductance(t -> 0.1; Erev = -70.0),
        )
        net = DewdropNetwork(_slif(), 64; input = 0.0, tspan = (0, 1), stimuli)
        g = init(net, FixedStep(0.1); backend = Serial())
        step!(g)
        @test @allocated(step!(g)) == 0
    end
end

@testitem "one step adds each kind of input in its own order" setup = [Stimuli] begin
    # The spacing at a is 2. Ties round to even, so (a + 1) + 3 is a + 6, (a + 3) + 1 is a + 2
    # and a + (1 + 3) is a + 4.
    a = 2.0^53 + 2
    conductance(g) = FunctionalConductance(t -> g; Erev = -1.0)
    kick(v) = TimedArray(reshape(v, :, 1); as = :kick)
    jump(v) = SynapticInput(DeltaSynapse(), kick(v), 1:4)
    projections = (jump([1.0, 0, 1, 0]), jump([3.0, 0, 0, 0]))
    stimuli = (
        ConstantCurrent(1.0), ConstantCurrent(3.0), conductance(a), conductance(1.0), conductance(3.0),
        kick([0.0, a, 3, 0]), kick([0.0, 1, 0, 0]), kick([0.0, 3, 0, 0]),
        _Given(:noise, -a), _Given(:noise, -1.0), _Given(:noise, -3.0),
    )
    m = LIF(; τ = Inf, EL = 0.0, Vθ = Inf, Vr = 0.0, R = 0.0, tref = 0.0)  # no drift
    net = DewdropNetwork(m, 4; input = a, tspan = (0, 1), projections, stimuli)
    record = (; I = Trace(:itot), g = Trace(:gtot))
    for backend in (Serial(), Fused())
        sol = solve(net, FixedStep(1.0); backend, v0 = [a, 0, a, 0], record, progress = false)
        # Currents add from the left, conductances from the right. Each reversal is -1.
        @test vec(sol.record.g.data) == fill(a + 4, 4)
        @test vec(sol.record.I.data) == fill(2.0, 4)
        # Two jumps, three kicks, one of each, or neither. Noise adds -(a + 4) to all four.
        @test isequal(sol.state.state.V, [0.0, 0, 2, -(a + 4)])
    end
end

@testitem "Serial and Fused agree at every step for combined stimuli and projections" setup = [Stimuli] begin
    function same_steps(net)
        alg = FixedStep(0.1)
        a = init(net, alg; backend = Serial())
        b = init(net, alg; backend = Fused())
        for _ in 1:a.nsteps
            step!(a)
            step!(b)
            isequal(a.state.state.V, b.state.state.V) || return false
            isequal(a.state.state.refrac, b.state.state.refrac) || return false
            a.spiked == b.spiked || return false
        end
        return a.spike_count == b.spike_count && minimum(a.spike_count) > 5
    end
    # Each combination runs in one of the two number types, since each takes seconds to compile.
    @testset "$T" for (T, single) in ((Float32, true), (Float64, false))
        N = 16
        m = LIF(; τ = T(5), EL = T(-65), Vθ = T(-50), Vr = T(-60), R = T(1), tref = T(0.7))
        net(ps, stimuli) = DewdropNetwork(m, N; input = T.(35 .+ (1:N)), tspan = (0, 60), projections = ps, stimuli)
        dual = (; τr = T(1), τd = T(5), Erev = T(-4))
        synapses = (DeltaSynapse(), CurrentSynapse(T(4)), ConductanceSynapse(T(4), T(-4)), DualExpSynapse(; dual...), FrozenDualExpSynapse(; dual...))
        conn = fixed_prob(CPU(), N, N, 0.25; weight = T(0.013), delay = steps(2), seed = 3)
        proj(s) = Projection(s, conn)
        sources = (
            PoissonSource(DeltaSynapse(), conn; rate = 600, seed = 4),
            SpikeSourceArray(DeltaSynapse(), conn, [iszero((i + n) % 13) for i in 1:N, n in 1:600]),
            Projection(DeltaSynapse(), conn; plasticity = STD()),
            SynapticInput(DeltaSynapse(), FunctionalKick(t -> T(-0.019)), 2:N),
        )
        groups = (
            ntuple(j -> FunctionalCurrent((i, t) -> T(0.11j) * i), 3),
            ntuple(j -> FunctionalConductance((i, t) -> T(0.00013j) * i; Erev = T(-7j)), 3),
            ntuple(j -> PoissonDrive(; rate = T(2.7j), weight = T(0.17j), seed = j), 3),
            ntuple(j -> WhiteNoise(T(0.37j); seed = j), 3),
        )
        together = (map(proj, synapses)..., sources...)
        @testset "$n of $(nameof(typeof(first(group))))" for group in groups, n in 1:3
            @test same_steps(net(isodd(n) == single ? together : (), group[1:n]))
        end
        mixed = (groups[1]..., groups[2]..., groups[3]..., groups[4]...)
        @test same_steps(net(single ? together : (), mixed))
        @testset "all stimuli with $(nameof(typeof(syn)))" for syn in synapses[(1 + single):2:end]
            @test same_steps(net((proj(syn),), mixed))
        end
    end
end

@testitem "phase by phase, conductances add in order on the CPU and the device" setup = [Stimuli] begin
    schedule = Schedule(:integrate, :record)
    GPUArrays.allowscalar(false)
    try
        for T in (Float32, Float64)
            a = T(2)^precision(T)                         # a + 1 rounds to a
            large = FunctionalConductance(t -> a; Erev = -one(T))
            small = FunctionalConductance(t -> one(T); Erev = one(T))
            for (stimuli, g, I) in (((large, small, small), a + 2, 2), ((small, small, large), a, 2))
                net = DewdropNetwork(convertfloat(T, _slif()), 3; input = a, tspan = (0, 1), schedule, stimuli)
                cpu = init(net, FixedStep(0.1))
                for integ in (cpu, adapt(JLArray, cpu))
                    step!(integ)
                    @test Array(integ.gtot) == fill(g, 3)
                    @test Array(integ.itot) == fill(I, 3)
                end
            end
        end
    finally
        GPUArrays.allowscalar(true)
    end
end

# Under a constant current `I` and conductance `g`, the LIF membrane is linear with constant coefficients: `V`
# relaxes to `V∞ = (EL + R·(I + g·Erev)) / (1 + R·g)` with time constant `τ / (1 + R·g)`. The oracle here is that
# solution, on the two scalar backends and on each column of a batched run.
@testitem "ConstantCurrent and FunctionalConductance: closed-form V(t)" setup = [Stimuli] begin
    let
        N, τ, EL, R, dt = 4, 20.0, -65.0, 2.0, 0.1
        ts = dt .* (1:1000)                                       # a trace column holds V at the end of its step
        m = LIF(; τ, EL, Vθ = 1.0e6, Vr = EL, R, tref = 2.0)      # never spikes
        net(input, stimuli) = DewdropNetwork(m, N; input, stimuli, tspan = (0.0, 100.0))
        function relax(V0, t; I, g = 0.0, Erev = 0.0)
            V∞ = (EL + R * (I + g * Erev)) / (1 + R * g)
            return V∞ + (V0 - V∞) * exp(-t * (1 + R * g) / τ)
        end
        function follows(prob, exact)
            rec = (V = Trace(:V),)
            scalar = [solve(prob, FixedStep(dt); record = rec, backend).record.V.data for backend in (Serial(), Fused())]
            batched = solve(prob, FixedStep(dt); record = rec, batch = 2).record.V.data
            return all(V -> maximum(abs, V .- exact) < 1.0e-9, (scalar..., batched[:, 1, :], batched[:, 2, :]))
        end

        @testset "ConstantCurrent: shared, per neuron, added to `input =`" begin
            I = [1.0, 3.0, -2.0, 5.0]
            @test follows(net(0.0, ConstantCurrent(2.5)), [relax(EL, t; I = 2.5) for i in 1:N, t in ts])
            @test follows(net(0.0, ConstantCurrent(I)), [relax(EL, t; I = I[i]) for i in 1:N, t in ts])
            @test follows(net(0.5, ConstantCurrent(I)), [relax(EL, t; I = 0.5 + I[i]) for i in 1:N, t in ts])
            perbatch = [I 2 .* I]                                 # N × B: one column per member
            V = solve(net(0.5, ConstantCurrent(perbatch)), FixedStep(dt); record = (V = Trace(:V),), batch = 2).record.V.data
            @test maximum(abs, V .- [relax(EL, t; I = 0.5 + perbatch[i, b]) for i in 1:N, b in 1:2, t in ts]) < 1.0e-9
        end

        @testset "FunctionalConductance: f(i, t) opening mid-run on top of a current" begin
            I, Erev, t0 = 1.5, 0.0, 20.0
            g(i) = 0.05 * i
            function exact(i, t)
                t < t0 + dt / 2 && return relax(EL, t; I)
                return relax(relax(EL, t0; I), t - t0; I, g = g(i), Erev)
            end
            opening = FunctionalConductance((i, t) -> t > t0 - dt / 2 ? g(i) : 0.0; Erev)
            @test follows(net(I, opening), [exact(i, t) for i in 1:N, t in ts])
        end

        @testset "FunctionalConductance: f(t), two reversal potentials sum" begin
            pair = (FunctionalConductance(t -> 0.1; Erev = 0.0), FunctionalConductance(t -> 0.3; Erev = -80.0))
            exact = [relax(EL, t; I = 1.5, g = 0.4, Erev = -60.0) for i in 1:N, t in ts]   # (0.1·0 - 0.3·80) / 0.4 = -60
            @test follows(net(1.5, pair), exact)
        end

        @testset "a row or a column of N currents is a per-neuron current" begin
            current = [10.0, 14.0, 18.0]
            spikes(; input = 0.0, batch = nothing, kw...) = solve(DewdropNetwork(LIF(; τ = 20.0, EL = 0.0, Vθ = 8.0, Vr = 0.0, R = 1.0, tref = 2.0), 3; input, tspan = (0.0, 100.0), kw...), FixedStep(0.1); batch).spike_count
            ref = spikes(input = current)
            @test allunique(ref)
            for c in (current', reshape(current, 1, 3), reshape(current, 3, 1))
                @test spikes(input = c) == spikes(stimuli = ConstantCurrent(c)) == ref
                @test spikes(; batch = 2, stimuli = ConstantCurrent(c)) == [ref ref]
            end

            for (input, expected) in (
                    (reshape([1.0, 2.0], 2, 1), [1 1; 2 2]),
                    (fill(3.0, 1, 1), [3 3]),
                    ([1.0 2.0], [1 2]),
                )
                prob = DewdropNetwork(m, size(expected, 1); input, tspan = (0.0, dt))
                sol = solve(prob, FixedStep(dt); batch = 2, record = (; i = Trace(:itot)), progress = false)
                @test sol.record.i.data[:, :, 1] == expected
            end
        end

        # unchecked, the `@inbounds` read runs past the end of the vector and returns whatever is there
        @testset "a per-neuron current of the wrong length is refused" begin
            @test_throws ArgumentError init(net(ones(2, 2), nothing), FixedStep(dt))    # four values in two rows
            for prob in (net(ones(N - 1), nothing), net(0.0, ConstantCurrent(ones(N - 1)))), batch in (nothing, 2)
                @test_throws ArgumentError solve(prob, FixedStep(dt); batch)
            end
            for sz in ((N - 1, 2), (N, 3))                        # a matrix must be N × B
                @test_throws ArgumentError solve(net(0.0, ConstantCurrent(ones(sz))), FixedStep(dt); batch = 2)
            end
            @test_throws ArgumentError solve(net(0.0, ConstantCurrent(ones(N - 1, 1))), FixedStep(dt))
            for sz in ((N, 2), (N, 0)), prob in (net(ones(sz), nothing), net(0.0, ConstantCurrent(ones(sz))))
                @test_throws "pass `batch = $(sz[2])`" solve(prob, FixedStep(dt))         # a column per member
            end
            @test solve(net(ones(N, 1), nothing), FixedStep(dt)).nsteps == solve(net(1.0, nothing), FixedStep(dt)).nsteps
            odd = DewdropNetwork(m, N; input = 0.0, noise = ConstantCurrent(ones(N, 1)), tspan = (0.0, 100.0))
            @test_throws ArgumentError solve(odd, FixedStep(dt); batch = 2)               # `noise` takes any stimulus
            @test_throws ArgumentError solve(batch([odd, odd]), FixedStep(dt))
        end

        @testset "`drive` takes a PoissonDrive alone" begin
            prob = DewdropNetwork(m, N; input = 0.0, drive = ConstantCurrent(1.0), tspan = (0.0, 100.0))
            for kw in ((;), (; batch = 2))
                @test_throws "give a ConstantCurrent through `stimuli =`" solve(prob, FixedStep(dt); kw...)
            end
            for mode in (:shared, :multirun, :block)
                @test_throws "give a ConstantCurrent through `stimuli =`" solve(batch([prob, prob]), FixedStep(dt); mode)
            end
        end
    end
end

# Tabulated inputs hold one value per step and are read without a bounds check.
@testitem "a step past the end needs data in the input tables" setup = [Stimuli] begin
    ext = Dewdrop.SparseCSR(SARCH, [(1, 1, 1.0, steps(1))]; npre = 1, npost = 3)
    inputs(L) = (
        (; stimuli = TimedArray(ones(L))), (; stimuli = TimedArray(ones(3, L); as = :kick)),
        (; stimuli = InhomogeneousPoisson(ones(3, L); weight = 0.1)),
        (; projection = Projection(SpikeSourceArray(DeltaSynapse(), ext, trues(1, L)), Dewdrop._empty_csr(SARCH, 3))),
    )
    for L in (10, 12), input in inputs(L), kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 2))
        integ = init(DewdropNetwork(_slif(), 3; input = 0.0, tspan = (0.0, 1.0), input...), FixedStep(0.1); kw...)
        foreach(_ -> step!(integ), 1:L)                      # a table may be longer than the run
        @test_throws "cannot take step $(L + 1): the run was set up for 10 steps" step!(integ)
        @test integ.n == L
    end
end

# The time of step `n` is `tspan[1] + n*dt`, whichever backend takes the step.
@testitem "a stimulus sees the time from the start of the run" setup = [Stimuli] begin
    function input_at(stimuli, tspan; kw...)
        prob = DewdropNetwork(_slif(), 1; input = 0.0, tspan, stimuli)
        return vec(solve(prob, FixedStep(0.1); record = (i = Trace(:itot),), kw...).record.i.data)
    end
    for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 1))
        clock(tspan) = input_at(FunctionalCurrent(t -> t), tspan; kw...)
        @test clock((0.0, 10.04)) ≈ 0.1 .* (0:99)
        @test clock((5.0, 15.0)) ≈ 5.0 .+ 0.1 .* (0:99)
        for tspan in ((0.0, 0.3), (0.0, 10.04), (0.1, 0.7), (5.0, 15.04))
            @test first(clock(tspan)) == tspan[1]
        end
        @test input_at(step_input(; amplitude = 2.0), (0.0, 0.3); kw...) == [2.0, 2.0, 2.0]      # on from the first step
        @test input_at(pulses(; amplitude = 2.0, period = 0.3, width = 0.15), (0.0, 0.6); kw...) == [2.0, 2.0, 0.0, 2.0, 2.0, 0.0]

        # 0.01f0 is a little less than 0.01, but step 50 of a run from -0.5 starts at 0
        prob = DewdropNetwork(
            Dewdrop.convertfloat(Float32, _slif()), 1;
            input = 0.0f0, tspan = (-0.5f0, 0.5f0), stimuli = step_input(; amplitude = 2.0f0)
        )
        i = vec(solve(prob, FixedStep(0.01f0); record = (i = Trace(:itot),), kw...).record.i.data)
        @test i == [zeros(50); fill(2, 50)]
    end
end

# A shape that jumps at the start of a step has jumped in that step, however the two times are rounded.
@testitem "an input shape switches in the step that rounding would put next to it" tags = [:fast] setup = [Stimuli] begin
    level(shape, t, n, dt) = Dewdrop._call_it(shape.f, (; t, n, dt))
    for (t0, t, n, dt, on) in (
            (0.0005, 0.0, 0, 1.0, 1), (0.005, 0.0, 0, 1.0, 0),                  # 1e-3 of a step
            (524288.0625f0, 524288.0f0, 0, 0.125f0, 1),                          # rounding in the time that is left,
            (131072.015625f0, 131072.0f0, 0, 1.0f0, 1),                          # in the time of the step,
            (131072.03125f0, 131072.0f0, 131072, 1.0f0, 1),                      # in the time run so far,
            (0.02f0, 0.0f0, 131072, 1.0f0, 1), (0.027f0, 0.0f0, 131072, 1.0f0, 0),       # and in the start of the run
            (0.0234375f0, 0.0f0, 131072, 1.0f0, 1),
        )
        @test level(step_input(; amplitude = one(t0), t0), t, n, dt) == on
    end
    for (period, width, t0, t, dt, on) in (
            (1.0, 0.25, 0.0, -0.0009765625, 0.9765625, 1), (1.0, 0.25, 0.0, 0.9990234375, 0.9765625, 1),       # a pulse starts
            (1.0, 0.25, 0.0, 0.2490234375, 0.9765625, 0),                                  # and ends
            (1.0, 0.9999, 0.0, 0.9999, 1.0, 0), (1.0, 0.999, 0.0, -0.00075, 1.0, 1),       # a gap shorter than the tolerance
            (131072.015625f0, 1.0f0, -131072.0f0, 0.0f0, 1.0f0, 1),
        )
        @test level(pulses(; amplitude = one(t0), period, width, t0), t, 0, dt) == on
    end
end

@testitem "an input shape jumps at the step that starts at its time" setup = [Stimuli] begin
    @testset "an input shape jumps at the step that starts at its time ($T)" for T in (Float64, Float32)
        quiet = LIF(; τ = T(1), EL = T(0), Vθ = T(1.0e6), Vr = T(0), R = T(1), tref = T(0))
        function on(stimuli, t0, dt, nsteps; var = :itot, kw...)                          # times are rational numbers
            prob = DewdropNetwork(quiet, 1; input = T(0), tspan = (T(t0), T(t0 + nsteps * dt)), stimuli)
            trace = solve(prob, FixedStep(T(dt)); record = (; x = Trace(var)), progress = false, kw...).record.x.data
            return reshape(trace, :, nsteps)[1, :] .> 0
        end
        amplitude, n = T(1), 0:99
        wrong = Tuple{Symbol, Float64, Float64, Int}[]
        for t0 in (-1000, -100, -1 // 2, 0, 13 // 50, 69 // 100, 13 // 10, 100),
                dt in (1 // 100, 1 // 50, 1 // 20, 1 // 10, 1 // 8, 1 // 5, 1 // 4, 1 // 2, 1), k in (1, 2, 3, 7, 9, 10, 33, 50, 77)

            at = T(t0 + k * dt)
            for (name, shape, expected) in (
                    (:step_input, step_input(; amplitude, t0 = at), n .≥ k),
                    (:ramp, ramp(; to = amplitude, t0 = at, t1 = at), n .≥ k),
                    (:pulses, pulses(; amplitude, t0 = at, period = T(10 * dt), width = T(3 * dt)), (n .≥ k) .& (mod.(n .- k, 10) .< 3)),
                )
                on(shape, t0, dt, 100) == expected || push!(wrong, (name, t0, dt, k))
            end
        end
        @test isempty(wrong)
        pulse(period, width; t0 = 0) = pulses(; amplitude, t0 = T(t0), period = T(period), width = T(width))
        far = T === Float32 ? 2^20 : 2^49                                                 # where `T` resolves a single step
        for t0 in (far, -far - 1)
            for shape in (step_input(; amplitude, t0 = T(t0 + 1 // 4)), ramp(; to = amplitude, t0 = T(t0 + 1 // 4), t1 = T(t0 + 1 // 4)))
                @test on(shape, t0, 1 // 8, 4) == [false, false, true, true]
            end
            @test on(pulse(1 // 4, 1 // 8; t0), t0, 1 // 8, 4) == [true, false, true, false]
        end
        late = T === Float32 ? 100_000 : 100_000 * 2^29                                   # `T` tells a quarter of a step from its rounding
        for shape in (step_input(; amplitude, t0 = T(late + 1 // 32)), ramp(; to = amplitude, t0 = T(late + 1 // 32), t1 = T(late + 1 // 32)))
            @test on(shape, late, 1 // 8, 4) == [false, true, true, true]
        end
        @test on(pulse(1 // 4, 1 // 16; t0 = late + 1 // 32), late, 1 // 8, 4) == falses(4)
        @test findfirst(on(step_input(; amplitude, t0 = T(100_000 + 1 // 32)), 0, 1 // 8, 800_010)) == 800_002
        @test on(pulse(2 // 5, 1.0e-5), 128, 1 // 10, 1000) == (mod.(0:999, 4) .== 0)     # shorter than the rounding of the time
        for width in (1 // 1000, 2.0^-14, 1.0e-6)                                         # pulses far shorter than a step
            @test on(pulse(1 // 4, width), 0, 1 // 8, 6) == [true, false, true, false, true, false]
            @test on(pulse(1 // 4, 1 // 4 - T(width)), 0, 1 // 8, 6) == trues(6)
            @test on(pulse(1 // 4, width; t0 = 1 // 16), 0, 1 // 8, 6) == falses(6)
        end
        @test sum(on(pulse(1 // 4, 0.05), 0, 1 // 8, 2^20)) == 2^19                       # over a long run
        @test !any(on(pulse(1, 0; t0 = 1.59), 69 // 100, 1 // 10, 25)) && sum(on(pulse(1, 1; t0 = 1.59), 69 // 100, 1 // 10, 25)) == 16
        for kw in ((; backend = Serial()), (; backend = Fused()), (; backend = Differentiable()), (; batch = 2))
            @test on(step_input(; amplitude, t0 = T(far + 1 // 4)), far, 1 // 8, 4; var = :V, kw...) == [false, false, true, true]
            @test findfirst(on(step_input(; amplitude, t0 = T(1.59)), 69 // 100, 1 // 10, 25; var = :V, kw...)) == 10
            @test findfirst(on(step_input(; amplitude, t0 = T(1.6)), 69 // 100, 1 // 10, 25; var = :V, kw...)) == 11      # not before its time
        end
    end
end

@testitem "convertfloat keeps the application point of a TimedArray" setup = [Stimuli] begin
    for as in (:current, :kick), data in (ones(100), ones(4, 100))
        ta = Dewdrop.convertfloat(Float32, TimedArray(data; as))
        @test ta isa TimedArray{as}
        @test eltype(ta.data) === Float32
    end
    # through a network specification: a kick of 25 mV per step fires at every step without a refractory period
    nb = network(; tspan = (0.0, 10.0))
    population!(nb, :E, LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 0.0), 4; input = 0.0)
    stimulate!(nb, TimedArray(fill(25.0, 100); as = :kick))
    sol = solve(Dewdrop.convertfloat(Float32, freeze(nb)), FixedStep(0.1); progress = false)
    @test eltype(sol.state.state.V) === Float32
    @test sol.spike_count == fill(100, 4)
    converted = solve(build(Dewdrop.convertfloat(Float32, nb)), FixedStep(0.1); progress = false)     # and the builder itself
    @test eltype(converted.state.state.V) === Float32 && converted.spike_count == sol.spike_count
end

@testitem "integer parameters of a stimulus become floats" tags = [:fast] setup = [Stimuli] begin
    @test PoissonDrive(; rate = 2, weight = 1) === PoissonDrive(; rate = 2.0, weight = 1.0)
    @test PoissonDrive(; rate = 2, weight = 0.5f0) isa PoissonDrive{Float32}
    @test PoissonDrive(; rate = UInt(2), weight = -1).weight === -1.0
    @test WhiteNoise(3) === WhiteNoise(3.0)
    @test InhomogeneousPoisson(2; weight = 1) === InhomogeneousPoisson(2.0; weight = 1.0)
    @test FunctionalConductance(t -> t; Erev = 0).Erev === 0.0
    shapes(x) = (
        ramp(; t1 = x(10), to = x(5)), step_input(; amplitude = x(3)), sinusoid(; amplitude = x(2), freq = x(1)),
        pulses(; amplitude = x(1), period = x(10), width = x(2)),
    )
    for (ints, floats, singles) in zip(shapes(Int), shapes(Float64), shapes(Float32))
        @test all(t -> ints.f(1, t) === floats.f(1, t), (0.0, 0.3, 5.0))
        @test singles.f(1, 0.3f0) isa Float32                # the default `t0`, `base`, … are no `Float64`
    end
    @test ramp(; t1 = UInt(2), from = -1, to = 3).f(1, 0.0) == -1
    @test step_input(; amplitude = UInt(3), t0 = 1, base = -1 // 2).f(1, 0.0) == -0.5
    @test sinusoid(; amplitude = UInt(3), freq = 1, offset = -1).f(1, 0.0) == -1
    @test pulses(; amplitude = UInt(3), period = 2, width = 1, base = -1).f(1, 1.5) == -1
end

@testitem "an input as a function of the neuron, the time, and the member" setup = [Stimuli] begin
    let
        N, B, alg = 5, 3, FixedStep(0.1)
        net(s; arch = SARCH) = DewdropNetwork(_slif(), N; input = 0.0, tspan = (0.0, 60.0), stimuli = s, arch)
        V(s; kw...) = solve(net(s), alg; record = (; V = Trace(:V)), progress = false, kw...).record.V.data
        f(i, t, b) = (i + t / 30) * b
        table = [f(i, 0, b) for i in 1:N, b in 1:B]
        @testset "$name" for (name, input) in (
                "current" => FunctionalCurrent,
                "kick" => f -> FunctionalKick(f), "conductance" => f -> FunctionalConductance(f; Erev = 30.0),
                "Poisson rate" => f -> InhomogeneousPoisson(f; weight = 0.2, seed = 3),
            )
            each = V(input(f); batch = B, streams = zeros(Int, B))
            own = [V(input((i, t) -> f(i, t, b))) for b in 1:B]
            @test allunique(own) && all(b -> each[:, b, :] == own[b], 1:B)
            for backend in (Serial(), Fused())
                @test V(input(f); backend) == V(input((i, t) -> f(i, t, 1)); backend)        # a single run is member 1
            end
            @test V(input(both); batch = 2)[:, 1, :] == V(input((i, t) -> 1.0 * i))          # `f(i, t)` goes first, as before

            # a function may hold arrays, which move to the device with the network
            held = input((i, t, b) -> table[i, b])
            ig = init(net(held; arch = StimDevice()), alg; batch = B)
            @test ig.state.state.V isa JLArray
            GPUArrays.allowscalar(false)
            solve!(ig)
            GPUArrays.allowscalar(true)
            @test Array(ig.state.state.V) == solve(net(held), alg; batch = B, progress = false).state.state.V
        end
        # on the CPU a function keeps its arrays: a caller may change them between steps
        gain = [1.0]
        ig = init(net(FunctionalCurrent((i, t) -> gain[1])), alg)
        step!(ig); before = copy(ig.state.state.V)
        gain[1] = 5.0; step!(ig)
        @test ig.state.state.V[1] - before[1] > 3 * before[1]
    end
end

@testitem "a function of time alone receives the network's time type" setup = [Stimuli] begin
    m = LIF(10.0f0, 0.0f0, 100.0f0, 0.0f0, 1.0f0, 0.0f0)
    function voltage(stimuli; kw...)
        net = DewdropNetwork(m, 2; input = 0.0f0, tspan = (0, 1), stimuli)
        return solve(net, FixedStep(0.1); progress = false, kw...).state.state.V
    end
    signal(::Type{T}) where {T} = (t::T) -> 4 + t
    @testset "$name" for (name, input) in (
            "current" => FunctionalCurrent, "kick" => FunctionalKick,
            "conductance" => f -> FunctionalConductance(f; Erev = 30.0f0),
            "Poisson rate" => f -> InhomogeneousPoisson(f; weight = 0.2f0, seed = 3),
        )
        ref = voltage(input(t -> 4 + t); backend = Serial())
        @test !iszero(ref)
        @test convertfloat(Float32, input(Gain(4.0))) === input(Gain(4.0f0))  # gains a two-argument method
        for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 2, streams = [0, 0]))
            for T in (Float32, AbstractFloat, Real)
                @test voltage(input(signal(T)); kw...) == (haskey(kw, :batch) ? [ref ref] : ref)
            end
            @test_throws MethodError voltage(input(signal(Float64)); kw...)
        end
    end
end

@testitem "the call form of an input function" setup = [Stimuli] begin
    m = LIF(; τ = 20.0f0, EL = 0.0f0, Vθ = 20.0f0, Vr = 0.0f0, R = 1.0f0, tref = 2.0f0)
    net(s; arch = SARCH) = DewdropNetwork(m, 2; input = 0.0f0, tspan = (0.0f0, 1.0f0), stimuli = s, arch)
    itot(s; kw...) = solve(net(s), FixedStep(0.5f0); record = (; I = Trace(:itot)), progress = false, kw...).record.I.data
    V(s; kw...) = Array(solve!(init(net(s; kw...), FixedStep(0.5f0))).state.state.V)
    @test itot(FunctionalCurrent(+))[:, 1] == [1, 2]      # both +(i, t) and +(t) apply
    @test all(==(2), itot(FunctionalCurrent(narrow))) && all(==(2), itot(FunctionalCurrent(narrow); batch = 2))
    @test itot(FunctionalCurrent(narrowmember); batch = 2)[1, :, 1] == [5, 10]
    for arch in (SARCH, StimDevice())
        @test V(GROWING[1]; arch) == V(FunctionalCurrent((i, t) -> 4.0f0))
        @test V(GROWING[2]; arch) == V(FunctionalKick((i, t) -> 4.0f0))
    end
    for S in (FunctionalCurrent, FunctionalKick, f -> FunctionalConductance(f; Erev = 30.0f0), f -> InhomogeneousPoisson(f; weight = 0.2f0))
        s = S(Stored([4.0f0]))
        moved = solve!(adapt(JLArray, init(net(s), FixedStep(0.5f0))))
        @test V(s) == V(S((i, t) -> 4.0f0)) == V(s; arch = StimDevice()) == Array(moved.state.state.V)
    end
    @test itot(Dewdrop.convertfloat(Float32, FunctionalCurrent(Gain(4.0))))[:, 1] == [4, 8]
    @test itot(FunctionalCurrent(Gain(4.0)))[:, 1] == [4, 4]
    @test all(==(1), itot(FunctionalCurrent(abs ∘ ((t::Float32) -> -1.0f0))))
    optional(i, t::Float32, b = 1) = b
    several(t::Float32) = 0
    several(i, t, b) = b
    @test itot(FunctionalCurrent(optional); batch = 2)[1, :, 1] == [1, 1]
    @test itot(FunctionalCurrent(several); batch = 2)[1, :, 1] == [1, 2]
    @test all(==(2), itot(FunctionalCurrent((args...) -> length(args))))
    @test FunctionalCurrent(t -> nothing).f(1, 0.0f0) === nothing
    # a composition accepts any arguments, so its innermost function decides; it was always called with two
    @test itot(FunctionalCurrent(abs ∘ mixedform))[:, 1] == [2, 4] && all(==(9), itot(FunctionalCurrent(mixedform)))
    @test all(==(1), itot(FunctionalCurrent(abs ∘ (t -> -1.0f0))))
    @test all(==(1), itot(FunctionalCurrent(abs ∘ ((i, t) -> -1.0f0 * i)))[1, :])
    @test itot(FunctionalCurrent(abs ∘ ((i, t, b) -> -1.0f0 * b)); batch = 2)[1, :, 1] == [1, 2]
end

@testitem "an array with a page per member is refused" tags = [:fast] setup = [Stimuli] begin
    net(s) = DewdropNetwork(_slif(), 4; input = 0.0, tspan = (0.0, 1.0), stimuli = s)
    pages = fill(0.1, 4, 10, 2)
    for s in (TimedArray(pages), TimedArray(pages; as = :kick), InhomogeneousPoisson(pages; weight = 1.0)), kw in ((;), (; batch = 2))
        @test_throws "f(i, t, b)" init(net(s), FixedStep(0.1); kw...)
    end
end

@testitem "a rate table may be a view of an array on a device" setup = [Stimuli] begin
    @testset "a rate table may be a view of an array on a device ($(nameof(typeof(rates))))" for rates in (
            [1.0f0 1.0f0; 2.0f0 1.0f0; 1.0f0 0.0f0; 0.0f0 700.0f0]', transpose([1.0f0 1.0f0; 2.0f0 1.0f0; 1.0f0 0.0f0; 0.0f0 700.0f0]),
            PermutedDimsArray([1.0f0 1.0f0; 2.0f0 1.0f0; 1.0f0 0.0f0; 0.0f0 700.0f0], (2, 1)),
            view([1.0f0 1.0f0; 2.0f0 1.0f0; 1.0f0 0.0f0; 0.0f0 700.0f0; 9.0f9 9.0f9]', :, 1:4),
            PermutedDimsArray([1.0f0 2.0f0 1.0f0 0.0f0; 1.0f0 1.0f0 0.0f0 700.0f0], (1, 2)),
            PermutedDimsArray(transpose([1.0f0 2.0f0 1.0f0 0.0f0; 1.0f0 1.0f0 0.0f0 700.0f0]), (2, 1)),
        )
        m = LIF(; τ = 1.0f0, EL = 0.0f0, Vθ = 10.0f0, Vr = 0.0f0, R = 1.0f0, tref = 0.0f0)
        start(rate, arch) = init(DewdropNetwork(m, 2; input = 0.0f0, tspan = (0.0, 2.0), arch, stimuli = InhomogeneousPoisson(rate; weight = 0.5f0)), FixedStep(1.0))
        for integ in (start(rates, StimDevice()), adapt(JLArray, start(rates, SARCH)))
            foreach(_ -> step!(integ), 1:3)                                # the third column is one step past the run
            @test Array(integ.state.state.V) == foldl((g, _) -> (step!(g); g), 1:3; init = start(Matrix(rates), SARCH)).state.state.V
            @test_throws "is too large" step!(integ)
        end
    end
end

@testitem "a column of a rate table is read on its device" setup = [Stimuli] begin
    let
        table = JLArray(ones(Float32, 4, 2))
        column(a) = Dewdrop._columns(a, 1:1)
        for a in (table, table', transpose(table), PermutedDimsArray(table, (2, 1)))
            table .= 1
            first_column = column(a)
            table .= 2
            @test maximum(first_column) == 2                               # it is no copy, so the table does not go to the host
        end
        wrapped = PermutedDimsArray(table, (1, 2))                          # which a device cannot reduce
        for a in (wrapped', transpose(wrapped), PermutedDimsArray(transpose(table), (2, 1)), view(transpose(table), :, 1:3))
            @test maximum(column(a)) == 2
        end
    end
end

@testitem "a conductance is any two values" setup = [Stimuli] begin
    let
        @testset "a conductance is any two values ($(nameof(typeof(value))))" for value in (1 => 2.0, 1:2, [1.0, 2.0], _TwoValues(1.0, 2.0))
            function run(value; kw...)
                net = DewdropNetwork(_slif(), 4; input = 0.0, tspan = (0.0, 1.0), stimuli = _Given(:conductance, value))
                integ = init(net, FixedStep(0.1); kw...)
                foreach(_ -> step!(integ), 1:3)
                return integ.state.state.V[1], @allocated step!(integ)
            end
            for kw in ((; backend = Serial()), (; backend = Fused()), (; backend = Differentiable()), (; batch = 2))
                @test first(run(value; kw...)) == first(run((1.0, 2.0); kw...))
            end
            @test last(run(value; backend = Fused())) == 0
        end
    end
end

@testitem "noise keeps its fraction beside a voltage that is a whole number" setup = [Stimuli] begin
    net = DewdropNetwork(_Whole(0.0, 1.2), 1; input = 8.0, tspan = (0.0, 0.125), stimuli = _Given(:noise, 0.25))
    for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 1))
        @test vec(solve(net, FixedStep(0.125); progress = false, kw...).spike_count) == [1]
    end
    @test only(solve(net, FixedStep(0.125); backend = Differentiable(; β = 10.0, smooth = true)).spike_count) ≈ 1 / (1 + exp(-0.5))
end

@testitem "a whole voltage is rounded before the threshold check, also with noise turned off" tags = [:fast] setup = [Stimuli] begin
    # the step returns the integer 2^24 + 1, which a Float32 rounds down
    for (Vθ, fires) in ((2.0^24, 1), (2.0^24 + 1, 0)), stimuli in (nothing, _Given(:noise, false)), backend in (Serial(), Fused())
        net = DewdropNetwork(_Whole(Float32(2^24), Vθ), 1; input = 1.0f0, tspan = (0, 1), stimuli)
        @test solve(net, FixedStep(1.0f0); backend, progress = false).spike_count == [fires]
    end
end

@testitem "a Float32 cell rounds the first current and each one added to it" setup = [Stimuli] begin
    a, x = Float32(2^24), 2.0^24 + 1                     # halfway to the next Float32, so x rounds down to a
    function current(input, stimuli)
        net = DewdropNetwork(convertfloat(Float32, _slif()), 1; input, tspan = (0, 1), stimuli)
        record = (; i = Trace(:itot))
        return only(solve(net, FixedStep(1.0f0); backend = Fused(), record, progress = false).record.i.data)
    end
    @test current(x, ConstantCurrent(-a)) == 0
    @test current(-a, ConstantCurrent(x)) == 0
    @test current(-a, TimedArray([x])) == 0
    for n in (2^24 + 1, UInt(2^24 + 1), (2^24 + 1) // 1)
        @test current(n, ConstantCurrent(one(n))) == a
    end
end

@testitem "a Float32 cell rounds each stimulus before adding it" setup = [Stimuli] begin
    let
        a, x = Float32(2^24), 2.0^24 + 1
        cell(stimuli; input = 0.0f0, EL = 0.0f0) = DewdropNetwork(
            LIF(1.0f0, EL, 2.0f0, 0.0f0, 1.0f0, 0.0f0), 1; input, stimuli, tspan = (0, 1),
        )
        conductances = (FunctionalConductance(t -> 1.0; Erev = x), FunctionalConductance(t -> x; Erev = 0.0))
        record = (; g = Trace(:gtot), i = Trace(:itot), v = Trace(:V))
        run(net; kw...) = solve(net, FixedStep(1.0f0); v0 = -a, record, progress = false, kw...).record
        @testset "stimuli add in Float32 ($way)" for (way, take) in (
                "Serial" => net -> run(net; backend = Serial()),
                "Fused" => net -> run(net; backend = Fused()),
                "batch" => net -> run(net; batch = 2),
                "block" => net -> solve(
                    batch([net, net]), FixedStep(1.0f0); mode = :block, v0 = -a, record, progress = false,
                ).raw.record,
            )
            r = take(cell(conductances; input = -a))
            @test all(==(a), r.g.data)
            @test all(iszero, r.i.data)
            @test all(iszero, take(cell(ConstantCurrent(x); input = -a)).i.data)
            @test all(iszero, take(cell(FunctionalKick(t -> x))).v.data)
            @test all(iszero, take(cell(_Given(:noise, x); EL = -a)).v.data)
        end
    end
end

@testitem "stimuli that reach threshold in Float32 give half a spike" setup = [Stimuli] begin
    let
        a, x = Float32(2^24), 2.0^24 + 1
        function count(stimuli; input = 0.0f0, EL = 0.0f0, v0 = EL, Vθ = 0.0f0, β = 1.0f0)
            m = LIF(1.0f0, EL, Vθ, 0.0f0, 1.0f0, 0.0f0)
            net = DewdropNetwork(m, 1; input, stimuli, tspan = (0, 1))
            return only(solve(net, FixedStep(1.0f0); backend = Differentiable(; β, smooth = true), v0, progress = false).spike_count)
        end
        @test count(ConstantCurrent(x); input = -a) == 0.5f0
        @test count(FunctionalKick(t -> x); v0 = -a) == 0.5f0
        @test count(_Given(:noise, x); EL = -a) == 0.5f0
        @test count(FunctionalConductance(t -> 1.0; Erev = x); input = -a) == 0.5f0
        @test count(FunctionalConductance(t -> x; Erev = 0.0); input = a, Vθ = 1.0f0, β = 1.0f6) == 0.5f0
    end
end

@testitem "a Float16 network takes values beyond the range of Float16" setup = [Stimuli] begin
    function V(T, parts)
        lif = LIF(; map(T, (; τ = 1 / 64, EL = 0, Vθ = 2000, Vr = 0, R = 1 / 1024, tref = 0))...)
        net = DewdropNetwork(lif, 1; input = 0.0, tspan = (0.0, 1 / 1024), parts...)
        return only(solve(net, FixedStep(1 / 1024); progress = false).state.state.V)
    end
    for parts in (
            (; stimuli = FunctionalConductance(t -> 1.0e6; Erev = -70.0)),
            (; stimuli = ConstantCurrent.((60_000.0, 60_000.0, -60_000.0))),
            (; stimuli = (FunctionalKick(t -> 60_000.0), FunctionalKick(t -> 60_000.0), FunctionalKick(t -> -119_000.0))),
            (; drive = PoissonDrive(; rate = 1.0e5, weight = 1.0)), (; stimuli = InhomogeneousPoisson(1.0e5; weight = 1.0)),
        )
        @test V(Float64, parts) != 0 && isapprox(V(Float16, parts), V(Float64, parts); rtol = 0.01)
    end
end

@testitem "a `Float16` network takes noise and random initial voltages" tags = [:fast] begin
    using Dewdrop: draw_normal, draw_uniform
    m = LIF(Float16(10), Float16(0), Float16(5), Float16(0), Float16(1), Float16(0))
    net = DewdropNetwork(m, 200; input = Float16(1), noise = WhiteNoise(0.5; seed = 1), tspan = (0, 20))
    V(backend) = solve(net, FixedStep(0.1); backend, v0 = (0, 1)).state.state.V
    @test eltype(V(Serial())) == Float16 && V(Serial()) == V(Fused()) && allunique(V(Serial())[1:10])
    u = [draw_uniform(Float16, 1, 0, i) for i in 1:10_000]
    x = [draw_normal(Float16, 1, 0, i) for i in 1:10_000]
    @test extrema(u) == (0, 1 - eps(Float16)) && isapprox(sum(Float64, u) / 10_000, 0.5; atol = 0.02)
    @test isapprox(sum(abs2 ∘ Float64, x) / 10_000, 1; atol = 0.06) && maximum(abs, x) > 3.5
end

# The sums over stimuli skip the points they do not know, so a misspelled one left its stimulus out without an error.
@testitem "a stimulus with an unknown point is refused" tags = [:fast] begin
    struct AtPoint{P} end                                           # a stimulus need not be an `AbstractStimulus`
    Dewdrop.stim_point(::Type{AtPoint{P}}) where {P} = Val(P)
    Dewdrop.stim_current(::AtPoint, x) = 1000.0
    Dewdrop.stim_noise(::AtPoint, x) = 1000.0
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0)
    make(; kw...) = DewdropNetwork(m, 1; input = 0.0, tspan = (0.0, 10.0), kw...)
    @test only(solve(make(stimuli = AtPoint{:current}()), FixedStep(0.1)).spike_count) > 0
    @test only(solve(make(noise = AtPoint{:noise}()), FixedStep(0.1)).spike_count) > 0
    for kw in ((; stimuli = AtPoint{:curent}()), (; stimuli = (WhiteNoise(1.0), AtPoint{:curent}())), (; noise = AtPoint{:nosie}()))
        @test_throws "Val{:" make(; kw...)
        @test_throws ArgumentError make(; kw...)
    end
    @test_throws ArgumentError SynapticInput(CurrentSynapse(; τ = 5.0), AtPoint{:kik}(), 1:1)
    nb = network(m, 1, 1; tspan = (0.0, 10.0))
    stimulate!(nb, AtPoint{:curent}())
    @test_throws ArgumentError build(nb)
    @test PoissonDrive <: AbstractStimulus && WhiteNoise <: AbstractStimulus
end
