@testsnippet Noise begin
    using Adapt

    using JLArrays

    # SDE noise: an additive-voltage white-noise source (`WhiteNoise`) attached to the
    # network, integrated by the EXACT Ornstein--Uhlenbeck discretization (the noise analogue of the
    # engine's exact drift propagator). Opt-in and compiling away when absent (the `Nothing`
    # strong-zero idiom). The increment is the counter-based Gaussian `draw_normal`, keyed by
    # (seed, step, neuron): pure, allocation-free, GPU-safe, reproducible.

    _meanvar(x) = (μ = sum(x) / length(x); (μ, sum(y -> (y - μ)^2, x) / length(x)))

    struct _WideTau <: Dewdrop.AbstractNeuronModel
        τ::Float64
    end

    Dewdrop.float_type(::_WideTau) = Float32

    Dewdrop.statevars(::Type{_WideTau}) = (:V, :refrac)

    Dewdrop._tau(m::_WideTau) = m.τ

    Dewdrop.membrane_step(m::_WideTau, V, gtot, itot, dt) = V + dt * (itot - V) / Float32(m.τ)

    Dewdrop.threshold(::_WideTau, V::Float32) = V ≥ 1.0f0

    Dewdrop.reset_value(::_WideTau) = 0.0f0

    Dewdrop.refractory(::_WideTau) = 0.0f0
end

@testitem "draw_normal (counter-based Gaussian)" tags = [:fast] setup = [Noise] begin
    let
        seed = UInt64(0x00C0FFEE)
        # purity: identical inputs -> identical draw
        @test Dewdrop.draw_normal(Float64, seed, 5, 3) === Dewdrop.draw_normal(Float64, seed, 5, 3)
        # distinct step/entity -> (almost surely) distinct draw
        @test Dewdrop.draw_normal(Float64, seed, 5, 3) != Dewdrop.draw_normal(Float64, seed, 5, 4)
        @test Dewdrop.draw_normal(Float64, seed, 5, 3) != Dewdrop.draw_normal(Float64, seed, 6, 3)
        # 4-arg ≡ 5-arg(batch = 0): the scalar path is the batch-0 column
        @test Dewdrop.draw_normal(Float64, seed, 5, 3) === Dewdrop.draw_normal(Float64, seed, 5, 3, 0)

        # standard-normal statistics over many independent draws
        N = 200_000
        s = [Dewdrop.draw_normal(Float64, seed, 1, i) for i in 1:N]
        μ, v = _meanvar(s)
        @test abs(μ) < 0.02
        @test abs(v - 1.0) < 0.03

        # distinct batches -> independent (uncorrelated) streams
        a = [Dewdrop.draw_normal(Float64, seed, 1, i, 0) for i in 1:N]
        b = [Dewdrop.draw_normal(Float64, seed, 1, i, 1) for i in 1:N]
        μa = _meanvar(a)[1]; μb = _meanvar(b)[1]
        cab = sum((a .- μa) .* (b .- μb)) / N
        @test abs(cab) < 0.02

        # parametric float type + finiteness (the log(0) guard holds)
        @test Dewdrop.draw_normal(Float32, seed, 1, 1) isa Float32
        @test all(isfinite, (Dewdrop.draw_normal(Float32, seed, k, 1) for k in 1:10_000))

        # zero allocation in the inner loop (both float widths)
        Dewdrop.draw_normal(Float32, UInt64(0x1234), 1, 1)
        Dewdrop.draw_normal(Float64, UInt64(0x1234), 1, 1)
        @test @allocated(Dewdrop.draw_normal(Float32, UInt64(0x1234), 2, 3)) == 0
        @test @allocated(Dewdrop.draw_normal(Float64, UInt64(0x1234), 2, 3)) == 0
    end
end

@testitem "white noise keeps the voltage at threshold in Float32 with a Float64 time constant" tags = [:fast] setup = [Noise] begin
    net = DewdropNetwork(_WideTau(1.0), 2; input = Float32[0, 2], tspan = (0, 1), noise = WhiteNoise(0.01))
    @test solve(net, FixedStep(1.0f0); backend = Fused(), progress = false).spike_count == [0, 1]
end

@testitem "WhiteNoise OU stationary variance (exact, dt-invariant)" tags = [:fast] setup = [Noise] begin
    # A purely subthreshold LIF (threshold pushed to +∞, no input) is an Ornstein--Uhlenbeck
    # process with stationary variance σ²τ/2. The exact-OU noise scaling reproduces this EXACTLY
    # at any dt; the literal Euler--Maruyama scaling σ√dt would be dt-biased; the dt-invariance
    # assertion is what pins the discretization choice.
    τ = 20.0
    m = LIF(; τ = τ, EL = -65.0, Vθ = 1.0e6, Vr = -65.0, R = 1.0, tref = 0.0)
    σ = 0.5
    analytic = σ^2 * τ / 2
    vars = Float64[]
    for dt in (0.1, 0.05)
        prob = DewdropNetwork(
            m, 200; input = 0.0, tspan = (0.0, 2000.0),
            noise = WhiteNoise(σ; seed = UInt64(42))
        )
        sol = solve(prob, FixedStep(dt); record = (V = Trace(:V),))
        V = sol.record.V.data
        burn = size(V, 2) ÷ 5
        _, vv = _meanvar(vec(V[:, (burn + 1):end]))
        push!(vars, vv)
        @test isapprox(vv, analytic; rtol = 0.1)
    end
    @test isapprox(vars[1], vars[2]; rtol = 0.08)   # dt-invariance (selects OU over EM)
end

@testitem "WhiteNoise scales the same draw for each neuron" tags = [:fast] begin
    m = LIF(; τ = 20.0f0, EL = -70.0f0, Vθ = -50.0f0, Vr = -60.0f0, R = 1.0f0, tref = 2.0f0)
    alg = FixedStep(0.1)
    net(; kw...) = DewdropNetwork(m, 3; input = 18, tspan = (0, 500), kw...)
    V(p; backend = Fused()) = solve(p, alg; backend, record = (; V = Trace(:V)), progress = false).record.V.data
    noise(σ) = WhiteNoise(σ; seed = 42)
    ref = V(net(; noise = noise(1.7)))
    @test isequal(V(net(; noise = noise(fill(1.7, 3)))), ref)
    @test isequal(V(net(; noise = noise(t -> 1.7))), ref)
    varied = net(; stimuli = noise([1.7, 0, 0.5]))
    v = V(varied)
    @test isequal(V(net(; noise = noise(Real[1.7, 0, 0.5]))), v)
    @test isequal(v[1, :], ref[1, :])
    @test isequal(v[2, :], V(net())[2, :])
    @test isequal(v[3, :], V(net(; noise = noise(0.5)))[3, :])
    for backend in (Serial(), Fused(), Differentiable())
        @test isequal(V(varied; backend), v)
        g = init(varied, alg; backend)
        step!(g)
        @test @allocated(step!(g)) == 0
    end
    for bad in (net(; noise = noise(ones(2))), net(; stimuli = noise(ones(4)))), batch in (nothing, 2)
        @test_throws r"WhiteNoise.*length 3" init(bad, alg; batch)
    end
    @test_throws r"WhiteNoise.*vector" WhiteNoise(ones(3, 2))
    @test_throws r"WhiteNoise.*number" WhiteNoise([0.5, missing])
end

@testitem "population strengths give each neuron the variance σ²τ/2" setup = [Noise] begin
    lif(τ) = LIF(; τ, EL = -70.0, Vθ = Inf, Vr = -60.0, R = 1.0, tref = 0.0)
    nb = network(; tspan = (0, 500_000))
    population!(nb, :E, lif(20.0), 2)
    population!(nb, :I, lif(10.0), 2)
    drive!(nb, :E, WhiteNoise(0.67; seed = 3))
    stimulate!(nb, :I, WhiteNoise([0.95, 0.4]; seed = 3))
    τ, σ = [20, 20, 10, 10], [0.67, 0.67, 0.95, 0.4]
    ref = DewdropNetwork(Heterogeneous(lif(20.0); τ), 4; input = 0, noise = WhiteNoise(σ; seed = 3), tspan = nb.tspan)
    V(p) = solve(p, FixedStep(5.0); record = (; V = Trace(:V)), progress = false).record.V.data
    v = V(freeze(nb))
    @test isequal(v, V(ref))
    for i in eachindex(τ)
        _, variance = _meanvar(view(v, i, 101:size(v, 2)))
        @test variance ≈ σ[i]^2 * τ[i] / 2 rtol = 0.05
    end
    stimulate!(nb, :I, WhiteNoise(ones(4)))
    @test_throws r"WhiteNoise.*length 2" init(build(nb), FixedStep(5.0))
    @test_throws ":X" build(drive!(nb, :X, WhiteNoise(1)))
end

@testitem "repeated drives add, with independent draws by default" tags = [:fast] setup = [Noise] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = Inf, Vr = 0.0, R = 1.0, tref = 0.0)
    start() = network(m, 2, 2; tspan = (0, 1))
    V(p) = solve(p, FixedStep(1.0); progress = false).state.state.V
    direct(w; stimuli = ()) = DewdropNetwork(m, 4; input = 0.0, tspan = (0, 1), noise = w, stimuli)
    w = WhiteNoise(1)
    nb = drive!(start(), w)
    first = V(direct(w))
    @test V(build(nb)) == first
    stimulate!(nb, :I, w)
    both = V(build(nb))
    @test both[1:2] == first[1:2]
    @test all(both[3:4] .!= 2 .* first[3:4])
    @test both == V(build(nb))
    @test V(direct(w; stimuli = w)) ≈ 2 .* first              # by hand nobody chooses another seed
    zero_seed = WhiteNoise(1; seed = 0)
    @test V(build(drive!(drive!(start(), zero_seed), zero_seed))) ≈ 2 .* first
    varying = InhomogeneousPoisson(10; weight = 1)
    @test V(build(stimulate!(stimulate!(start(), varying), varying))) != 2 .* V(build(stimulate!(start(), varying)))

    # Shared draws add amplitudes. Independent draws add variances.
    same = WhiteNoise(1; seed = 8)
    @test V(build(drive!(drive!(start(), same), :all, same))) == V(direct(WhiteNoise(2; seed = 8)))
    @test V(direct(same; stimuli = w)) == V(direct(same)) + first
    n = 20_000
    draws = V(build(drive!(drive!(population!(network(; tspan = (0, 1)), :all_of_them, m, n), w), w)))
    @test last(_meanvar(draws)) ≈ m.τ * (1 - exp(-2 / m.τ)) rtol = 0.04

    d = PoissonDrive(; rate = 10, weight = 1, seed = 2)
    kick = V(build(drive!(start(), d)))
    @test all(>(0), kick)
    @test V(build(drive!(start(), :I, d))) == [0, 0, kick[3], kick[4]]
    @test V(build(drive!(drive!(start(), d), d))) == 2 .* kick
    p = PoissonDrive(; rate = 10, weight = 1)
    @test V(build(drive!(drive!(start(), p), p))) != 2 .* V(build(drive!(start(), p)))
    @test_throws "700" init(build(drive!(start(), :E, PoissonDrive(; rate = 700, weight = 1))), FixedStep(1.0))
    @test_throws r"stimulate!.*Use" stimulate!(start(), :E, ConstantCurrent(1))
end

@testitem "an input without a seed keeps its place and its own draws" tags = [:fast] setup = [Noise] begin
    start(m = LIF(; τ = 20.0, EL = 0.0, Vθ = Inf, Vr = 0.0, R = 1.0, tref = 0.0)) = network(m, 2, 2; tspan = (0, 1))
    V(nb) = solve(build(nb), FixedStep(1.0); progress = false).state.state.V
    poisson(weight = 1.0; kw...) = PoissonDrive(; rate = 10.0, weight, kw...)
    varying(weight = 1.0; kw...) = InhomogeneousPoisson(10.0; weight, kw...)
    noise(σ = 1.0; kw...) = WhiteNoise(σ; kw...)
    # one of zero strength changes nothing, in either order and by either verb
    for first! in (drive!, stimulate!), target in (:all, :I)
        one = V(first!(start(), target, poisson()))
        @test any(!iszero, one)
        @test V(drive!(first!(start(), target, poisson()), poisson(0.0))) == one
        @test V(stimulate!(first!(start(), target, poisson()), poisson(0.0))) == one
    end
    # without a seed it differs from one that was given the seed that it would have by itself
    for make in (poisson, varying, noise), (a, b) in ((make(; seed = 0), make()), (make(), make(; seed = 0)))
        alone = V(stimulate!(start(), make()))
        @test V(stimulate!(start(), make(; seed = 0))) == alone
        both = V(stimulate!(stimulate!(start(), a), b))
        @test !(both ≈ 2 .* alone)
        @test both == V(stimulate!(stimulate!(start(), a), b))
    end
    taken = V(drive!(stimulate!(start(), poisson(; seed = 0)), poisson()))
    @test !(taken ≈ 2 .* V(drive!(start(), poisson())))
    # calls add up, so nothing takes an input back
    @test all(iszero, V(drive!(start(), nothing)))
    for input in (poisson(), noise())
        @test_throws r"drive!\(nb, nothing\).*add up" drive!(drive!(start(), input), nothing)
    end
end

@testitem "a population's input in another network" tags = [:fast] setup = [Noise] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = Inf, Vr = 0.0, R = 1.0, tref = 0.0)
    built = build(drive!(network(m, 2, 2; tspan = (0, 1)), :I, WhiteNoise([1.0, 2.0])))
    V(net) = solve(net, FixedStep(1.0); progress = false).state.state.V
    for n in (2, 3)
        @test_throws r"WhiteNoise → 3:4.*does not have" V(DewdropNetwork(m, n; input = 0.0, tspan = (0, 1), stimuli = built.stimuli))
    end
    @test V(DewdropNetwork(m, 4; input = 0.0, tspan = (0, 1), stimuli = built.stimuli)) == V(built)
    @test V(build(stimulate!(network(m, 2, 2; tspan = (0, 1)), only(built.stimuli)))) == V(built)
end

@testitem "batches keep and compare noise by its effect" tags = [:fast] setup = [Noise] begin
    using Adapt, JLArrays
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = Inf, Vr = 0.0, R = 1.0, tref = 0.0)
    struct Device <: Dewdrop.AbstractArchitecture end
    Dewdrop.array_type(::Device) = JLArray
    net(noise; kw...) = DewdropNetwork(m, 2; input = 0.0, tspan = (0, 1), noise, kw...)
    V(x; kw...) = Array(solve(x, FixedStep(1.0); progress = false, kw...).state.state.V)
    pair = solve(batch([net(WhiteNoise(1.0)), net(WhiteNoise(1.0; seed = 0))]), FixedStep(1.0); streams = [0, 0], progress = false).raw.state.state.V
    @test pair[:, 1] == pair[:, 2] == V(net(WhiteNoise(1.0)))
    @test_throws "differ in `noise`" solve(batch([net(WhiteNoise(1.0)), net(WhiteNoise(1.0; seed = 1))]), FixedStep(1.0))
    # a strength that changes its own table when it moves to a device moves once
    struct Percent{A}
        x::A
        Percent(x) = new{typeof(x)}(x)
        Percent(x::JLArray) = new{typeof(x)}(x ./= 100)
    end
    Adapt.@adapt_structure Percent
    (f::Percent{<:Array})(i, t) = f.x[i] / 100
    (f::Percent)(i, t) = f.x[i]
    on_device = net(WhiteNoise(Percent([100.0, 200.0])); arch = Device())
    before = V(on_device)
    batch(on_device; input = [0.0, 1.0])
    @test V(on_device) == before ≈ V(net(WhiteNoise([1.0, 2.0])))
end

@testitem "WhiteNoise checks its strengths and the models that it reaches" tags = [:fast] setup = [Noise] begin
    using Unitful
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = Inf, Vr = 0.0, R = 1.0, tref = 0.0)
    # numbers of several types, and a plain zero beside a quantity
    for (σ, T) in ((Real[1.0f0, 2.0], Float64), (AbstractFloat[1.0f0, 2.0f0], Float32), (Real[1, 2.0f0], Float32), (Real[], Float64))
        @test WhiteNoise(σ).σ isa Vector{T}
    end
    @test WhiteNoise([0, 1u"mV/ms^(1//2)"]).σ == [0, 1]
    @test_throws "number in mV/√ms" WhiteNoise([1.0 + im, 0.0])
    @test_throws Unitful.DimensionError WhiteNoise([0u"mV", 1u"mV/ms^(1//2)"])
    plain = DewdropNetwork(m, 3; input = [0, 1u"pA", 2], tspan = (0, 1))
    @test plain.input == [0, 1, 2]
    # a model without a membrane time constant, alone and as a group
    struct NoTau <: Dewdrop.AbstractNeuronModel end
    Dewdrop.float_type(::NoTau) = Float64
    Dewdrop.statevars(::Type{NoTau}) = (:V, :refrac)
    Dewdrop.membrane_step(::NoTau, V, g, i, dt) = V
    Dewdrop.threshold(::NoTau, V) = false
    Dewdrop.reset_value(::NoTau) = 0.0
    Dewdrop.refractory(::NoTau) = 0.0
    groups() = population!(population!(network(; tspan = (0, 1)), :E, m, 1), :I, NoTau(), 1)
    for kw in ((;), (; batch = 2))
        start(net) = init(net, FixedStep(1.0); kw...)
        @test_throws r"time constant of NoTau.*_tau" start(DewdropNetwork(NoTau(), 1; input = 0.0, tspan = (0, 1), noise = WhiteNoise(1)))
        @test_throws r"time constant of NoTau.*_tau" start(build(drive!(groups(), :I, WhiteNoise(1))))
        @test start(build(drive!(groups(), :E, WhiteNoise(1)))).n == 0
    end
    # every mode of a batch, also where the members have parameters of their own
    noisy(R) = DewdropNetwork(LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R, tref = 0.0), 2; input = 1.0, tspan = (0, 1), noise = WhiteNoise(1.0))
    for mode in (:fused, :multirun, :block)
        @test solve(batch([noisy(1.0), noisy(2.0)]), FixedStep(1.0); mode).mode === mode
    end
    shown = sprint(show, MIME"text/plain"(), DewdropNetwork(m, 1000; input = 0.0, tspan = (0, 1), noise = WhiteNoise(ones(1000))))
    @test occursin("noise  WhiteNoise", shown) && length(shown) < 1000
end

@testitem "noise strengths use the population index and the batch member" begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 10.0, Vr = 0.0, R = 1.0, tref = 2.0)
    alg = FixedStep(0.1)
    tspan = (0, 100)
    nb = network(m, 2, 2; tspan)
    drive!(nb, :E, WhiteNoise([0.5, 1]; seed = 7))
    stimulate!(nb, :I, WhiteNoise((i, t, b) -> i * b; seed = 7))
    net = build(nb)
    own(b) = DewdropNetwork(m, 4; tspan, input = 0, noise = WhiteNoise([0.5, 1, b, 2b]; seed = 7))
    V(sol) = sol.record.V.data
    record = (; V = Trace(:V))
    for mode in (:shared, :fused, :block, :multirun)
        bs = solve(batch([net, net]), alg; mode, streams = [0, 0], record, progress = false)
        for b in 1:2
            v = mode === :multirun ? V(bs.raw[b]) : mode === :block ? V(bs.raw)[(4b - 3):4b, :] : V(bs.raw)[:, b, :]
            @test isequal(v, V(solve(own(b), alg; record, progress = false)))
        end
    end
end

@testitem "noise vectors and functions with units on a device" setup = [Noise] begin
    using GPUArrays
    using Unitful

    struct NoiseDevice <: Dewdrop.AbstractArchitecture end
    Dewdrop.array_type(::NoiseDevice) = JLArray

    params = (; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
    model = MultiModel((LIF(; params...), AdaptLIF(; params..., a = 0.1, b = 1.0, τw = 100.0)), (2, 2))
    alg = FixedStep(0.1)
    net(σ, arch = CPU()) = DewdropNetwork(model, 4; input = 16, tspan = (0, 10), noise = WhiteNoise(σ), arch)
    σ = collect(1.0:4.0)
    ref = solve(net(σ .* 1000u"μV/ms^(1//2)"), alg; batch = 2, progress = false).state.state.V
    @test_throws Unitful.DimensionError WhiteNoise([1, 2] .* u"mV")
    GPUArrays.allowscalar(false)
    try
        for make in (identity, a -> (i, t) -> a[i] * u"mV/ms^(1//2)")
            a = copy(σ)
            s = make(a)
            runs = (init(net(s, NoiseDevice()), alg; batch = 2), adapt(JLArray, init(net(s), alg; batch = 2)))
            fill!(a, 0)   # both runs must use the device copy
            for g in runs
                @test isequal(Array(solve!(g).state.state.V), ref)
            end
        end
    finally
        GPUArrays.allowscalar(true)
    end
end

@testitem "WhiteNoise: off ≡ no-noise; reproducible; raises rate" tags = [:fast] setup = [Noise] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    dt, tend = 0.1, 500.0
    # the noise = nothing path is identical to a build with no noise kwarg (regression guard)
    a = solve(DewdropNetwork(m, 40; input = 0.0, tspan = (0.0, tend)), FixedStep(dt))
    b = solve(DewdropNetwork(m, 40; input = 0.0, tspan = (0.0, tend), noise = nothing), FixedStep(dt))
    @test a.spike_count == b.spike_count

    # reproducible: same seed -> identical run
    p = DewdropNetwork(m, 40; input = 15.0, tspan = (0.0, tend), noise = WhiteNoise(2.0; seed = UInt64(7)))
    @test solve(p, FixedStep(dt)).spike_count == solve(p, FixedStep(dt)).spike_count

    # subthreshold mean (V∞ = 17 < Vθ = 20) -> silent without noise, fires with it; more σ -> more
    sub = 17.0
    r0 = sum(solve(DewdropNetwork(m, 200; input = sub, tspan = (0.0, tend)), FixedStep(dt)).spike_count)
    r1 = sum(
        solve(
            DewdropNetwork(
                m, 200; input = sub, tspan = (0.0, tend),
                noise = WhiteNoise(1.0; seed = UInt64(1))
            ), FixedStep(dt)
        ).spike_count
    )
    r2 = sum(
        solve(
            DewdropNetwork(
                m, 200; input = sub, tspan = (0.0, tend),
                noise = WhiteNoise(2.0; seed = UInt64(1))
            ), FixedStep(dt)
        ).spike_count
    )
    @test r0 == 0
    @test r2 > r1 > 0
end

@testitem "WhiteNoise: CPU broadcast ≡ JLArray fused; allocation-free" tags = [:fast] setup = [Noise] begin
    let
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
        dt = 0.1
        prob = DewdropNetwork(
            m, 64; input = 16.0, tspan = (0.0, 50.0),
            noise = WhiteNoise(2.0; seed = UInt64(99))
        )
        cpu = init(prob, FixedStep(dt); backend = Serial())
        gpu = adapt(JLArray, init(prob, FixedStep(dt)))
        for _ in 1:500
            step!(cpu); step!(gpu)
        end
        @test Array(gpu.spike_count) == cpu.spike_count
        @test isequal(Array(gpu.state.state.V), cpu.state.state.V)
        @test sum(cpu.spike_count) > 0   # the regime actually fires (noise-driven)

        # allocation-free hot loop with noise active
        warm = init(prob, FixedStep(dt)); step!(warm)
        @test @allocated(step!(warm)) == 0
    end
end

@testitem "WhiteNoise: batched ≡ scalar reference (per-column streams)" tags = [:fast] setup = [Noise] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    dt = 0.1
    prob = DewdropNetwork(
        m, 32; input = 16.0, tspan = (0.0, 80.0),
        noise = WhiteNoise(2.0; seed = UInt64(5))
    )
    B = 4
    # streams all-zero -> every column shares the scalar (batch-0) noise draw, so each column
    # equals the scalar solve (the bit-exact ensemble reference, as for the Poisson drive).
    bsol = solve(prob, FixedStep(dt); batch = B, streams = zeros(Int, B))
    ssol = solve(prob, FixedStep(dt))
    for b in 1:B
        @test bsol.spike_count[:, b] == ssol.spike_count
    end
    # default streams (0:B-1) -> independent columns (not all identical to column 1)
    dsol = solve(prob, FixedStep(dt); batch = B)
    @test any(dsol.spike_count[:, b] != dsol.spike_count[:, 1] for b in 2:B)
end
