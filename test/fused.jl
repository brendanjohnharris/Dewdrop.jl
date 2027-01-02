@testsnippet Fused begin
    using JLArrays

    using GPUArrays

    using Adapt: adapt

    # Adapting to JLArray runs the device kernel with the same math library as Serial.
    function _cpu_vs_fused(prob, alg; kw...)
        cpu = solve(prob, alg; backend = Serial(), kw...)
        ig = adapt(JLArray, Dewdrop.init(prob, alg; kw...))   # JLArray ⇒ JLBackend ⇒ fused step!
        # a non-CPU backend ⇒ `step!` routes through `_fused_step!` (not the broadcast phases)
        @test typeof(Dewdrop.get_backend(ig.state.state.V)) !== typeof(Dewdrop.get_backend(zeros(1)))
        Dewdrop.solve!(ig)
        return cpu, Dewdrop.DewdropSolution(ig)
    end
end

@testitem "fused device megakernel ≡ broadcast (JLArrays, no GPU)" setup = [Fused] begin
    GPUArrays.allowscalar(false)                          # the fused path must never scalar-index
    rec() = (spikes = Spikes(), V = Trace(:V), rate = Aggregate(Spikes(), sum))

    @testset "delta multi-projection (E/I) + Poisson drive + monitors" begin
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
        ce = fixed_prob(Dewdrop.CPU(), 120, 120, 0.1; weight = 0.5, delay = steps(5), seed = UInt64(1), sources = 1:90, allow_self = false)
        ci = fixed_prob(Dewdrop.CPU(), 120, 120, 0.1; weight = -1.0, delay = steps(5), seed = UInt64(2), sources = 91:120, allow_self = false)
        prob = DewdropNetwork(
            m, 120; input = 0.0, tspan = (0.0, 80.0), arch = Dewdrop.CPU(),
            projections = (Projection(DeltaSynapse(), ce), Projection(DeltaSynapse(), ci)),
            drive = PoissonDrive(rate = 20.0, weight = 0.5, seed = UInt64(3))
        )
        c, g = _cpu_vs_fused(prob, FixedStep(0.1); record = rec())
        @test Array(g.spike_count) == c.spike_count                  # bit-identical (delta + counter RNG)
        @test g.record.spikes.data == c.record.spikes.data
        @test g.record.rate.data == c.record.rate.data
        @test isequal(g.record.V.data, c.record.V.data)
    end

    @testset "COBA conductance synapses + randomized init" begin
        mc = LIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 5.0)
        ce = fixed_prob(Dewdrop.CPU(), 150, 150, 0.08; weight = 0.6, delay = steps(1), seed = UInt64(1), sources = 1:120)
        ci = fixed_prob(Dewdrop.CPU(), 150, 150, 0.08; weight = 6.7, delay = steps(1), seed = UInt64(2), sources = 121:150)
        prob = DewdropNetwork(
            mc, 150; input = 0.0, tspan = (0.0, 120.0), arch = Dewdrop.CPU(),
            projections = (
                Projection(ConductanceSynapse(τ = 5.0, Erev = 0.0), ce),
                Projection(ConductanceSynapse(τ = 10.0, Erev = -80.0), ci),
            ),
            drive = PoissonDrive(rate = 6.0, weight = 0.1, seed = UInt64(7))
        )
        c, g = _cpu_vs_fused(prob, FixedStep(0.1); v0 = (-60.0, -50.0), record = (spikes = Spikes(),))
        # JLArrays runs the kernel on CPU libm, so the exp-based COBA step matches bit-for-bit.
        @test Array(g.spike_count) == c.spike_count
    end

    @testset "CUBA current synapse" begin
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 1.0)
        ce = fixed_prob(Dewdrop.CPU(), 80, 80, 0.1; weight = 1.2, delay = steps(3), seed = UInt64(4), allow_self = false)
        prob = DewdropNetwork(
            m, 80; input = 0.0, tspan = (0.0, 60.0), arch = Dewdrop.CPU(),
            projection = Projection(CurrentSynapse(τ = 5.0), ce),
            drive = PoissonDrive(rate = 30.0, weight = 0.8, seed = UInt64(5))
        )
        c, g = _cpu_vs_fused(prob, FixedStep(0.1); record = (spikes = Spikes(),))
        @test Array(g.spike_count) == c.spike_count
        @test g.record.spikes.data == c.record.spikes.data
    end

    @testset "unconnected driven population (empty projection tuple fuses too)" begin
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 15.0, Vr = 0.0, R = 1.0, tref = 2.0)
        prob = DewdropNetwork(
            m, 64; input = 0.0, tspan = (0.0, 50.0), arch = Dewdrop.CPU(),
            drive = PoissonDrive(rate = 40.0, weight = 0.6, seed = UInt64(9))
        )
        c, g = _cpu_vs_fused(prob, FixedStep(0.1); record = (V = Trace(:V), spikes = Spikes()))
        @test Array(g.spike_count) == c.spike_count
        @test isequal(g.record.V.data, c.record.V.data)
    end
end

@testitem "the CPU step selected by :fused matches Serial" setup = [Fused] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
    ce = fixed_prob(Dewdrop.CPU(), 160, 160, 0.1; weight = 0.5, delay = steps(5), seed = UInt64(1), sources = 1:120, allow_self = false)
    ci = fixed_prob(Dewdrop.CPU(), 160, 160, 0.1; weight = -1.0, delay = steps(5), seed = UInt64(2), sources = 121:160, allow_self = false)
    prob = DewdropNetwork(
        m, 160; input = 0.0, tspan = (0.0, 100.0),
        projections = (Projection(DeltaSynapse(), ce), Projection(DeltaSynapse(), ci)),
        drive = PoissonDrive(rate = 20.0, weight = 0.5, seed = UInt64(3))
    )
    serial = solve(prob, FixedStep(0.1); backend = Serial(), advise = false, record = (spikes = Spikes(), V = Trace(:V)))
    fused = solve(prob, FixedStep(0.1); backend = Fused(), advise = false, record = (spikes = Spikes(), V = Trace(:V)))
    @test sum(serial.spike_count) > 0
    @test fused.spike_count == serial.spike_count
    @test fused.state.state.V == serial.state.state.V
    @test fused.record.spikes.data == serial.record.spikes.data
    @test fused.record.V.data == serial.record.V.data

    # Compare the AdEx loop with the phases of Serial.
    ad = AdEx(;
        C = 200.0, gL = 10.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -58.0, Vpeak = -40.0,
        a = 0.0, b = 40.0, τw = 100.0, tref = 0.0
    )
    padex = DewdropNetwork(ad, 200; input = 400.0, tspan = (0.0, 60.0))
    @test solve(padex, FixedStep(0.1); backend = Fused(), advise = false).spike_count ==
        solve(padex, FixedStep(0.1); backend = Serial(), advise = false).spike_count

    @test_throws ArgumentError Dewdrop.init(prob, FixedStep(0.1); step = :bogus)
end

# Julia loses the types of a tuple with more than about 30 elements in `Base.tail`, `map`, `filter` and `any`. A step then
# allocates for each neuron, hundreds of times slower.
@testsnippet ManyParts begin
    const K = 34
    lif = LIF(; τ = 10.0, EL = 0.0, Vθ = 15.0, Vr = 0.0, R = 1.0, tref = 2.0)
    network_of(model = lif; n = 40, kw...) = DewdropNetwork(model, n; input = 20.0, tspan = (0.0, 5.0), kw...)
    function bytes(net; kw...)
        integ = init(net, FixedStep(0.1); kw...)
        step!(integ); step!(integ)
        return @allocated step!(integ)
    end
end

@testitem "a step with many projections does not allocate" setup = [ManyParts] begin
    synapse(j) = isodd(j) ? CurrentSynapse(; τ = 2.0 + j / 100) : ConductanceSynapse(; τ = 2.0 + j / 100, Erev = 0.0)     # none alike
    wiring(j) = fixed_prob(CPU(), 40, 40, 0.1; weight = 0.1, delay = 1.0, seed = j)
    net = network_of(; projections = Tuple(Projection(synapse(j), wiring(j)) for j in 1:K))
    for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 2))
        @test bytes(net; kw...) == 0
    end
end

@testitem "a step with many monitors, stimuli, and groups does not allocate" setup = [ManyParts] begin
    record = NamedTuple(Symbol(:r, j) => (Trace(:V; of = j:j), Spikes(; of = j:j), Aggregate(Spikes(), sum))[mod1(j, 3)] for j in 1:K)
    stimulus(j) = (FunctionalCurrent(t -> 0.1), FunctionalKick(t -> 0.1), FunctionalConductance(t -> 0.1; Erev = 0.0), WhiteNoise(0.1; seed = j))[mod1(j, 4)]
    stimuli = ntuple(stimulus, K)
    adapting = AdaptLIF(; τ = 10.0, EL = 0.0, Vθ = 15.0, Vr = 0.0, R = 1.0, tref = 2.0, a = 0.0, b = 1.0, τw = 50.0)
    groups = MultiModel(ntuple(j -> isodd(j) ? lif : adapting, K), ntuple(_ -> 2, K))
    for backend in (Serial(), Fused())
        @test bytes(network_of(); backend, record) == 0
        @test bytes(network_of(; stimuli); backend) == 0
    end
    @test bytes(network_of(groups; n = 2K)) == 0
end

@testitem "a step of a model with many variables does not allocate" setup = [ManyParts] begin
    vars = [Symbol(:x, j) for j in 1:K]
    @eval @neuron Wide begin
        @parameters b = 1.0
        @state V refrac $(vars...)
        $([:(@step $x = $x + $j * b * dt) for (j, x) in pairs(vars)]...)
        @asymptote I
        @resistance 1
        @timeconstant 10
        @threshold V ≥ 15
        $([:(@jump $x = $x / 2) for x in vars]...)
        @reset 0
        @refractory 2
    end
    net = network_of(Wide(); tspan = (0.0, 20.0))
    for kw in ((; backend = Serial()), (; backend = Fused()), (; backend = Differentiable()), (; batch = 2))
        @test bytes(net; kw...) == 0
    end
    sol = solve(net, FixedStep(0.1))
    # V reaches 15 of 20 after τ log(4) = 13.9 ms, and each variable, which grows at its own rate, halves there
    @test all(==(1), sol.spike_count)
    @test all(j -> getproperty(sol.state.state, vars[j])[1] ≈ j * (20 - 13.9 / 2), 1:K)
end

@testitem "a model that returns other variables is refused" tags = [:fast] begin
    import Dewdrop as D
    struct Driven <: D.AbstractNeuronModel
        key::Symbol                                    # so the compiler cannot know the names
    end
    D.statevars(::Type{Driven}) = (:V, :refrac, :u)
    D.float_type(::Driven) = Float64
    D.threshold(::Driven, V) = V ≥ 1
    D.threshold_voltage(::Driven) = 1.0
    D.reset_value(::Driven) = 0.0
    D.refractory(::Driven) = 0.0
    D.step_state(m::Driven, s, g, i, dt) = merge(s, NamedTuple{(m.key,)}((s.u + dt,)))
    run(key; kw...) = solve(DewdropNetwork(Driven(key), 1; input = 20.0, tspan = (0.0, 0.2)), FixedStep(0.1); kw...).state.state.u
    for kw in ((; backend = Fused()), (; backend = Differentiable()), (; batch = 2))
        @test all(≈(0.2), run(:u; kw...))
        @test_throws r"variables \(:V, :u\), in this order.*:w" run(:w; kw...)
    end
end

@testitem "a step with many parameters per neuron or member does not allocate" setup = [ManyParts] begin
    parameters = [Symbol(:p, j) for j in 1:K]
    @eval @neuron ManyParameters begin
        @parameters $(parameters...)
        @state V refrac
        @asymptote I + p1 + $(last(parameters))
        @resistance 1
        @timeconstant 1
        @threshold V ≥ 50
        @reset 0
        @refractory 2
    end
    m = ManyParameters(ones(K)...)
    varied = NamedTuple{Tuple(parameters)}(ntuple(j -> fill(Float64(j), 8), K))
    @test bytes(network_of(Heterogeneous(m, varied); n = 8)) == 0
    @test bytes(network_of(m; n = 1); batch = 8, model_overrides = varied) == 0
    @test convertfloat(Float32, varied) isa NamedTuple{Tuple(parameters), NTuple{K, Vector{Float32}}}
end

@testitem "the types of a run with many parts stay known" setup = [ManyParts] begin
    wiring = fixed_prob(CPU(), 8, 8, 0.3; weight = 0.25, delay = steps(1), seed = 1)
    net = network_of(; n = 8, projections = ntuple(_ -> Projection(DeltaSynapse(), wiring), K))
    @test @inferred(init(net, FixedStep(0.1); backend = Differentiable())) isa Dewdrop.DewdropIntegrator
    record = NamedTuple(Symbol(:r, j) => Trace(:V) for j in 1:K)
    for kw in ((;), (; batch = 2))
        @test isconcretetype(Base.promote_op(solve!, typeof(init(network_of(), FixedStep(0.1); record, kw...))))
    end
end

@testitem "a device writes only what changes" tags = [:fast] begin
    import Dewdrop as D
    using Dewdrop.Adapt: Adapt, adapt
    # Host arrays that count their writes, and take the path of a device since they are no `Array`
    struct Counted{T, N} <: AbstractArray{T, N}
        data::Array{T, N}
        writes::Base.RefValue{Int}
    end
    Base.size(a::Counted) = size(a.data)
    Base.@propagate_inbounds Base.getindex(a::Counted{T, N}, i::Vararg{Int, N}) where {T, N} = a.data[i...]
    Base.@propagate_inbounds Base.setindex!(a::Counted{T, N}, x, i::Vararg{Int, N}) where {T, N} = (a.writes[] += 1; a.data[i...] = x)
    D._KA.get_backend(::Counted) = D._KA.CPU()
    struct Counting end
    Adapt.adapt_storage(::Counting, a::Array) = Counted(copy(a), Ref(0))

    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 0.5)
    wiring = fixed_prob(CPU(), 50, 50, 0.2; weight = 0.5, delay = steps(2), seed = 1)
    net(input) = DewdropNetwork(m, 50; input, tspan = (0.0, 50.0), projection = Projection(CurrentSynapse(; τ = 5.0), wiring))
    written(a) = a.writes[]
    function launch(integ)                                          # the neurons of one step, without the delivery
        counted = adapt(Counting(), integ)
        D._launch_groups!(counted, D.ThresholdSpikes())
        syn = only(counted.syns)
        return counted, map(written, (; counted.state.state.V, counted.state.state.refrac, counted.spike_count, slots = syn.buf.slots, acc = only(syn.acc)))
    end
    quiet = init(net(10.0), FixedStep(0.1); backend = Serial())
    @test launch(quiet)[2] == (; V = 50, refrac = 0, spike_count = 0, slots = 0, acc = 0)

    # with spikes, the values are those of the CPU, and only the neurons concerned are written
    busy = init(net(range(15, 60; length = 50)), FixedStep(0.1); backend = Serial())
    for _ in 1:400
        before = copy(busy.spike_count)
        counted, writes = launch(busy)
        step!(busy)
        @assert counted.state.state.V.data == busy.state.state.V && counted.state.state.refrac.data == busy.state.state.refrac
        @assert only(only(counted.syns).acc).data == only(only(busy.syns).acc) && counted.spike_count.data == busy.spike_count
        @assert writes.spike_count == sum(busy.spike_count .- before)
    end
    @test sum(busy.spike_count) > 20
end
