@testsnippet Synapticinput begin
    using GPUArrays, JLArrays

    # `SynapticInput` (src/SynapticInput.jl): a stimulus that arrives through a synapse. The stimulus gives the weight that
    # reaches each neuron in each step, and the synapse its decay, its reversal potential, and its way into the membrane.

    struct InputDevice <: Dewdrop.AbstractArchitecture end                    # a stand-in for a device: its arrays are `JLArray`s

    Dewdrop.array_type(::InputDevice) = JLArray

    _inlif(::Type{T} = Float64) where {T} = LIF(; τ = T(20), EL = T(-70), Vθ = T(-50), Vr = T(-60), R = T(0.1), tref = T(2))

    _input(syn, stim, targets, N; arch = Dewdrop.CPU()) = Projection(SynapticInput(syn, stim, targets), Dewdrop._empty_csr(arch, N))

    function _innet(syn, stim; N = 6, targets = 1:N, model = _inlif(), arch = Dewdrop.CPU(), kw...)
        T = Dewdrop.float_type(model)
        return DewdropNetwork(model, N; input = T(150), tspan = (T(0), T(60)), arch, projection = _input(syn, stim, targets, N; arch), kw...)
    end

    _involts(net; kw...) = solve(net, FixedStep(0.1); record = (; V = Trace(:V)), progress = false, kw...).record.V.data

    # one of each kind, for 600 steps
    _instims(N; w = 1.0) = (
        "PoissonDrive" => PoissonDrive(; rate = 0.4, weight = w, seed = 3),
        "a rate per neuron" => InhomogeneousPoisson([0.1i for i in 1:N]; weight = w, seed = 4),
        "a rate per neuron and step" => InhomogeneousPoisson([0.1i * (n > 200) for i in 1:N, n in 1:600]; weight = w, seed = 5),
        "a rate function" => InhomogeneousPoisson((i, t) -> 0.1i + t / 200; weight = w, seed = 6),
        "FunctionalKick" => FunctionalKick((i, t) -> w * (i + t / 30) / 20),
        "TimedArray" => TimedArray([w * i * (n % 40 == 0) for i in 1:N, n in 1:600]; as = :kick),
    )

    # a stimulus that is only a description of its data until the network is built
    struct Recipe <: Dewdrop.AbstractStimulus
        steps::Int
    end

    Dewdrop.stim_point(::Type{Recipe}) = Val(:kick)

    Dewdrop.stim_upload(r::Recipe, arch) = Dewdrop.stim_upload(TimedArray(zeros(r.steps); as = :kick), arch)

    struct TableKick                                           # a stimulus by its methods alone
        table::Matrix{Float64}
    end

    Dewdrop.stim_point(::Type{TableKick}) = Val(:kick)

    Dewdrop.stim_kick(s::TableKick, x) = s.table[x.i, x.n + 1]

    struct ReadsV <: Dewdrop.AbstractStimulus end                 # a kick that depends on the voltage

    Dewdrop.stim_point(::Type{ReadsV}) = Val(:kick)

    Dewdrop.stim_kick(::ReadsV, x) = x.v / 100
end

@testitem "through a DeltaSynapse, the input is the voltage kick itself" setup = [Synapticinput] begin
    @testset "$name" for (name, stim) in _instims(6)
        plain = DewdropNetwork(_inlif(), 6; input = 150.0, tspan = (0.0, 60.0), stimuli = stim)
        for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 3))
            @test _involts(_innet(DeltaSynapse(), stim); kw...) == _involts(plain; kw...)
        end
    end
end

@testitem "the synapse gives the events its decay and reversal potential" setup = [Synapticinput] begin
    let
        N, nsteps, dt, τ, w = 3, 600, 0.1, 5.0, 2.0
        events = [w * i * (n % (50i) == 7) for i in 1:N, n in 0:(nsteps - 1)]
        held = accumulate((g, e) -> g * exp(-dt / τ) + e, events; dims = 2, init = 0.0)       # the state after each delivery
        at(i, t) = held[i, round(Int, t / dt) + 1]
        direct(stim) = _involts(DewdropNetwork(_inlif(), N; input = 150.0, tspan = (0.0, 60.0), stimuli = stim))
        stim = TimedArray(events; as = :kick)
        @test maximum(held) > w
        @test _involts(_innet(ConductanceSynapse(; τ, Erev = 0.0), stim; N)) ≈ direct(FunctionalConductance(at; Erev = 0.0)) rtol = 1.0e-10
        @test _involts(_innet(CurrentSynapse(; τ), stim; N)) ≈ direct(FunctionalCurrent(at)) rtol = 1.0e-10
        @test direct(FunctionalConductance(at; Erev = 0.0)) != direct(FunctionalCurrent(at))
    end
end

# A synapse and a stimulus dispatch independently of each other, so every one of them takes part once.
@testitem "the same input on every path" setup = [Synapticinput] begin
    GPUArrays.allowscalar(false)
    alg = FixedStep(0.1)
    dual = (; τr = 1.0, τd = 5.0, Erev = 0.0)
    syns = (
        ConductanceSynapse(; τ = 5.0, Erev = 0.0), DeltaSynapse(), DualExpSynapse(; dual...), CurrentSynapse(; τ = 5.0),
        FrozenDualExpSynapse(; dual...), ConductanceSynapse(; τ = 5.0, Erev = -80.0),
    )
    @testset "$(nameof(typeof(syn))), $name" for (syn, (name, stim)) in zip(syns, _instims(6; w = 2.0))
        net = _innet(syn, stim; targets = 2:5)
        ref = _involts(net; backend = Serial())
        @test ref[1, :] == ref[6, :] != ref[2, :]                       # neurons 1 and 6 are not targets
        @test _involts(net; backend = Fused()) == ref
        all_ = _involts(net; batch = 3)
        @test all_[:, 1, :] == ref                                      # member 1 has the stream of a single run
        @test (all_[:, 2, :] == ref) == (stim isa Union{FunctionalKick, TimedArray})            # the others draw anew
        ig = init(_innet(syn, stim; targets = 2:5, arch = InputDevice()), alg; batch = 3)
        @test ig.state.state.V isa JLArray
        solve!(ig)
        @test Array(ig.state.state.V) == solve(net, alg; batch = 3, progress = false).state.state.V
    end
end

@testitem "inputs add up, and keep the float type of the network" setup = [Synapticinput] begin
    ampa, gaba = ConductanceSynapse(; τ = 5.0f0, Erev = 0.0f0), ConductanceSynapse(; τ = 10.0f0, Erev = -80.0f0)
    N, arch = 6, Dewdrop.CPU()
    drive(seed) = PoissonDrive(; rate = 0.5, weight = 0.8, seed)                  # `Float64` parameters
    net(projections...) = DewdropNetwork(_inlif(Float32), N; input = 300.0f0, tspan = (0.0f0, 60.0f0), projections)
    conn = fixed_prob(arch, N, N, 0.5; weight = 1.0f0, delay = steps(3), seed = 1)
    all_ = (_input(ampa, drive(1), 1:N, N), _input(gaba, drive(2), 1:N, N), Projection(ampa, conn))
    ig = init(net(all_...), FixedStep(0.1f0))
    @test eltype(ig.state.state.V) == eltype(ig.syns[1].inner.acc.g) == Float32
    @test @inferred(Dewdrop._fused_step!(ig)) === nothing
    volts(net; kw...) = solve(net, FixedStep(0.1f0); record = (; V = Trace(:V), g = Trace(:g; projection = 1)), progress = false, kw...).record
    ref = volts(net(all_...); backend = Serial())
    @test volts(net(all_...); backend = Fused()).V.data == ref.V.data
    @test volts(net(all_...); batch = 2).V.data[:, 1, :] == ref.V.data
    @test volts(net(all_...); batch = 2).g.data[:, 1, :] == ref.g.data
    @test any(>(0), ref.g.data)
    @test ref.V.data != volts(net(all_[1:2]...)).V.data                            # the spikes arrive as well
    # one seed, one release: the two receptors open together
    pair = solve(
        net(_input(ampa, drive(1), 1:N, N), _input(gaba, drive(1), 1:N, N)), FixedStep(0.1f0);
        record = (; a = Trace(:g; projection = 1), b = Trace(:g; projection = 2)), progress = false
    ).record
    @test (diff(pair.a.data; dims = 2) .> 0) == (diff(pair.b.data; dims = 2) .> 0)
end

@testitem "a synaptic input decays its conductance in Float32" setup = [Synapticinput] begin
    syn = ConductanceSynapse(; τ = 0.03, Erev = 0.0)
    projection = SynapticInput(syn, FunctionalKick(t -> 1.0f0), 1:1)
    net = DewdropNetwork(_inlif(Float32), 1; input = 0.0f0, tspan = (0, 1), projection)
    record = (; g = Trace(:g; projection = 1))
    for batch in (nothing, 2)
        g = solve(net, FixedStep(1.0f0); batch, record, progress = false).record.g.data
        @test vec(g) ≈ fill(exp(-1.0f0 / 0.03f0), something(batch, 1)) rtol = 4eps(Float32)
    end
end

@testitem "a parameter of the synapse per member" tags = [:fast] setup = [Synapticinput] begin
    net(τ) = _innet(ConductanceSynapse(; τ, Erev = 0.0), PoissonDrive(; rate = 0.4, weight = 1.0, seed = 3))
    each = _involts(net(5.0); batch = 2, streams = [0, 0], syn_overrides = Dict(1 => (; τ = [5.0, 9.0])))
    @test each[:, 1, :] == _involts(net(5.0)) != _involts(net(9.0)) == each[:, 2, :]
end

@testitem "a stacked member checks and offsets its own input" tags = [:fast] setup = [Synapticinput] begin
    N, alg = 6, FixedStep(0.1)
    rates(k) = InhomogeneousPoisson([0.1i for i in 1:k]; weight = 1.0, seed = 4)
    member(input; stim = rates(N)) = _innet(ConductanceSynapse(; τ = 5.0, Erev = 0.0), stim; targets = 2:4)
    for mode in (:multirun, :block)
        @test_throws "≠ N" solve(batch(fill(member(1.0; stim = rates(2N)), 2)), alg; mode, progress = false)
    end
end

@testitem "what cannot be an input is refused" setup = [Synapticinput] begin
    N, alg = 6, FixedStep(0.1)
    ampa, poisson = ConductanceSynapse(; τ = 5.0, Erev = 0.0), PoissonDrive(; rate = 0.4, weight = 1.0)
    for stim in (FunctionalCurrent(t -> 1.0), FunctionalConductance(t -> 1.0; Erev = 0.0), TimedArray(zeros(600)), WhiteNoise(1.0))
        @test_throws "kick" SynapticInput(ampa, stim, 1:N)
    end
    @test_throws ArgumentError SynapticInput(ampa, ampa, 1:N)
    for targets in ([1, 3, 5], 1:2:5, 3)                                   # not a `MethodError`
        @test_throws "consecutive" SynapticInput(ampa, poisson, targets)
    end
    @test_throws "kick" drive!(network(; tspan = (0.0, 60.0)), :E, ampa, FunctionalCurrent(t -> 1.0))       # before `build`
    for kw in ((;), (; batch = 2))
        start(net) = init(net, alg; kw...)
        @test_throws "neurons 1:6" start(_innet(ampa, poisson; targets = 1:7))
        @test_throws "neurons 1:6" start(_innet(ampa, poisson; targets = 0:3))
        @test_throws "≠ N" start(_innet(ampa, InhomogeneousPoisson(fill(0.1, 4); weight = 1.0)))
        @test_throws "too large" start(_innet(ampa, PoissonDrive(; rate = 1.0e4, weight = 1.0)))
        @test_throws "time points" start(_innet(ampa, TimedArray(zeros(599); as = :kick)))
        conn = fixed_prob(Dewdrop.CPU(), N, N, 0.5; weight = 1.0, delay = steps(1), seed = 1)
        one(p) = DewdropNetwork(_inlif(), N; input = 0.0, tspan = (0.0, 60.0), projection = p)
        @test_throws "must be empty" start(one(Projection(SynapticInput(ampa, poisson, 1:N), conn)))
        @test_throws "cannot wrap" start(one(_input(SynapticInput(ampa, poisson, 1:N), poisson, 1:N, N)))
        for plasticity in (STDP(; Aplus = 0.1, Aminus = 0.1, τplus = 20.0, τminus = 20.0), STD(; U = 0.5, τD = 100.0))
            @test_throws "external drive" start(one(Projection(SynapticInput(ampa, poisson, 1:N), Dewdrop._empty_csr(Dewdrop.CPU(), N); plasticity)))
        end
    end
    # a run may not be stepped past the data of its input
    ig = init(_innet(ampa, TimedArray(zeros(600); as = :kick)), alg)
    foreach(_ -> step!(ig), 1:600)
    @test_throws "covers only 600" step!(ig)
end

@testitem "an input is set up with the network, like any other stimulus" setup = [Synapticinput] begin
    let
        alg, ampa = FixedStep(0.1), ConductanceSynapse(; τ = 5.0, Erev = 0.0)
        for kw in ((;), (; batch = 2))                                         # so the checks see the data that the run reads
            @test init(_innet(ampa, Recipe(600)), alg; kw...).nsteps == 600
            @test_throws "time points" init(_innet(ampa, Recipe(599)), alg; kw...)
        end
        gain = fill(1.0, 6)                                                    # and a device copies the arrays then
        stim, arch = FunctionalKick((i, t) -> gain[i]), InputDevice()
        direct = DewdropNetwork(_inlif(), 6; input = 150.0, tspan = (0.0, 60.0), arch, stimuli = stim)
        through = _innet(DeltaSynapse(), stim; arch)
        gain .= 5.0
        V(net) = Array(solve!(init(net, alg)).state.state.V)
        @test V(through) == V(direct) != V(_innet(DeltaSynapse(), stim; arch))
    end
end

@testitem "a population may have any name" tags = [:fast] setup = [Synapticinput] begin
    for name in (:input, :__input__)
        nb = network(; tspan = (0.0, 60.0))
        population!(nb, name, _inlif(), 2; input = 150.0)
        project!(nb, name => name, DeltaSynapse(); p = 1.0, weight = 1.0, seed = 1, delay = steps(1))
        drive!(nb, name, ConductanceSynapse(; τ = 5.0, Erev = 0.0), PoissonDrive(; rate = 0.4, weight = 1.0))
        net = build(nb)
        @test Dewdrop.nedges.(getproperty.(net.projections, :conn)) == (2, 0)
        @test net.projlabels == (name => name, :input => name)
    end
end

@testitem "drive!(nb, target, synapse, stimulus)" setup = [Synapticinput] begin
    let
        ampa = ConductanceSynapse(; τ = 5.0, Erev = 0.0)
        stim = InhomogeneousPoisson((i, t, b) -> 0.1i + 0.05b; weight = 1.0, seed = 4)
        function net(add!)
            nb = network(; tspan = (0.0, 60.0))
            population!(nb, :E, _inlif(), 4; input = 150.0)
            population!(nb, :I, _inlif(), 2; input = 150.0)
            add!(nb)
            return build(nb)
        end
        built = net(nb -> drive!(nb, :I, ampa, stim))
        p = only(built.projections)
        @test p.synapse isa SynapticInput && p.synapse.targets == 5:6
        @test _involts(built; batch = 2) == _involts(_innet(ampa, stim; targets = 5:6); batch = 2)
        @test net(nb -> drive!(nb, :all, ampa, stim)).projections[1].synapse.targets == 1:6
        @test eltype(solve(convertfloat(Float32, built), FixedStep(0.1f0); batch = 2, progress = false).state.state.V) == Float32
        @test_throws "kick" net(nb -> drive!(nb, :I, ampa, FunctionalCurrent(t -> 1.0)))
        # it takes no part in the default seeds of the virtual sources
        sources!(nb) = drive!(nb, :E, ampa; rate = 20.0, n_ext = 10, p = 0.5)
        @test net(nb -> (drive!(nb, :I, ampa, stim); sources!(nb))).projections[2].synapse.seed == net(sources!).projections[1].synapse.seed
        nb = network(; tspan = (0.0, 60.0))
        population!(nb, :E, _inlif(), 4)
        drive!(nb, :E, ampa, stim)
        for shown in (nb, build(nb))
            @test occursin("input → E", sprint(show, MIME("text/plain"), shown))
        end
        text = sprint(show, MIME("text/plain"), p.synapse)
        @test occursin("ConductanceSynapse", text) && occursin("InhomogeneousPoisson", text) && occursin("5:6", text)
        @test count('\n', sprint(show, p.synapse)) == 0
        # nor does the display spell out a table
        for table in (TimedArray(zeros(6, 600); as = :kick), TableKick(zeros(6, 600)))
            nb = network(; tspan = (0.0, 60.0))
            population!(nb, :E, _inlif(), 6)
            drive!(nb, :E, ampa, table)
            p = only(build(nb).projections)
            for shown in (nb, build(nb), p, p.synapse), text in (sprint(show, MIME("text/plain"), shown), sprint(show, shown))
                @test length(text) < 1000
            end
        end
        @test occursin("rate=0.4", sprint(show, SynapticInput(ampa, PoissonDrive(; rate = 0.4, weight = 1.0), 1:6)))
    end
end

@testitem "a step with an input allocates nothing" setup = [Synapticinput] begin
    let
        poisson, alg = PoissonDrive(; rate = 0.4, weight = 1.0, seed = 3), FixedStep(0.1)
        dual = DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0)
        cases = (
            (ConductanceSynapse(; τ = 5.0, Erev = 0.0), poisson, Serial()), (DeltaSynapse(), poisson, Serial()), (dual, poisson, Serial()),
            (CurrentSynapse(; τ = 5.0), InhomogeneousPoisson((i, t) -> 0.1i + t / 200; weight = 1.0, seed = 6), Serial()), (dual, poisson, Fused()),
        )
        @testset "$(nameof(typeof(syn))), $(nameof(typeof(stim))), $backend" for (syn, stim, backend) in cases
            warm = init(_innet(syn, stim), alg; backend)
            step!(warm)
            @test @allocated(step!(warm)) == 0
        end
    end
end

@testitem "each synaptic input is evaluated once per target, step and member" setup = [Synapticinput] begin
    using LoopVectorization
    dual = (; τr = 1.0, τd = 5.0, Erev = 0.0)
    synapses = (DeltaSynapse(), CurrentSynapse(5.0), ConductanceSynapse(5.0, 0.0), DualExpSynapse(; dual...), FrozenDualExpSynapse(; dual...))
    runs = ((; backend = Serial()), (; backend = Fused()), (; backend = Turbo()), (; backend = Differentiable()), (; batch = 2))
    @testset "$(nameof(typeof(syn))), $kw" for syn in synapses, kw in runs
        calls = zeros(Int, 6, 60, get(kw, :batch, 1))
        stimulus = FunctionalKick() do i, t, b
            calls[i, Int(t) + 1, b] += 1
            return 0.01
        end
        solve(_innet(syn, stimulus; targets = 2:5), FixedStep(1.0); progress = false, kw...)
        @test all(isone, calls[2:5, :, :])
        @test all(iszero, calls[[1, 6], :, :])
    end
end

@testitem "an input leaves the sign of zero outside its targets alone" setup = [Synapticinput] begin
    struct Hold <: Dewdrop.AbstractNeuronModel end
    Dewdrop.float_type(::Hold) = Float64
    Dewdrop.statevars(::Type{Hold}) = (:V, :refrac)
    Dewdrop.membrane_step(::Hold, v, g, i, dt) = v
    Dewdrop.threshold(::Hold, v) = false
    Dewdrop.reset_value(::Hold) = -0.0
    Dewdrop.refractory(::Hold) = 0.0

    input(s, v) = SynapticInput(s, FunctionalKick(t -> v), 2:2)
    projections = (input(DeltaSynapse(), -0.0), input(CurrentSynapse(1.0), 1.0))
    net = DewdropNetwork(Hold(), 3; input = -0.0, projections, tspan = (0, 1))
    for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 2))
        sol = solve(net, FixedStep(1.0); record = (; I = Trace(:itot)), progress = false, kw...)
        @test all(isequal(-0.0), sol.state.state.V)
        @test isequal(vec(sol.record.I.data), repeat([-0.0, 1.0, -0.0], get(kw, :batch, 1)))
    end
end

@testitem "a device schedule keeps the arrivals of each phase separate" setup = [Synapticinput] begin
    using Adapt: adapt
    GPUArrays.allowscalar(false)
    dual = DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0)
    projections = (
        SynapticInput(dual, TimedArray(fill(0.1, 6, 10); as = :kick), 2:4),
        SynapticInput(DeltaSynapse(), ReadsV(), 3:5),
    )
    stimuli = (FunctionalKick(t -> 0.3), ReadsV(), FunctionalConductance(t -> 0.1; Erev = -4.0), WhiteNoise(0.1))
    net(schedule) = DewdropNetwork(_inlif(), 6; input = 1.0, projections, stimuli, tspan = (0, 1), schedule)
    start(schedule) = init(net(schedule), FixedStep(0.1))
    for phases in ((:deliver, :integrate), (:integrate, :deliver), (:integrate,))
        cpu = start(Schedule(phases..., :record))
        device = adapt(JLArray, cpu)
        ref = start(Dewdrop.default_schedule())
        for _ in 1:10
            step!(cpu)
            step!(device)
            step!(ref)
            V = Array(device.state.state.V)
            @test isequal(V, cpu.state.state.V)
            @test isequal(V[[1, 5, 6]], ref.state.state.V[[1, 5, 6]])
        end
        phases == (:deliver, :integrate) && @test isequal(cpu.state.state.V, ref.state.state.V)
    end
end

@testitem "every jump of a step is taken from the voltage at its start" setup = [Synapticinput] begin
    jumps = (_input(DeltaSynapse(), FunctionalKick(t -> 1.0), 1:6, 6), _input(DeltaSynapse(), ReadsV(), 1:6, 6))
    net(projections) = DewdropNetwork(_inlif(), 6; input = 150.0, tspan = (0.0, 60.0), projections)
    ref = _involts(net(jumps); backend = Fused())
    @test _involts(net(jumps); batch = 2)[:, 1, :] == ref
    for order in (jumps, reverse(jumps))
        @test isequal(_involts(net(order); backend = Serial()), ref)
        direct = _innet(DeltaSynapse(), order[1].synapse.stimulus; stimuli = order[2].synapse.stimulus)
        @test isequal(_involts(direct; backend = Serial()), _involts(direct; backend = Fused()))
    end
end

@testitem "an input is a projection by itself" tags = [:fast] setup = [Synapticinput] begin
    N, ampa, stim = 6, ConductanceSynapse(; τ = 5.0, Erev = 0.0), PoissonDrive(; rate = 0.4, weight = 1.0, seed = 3)
    net(; kw...) = DewdropNetwork(_inlif(), N; input = 150.0, tspan = (0.0, 60.0), kw...)
    input = SynapticInput(ampa, stim, 2:5)
    ref = _involts(_innet(ampa, stim; targets = 2:5))
    @test _involts(net(; projection = input)) == ref
    conn = fixed_prob(Dewdrop.CPU(), N, N, 0.5; weight = 1.0, delay = steps(3), seed = 1)
    @test net(; projections = (input, Projection(DeltaSynapse(), conn))).projections[1].conn isa Dewdrop.SparseCSR
    @test Array(solve!(init(net(; projection = input, arch = InputDevice()), FixedStep(0.1); batch = 2)).state.state.V)[:, 1] == ref[:, end]
    @test_throws "connectome" net(; projection = ampa)        # a synapse between neurons needs its connections
    extconn = Dewdrop.SparseCSR(Dewdrop.CPU(), [(1, 5, 0.5, steps(1))]; npre = 1, npost = N)             # and so may the other sources
    replay = net(; projection = SpikeSourceArray(DeltaSynapse(), extconn, fill(true, 1, 600))).projections[1]
    @test replay.synapse isa SpikeSourceArray && Dewdrop.nedges(replay.conn) == 0
end

@testitem "a batch keeps no delay ring for an input" tags = [:fast] setup = [Synapticinput] begin
    ig = init(_innet(ConductanceSynapse(; τ = 5.0, Erev = 0.0), PoissonDrive(; rate = 0.4, weight = 1.0)), FixedStep(0.1); batch = 3)
    @test size(ig.syns[1].inner.buf.slots) == (0, 3, 1)
    @test size(ig.syns[1].inner.acc.g) == (6, 3)
end

@testitem "the inputs of a builder are independent, unless they share a seed" setup = [Synapticinput] begin
    let
        ampa = ConductanceSynapse(; τ = 5.0, Erev = 0.0)
        function events(first, second)                            # of two inputs, in each neuron and step
            nb = network(; tspan = (0.0, 100.0))
            population!(nb, :E, _inlif(), 200; input = 0.0)
            drive!(nb, :E, ampa, first)
            drive!(nb, :E, ampa, second)
            record = (; a = Trace(:g; projection = 1), b = Trace(:g; projection = 2))
            g = solve(build(nb), FixedStep(0.1); record, progress = false).record
            return diff(g.a.data; dims = 2) .> 0, diff(g.b.data; dims = 2) .> 0
        end
        poisson(rate; kw...) = PoissonDrive(; rate, weight = 0.5, kw...)
        varying(; kw...) = InhomogeneousPoisson((i, t) -> 0.4; weight = 0.5, kw...)
        for (first, second) in ((poisson(0.4), poisson(0.4)), (varying(), varying()))
            a, b = events(first, second)
            @test 0.03 < count(a) / length(a) < 0.05              # 0.04 events per step
            @test count(a .& b) < 0.1 * count(a)                  # 4% of them coincide by chance; all would in one stream
        end
        a, b = events(poisson(2.4), poisson(1.0))
        @test count(b .& .!a) > 0.5 * count(b)                    # in one stream, the slower never has an event alone
        a, b = events(poisson(0.4; seed = 7), poisson(0.4; seed = 7))
        @test a == b && any(a)                                    # one release that opens two kinds of receptor
    end
end

@testitem "a builder keeps a seed of 0, and gives one to an input without a seed" tags = [:fast] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)
    poisson(; kw...) = PoissonDrive(; rate = 1.0, weight = 1.0, kw...)
    varying(; kw...) = InhomogeneousPoisson(1.0; weight = 1.0, kw...)
    function currents(inputs...)
        nb = network(m, 2, 1; tspan = (0.0, 50.0))
        foreach(input -> drive!(nb, :E, CurrentSynapse(; τ = 5.0), input), inputs)
        record = (a = Trace(:Isyn; projection = 1), b = Trace(:Isyn; projection = 2))
        sol = solve(build(nb), FixedStep(0.1); record)
        return sol.record.a.data, sol.record.b.data
    end
    for input in (poisson, varying)
        for seed in (0, 1, UInt8(0))
            a, b = currents(input(; seed), input(; seed))
            @test a == b && any(!iszero, a)
        end
        a, b = currents(input(), input())
        @test a != b && a != first(currents(input(; seed = 0), input()))
        @test (a, b) == currents(input(; seed = nothing), input(; seed = nothing))
        # by hand there is nobody to choose a seed, and the draws are those of seed 0
        alone(stimulus) = solve(DewdropNetwork(m, 3; input = 0.0, tspan = (0.0, 50.0), stimuli = stimulus), FixedStep(0.1); record = (V = Trace(:V),)).record.V.data
        @test alone(input()) == alone(input(; seed = 0)) != alone(input(; seed = 1))
    end
end
