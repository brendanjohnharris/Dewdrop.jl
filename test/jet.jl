@testitem "code quality (JET)" begin
    using JET

    # a @neuron-defined model, to pin that the macro-generated hooks keep step! dispatch-free
    @neuron JetLIF begin
        @parameters τ = 20.0 EL = -70.0 Vθ = -50.0 Vr = -60.0 R = 100.0 tref = 2.0
        @state V refrac
        @asymptote EL + R * I
        @resistance R
        @timeconstant τ
        @threshold V ≥ Vθ
        @reset Vr
        @refractory tref
    end

    # Static analysis (JET), two layers:
    #   1. whole-package ERROR analysis (test_package): catches undefined methods etc.
    #   2. OptAnalyzer assertions that PIN per-step type-stability / dispatch-freedom.
    #
    # JET tracks Julia's inference internals and is version-sensitive, so this whole block is
    # version-gated and ISOLATED in its own file: a JET/Julia upgrade can never turn the
    # version-stable @allocated/@inferred backbone (engine.jl/rng.jl/gpu_readiness.jl) red.
    # Every assertion is scoped with target_modules=(Dewdrop,) so only dispatch failures
    # attributable to Dewdrop's OWN methods count; this filters Adapt / StructArrays /
    # Random123 / Base.Broadcast inference noise while keeping a genuine non-concrete result
    # INSIDE a Dewdrop method visible (it is attributed to that method).
    if VERSION >= v"1.10"
        @testset "code quality (JET)" begin
            @testset "error analysis (concrete entry points)" begin
                # Concrete-call error analysis over the real entry points; preferred here over
                # test_package, whose ABSTRACT analysis of the backend-generic `scatter!` kernel
                # launcher reports a GPU-branch false positive (an abstract GPU `Kernel` has no
                # matching `kwcall`) that occurs for NO concrete CPU/GPU call, as the connected
                # `solve` below (which drives `scatter!` with concrete types) confirms.
                m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
                prob = DewdropNetwork(m, 8; input = 0.5, tspan = (0.0, 5.0))
                JET.@test_call target_modules = (Dewdrop,) solve(prob, FixedStep(0.1))
                JET.@test_call target_modules = (Dewdrop,) Dewdrop.draw_uniform(Float64, UInt64(1), 1, 1)

                conn = SparseCSR(Dewdrop.CPU(), [(1, 2, 40.0, steps(15))]; npre = 2, npost = 2)
                cprob = DewdropNetwork(
                    m, 2; input = [0.5, 0.0], tspan = (0.0, 5.0),
                    projection = Projection(CurrentSynapse(τ = 5.0), conn)
                )
                JET.@test_call target_modules = (Dewdrop,) solve(cprob, FixedStep(0.1))
                buf = Dewdrop.DelayBuffer(Dewdrop.CPU(), Float64, 2, 5)
                JET.@test_call target_modules = (Dewdrop,) Dewdrop.scatter!(buf, conn, [true, false], 0)
            end

            @testset "per-step optimization (no runtime dispatch)" begin
                m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
                prob = DewdropNetwork(m, 64; input = 0.5, tspan = (0.0, 10.0))
                integ = init(prob, FixedStep(0.1))
                step!(integ)   # warm
                step!(integ)

                # THE load-bearing assertion: the whole fixed-step is dispatch-free. Pins that
                # the @generated schedule unroll fully resolves and the fused SoA broadcasts
                # stay concrete. Complements @allocated(step!)==0 (boxing) in engine.jl; this
                # catches runtime dispatch that need not allocate (e.g. a Nothing-returning one).
                JET.@test_opt target_modules = (Dewdrop,) step!(integ)

                # per-phase localisation so a regression points at the offending @. broadcast
                JET.@test_opt target_modules = (Dewdrop,) Dewdrop.run_phase!(Val(:integrate), integ)
                JET.@test_opt target_modules = (Dewdrop,) Dewdrop.run_phase!(Val(:threshold), integ)
                JET.@test_opt target_modules = (Dewdrop,) Dewdrop.run_phase!(Val(:reset), integ)
                JET.@test_opt target_modules = (Dewdrop,) Dewdrop.run_phase!(Val(:record), integ)

                # the generated schedule unroll itself
                JET.@test_opt target_modules = (Dewdrop,) Dewdrop.run_phases!(integ.schedule, integ)

                # RNG inner loop (complements the @allocated==0 SROA guard in rng.jl)
                JET.@test_opt target_modules = (Dewdrop,) Dewdrop.draw_uniform(Float64, UInt64(1), 1, 1)
                JET.@test_opt target_modules = (Dewdrop,) Dewdrop.draw_uniform(Float32, UInt64(1), 1, 1)

                # construction + the solve verb surface at call granularity
                JET.@test_opt target_modules = (Dewdrop,) init(prob, FixedStep(0.1))
                JET.@test_call target_modules = (Dewdrop,) solve(prob, FixedStep(0.1))

                # the CONNECTED (synapse-coupled) step must also be dispatch-free: the phase
                # dispatch on synaptic-state type, per-unit input, and the KA scatter launch all
                # resolve at compile time.
                conn = SparseCSR(Dewdrop.CPU(), [(1, 2, 40.0, steps(15))]; npre = 2, npost = 2)
                cprob = DewdropNetwork(
                    m, 2; input = [0.5, 0.0], tspan = (0.0, 10.0),
                    projection = Projection(CurrentSynapse(τ = 5.0), conn)
                )
                cinteg = init(cprob, FixedStep(0.1))
                step!(cinteg)
                JET.@test_opt target_modules = (Dewdrop,) step!(cinteg)
                JET.@test_opt target_modules = (Dewdrop,) init(cprob, FixedStep(0.1))

                # the Brunel path: delta synapses + Poisson drive must also be dispatch-free
                dconn = SparseCSR(Dewdrop.CPU(), [(1, 2, 0.2, steps(15)), (2, 1, -1.0, steps(15))]; npre = 2, npost = 2)
                dprob = DewdropNetwork(
                    m, 2; input = 0.0, tspan = (0.0, 5.0),
                    projection = Projection(DeltaSynapse(), dconn),
                    drive = PoissonDrive(; rate = 6.0, weight = 0.2, seed = UInt64(2))
                )
                dinteg = init(dprob, FixedStep(0.1))
                step!(dinteg)
                JET.@test_opt target_modules = (Dewdrop,) step!(dinteg)
                JET.@test_opt target_modules = (Dewdrop,) Dewdrop.draw_poisson(2.0, UInt64(1), 1, 1)

                # multiple heterogeneous projections (COBA E + COBA I): the tuple-recursion
                # dispatch and conductance accumulation must stay dispatch-free.
                mconn = SparseCSR(Dewdrop.CPU(), [(1, 2, 15.0, steps(1))]; npre = 2, npost = 2)
                mprob = DewdropNetwork(
                    m, 2; input = [0.5, 0.0], tspan = (0.0, 5.0),
                    projections = (
                        Projection(ConductanceSynapse(τ = 5.0, Erev = 0.0), mconn),
                        Projection(ConductanceSynapse(τ = 10.0, Erev = -80.0), mconn),
                    )
                )
                minteg = init(mprob, FixedStep(0.1))
                step!(minteg)
                JET.@test_opt target_modules = (Dewdrop,) step!(minteg)
                # which projections share a synapse is known at run time, so `init` infers its types without sharing alone
                JET.@test_opt target_modules = (Dewdrop,) init(mprob, FixedStep(0.1); _sharing = nothing)

                # a @neuron-generated model: the macro's membrane_step/threshold dispatch + the
                # Val-based Population (replacing the @generated one) must stay dispatch-free.
                jprob = DewdropNetwork(JetLIF(), 8; input = 0.5, tspan = (0.0, 5.0))
                jinteg = init(jprob, FixedStep(0.1))
                step!(jinteg)
                JET.@test_opt target_modules = (Dewdrop,) step!(jinteg)
                JET.@test_opt target_modules = (Dewdrop,) init(jprob, FixedStep(0.1))
            end
        end
    end
end

# Each step below has to run without dynamic dispatch, and each `solve` without an error that JET can prove.
@testitem "JET: every backend, model, synapse, input, monitor, and batch" begin
    using JET, LoopVectorization

    lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0)
    adex = AdEx(;
        C = 281.0, gL = 30.0, EL = -70.6, VT = -50.4, ΔT = 2.0, Vr = -70.6, Vpeak = -40.0, a = 4.0, b = 0.0805, τw = 144.0
    )
    varied = Heterogeneous(lif; Vθ = fill(-50.0, 8))
    mixed = MultiModel([adex, lif], [4, 4])
    conn = fixed_prob(Dewdrop.CPU(), 8, 8, 0.5; weight = 0.1, delay = 1.0, seed = 1)
    current = Projection(CurrentSynapse(; τ = 5.0), conn)
    dual = Projection(DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0), conn)
    learning(rule) = Projection(CurrentSynapse(; τ = 5.0), conn; plasticity = rule)
    stdp = learning(STDP(; Aplus = 0.001, Aminus = 0.001, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 0.5))
    std = learning(STD(; U = 0.2, τD = 400.0))
    ext = fixed_prob(CPU(), 3, 8, 1.0; weight = 0.1, delay = 1.0, seed = 1)
    source = PoissonSource(current.synapse, ext; rate = 15.0, plasticity = stdp.plasticity)
    replay = SpikeSourceArray(current.synapse, ext, fill(true, 3, 50); plasticity = std.plasticity)
    stimuli = (FunctionalCurrent(t -> 0.1 * t), WhiteNoise(1.0; seed = 1))
    monitors() = (; s = Spikes(), v = Trace(:V), a = Aggregate(Trace(:V), :mean))
    net(model; kw...) = DewdropNetwork(model, 8; input = 25.0, tspan = (0.0, 5.0), kw...)
    serial, fused = Dewdrop.Serial(), Dewdrop.Fused()
    turbo = Base.get_extension(Dewdrop, :DewdropLoopVectorizationExt)    # the code of `Turbo`

    # A literal spec determines the monitor types, including the selector and reducer.
    recorded(network, batch) = init(network, FixedStep(0.1); batch, record = monitors())
    for batch in (nothing, 2)
        g = @inferred recorded(net(lif), batch)
        JET.@test_opt target_modules = (Dewdrop,) step!(g)
    end

    @testset "$name" for (name, network, kw) in (
            ("AdEx, Serial", net(adex), (; backend = serial)),
            ("LIF, Fused", net(lif; projection = current), (; backend = fused)),
            ("AdEx, Fused", net(adex; projection = current), (; backend = fused)),
            ("LIF, Turbo", net(lif; projection = current), (; backend = Dewdrop.Turbo())),
            ("LIF, Differentiable", net(lif; projection = current), (; backend = Differentiable())),
            ("LIF, smooth spikes", net(lif; projection = current), (; backend = Differentiable(; smooth = true))),
            ("Heterogeneous, Differentiable", net(varied), (; backend = Differentiable())),
            ("MultiModel, Differentiable", net(mixed), (; backend = Differentiable())),
            ("Heterogeneous", net(varied), (; backend = fused)),
            ("MultiModel", net(mixed), (; backend = fused)),
            ("STDP", net(lif; projection = stdp), (; backend = serial)),
            ("STD", net(lif; projection = std), (; backend = serial)),
            ("PoissonSource with STDP", net(mixed; projection = source), (; backend = fused)),
            ("SpikeSourceArray with STD", net(lif; projection = replay), (; batch = 2)),
            ("DualExpSynapse", net(lif; projection = dual), (; backend = fused)),
            ("stimuli", net(lif; stimuli), (; backend = fused)),
            ("monitors", net(lif), (; record = monitors())),
            ("single run with a reducer", net(lif), (; record = (; f = Fano(; taus = [1.0])))),
            ("batch", net(lif; projection = current), (; batch = 2)),
            ("batch with a reducer", net(lif), (; batch = 2, record = (; f = Fano(; taus = [1.0])))),
        )
        integ = init(network, FixedStep(0.1); progress = false, kw...)
        step!(integ)
        JET.@test_opt target_modules = (Dewdrop, turbo) step!(integ)
        JET.@test_call target_modules = (Dewdrop, turbo) step!(integ)
        JET.@test_call target_modules = (Dewdrop, turbo) solve(network, FixedStep(0.1); progress = false, kw...)
    end
end

# The whole package, with arguments of the declared types only. What JET finds depends on the version of Julia, so one
# version is checked. `known` lists calls that no concrete arguments reach.
@testitem "JET: the whole package" begin
    using JET

    if v"1.13" <= VERSION < v"1.14-"
        known = (
            "::KernelAbstractions.Kernel{Backend,",                  # the launch of a kernel on a backend that is not known
            "_uniform(::Type{T} where T<:AbstractFloat, ::UInt32)",  # `philox` of 64-bit words gives 64-bit words
            "(::Nothing)(::Dewdrop.DewdropIntegrator)",              # `init` refuses `Turbo` for a model without a kernel
            "getfield(n::Bool",                                      # `nets` holds networks
            "_unit_for(::Any, ::Int64)",                             # the fields of a model have names
            "*(::String, ::Nothing)",                                # `join` without a stream gives a `String`
        )
        found = JET.get_reports(JET.report_package(Dewdrop; target_modules = (Dewdrop,), toplevel_logger = nothing))
        texts = [sprint(JET.print_report, report) for report in found]
        @test filter(text -> !any(k -> occursin(k, text), known), texts) == String[]
    end
end

@testitem "inference for a neuron with two additional variables" setup = [Coupled] begin
    using JET
    net = DewdropNetwork(CoupledCell(), 4; input = 6, tspan = (0, 10))
    for backend in (Serial(), Fused(), Differentiable())
        g = init(net, FixedStep(0.1); backend)
        JET.@test_opt target_modules = (Dewdrop,) step!(g)
    end
end
