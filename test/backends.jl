# Execution backends (Auto/Serial/Fused/Turbo): HOW the per-step engine runs, orthogonal to the
# CPU/GPU architecture. `Serial` = the per-phase broadcast (bit-reproducible baseline); `Fused` = the
# tight single-pass loop (CPU) / megakernel (GPU), bit-identical and faster; `Turbo` = SIMD
# (LoopVectorization ext, opt-in); `Auto` = the advisor picks. See src/Backends.jl.

@testitem "execution backends" setup = [Macro] begin
    struct ByHand <: Dewdrop.AbstractNeuronModel end          # its cost is not known
    Dewdrop.float_type(::ByHand) = Float64
    Dewdrop.statevars(::Type{ByHand}) = (:V, :refrac)
    Dewdrop.reset_value(::ByHand) = 0.0

    let
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
        N = 64
        conn = fixed_prob(Dewdrop.CPU(), N, N, 0.1; weight = 0.5, delay = steps(2), seed = UInt64(1))
        prob = DewdropNetwork(
            m, N; input = 30.0, tspan = (0.0, 100.0),
            projection = Projection(DeltaSynapse(), conn)
        )   # exact weights → scatter order-independent

        @testset "types exported + are SimBackends" begin
            for b in (Dewdrop.Auto(), Serial(), Fused(), Turbo())
                @test b isa SimBackend
            end
        end

        @testset "Serial ≡ Fused on CPU (bit-identical)" begin
            ss = solve(prob, FixedStep(0.1); backend = Serial())
            sf = solve(prob, FixedStep(0.1); backend = Fused())
            @test sum(ss.spike_count) > 0
            @test sf.spike_count == ss.spike_count           # same spikes
            @test sf.state.state.V == ss.state.state.V       # bit-identical V (exact-weight delta scatter)
        end

        # A synapse whose `_syn_membrane` reads `v` (today only `FrozenDualExpSynapse`) evaluates
        # `g·(Erev − V)` itself, so it is the only case that can see a different V on the two paths. Both
        # must use the START-of-step V, with :jump deliveries and :kick stimuli applied afterwards
        # (BrainPy's `sum_current_inputs` before `sum_delta_inputs`; Brian2's `groups` slot before
        # `synapses`). The delta-only test above cannot catch this: delta never reads v.
        @testset "Serial ≡ Fused for a V-reading synapse (start-of-step V)" begin
            fz = FrozenDualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0)
            conn2 = fixed_prob(Dewdrop.CPU(), N, N, 0.1; weight = 0.5, delay = steps(3), seed = UInt64(7))
            both(p) = (solve(p, FixedStep(0.1); backend = Serial()), solve(p, FixedStep(0.1); backend = Fused()))

            kick = DewdropNetwork(
                m, N; input = 30.0, tspan = (0.0, 100.0),
                projection = Projection(fz, conn), stimuli = (FunctionalKick((i, t) -> 0.05),)
            )
            sk, fk = both(kick)
            @test sum(sk.spike_count) > 0
            @test sk.spike_count == fk.spike_count
            @test sk.state.state.V == fk.state.state.V

            # …and with an instantaneous jump alongside it, in both projection orders.
            first_fz = DewdropNetwork(
                m, N; input = 30.0, tspan = (0.0, 100.0),
                projections = (Projection(fz, conn), Projection(DeltaSynapse(), conn2))
            )
            first_delta = DewdropNetwork(
                m, N; input = 30.0, tspan = (0.0, 100.0),
                projections = (Projection(DeltaSynapse(), conn2), Projection(fz, conn))
            )
            sa, fa = both(first_fz)
            sb, fb = both(first_delta)
            @test sa.state.state.V == fa.state.state.V
            @test sb.state.state.V == fb.state.state.V
            @test sa.state.state.V == sb.state.state.V     # projection order must not matter
            @test sa.spike_count == sb.spike_count
        end

        @testset "Auto resolution" begin
            @test Dewdrop._resolve_backend(Serial(), prob) isa Serial   # explicit passes through
            @test Dewdrop._resolve_backend(Dewdrop.Auto(), prob) isa Fused      # canonical CPU → work-aware tight loop
            big = DewdropNetwork(m, 20_000; input = 30.0, tspan = (0.0, 1.0))
            @test Dewdrop._resolve_backend(Dewdrop.Auto(), big) isa Fused       # large net → Fused (threads itself)
            hm = Heterogeneous(m; Vθ = fill(m.Vθ, N))
            hp = DewdropNetwork(hm, N; input = 30.0, tspan = (0.0, 50.0))
            @test Dewdrop._resolve_backend(Dewdrop.Auto(), hp) isa Fused        # hetero → Fused
        end

        @testset "step=:fused deprecated alias maps to Fused" begin
            a = solve(prob, FixedStep(0.1); step = :fused)
            b = solve(prob, FixedStep(0.1); backend = Fused())
            @test a.spike_count == b.spike_count
            @test solve(prob, FixedStep(0.1); step = :auto).spike_count == solve(prob, FixedStep(0.1)).spike_count
            @test_throws Exception init(prob, FixedStep(0.1); step = :bogus)
            @test_logs (:warn, r"`step = :serial` is deprecated.*backend") match_mode = :any init(prob, FixedStep(0.1); step = :serial)
            for backend in (Differentiable(), Serial(), Dewdrop.Auto())
                @test_throws r"`step = :serial` and `backend = .*Give `backend` alone" init(prob, FixedStep(0.1); backend, step = :serial)
            end
        end

        @testset "Serial rejects heterogeneous; Fused/Auto accept" begin
            hm = Heterogeneous(m; Vθ = fill(m.Vθ, N))
            hp = DewdropNetwork(hm, N; input = 30.0, tspan = (0.0, 50.0))
            @test_throws Exception init(hp, FixedStep(0.1); backend = Serial())
            @test sum(solve(hp, FixedStep(0.1); backend = Fused()).spike_count) == 128   # Fused works
            @test sum(solve(hp, FixedStep(0.1)).spike_count) == 128                       # Auto → Fused
        end

        # (the Turbo backend, numerics + with-extension error paths, is tested in test/turbo.jl,
        # which loads LoopVectorization; it must run AFTER this file, which assumes the ext is dormant.)

        @testset "the tight loop starts threads only for enough work" begin
            nt = Threads.nthreads()
            adex = AdEx(; C = 281.0, gL = 30.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -60.0, Vpeak = -40.0, a = 4.0, b = 80.0, τw = 144.0, tref = 2.0)
            coba = ConductanceSynapse(; τ = 5.0, Erev = 0.0)
            function threads(model, N; synapses = (), kw...)     # does a step start tasks? they are what it allocates
                projections = map(s -> Projection(s, Dewdrop._empty_csr(Dewdrop.CPU(), N)), synapses)
                net = DewdropNetwork(model, N; input = 0.0, tspan = (0.0, 10.0), projections, kw...)
                integ = init(net, FixedStep(0.1); backend = Fused(), _sharing = nothing)      # keeps projections without connections
                foreach(_ -> step!(integ), 1:3)
                return (@allocated step!(integ)) > 0
            end
            @test !threads(m, 1024 * nt)                         # 0.5 ns per neuron: a few µs in all, less than the threads cost
            @test !threads(Heterogeneous(m; Vθ = fill(20.0, 1024 * nt)), 1024 * nt)
            @test !threads(m, 256 * nt; synapses = (CurrentSynapse(; τ = 5.0),))
            @test !threads(m, 2; synapses = fill(DeltaSynapse(), 32))             # nor does the decision itself allocate
            if nt > 1                                            # and they do start where they pay
                group = 250 * (10 + nt)   # enough work together, too little per group
                @test !threads(MultiModel([adex, adex], [group, group]), 2 * group)
                @test threads(adex, 2 * group)
                many = 4000 * (10 + nt)
                @test threads(m, many) && threads(m, many; synapses = (coba,))
                @test !threads(adex, 256 * nt) && threads(m, 256 * nt; drive = PoissonDrive(; rate = 1.0, weight = 0.1))
            else
                @test !threads(adex, 1024)
            end
            half = LIF(; map(Float16, (; τ = 20, EL = 0, Vθ = 20, Vr = 0, R = 1, tref = 2))...)
            varied(key) = Heterogeneous(m; key => fill(getfield(m, key), 8))
            function pays(model; synapses = (), input = 0.0, stimuli = nothing)
                projections = map(s -> Projection(s, Dewdrop._empty_csr(Dewdrop.CPU(), 8)), synapses)
                g = init(DewdropNetwork(model, 8; input, tspan = (0.0, 1.0), projections, stimuli), FixedStep(0.1); _sharing = nothing)
                return (N, nt) -> Dewdrop._threads_pay(g.model, g.syns, g.stimuli, N, nt)
            end
            each(arrays) = [f for a in arrays for f in (pays(m; input = a), pays(Heterogeneous(m; EL = a)))]
            adapt = AdaptLIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0, a = 0.1, b = 1.0, τw = 10.0)
            cheap = (
                pays.((m, MacroLIF(), adapt, varied(:Vθ), varied(:EL), varied(:Vr)))...,
                pays(Dewdrop.convertfloat(Float32, m); input = 0.0f0),
                each((ones(8), ones(Int, 8), range(0.0, 1.0; length = 8), 1:8, view(ones(8, 2), :, 2)))...,
            )
            slow = (view(ones(8), [1:8;]), Real[ones(8);], Union{Float32, Float64}[ones(8);])      # these may take long to read
            ext = SparseCSR(Dewdrop.CPU(), [(1, 1, 0.5, steps(1))]; npre = 1, npost = 8)
            source = PoissonSource(DeltaSynapse(), ext; rate = 1.0)
            replay = SpikeSourceArray(DeltaSynapse(), ext, trues(1, 10))
            costly = (
                pays(half), pays(ByHand()), each(slow)...,
                pays(Heterogeneous(m; Vθ = fill(m.Vθ, 8), EL = Real[ones(8);])),
                pays(m; synapses = (source,)), pays(m; synapses = (DeltaSynapse(), replay)),
                pays(m; stimuli = ConstantCurrent(1.0)),
            )
            adapting = pays.((adex, FNSNeuron(), Heterogeneous(adex; b = fill(80.0, 8))))
            middling = (
                adapting...,
                pays.(varied.((:τ, :R, :tref)))..., pays(m; synapses = (coba,)),
                pays(Heterogeneous(m; Vθ = fill(m.Vθ, 8), τ = fill(m.τ, 8))),
            )
            for nt in (2, 4, 8, 16, 32, 64, 128)
                @test !any(f -> f(256 * nt - 1, nt), (cheap..., costly..., middling...))
                @test all(f -> f(256 * nt, nt), costly)
                @test !any(f -> f(256 * nt, nt), adapting)
                @test all(f -> f(max(256 * nt, 1000 * (10 + nt)), nt), middling)
                @test !any(f -> f(1000 * (10 + nt), nt), cheap) && all(f -> f(4000 * (10 + nt), nt), cheap)
            end
            delta, current = DeltaSynapse(), CurrentSynapse(; τ = 5.0)
            dual = DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0)
            frozen = FrozenDualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0)
            @testset "each projection adds work and a conductance adds more" begin
                first_threaded(f) = first(n for n in 512:64:65536 if f(n, 4))
                starts(synapses...) = first_threaded(pays(m; synapses))
                @test first_threaded(pays(adex)) < starts(current, coba) < starts(coba) < starts()
                for model in (adapt, adex, FNSNeuron(), MacroLIF())
                    @test first_threaded(pays(model; synapses = (coba,))) < first_threaded(pays(model))
                end
                @test starts(coba) == starts(dual)
                @test starts(coba) < starts(delta, delta) < starts(delta) < starts()
                @test starts(current) == starts(delta) == starts(frozen)
            end
            kinds = (delta, current, CurrentSynapse(; τ = 5.0f0), coba, frozen)
            many = pays(m; synapses = [kinds[mod1(j, 5)] for j in 1:40])
            bytes(f, N, nt) = @allocated f(N, nt)
            foreach(N -> bytes(many, N, 2), (128, 4096))
            @test bytes(many, 128, 2) ≤ 32 && bytes(many, 4096, 2) ≤ 32 && !many(128, 2) && many(4096, 2)     # no more than its answer
        end

        @testset "allocation-free Serial dense phases" begin
            # unconnected net → no sparse scatter (the threaded scatter allocates the @threads tasks at
            # >1 thread regardless of backend); this isolates the Serial dense-phase allocation-free guarantee.
            unconn = DewdropNetwork(m, N; input = 30.0, tspan = (0.0, 50.0))
            warm = init(unconn, FixedStep(0.1); backend = Serial())
            step!(warm)
            @test @allocated(step!(warm)) == 0
        end
    end
end

# The guard against recording an accumulator a backend never materialises matched a bare `Trace`
# only, so wrapping the same variable in an `Aggregate` slipped past it and returned silent zeros.
@testitem "accumulator-record guard sees through Aggregate" tags = [:fast] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    prob = DewdropNetwork(m, 3; input = 0.5, tspan = (0.0, 20.0))
    for spec in (Trace(:itot), Aggregate(Trace(:itot), :sum), Aggregate(Trace(:gtot), :mean))
        recorded(bk) = solve(prob, FixedStep(0.1); backend = bk, record = (r = spec,)).record.r.data
        @test recorded(Differentiable()) == recorded(Serial()) == recorded(Differentiable(; smooth = true))
    end
    @test solve(
        prob, FixedStep(0.1); backend = Differentiable(; smooth = true),   # a non-accumulator aggregate is fine
        record = (r = Aggregate(Trace(:V), :mean),)
    ) isa Any
end
