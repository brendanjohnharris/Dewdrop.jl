@testsnippet BatchedParams begin
    # Generic per-member ("(N,B)") batched parameters: the shared-connectome ensemble extended so a
    # parameter may carry a per-member batch axis, resolved at the EXISTING `_resolve(m,i,b)` /
    # `_bsyn_one(s,i,b)` seams (no new kernels). Built model-agnostically. Cases:
    #   (a) a single-group `Heterogeneous` model runs in the (N,B) batch (per-neuron resolve under the batch axis);
    #   (b) `BatchedModel` wraps ANY base + per-member (B) or per-(neuron,member) (N×B) overrides;
    #   (c) synapse scalar params may be per-member (length B).

    _adex() = AdEx(;
        C = 281.0, gL = 30.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -60.0,
        Vpeak = -40.0, a = 4.0, b = 80.0, τw = 144.0, tref = 2.0
    )

    _net(model, N) = DewdropNetwork(model, N; input = 800.0, tspan = (0.0, 200.0))

    _run(model, N; kw...) = solve(_net(model, N), FixedStep(0.1); progress = false, kw...)
end

@testitem "batched per-member params" setup = [BatchedParams] begin
    @testset "(a) Heterogeneous model runs in the (N,B) batch ≡ standalone" begin
        N = 8
        # E/I adaptation pattern: first half adapt, second half do not.
        hm = Heterogeneous(_adex(); b = [i <= N ÷ 2 ? 80.0 : 0.0 for i in 1:N])
        s = _run(hm, N)
        @test sum(s.spike_count) > 0
        bs = _run(hm, N; batch = 4)
        @test all(bs.spike_count[:, b] == s.spike_count for b in 1:4)     # every column ≡ standalone (deterministic)
    end

    @testset "(b) BatchedModel over a Heterogeneous base + per-member (B) override ≡ standalone" begin
        N = 8; B = 3
        gL = [i <= N ÷ 2 ? 30.0 : 22.0 for i in 1:N]          # per-neuron base structure (E/I leak), shared across members
        hbase = Heterogeneous(_adex(); gL = gL)
        VT_mem = [-52.0, -49.0, -46.0]                        # threshold swept per member (length B)
        bm = Dewdrop.BatchedModel(hbase, (; VT = VT_mem))
        bs = _run(bm, N; batch = B)
        @test bs.spike_count[:, 1] != bs.spike_count[:, 3]    # the members really differ
        for m in 1:B
            s = _run(Heterogeneous(_adex(); gL = gL, VT = fill(VT_mem[m], N)), N)
            @test bs.spike_count[:, m] == s.spike_count       # column m ≡ the member-m standalone (per-neuron gL + per-member VT)
        end
    end

    @testset "(b) BatchedModel per-(neuron,member) N×B override ≡ standalone" begin
        N = 8; B = 3
        isE = [i <= N ÷ 2 for i in 1:N]
        b_mem = [0.0, 150.0, 300.0]                           # spike-adaptation increment swept per member
        bmat = [isE[i] ? b_mem[m] : 0.0 for i in 1:N, m in 1:B]   # N×B: E gets a per-member b, I stays 0 (for free)
        bm = Dewdrop.BatchedModel(_adex(), (; b = bmat))
        bs = _run(bm, N; batch = B)
        @test bs.spike_count[:, 1] != bs.spike_count[:, 3]
        for m in 1:B
            s = _run(Heterogeneous(_adex(); b = bmat[:, m]), N)
            @test bs.spike_count[:, m] == s.spike_count       # column m ≡ the member-m standalone (per-neuron-per-member b)
        end
    end

    @testset "(c) per-member synapse `a` (conductance scale) takes effect ≡ standalone" begin
        N = 8; B = 2
        lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
        mk(w) = (
            nb = network(; tspan = (0.0, 200.0));
            population!(nb, :E, lif, N; input = 0.25);
            project!(
                nb, :E => :E, FrozenDualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0);
                p = 0.6, weight = w, delay = steps(1), seed = UInt64(1), allow_self = false
            );
            build(nb)
        )
        s_rec = solve(mk(0.5), FixedStep(0.1); progress = false)       # excitatory recurrence on
        s_off = solve(mk(0.0), FixedStep(0.1); progress = false)       # recurrence off (zero weights, same structure)
        @test sum(s_rec.spike_count) > 0
        @test s_rec.spike_count != s_off.spike_count                    # the recurrent synapse matters
        a_base = Dewdrop._dualexp_a(1.0, 5.0)
        # ONE shared connectome (weight 0.5); member 1 gets the full conductance scale, member 2 gets a = 0.
        # a is linear in the deposited weight, so a = a_base ≡ weight 0.5 and a = 0 ≡ weight 0 (synapse off).
        bs = solve(
            mk(0.5), FixedStep(0.1); batch = B,
            syn_overrides = Dict(1 => (; a = [a_base, 0.0])), progress = false
        )
        @test bs.spike_count[:, 1] == s_rec.spike_count                 # a = a_base ≡ full recurrence
        @test bs.spike_count[:, 2] == s_off.spike_count                 # a = 0 ≡ recurrence off
    end

    @testset "(d) PoissonSource streaming drive runs in the (N,B) batch ≡ standalone" begin
        # a net sustained by streaming Poisson drives (a `PoissonSource` synapse); the batched
        # path must generate + scatter them per step into the (N,B) ring, SHARED across columns (same drive
        # realization), so each column reproduces the standalone solve. (Without it the batch is silent.)
        N = 8; B = 3
        lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
        nb = network(; tspan = (0.0, 200.0))
        population!(nb, :E, lif, N; input = 0.0)
        drive!(
            nb, :E, DeltaSynapse(); rate = 200.0, n_ext = 12, p = 0.5, weight = 2.0,
            delay = steps(1), seed = UInt64(7)
        )
        net = build(nb)
        s = solve(net, FixedStep(0.1); progress = false)               # standalone (the drive sustains it)
        @test sum(s.spike_count) > 0
        bs = solve(net, FixedStep(0.1); batch = B, progress = false)   # batched, shared drive
        @test all(bs.spike_count[:, b] == s.spike_count for b in 1:B)  # every column ≡ standalone
    end

    @testset "(e) `model_overrides` kwarg wraps the model ≡ per-member standalone" begin
        # the ergonomic entry point: pass the per-(neuron,member) field array directly to
        # `solve`, which wraps the network's model in a `BatchedModel` (no hand-built engine types).
        N = 8; B = 3
        isE = [i <= N ÷ 2 for i in 1:N]
        b_mem = [0.0, 150.0, 300.0]
        bmat = [isE[i] ? b_mem[m] : 0.0 for i in 1:N, m in 1:B]
        net = DewdropNetwork(_adex(), N; input = 800.0, tspan = (0.0, 200.0))
        bs = solve(net, FixedStep(0.1); batch = B, model_overrides = (; b = bmat), progress = false)
        for m in 1:B
            s = _run(Heterogeneous(_adex(); b = bmat[:, m]), N)
            @test bs.spike_count[:, m] == s.spike_count
        end
    end

    @testset "(f) batched :itot/:gtot recording ≡ scalar (materialised in-kernel)" begin
        # recording the E INPUT current (`itot`); the batched kernel must materialise itot/gtot
        # per (neuron, member) (like the scalar fused path) so each column's recorded trace equals the
        # standalone fused solve.
        N = 8; B = 3
        lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
        nb = network(; tspan = (0.0, 150.0))
        population!(nb, :E, lif, N; input = 0.3)
        project!(
            nb, :E => :E, FrozenDualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0);
            p = 0.5, weight = 0.4, delay = steps(1), seed = UInt64(2), allow_self = false
        )
        net = build(nb)
        rec = (it = Trace(:itot), gt = Trace(:gtot))
        s = solve(net, FixedStep(0.1); backend = Fused(), record = rec, progress = false)
        bs = solve(net, FixedStep(0.1); batch = B, record = rec, progress = false)
        @test maximum(abs, s.record.it.data) > 0                  # itot non-trivial (input + recurrence)
        @test all(bs.record.it.data[:, b, :] == s.record.it.data for b in 1:B)   # column ≡ scalar fused itot
        @test all(bs.record.gt.data[:, b, :] == s.record.gt.data for b in 1:B)   # and gtot
    end

    @testset "(g) generic PHYSICAL-parameter synapse sweeps (any synapse; mixed model/sweep eltype)" begin
        # A.2: batching a synapse PHYSICAL parameter is generic: pass τ / τr / τd / Erev directly and Dewdrop
        # derives each member's coefficients. Covers a CUBA τ sweep (which could not batch ANY parameter before)
        # and a Float32-model + Float64-sweep case (`_rebuild_syn` must convert to the field type; the WRCircuit path).
        mkn(T, syn) = DewdropNetwork(
            LIF(; τ = T(20.0), EL = T(-65.0), Vθ = T(-50.0), Vr = T(-65.0), R = T(1.0), tref = T(2.0)), 20;
            input = T(1.4), tspan = (0.0, 150.0),
            projections = (Projection(syn, fixed_prob(Dewdrop.CPU(), 20, 20, 0.2; weight = T(0.4), delay = steps(2), seed = UInt64(1), allow_self = false)),),
            drive = PoissonDrive(rate = 6.0, weight = T(0.4), seed = UInt64(3))
        )
        let B = 3, τ = [4.0, 6.0, 8.0]                                 # CUBA τ sweep (no per-member CUBA param before A.2)
            bs = solve(
                mkn(Float64, CurrentSynapse(; τ = τ[1])), FixedStep(0.1); batch = B, streams = fill(0, B),
                syn_overrides = Dict(1 => (; τ = τ)), progress = false
            )
            @test all(bs.spike_count[:, b] == solve(mkn(Float64, CurrentSynapse(; τ = τ[b])), FixedStep(0.1); progress = false).spike_count for b in 1:B)
        end
        let B = 3, τr = [0.6, 1.0, 1.4], τd = [4.0, 5.0, 6.0]          # Float32 model + Float64 sweep vectors
            f32(tr, td) = mkn(Float32, DualExpSynapse(; τr = Float32(tr), τd = Float32(td), Erev = 0.0f0))
            bs = solve(
                f32(τr[1], τd[1]), FixedStep(0.1); batch = B, streams = fill(0, B),
                syn_overrides = Dict(1 => (; τr = τr, τd = τd)), progress = false
            )
            @test all(bs.spike_count[:, b] == solve(f32(τr[b], τd[b]), FixedStep(0.1); progress = false).spike_count for b in 1:B)
        end
        for synapse in (τ -> CurrentSynapse(; τ), τ -> ConductanceSynapse(; τ, Erev = 0)), T in (Float16, Float32, Float64)
            lif = LIF(; map(T, (; τ = 20, EL = 0, Vθ = 20, Vr = 0, R = 1, tref = 2))...)      # the decay of `g` or `Isyn` alone
            net(τ) = DewdropNetwork(lif, 1; input = T(0), tspan = (0, 8), projection = Projection(synapse(τ), SparseCSR(Dewdrop.CPU(), [(1, 1, 1.0, 1)]; npre = 1, npost = 1)))
            function decay(τ; kw...)
                integ = init(net(τ), FixedStep(T(1)); kw...)
                acc = only(integ.syns[1].acc)
                fill!(acc, 3)
                return [(step!(integ); copy(vec(acc))) for _ in 1:8]
            end
            @test decay(5; batch = 2, syn_overrides = Dict(1 => (; τ = [5, 7]))) == vcat.(decay(5), decay(7))
        end
    end
end

# With no explicit v0 each cell must start at its OWN resolved resting potential. A `BatchedModel`
# delegated straight to its unswept base, so sweeping `EL` left every column starting at the base's.
@testitem "a swept EL sets each member's initial V" tags = [:fast] setup = [BatchedParams] begin
    ELs = [-70.0, -60.0, -50.0]
    B = length(ELs)
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -45.0, Vr = -60.0, R = 100.0, tref = 2.0)
    prob = DewdropNetwork(m, 5; input = 0.0, tspan = (0.0, 5.0))
    integ = init(prob, FixedStep(0.1); batch = B, model_overrides = (; EL = ELs))
    V = Array(integ.state.state.V)
    @test size(V) == (5, B)
    for b in 1:B
        @test all(==(ELs[b]), V[:, b])                  # column b rests at ITS EL
    end
    # an explicit v0 still overrides, uniformly
    integ2 = init(prob, FixedStep(0.1); batch = B, model_overrides = (; EL = ELs), v0 = -65.0)
    @test all(==(-65.0), Array(integ2.state.state.V))
end

# The kernels read the arrays unchecked, and an override under an unknown name would change nothing.
@testitem "the parameter arrays of a batch are checked by name and size" setup = [BatchedParams] begin
    N, B = 4, 3
    lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    conn = fixed_prob(Dewdrop.CPU(), N, N, 0.8; weight = 0.1, delay = steps(1), seed = UInt64(1), allow_self = true)
    mk(; model = lif, synapse = DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0)) =
        DewdropNetwork(model, N; input = 0.3, tspan = (0.0, 50.0), projection = Projection(synapse, conn))
    run(net; kw...) = solve(net, FixedStep(0.1); batch = B, progress = false, kw...)
    τ = [10.0, 20.0, 30.0]

    @test_throws ArgumentError run(mk(); model_overrides = (; Vth = [-50.0, -52.0, -54.0]))
    @test_throws "τ, EL, Vθ, Vr, R, tref" run(mk(); model_overrides = (; Vth = [-50.0, -52.0, -54.0]))
    for wrong in (τ[1:2], ones(N - 1, B), ones(B, N))
        @test_throws DimensionMismatch run(mk(); model_overrides = (; τ = wrong))
        @test_throws DimensionMismatch run(mk(; model = Dewdrop.BatchedModel(lif, (; τ = wrong))))
    end
    @test run(mk(); model_overrides = (; τ)).spike_count == run(mk(); model_overrides = (; τ = repeat(τ', N))).spike_count
    @test_throws ArgumentError run(mk(; model = Heterogeneous(lif; Vθ = fill(-50.0, N - 1))))
    @test_throws ArgumentError run(mk(; model = Heterogeneous(lif; Vθ = fill(-50.0, N - 1))); model_overrides = (; τ))

    for over in (Dict(2 => (; τd = τ)), Dict(1 => (; τd = τ), 0 => (; τd = τ)), (; E = (; τd = τ), I = (; τd = τ)))
        @test_throws ArgumentError run(mk(); syn_overrides = over)
    end
    for wrong in (τ[1:2], ones(N, B))
        @test_throws DimensionMismatch run(mk(); syn_overrides = Dict(1 => (; τd = wrong)))
    end
    for over in ([(; τd = τ)], ((; τd = τ),), (; E = (; τd = τ)), Dict(1 => (; τd = τ')))       # by position; a row
        @test run(mk(); syn_overrides = over).spike_count == run(mk(); syn_overrides = Dict(1 => (; τd = τ))).spike_count
    end
    @test run(mk(); model_overrides = (; τ = 10.0)).spike_count == run(mk(); model_overrides = (; τ = fill(10.0, B))).spike_count
end

@testitem "a sweep refuses equal rise and decay times" setup = [BatchedParams] begin
    lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    conn = fixed_prob(Dewdrop.CPU(), 4, 4, 0.8; weight = 0.1, delay = steps(1), seed = UInt64(1), allow_self = true)
    for Synapse in (DualExpSynapse, FrozenDualExpSynapse)
        net = DewdropNetwork(
            lif, 4; input = 0.3, tspan = (0.0, 50.0),
            projection = Projection(Synapse(; τr = 1.0, τd = 5.0, Erev = 0.0), conn)
        )
        run(over) = solve(net, FixedStep(0.1); batch = 3, syn_overrides = Dict(1 => over), record = (v = Trace(:V),), progress = false)
        @test all(isfinite, run((; τd = [4.0, 2.0, 5.0])).record.v.data)
        for over in ((; τd = [4.0, 1.0, 5.0]), (; τr = [1.0, 2.0, 3.0], τd = [4.0, 2.0, 5.0]))
            @test_throws ArgumentError run(over)
            @test_throws "for member 2" run(over)
        end
    end
end
