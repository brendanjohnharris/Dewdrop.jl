# Projections with the same synapse share its state. `_sharing = nothing` gives each its own, for comparison.
@testsnippet Sharing begin
    const lif = LIF(; τ = 10.0, EL = 0.0, Vθ = 15.0, Vr = 0.0, R = 1.0, tref = 2.0)
    const n = 120
    wiring(j; w = 0.3) = fixed_prob(CPU(), n, n, 0.1; weight = (pre, post) -> w * (1 + 0.1sin(pre + 7post + j)), delay = 1.0 + mod(j, 5) / 10, seed = j)
    network_of(projections; model = lif) = DewdropNetwork(model, n; input = collect(range(13.0, 20.0; length = n)), tspan = (0.0, 100.0), projections)
    # the synaptic states that act on the neurons
    acting(s) = s isa Dewdrop.SharedSyn ? s.lead !== nothing : true
    states(net; kw...) = count(acting, init(net, FixedStep(0.1); kw...).syns)
    run(net; kw...) = solve(net, FixedStep(0.1); progress = false, kw...)
end

@testitem "projections with one synapse share its state, with the same spikes" setup = [Sharing] begin
    kinds = (
        CurrentSynapse(; τ = 2.0), DeltaSynapse(), ConductanceSynapse(; τ = 2.0, Erev = 60.0),
        DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 60.0), FrozenDualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 60.0),
    )
    record = (; V = Trace(:V))
    for kind in kinds
        net = network_of(Tuple(Projection(kind, wiring(j; w = 0.05)) for j in 1:6))
        own = run(net; record, _sharing = nothing)
        @test sum(own.spike_count) > 0 && own.spike_count != run(network_of(())).spike_count
        for kw in ((; backend = Serial()), (; backend = Fused()), (; scatter = :compacted))
            @test states(net; kw...) == 1
            sol = run(net; record, kw...)
            @test sol.spike_count == own.spike_count
            @test maximum(abs, sol.record.V.data .- own.record.V.data) < 1.0e-9
        end
        @test states(net; batch = 2) == 1
        @test run(net; batch = 2).spike_count == [own.spike_count own.spike_count]
    end
    # in every mode of a batch, also where the members differ in their synapses
    nets = [network_of(Tuple(Projection(CurrentSynapse(; τ), wiring(j)) for (j, τ) in pairs(τs))) for τs in ((2.0, 2.0, 2.0, 3.0), (2.0, 3.0, 3.0, 3.0))]
    for mode in (:multirun, :block)
        @test solve(batch(nets), FixedStep(0.1); mode).spike_counts == [run(net).spike_count for net in nets]
    end
end

@testitem "what stays a projection of its own" setup = [Sharing] begin
    syn = CurrentSynapse(; τ = 2.0)
    both(a, b) = states(network_of((a, b)))
    p(synapse = syn; kw...) = Projection(synapse, wiring(1); kw...)
    @test both(p(), p()) == 1
    @test both(p(), p(CurrentSynapse(; τ = 2.5))) == 2
    @test both(p(ConductanceSynapse(; τ = 2.0, Erev = 0.0)), p(ConductanceSynapse(; τ = 2.0, Erev = -80.0))) == 2
    for plasticity in (STDP(; Aplus = 0.01, Aminus = 0.01, τplus = 20.0, τminus = 20.0), STD())
        @test both(p(; plasticity), p(; plasticity)) == 2
    end
    source = PoissonSource(syn, SparseCSR(CPU(), [(1, 1, 0.5, 1.0)]; npre = 1, npost = n); rate = 10.0)
    @test states(network_of((source, source))) == 2
    single, whole = (fixed_prob(CPU(), n, n, 0.1; weight = w, delay = d, seed = 1) for (w, d) in ((0.3f0, steps(2)), (1, 1.0)))
    @test both(p(), Projection(syn, single)) == 1                      # number types of connections do not matter,
    @test both(p(), Projection(syn, whole)) == 2                       # but the ring of integers has another scale
    # a model of your own may saturate
    struct Saturating <: Dewdrop.AbstractSynapseModel end
    @test !Dewdrop._can_share(p(Saturating()))
    # one without connections needs no state, whatever its number types
    none = SparseCSR(CPU(), Tuple{Int, Int, Float32, Float32}[]; npre = n, npost = n)
    @test states(network_of((p(), p(), Projection(CurrentSynapse(; τ = 9.0), none)))) == 1
    @test all(iszero, run(network_of((p(), Projection(syn, none))); record = (; I = Trace(:Isyn; projection = 2))).record.I.data)
    # one that a sweep names
    net = network_of(ntuple(_ -> p(), 4))
    @test states(net; batch = 2, syn_overrides = Dict(3 => (; τ = [2.0, 4.0]))) == 2
end

@testitem "projections that share a state keep their numbers" setup = [Sharing] begin
    syn = CurrentSynapse(; τ = 2.0)
    rule = STDP(; Aplus = 0.01, Aminus = 0.01, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 1.0)
    conns = [wiring(j; w = 0.1j) for j in 1:5]
    net = network_of(Tuple(Projection(syn, conns[j]; plasticity = j == 4 ? rule : nothing) for j in 1:5))
    plain = run(net; record = (; V = Trace(:V)))
    for j in 1:5, kw in ((; backend = Serial()), (; backend = Fused()))
        record = (; V = Trace(:V), I = Trace(:Isyn; projection = j), s = Aggregate(Trace(:Isyn; projection = j), sum))
        sol = run(net; record, kw...)
        own = run(net; record, _sharing = nothing).record
        @test sol.record.I.data ≈ own.I.data && sol.record.s.data ≈ own.s.data
        @test sol.record.V.data == plain.record.V.data                  # recording does not change the run
    end
    integ = init(net, FixedStep(0.1))
    @test length(integ.syns) == 5 && map(acting, integ.syns) == (true, false, false, true, false)
    @test length(integ.syns[4].weight) == length(conns[4].weight)
    @test all(j -> integ.syns[j].conn.weight === conns[j].weight, (1, 2, 3, 5))      # no copies
    # the current of the group does not pass for one of its projections
    for j in (1, 2, 5), name in (:acc, :model, :coeffs)
        @test_throws r"no `\w+` of its own.*Trace" getproperty(integ.syns[j], name)
    end
    for j in (0, 6)
        @test_throws r"projection" init(net, FixedStep(0.1); record = (; I = Trace(:Isyn; projection = j)))
    end
    three = network_of(net.projections[1:3])
    @test_throws r"projection" init(three, FixedStep(0.1); batch = 2, syn_overrides = Dict(4 => (; τ = [2.0, 4.0])))
    record = (; I = Trace(:Isyn; projection = 3))
    sweep = (; batch = 2, syn_overrides = Dict(3 => (; τ = [2.0, 4.0])), record)
    a, b = run(three; sweep...), run(three; sweep..., _sharing = nothing)
    @test a.spike_count == b.spike_count && a.record.I.data ≈ b.record.I.data
    # by the number of the member in a batch
    nets = [three, network_of((Projection(syn, conns[1]), Projection(CurrentSynapse(; τ = 3.0), conns[2]), Projection(syn, conns[3])))]
    own = [run(x; record).record.I.data for x in nets]
    blocks = [solve(batch(nets), FixedStep(0.1); mode = :block, record = (; I = Trace(:Isyn; projection = 3, of))).raw.record.I.data for of in (:member1, :member2)]
    @test blocks ≈ own
    @test [r.record.I.data for r in solve(batch(nets), FixedStep(0.1); mode = :multirun, record).raw] ≈ own
end

@testitem "training keeps projections apart" setup = [Sharing] begin
    net = network_of(ntuple(j -> Projection(CurrentSynapse(; τ = 2.0), wiring(j; w = 0.05)), 4))
    @test states(net; backend = Differentiable()) == 4 && states(net; backend = Fused()) == 1
    @test run(net; backend = Differentiable()).spike_count == run(net).spike_count
end

# One input at step 2 through each projection, onto a neuron whose threshold a single rounding can decide.
@testsnippet OnThreshold begin
    alg = FixedStep(1.0)
    slow = LIF(10.0, 0.0, 15.0, 0.0, 1.0, 2.0)
    sharp = LIF(0.01f0, 0.0f0, 15.0f0, 0.0f0, 1.0f0, 2.0f0)
    edge(w, τ = 2.0; delay = steps(1), from = 1, copies = 1, index_type = Int) =
        Projection(CurrentSynapse(; τ), SparseCSR(CPU(), fill((from, 3 - from, w, delay), copies); npre = 2, npost = 2, index_type))
    pair(ps...; model = slow, steps = 2) = DewdropNetwork(model, 2; input = [200.0, 0.0], tspan = (0.0, Float64(steps)), projections = ps)
    total = (; I = Trace(:itot))
    first_too = (; total..., s = Trace(:Isyn; projection = 1))
    arrives(sol) = sol.record.I.data[2, 2]
end

@testitem "weights that change after `init` count at once" setup = [OnThreshold] begin
    a = edge(2.0)
    integ = init(pair(a, edge(3.0); steps = 5), alg; record = first_too)
    a.conn.weight[1] = 4.0
    step!(integ, steps(2))
    a.conn.weight[1] = 0.0                                              # of no effect until neuron 1 fires again
    sol = solve!(integ)
    @test arrives(sol) == 4 + 3 && sol.record.s.data[2, 2] ≈ 4exp(-1 / 2)      # recorded at the end of the step
    @test sol.record.I.data[2, 5] ≈ 7exp(-3 / 2) + 3
    own = init(pair(a, edge(3.0); steps = 5), alg; record = first_too, _sharing = nothing)
    a.conn.weight[1] = 4.0
    step!(own, steps(2))
    a.conn.weight[1] = 0.0
    @test sol.record.I.data ≈ solve!(own).record.I.data
end

@testitem "a shared ring holds every weight as a ring of its own does" setup = [OnThreshold] begin
    for (ps, sum) in (
            ((edge(2^32), edge(2^32)), 2.0^33),                          # integers, whose ring would overflow
            ((edge(1.4), edge(2.0^51; from = 2)), 1.4),                  # a connection that never acts, but would set the scale
            ((edge(1.0; index_type = BigInt), edge(1.0; index_type = BigInt)), 2.0),
            ((edge(1.0; copies = 70, index_type = Int8), edge(1.0; copies = 70, index_type = Int8)), 140.0),
        )
        @test arrives(solve(pair(ps...), alg; record = total)) == sum
    end
    # more projections than one ring has room for
    (; first, scale) = Dewdrop._sharing(ntuple(_ -> edge(2.0), 1200), 2)
    for lead in unique(first)
        @test count(==(lead), first) * 2.0 * scale[lead] < typemax(Dewdrop.FPCount)
    end
end

@testitem "a member shares its synapses alike in every mode" setup = [OnThreshold] begin
    both(net) = batch([net, net])
    for delay in (1.0, steps(1)), τs in ((3.0, 2.0, 2.0), (2.0, 3.0, 2.0), (2.0, 3.0, 4.0), (2.0, 2.0, 2.0))
        net = pair(edge(0.2f0, τs[1]), edge(0.4f0, τs[2]), edge(14.4f0, τs[3]; delay); model = sharp)
        for backend in (Fused(), Differentiable())
            own = solve(net, alg; backend, record = total)
            for record in (total, first_too)
                @test solve(net, alg; backend, record).spike_count == own.spike_count
                for mode in (:block, :multirun)
                    bs = solve(both(net), alg; mode, backend, record)
                    @test bs[1] == bs[2] == own.spike_count
                end
            end
        end
        own = solve(net, alg).spike_count
        for mode in (:shared, :fused)
            @test solve(both(net), alg; mode)[1] == own
        end
        @test solve(net, alg; batch = 2, syn_overrides = Dict(1 => (;))).spike_count == [own own]      # no override at all
    end
end

@testitem "one monitor records a projection of all members" setup = [OnThreshold] begin
    a = edge(1.0; copies = 70, index_type = Int8)
    record = (; s = Trace(:Isyn; projection = 1), sum = Aggregate(Trace(:Isyn; projection = 1), sum))
    # it shares its synapse in the first member alone
    for other in (edge(1.0; index_type = Int8), edge(1.0, 3.0))
        own = solve(pair(a, other), alg; record).record.s.data[2, 2]
        got = solve(batch([pair(a, a), pair(a, other)]), alg; mode = :block, record).raw.record
        @test got.s.data[[2, 4], 2] ≈ [own, own] && got.sum.data[:, 2] ≈ [own, own]
    end
    member(τ) = pair(edge(1.0), edge(3.0, 3.0), edge(2.0, τ))
    got = solve(batch([member(2.0), member(4.0)]), alg; mode = :block, record = (; s = Trace(:Isyn; projection = 2))).raw.record.s
    @test got.monitor.projection == 2 && got.data[2, 2] ≈ solve(member(2.0), alg; record = (; s = Trace(:Isyn; projection = 2))).record.s.data[2, 2]
    probed = solve(pair(edge(2.0), edge(3.0), edge(7.0, 4.0)), alg; record = (; last = Probe(g -> g.syns[end].acc.Isyn; n = 2), third = Trace(:Isyn; projection = 3)))
    @test probed.record.last.data == probed.record.third.data
end

@testitem "a delay of no step is refused" tags = [:fast] setup = [OnThreshold] begin
    for others in ((), (edge(1.0; delay = steps(3)),))
        bad = edge(1.0)
        bad.conn.delay .= 0
        @test_throws r"delay of 0 steps.*steps\(1\)" init(pair(bad, others...), alg)
    end
    @test arrives(solve(pair(edge(1.0; delay = 0.0)), alg; record = total)) > 0        # 0 ms is the next step
end

@testitem "a network takes no more memory for projections that share a synapse" setup = [Sharing] begin
    net = network_of(ntuple(j -> Projection(CurrentSynapse(; τ = 2.0), wiring(j)), 8))
    shared, own = init(net, FixedStep(0.1)), init(net, FixedStep(0.1); _sharing = nothing)
    @test Base.summarysize((net, shared)) < Base.summarysize((net, own))
    # the neurons that it looks at for spikes are those with connections
    some = SparseCSR(CPU(), [(5, 1, 1.0, 1.0), (9, 2, 1.0, 1.0), (7, 3, 1.0, 1.0)]; npre = n, npost = n)
    @test Dewdrop._source_rows(some) == 5:9 && Dewdrop._source_rows(wiring(1)) == findfirst(>(0), diff(wiring(1).rowptr)):findlast(>(0), diff(wiring(1).rowptr))
    step!(shared); step!(shared)
    @test (@allocated step!(shared)) == 0
end

@testitem "moved to a device, projections still share one ring" setup = [Sharing] begin
    using Adapt, GPUArrays, JLArrays
    GPUArrays.allowscalar(false)
    net = network_of(ntuple(j -> Projection(CurrentSynapse(; τ = 2.0), wiring(j; w = 0.1)), 4))
    record = (; I = Trace(:Isyn; projection = 2))
    for batch in ((;), (; batch = 2)), scatter in (:edge, :compacted)
        integ = adapt(JLArray, init(net, FixedStep(0.1); record, scatter, batch...))
        @test integ.syns[1].buf.slots isa JLArray && all(s -> s.buf === integ.syns[1].lead.buf, integ.syns)
        sol, own = solve!(integ), run(net; record, batch...)
        @test Array(sol.spike_count) == own.spike_count && sol.record.I.data ≈ own.record.I.data
    end
end

@testitem "Turbo runs projections that share a synapse" setup = [Sharing] begin
    using LoopVectorization
    for synapse in (CurrentSynapse(; τ = 2.0), ConductanceSynapse(; τ = 5.0, Erev = 0.0))
        net = network_of(ntuple(j -> Projection(synapse, wiring(j; w = 0.02)), 4))
        @test states(net; backend = Turbo()) == 1
        fused, turbo = run(net; backend = Fused()), run(net; backend = Turbo())
        @test sum(fused.spike_count) > 0 && turbo.spike_count == fused.spike_count && turbo.state.state.V ≈ fused.state.state.V
    end
end
