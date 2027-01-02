# Projections with the same synapse run as one. `_merged = true` keeps them apart, for comparison.
@testsnippet Merging begin
    using Dewdrop: MergedSyn, ObservedSyn
    const lif = LIF(; τ = 10.0, EL = 0.0, Vθ = 15.0, Vr = 0.0, R = 1.0, tref = 2.0)
    const n = 120
    wiring(j; w = 0.3) = fixed_prob(CPU(), n, n, 0.1; weight = (pre, post) -> w * (1 + 0.1sin(pre + 7post + j)), delay = 1.0 + mod(j, 5) / 10, seed = j)
    network_of(projections; model = lif) = DewdropNetwork(model, n; input = collect(range(13.0, 20.0; length = n)), tspan = (0.0, 100.0), projections)
    states(net; kw...) = count(s -> !(s isa Union{MergedSyn, ObservedSyn}), init(net, FixedStep(0.1); kw...).syns)
    run(net; kw...) = solve(net, FixedStep(0.1); progress = false, kw...)
end

@testitem "projections with one synapse run as one, with the same spikes" setup = [Merging] begin
    kinds = (
        CurrentSynapse(; τ = 2.0), DeltaSynapse(), ConductanceSynapse(; τ = 2.0, Erev = 60.0),
        DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 60.0), FrozenDualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 60.0),
    )
    record = (; V = Trace(:V))
    for kind in kinds
        net = network_of(Tuple(Projection(kind, wiring(j; w = 0.05)) for j in 1:6))
        own = run(net; record, _merged = true)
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

@testitem "what stays a projection of its own" setup = [Merging] begin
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
    single = fixed_prob(CPU(), n, n, 0.1; weight = 0.3f0, delay = 1.0, seed = 1)
    @test both(p(), Projection(syn, single)) == 2                      # weights of another number type
    # a model of your own may saturate
    struct Saturating <: Dewdrop.AbstractSynapseModel end
    @test !Dewdrop._can_merge(p(Saturating()))
    # one without connections needs no state, whatever its number types
    none = SparseCSR(CPU(), Tuple{Int, Int, Float32, Float32}[]; npre = n, npost = n)
    @test states(network_of((p(), p(), Projection(CurrentSynapse(; τ = 9.0), none)))) == 1
    @test all(iszero, run(network_of((p(), Projection(syn, none))); record = (; I = Trace(:Isyn; projection = 2))).record.I.data)
    # one that a sweep names
    net = network_of(ntuple(_ -> p(), 4))
    @test states(net; batch = 2, syn_overrides = Dict(3 => (; τ = [2.0, 4.0]))) == 2
end

@testitem "merged projections keep their numbers" setup = [Merging] begin
    syn = CurrentSynapse(; τ = 2.0)
    rule = STDP(; Aplus = 0.01, Aminus = 0.01, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 1.0)
    conns = [wiring(j; w = 0.1j) for j in 1:5]
    net = network_of(Tuple(Projection(syn, conns[j]; plasticity = j == 4 ? rule : nothing) for j in 1:5))
    plain = run(net; record = (; V = Trace(:V)))
    for j in 1:5, kw in ((; backend = Serial()), (; backend = Fused()))
        record = (; V = Trace(:V), I = Trace(:Isyn; projection = j), s = Aggregate(Trace(:Isyn; projection = j), sum))
        sol = run(net; record, kw...)
        own = run(net; record, _merged = true).record
        @test sol.record.I.data ≈ own.I.data && sol.record.s.data ≈ own.s.data
        @test sol.record.V.data == plain.record.V.data                  # recording does not change the run
    end
    integ = init(net, FixedStep(0.1))
    @test [s isa MergedSyn for s in integ.syns] == [true, true, true, false, true, false]
    @test length(integ.syns[4].weight) == length(conns[4].weight)
    @test net.projections[1].conn === conns[1] && length(net.projections) == 5      # the network is as it was given
    for name in (:acc, :weight, :conn)
        @test_throws r"no `\w+` of its own.*Trace" getproperty(integ.syns[2], name)
    end
    # the joined projection has no number
    for j in (0, 6)
        @test_throws r"projection" init(net, FixedStep(0.1); record = (; I = Trace(:Isyn; projection = j)))
    end
    three = network_of(net.projections[1:3])
    @test_throws r"projection" init(three, FixedStep(0.1); batch = 2, syn_overrides = Dict(4 => (; τ = [2.0, 4.0])))
    record = (; I = Trace(:Isyn; projection = 3))
    sweep = (; batch = 2, syn_overrides = Dict(3 => (; τ = [2.0, 4.0])), record)
    a, b = run(three; sweep...), run(three; sweep..., _merged = true)
    @test a.spike_count == b.spike_count && a.record.I.data ≈ b.record.I.data
    # by the number of the member in a batch
    nets = [three, network_of((Projection(syn, conns[1]), Projection(CurrentSynapse(; τ = 3.0), conns[2]), Projection(syn, conns[3])))]
    own = [run(x; record).record.I.data for x in nets]
    blocks = [solve(batch(nets), FixedStep(0.1); mode = :block, record = (; I = Trace(:Isyn; projection = 3, of))).raw.record.I.data for of in (:member1, :member2)]
    @test blocks ≈ own
    @test [r.record.I.data for r in solve(batch(nets), FixedStep(0.1); mode = :multirun, record).raw] ≈ own
end

@testitem "the joined connectome has every connection once" tags = [:fast] setup = [Merging] begin
    conns = [wiring(j) for j in 1:3]
    joined = Dewdrop._join_connectomes(CPU(), conns)
    edges(c) = collect(zip(c.src, c.post, c.weight, c.delay))
    @test sort(edges(joined)) == sort(reduce(vcat, edges.(conns)))
    @test issorted(joined.src) && joined.rowptr[end] == length(joined.post) + 1
    @test all(i -> all(==(i), joined.src[joined.rowptr[i]:(joined.rowptr[i + 1] - 1)]), 1:n)
    @test joined.maxdeg == maximum(diff(joined.rowptr))
    @test (joined.npre, joined.npost) == (n, n)
end

@testitem "training keeps projections apart" setup = [Merging] begin
    net = network_of(ntuple(j -> Projection(CurrentSynapse(; τ = 2.0), wiring(j; w = 0.05)), 4))
    @test states(net; backend = Differentiable()) == 4 && states(net; backend = Fused()) == 1
    @test run(net; backend = Differentiable()).spike_count == run(net).spike_count
end
