@testsnippet Compaction begin
    using JLArrays

    using GPUArrays

    using Adapt: adapt

    # Compacted scatter (src/Compaction.jl): the opt-in device fast path that processes only ACTIVE
    # synapses (compactify spiking neurons → 2-level launch over active×maxdeg). It must deposit the
    # SAME set of contributions as the edge-parallel scatter. With exactly-representable weights the
    # ring accumulation is order-independent, so compacted == edge == the serial CPU reference
    # BIT-FOR-BIT. No GPU needed: JLArrays routes the device step through the compacted path, and
    # allowscalar(false) proves the `na` host read uses a bulk copy (not a scalar index).

    const ARCH = Dewdrop.CPU()

    _lif() = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)

    # run a problem under JLArrays with a given scatter mode (→ JLBackend → the device step)
    function _jl_run(prob, alg; scatter, kw...)
        ig = adapt(JLArray, Dewdrop.init(prob, alg; scatter = scatter, kw...))
        Dewdrop.solve!(ig)
        return Dewdrop.DewdropSolution(ig)
    end
end

@testitem "compacted scatter" setup = [Compaction] begin
    GPUArrays.allowscalar(false)

    @testset "compacted ≡ edge ≡ CPU reference (delta E/I + drive, exact weights)" begin
        N = 300
        ce = fixed_prob(ARCH, N, N, 0.1; weight = 0.5, delay = steps(5), seed = UInt64(1), sources = 1:(4N ÷ 5), allow_self = false)
        ci = fixed_prob(ARCH, N, N, 0.1; weight = -1.0, delay = steps(5), seed = UInt64(2), sources = (4N ÷ 5 + 1):N, allow_self = false)
        prob = DewdropNetwork(
            _lif(), N; input = 0.0, tspan = (0.0, 80.0), arch = ARCH,
            projections = (Projection(DeltaSynapse(), ce), Projection(DeltaSynapse(), ci)),
            drive = PoissonDrive(rate = 20.0, weight = 0.5, seed = UInt64(3))
        )
        ref = solve(prob, FixedStep(0.1); record = (spikes = Spikes(),), advise = false)
        comp = _jl_run(prob, FixedStep(0.1); scatter = :compacted, record = (spikes = Spikes(),))
        edge = _jl_run(prob, FixedStep(0.1); scatter = :edge, record = (spikes = Spikes(),))
        @test comp.spike_count isa JLArray || Array(comp.spike_count) == ref.spike_count
        @test Array(comp.spike_count) == ref.spike_count           # compacted == serial CPU
        @test Array(comp.spike_count) == Array(edge.spike_count)   # compacted == edge-parallel
        @test Array(comp.record.spikes.data) == ref.record.spikes.data

        # `scatter = :compacted` is HONOURED on a native CPU Array backend too (not a silent no-op):
        # the broadcast propagate routes through the same compaction seam (KA.CPU compaction kernels).
        cpu_comp = solve(prob, FixedStep(0.1); scatter = :compacted, advise = false)
        @test cpu_comp.spike_count == ref.spike_count
    end

    @testset "compacted ≡ CPU reference for COBA (exact weights)" begin
        N = 200
        mc = LIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 5.0)
        ce = fixed_prob(ARCH, N, N, 0.08; weight = 0.5, delay = steps(1), seed = UInt64(1), sources = 1:160)
        ci = fixed_prob(ARCH, N, N, 0.08; weight = 4.0, delay = steps(1), seed = UInt64(2), sources = 161:N)
        prob = DewdropNetwork(
            mc, N; input = 0.0, tspan = (0.0, 100.0), arch = ARCH,
            projections = (
                Projection(ConductanceSynapse(τ = 5.0, Erev = 0.0), ce),
                Projection(ConductanceSynapse(τ = 10.0, Erev = -80.0), ci),
            ),
            drive = PoissonDrive(rate = 6.0, weight = 0.1, seed = UInt64(7))
        )
        ref = solve(prob, FixedStep(0.1); v0 = -60.0, advise = false).spike_count
        comp = _jl_run(prob, FixedStep(0.1); scatter = :compacted, v0 = -60.0)
        @test Array(comp.spike_count) == ref
    end

    @testset "empty + single-edge connectivity compact cleanly" begin
        # zero spikes / zero edges must not crash the compactify or the 2-level launch
        N = 64
        prob = DewdropNetwork(
            _lif(), N; input = 0.0, tspan = (0.0, 30.0), arch = ARCH,
            projection = Projection(DeltaSynapse(), fixed_prob(ARCH, N, N, 0.1; weight = 0.5, delay = steps(2), seed = UInt64(4))),
            drive = PoissonDrive(rate = 5.0, weight = 0.5, seed = UInt64(9))
        )
        comp = _jl_run(prob, FixedStep(0.1); scatter = :compacted)
        ref = solve(prob, FixedStep(0.1); advise = false).spike_count
        @test Array(comp.spike_count) == ref
    end

    @testset "hubs: a step scatters by edge where the compacted launch would be larger" begin
        N, alg = 64, FixedStep(0.1)
        wire(edges) = Dewdrop.SparseCSR(ARCH, edges; npre = N, npost = N)
        star = wire([(1, j, 0.5, steps(2)) for j in 1:N])                                 # N edges, all from neuron 1
        ring = wire([(i, mod1(i + 1, N), 0.25, steps(3)) for i in 1:N])
        @test Dewdrop._compacts(star, 1) && !Dewdrop._compacts(star, 2)            # N threads for every spike
        @test Dewdrop._compacts(ring, N)
        net = DewdropNetwork(
            _lif(), N; input = [21.0 + (i % 2) * i / 8 for i in 1:N], tspan = (0.0, 100.0), arch = ARCH,
            projections = (Projection(DeltaSynapse(), star), Projection(DeltaSynapse(), ring))
        )
        ref = solve(net, alg; advise = false)
        @test maximum(ref.spike_count) > 1
        comp = _jl_run(net, alg; scatter = :compacted)
        @test Array(comp.spike_count) == ref.spike_count && Array(comp.state.state.V) == ref.state.state.V
        ig = adapt(JLArray, init(net, alg; batch = 2, scatter = :compacted))
        solve!(ig)
        @test all(==(ref.spike_count), eachcol(Array(ig.spike_count)))
    end

    @testset "scatter mode validation" begin
        prob = DewdropNetwork(_lif(), 8; input = 12.0, tspan = (0.0, 5.0), arch = ARCH)
        @test_throws ArgumentError Dewdrop.init(prob, FixedStep(0.1); scatter = :nonsense)
        @test solve(prob, FixedStep(0.1); scatter = :edge, advise = false) isa Dewdrop.DewdropSolution
    end

    @testset "scatter = :auto crossover resolution" begin
        # `_resolve_scatter` only reads each connectome's edge count + index eltype and the `arch` (for the
        # GPU check + L2 threshold), never device memory, so we build the networks on the host CPU and
        # pass the target arch to the resolver separately. A UnitRange `src` (O(1) memory) stands in for an
        # arbitrarily large connectome, and CPU construction keeps this runnable without a functional CUDA.
        fakeconn(ne) = Dewdrop.SparseCSR([1, 1], 1:ne, Float64[], Int[], 1:1, 1, 1, 1)
        prob(ne; plastic = nothing) = DewdropNetwork(
            _lif(), 1000; input = 0.0, tspan = (0.0, 1.0),
            arch = Dewdrop.CPU(), projection = Projection(DeltaSynapse(), fakeconn(ne); plasticity = plastic)
        )
        unconn() = DewdropNetwork(_lif(), 1000; input = 0.0, tspan = (0.0, 1.0), arch = Dewdrop.CPU())
        res(s, arch, p) = Dewdrop._resolve_scatter(s, arch, p.projections)
        L2 = Dewdrop._l2_cache_bytes(Dewdrop.GPU())
        small = 20_000                                        # ~0.16 MB index footprint → L2-resident
        large = (L2 ÷ 2) ÷ sizeof(Int) + 1_000_000            # comfortably past the L2/2 crossover
        # GPU: small → :edge (the no-sync edge launch wins), large → :compacted (the edge rescan spills L2)
        @test res(:auto, Dewdrop.GPU(), prob(small)) === :edge
        @test res(:auto, Dewdrop.GPU(), prob(large)) === :compacted
        # CPU never compacts (its scatter already walks only spiking rows); unconnected → :edge
        @test res(:auto, Dewdrop.CPU(), prob(large)) === :edge
        @test res(:auto, Dewdrop.GPU(), unconn()) === :edge
        # plastic projections must stay on :edge (compacted can't drive STDP potentiation)
        stdp = Dewdrop.STDP(; Aplus = 0.01, Aminus = 0.012, τplus = 20.0, τminus = 20.0)
        @test res(:auto, Dewdrop.GPU(), prob(large; plastic = stdp)) === :edge
        # the edge scatter of a batch visits every edge once per member, and the compacted scatter costs a launch
        # per projection, so a batch switches at 1e7 visits and 1e6 more per projection with edges
        conns(P; T = Int, maxdeg = 40) = Tuple(
            Projection(DeltaSynapse(), Dewdrop.SparseCSR(T[1, 1], T(1):T(small ÷ P), Float64[], Int[], T(1):T(small ÷ P), maxdeg, 1000, 1000))
                for _ in 1:P
        )
        batched(projections, members; arch = Dewdrop.GPU()) = Dewdrop._resolve_scatter(:auto, arch, projections, members)
        empty = Projection(DeltaSynapse(), Dewdrop._empty_csr(Dewdrop.CPU(), 1000))
        hub = conns(1; maxdeg = 201)                          # one neuron reaches more than 10 times the mean number of targets
        for (projections, members) in (
                (conns(1), 550), (conns(1; T = Int32), 550), (conns(5), 750), ((conns(1)..., empty), 550), ((conns(1)..., hub...), 550),
            )
            @test batched(projections, members) === :edge && batched(projections, members + 1) === :compacted
            @test batched(projections, 1000; arch = Dewdrop.CPU()) === :edge
        end
        @test batched(prob(small; plastic = stdp).projections, 1000) === :edge
        @test batched(conns(1; maxdeg = 200), 1000) === :compacted && batched(hub, 1000) === :edge
        # what `:auto` compacts in a single run, it compacts in a batch
        @test batched(prob(large).projections, 1) === batched(prob(large).projections, 2) === :compacted
        # an explicit mode always passes through unchanged
        @test res(:edge, Dewdrop.GPU(), prob(large)) === :edge
        @test res(:compacted, Dewdrop.GPU(), prob(small)) === :compacted
    end
end

@testitem "a batch without members steps with either scatter" tags = [:fast] setup = [Compaction] begin
    conn = fixed_prob(ARCH, 4, 4, 0.5; weight = 1.0, delay = steps(1), seed = 1)
    net = DewdropNetwork(_lif(), 4; input = 30.0, tspan = (0.0, 5.0), projection = Projection(DeltaSynapse(), conn))
    for scatter in (:edge, :compacted)
        @test size(solve(net, FixedStep(0.1); batch = 0, scatter, progress = false).state.state.V) == (4, 0)
    end
end
