@testsnippet CalculatedRows begin
    const D = Dewdrop
    lif(T = Float32) = LIF(; τ = T(10), EL = T(0), Vθ = T(15), Vr = T(5), R = T(1), tref = T(1))
    syn() = CurrentSynapse(; τ = 3.0f0)
    function wired(wrap; T = Float32, arch = CPU(), n = 64)
        nb = network(lif(T), n, 0; tspan = (0, 50), arch)
        if wrap !== nothing
            project!(
                nb, :E, syn(), wrap(FixedProbability(0.4)); weight = let w = one(T)
                    i -> oftype(w, 0.8 + 0.01i)
                end, delay = (i, j) -> 0.1 * (1 + mod(i + j, 15)), seed = 1
            )
        end
        return build(nb; input = collect(T, range(15, 40; length = n)))
    end
    start(net; kw...) = init(net, FixedStep(0.1); v0 = (0, 15), progress = false, kw...)
    struct Square <: D.AbstractConnectivity
        side::Int
    end
    D.npre(c::Square) = c.side^2
    D.npost(c::Square) = D.npre(c)
    @inline function D.for_each_post(f::F, c::Square, pre) where {F}
        y, x = divrem(pre - 1, c.side)
        for (i, j) in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            f(1 + mod(i, c.side) + c.side * mod(j, c.side), 2.0f0, 1)
        end
        return nothing
    end
end

@testitem "calculated rows reproduce stored arrivals and every spike" setup = [CalculatedRows] begin
    function compare(a, b, offline)
        x, y = only(a.syns), only(b.syns)
        @test D.nedges(x.conn) == D.nedges(y.conn)
        @test x.buf.scale === y.buf.scale
        @test x.buf.L == y.buf.L
        for i in 1:500
            step!(a)
            @inferred step!(b)
            step!(offline)
            @test a.spiked == b.spiked && isequal(a.state.state.V, b.state.state.V) && x.buf.slots == y.buf.slots
        end
        @test !allequal(b.spike_count)
        @test b.spike_count != offline.spike_count
        @test @allocated(step!(b)) == 0
    end
    for (T, backend) in ((Float32, Fused()), (Float64, Serial()))
        run(w) = start(wired(w; T); backend)
        compare(run(identity), run(Calculated), run(nothing))
    end
end

@testitem "a lattice needs only sizes and a row visitor" setup = [CalculatedRows] begin
    p = Projection(syn(), Square(8))
    g = init(DewdropNetwork(lif(), 64; tspan = (0, 2), input = 0, projection = p), FixedStep(0.1); v0 = [i == 1 ? 20.0f0 : 0.0f0 for i in 1:64])
    @inferred step!(g)
    @test findall(!iszero, only(g.syns).buf.slots[:, 2]) == [2, 8, 9, 57]
    @test D.nedges(only(g.syns).conn) == 256
    fill!(g.state.state.V, 20)
    fill!(g.state.state.refrac, 0)
    @test @allocated(step!(g)) == 0
    @test all(g.spiked)
end

@testsnippet RowDevice begin
    using JLArrays, GPUArrays
    struct Device <: D.AbstractArchitecture end
    D.array_type(::Device) = JLArray
    GPUArrays.allowscalar(false)
end

@testitem "device scans carry gaps across windows and skip absent self connections" setup = [CalculatedRows, RowDevice] begin
    a, b = map(w -> start(wired(w; arch = Device(), n = 384)), (identity, Calculated))
    x, y = only(a.syns), only(b.syns)
    @test x.buf.scale == y.buf.scale
    @test D.nedges(x.conn) == D.nedges(y.conn)
    for i in 1:15
        step!(a)
        step!(b)
        @test Array(a.spiked) == Array(b.spiked)
        @test Array(x.buf.slots) == Array(y.buf.slots)
    end
    @test sum(Array(b.spike_count)) > 0
    net = DewdropNetwork(lif(), 64; arch = Device(), tspan = (0, 2), input = 0, projection = Projection(syn(), Square(8)))
    g = init(net, FixedStep(0.1); v0 = fill(20.0f0, 64))
    step!(g)
    @test all(==(8.0f0), D.slotvalues(only(g.syns).buf)[:, 2])
end

@testitem "distance candidates, units and scale boundaries agree with stored rows" setup = [CalculatedRows, RowDevice] begin
    using Unitful
    function placed(wrap)
        nb = network(; arch = Device(), tspan = (0, 5))
        population!(nb, :cells, lif(), 144; positions = line_positions(144; spacing = 2u"μm"))
        connect = DistanceKernel(box_kernel(48u"μm"; p = 0.5); period = (288u"μm",))
        project!(nb, :cells, syn(), wrap(connect); weight = by_distance(d -> (d + 1) * 0.01u"pA"), delay = by_distance(d -> (d + 1) * 10u"μs"), seed = 8)
        return init(build(nb), FixedStep(0.1); v0 = fill(20.0f0, 144))
    end
    a, b = placed(identity), placed(Calculated)
    step!(a)
    step!(b)
    x, y = only(a.syns), only(b.syns)
    @test D.nedges(x.conn) == D.nedges(y.conn) > 0
    @test x.buf.scale == y.buf.scale
    @test Array(x.buf.slots) == Array(y.buf.slots)
    # A change of order can halve the scale and lose all 64 small arrivals.
    struct Boundary <: D.AbstractConnectivity end
    D.npre(::Boundary) = 65
    D.npost(::Boundary) = 1
    D.for_each_post(f, ::Boundary, i) = f(1, i == 1 ? 1.0 : 2.0^-53, 1)
    expected = D.fixedpoint_scale(ones(Int, 65), [1.0;fill(2.0^-53, 64)], 1)
    @test D._prepare(Device(), Boundary(), 0.1).fit.scale == expected
    # Force the opposite summation order even on a serial device.
    a = D._incoming(Device(), Boundary())
    D._measure!(Device(), a, Boundary())
    reverse_peak = 1 + 64 * 2.0^-53
    fill!(a.total, reverse_peak)
    @test D._scale_from_peak(reverse_peak) != expected
    @test D._scale_from_peak(D._peak(a, Boundary(), Device(), 65, 2.0^-53)) == expected
end

@testitem "stored and calculated projections share one ring and keep their recorded currents" setup = [CalculatedRows, RowDevice] begin
    function mixed(arch, wrap)
        nb = network(lif(), 40, 24; arch, tspan = (0, 10))
        for (i, src) in enumerate((:I, :E, :all, :E))
            rule = FixedProbability(i / 10)
            project!(nb, src, syn(), iseven(i) ? wrap(rule) : rule; weight = i == 1 ? -0.3f0 : 0.5f0, delay = 0.1i, seed = i)
        end
        return build(nb; input = 32)
    end
    let arch = Device()
        a, b = map((identity, Calculated)) do wrap
            start(mixed(arch, wrap); record = (; I = Trace(:Isyn; projection = 2)))
        end
        for g in (a, b)
            @test length(g.syns) == 4
            @test all(s -> s isa D.SharedSyn && s.buf === first(g.syns).buf, g.syns)
        end
        x, y = first(a.syns), first(b.syns)
        @test x.buf.scale === y.buf.scale && x.buf.L == y.buf.L
        @test map(s -> D.nedges(s.conn), a.syns) == map(s -> D.nedges(s.conn), b.syns)
        for i in 1:60
            step!(a)
            step!(b)
            @test Array(a.spiked) == Array(b.spiked)
            @test Array(x.buf.slots) == Array(y.buf.slots)
        end
        @test sum(Array(b.spike_count)) > 0
        @test solve!(a).record.I.data == solve!(b).record.I.data
    end
end

@testitem "threading over calculated rows or members leaves the same counts" setup = [CalculatedRows, Scatter] begin
    if Threads.nthreads() > 1
        n = 64 * ceil(Int, sqrt(Threads.nthreads()))
        (; buf, conn) = only(start(wired(Calculated; n)).syns)
        D._scatter!(buf, conn, trues(n), 0, false; sync = false)
        expected = copy(buf.slots)
        fill!(buf.slots, 0)
        spikes = _WatchedSpikes(Vector{Task}(undef, n))
        D._scatter!(buf, conn, spikes, 0, true; sync = false)
        @test first(spikes.readers) !== last(spikes.readers)
        @test buf.slots == expected
        batch = D.BatchedRing(CPU(), Float32, n, 3, buf.L - 1; scale = buf.scale)
        D.batched_scatter!(batch, conn, trues(n, 3), 0)
        @test all(==(expected), eachslice(batch.slots; dims = 2))
    end
end

@testitem "members and virtual sources keep their own spike lists" setup = [CalculatedRows, RowDevice] begin
    function driven(wrap, arch)
        nb = network(lif(), 32, 16; tspan = (0, 4), arch)
        project!(nb, :I, syn(), wrap(FixedProbability(0.6)); weight = -2.0f0, delay = 0.1, seed = 1)
        spikes = [mod(i + j, 5) == 0 for i in 1:87, j in 1:40]
        drive!(nb, :E, syn(), wrap(FixedProbability(0.5)); spikes, weight = 3.0f0, delay = 0.2, seed = 2)
        return build(nb; input = 30)
    end
    let arch = Device()
        a, b = map(w -> start(driven(w, arch); batch = 2, scatter = :compacted), (identity, Calculated))
        for i in 1:40
            step!(a)
            step!(b)
            @test Array(a.spiked) == Array(b.spiked)
        end
        @test !allequal(Array(b.spike_count))
    end
end


@testitem "calculated networks survive copying, conversion and device transfer" setup = [CalculatedRows, RowDevice] begin
    using Adapt: adapt
    a, c = map(w -> convertfloat(Float32, deepcopy(wired(w; T = Float64))), (identity, Calculated))
    @test occursin("calculated", repr("text/plain", c))
    @test occursin("calculated", repr(only(c.projections)))
    function arrivals(net)
        conn = D._resolve_delays(only(net.projections).conn, 0.1f0)
        edges = Tuple[]
        for i in 1:net.n
            D.for_each_post(conn, i) do j, w, d
                push!(edges, (i, j, w, d))
            end
        end
        return edges
    end
    @test arrivals(c) == arrivals(a)
    @test all(e -> e[3] isa Float32, arrivals(c))
    @test arrivals(convertfloat(Float64, c)) == arrivals(convertfloat(Float64, a))
    reuse = network(lif(), 64, 0; tspan = (0, 1))
    project!(reuse, :E, syn(), only(c.projections).conn)
    @test arrivals(build(reuse)) == arrivals(a)
    nb = network(lif(), 32, 32; tspan = (0, 1))
    weights = collect(Float32, 1:64)
    project!(
        nb, :E => :I, syn(), Calculated(FixedProbability(0.5)); weight = let w = weights
            i -> w[i]
        end, delay = 1, seed = 1
    )
    p = only(build(nb).projections)
    net = DewdropNetwork(lif(), 64; input = 32, tspan = (0, 1), projection = p, subpops = (E = 1:32, I = 33:64))
    @test occursin("E → I", repr("text/plain", net))
    host = init(net, FixedStep(0.1); v0 = fill(20.0f0, 64))
    moved = adapt(JLArray, host)
    @test only(moved.syns).conn.conn.weight.w isa JLArray
    step!(host)
    step!(moved)
    @test only(host.syns).buf.slots == Array(only(moved.syns).buf.slots)
end

@testitem "invalid rows and operations that need stored edges fail before a step" setup = [CalculatedRows, RowDevice] begin
    @test_throws "by target" Calculated(FixedIndegree(8))
    @test_throws "globally" Calculated(DistanceFixedCount(box_kernel(2), 4))
    nb = network(lif(), 32, 0; tspan = (0, 1))
    project!(nb, :E, syn(), Calculated(FixedProbability(0.5)); weight = 1.0, delay = 1, seed = 1, index_type = Int32)
    @test_throws "index_type" build(nb)
    nb = network(lif(), 32, 0; tspan = (0, 1))
    drive!(nb, :E, syn(), Calculated(FixedProbability(0.5)); rate = 10, n_ext = 5, index_type = Int32)
    @test_throws "index_type" build(nb)
    net = wired(Calculated)
    conn = only(net.projections).conn
    @test_throws "stored" correlate_weights!(conn, 1; seed = 1)
    @test_throws "stored" start(net; backend = Differentiable())
    @test_throws "multirun" solve(batch([net, net]), FixedStep(0.1); mode = :block)
    std = STD(; U = 0.2, τD = 100)
    stdp = STDP(; Aplus = 0.1, Aminus = 0.1, τplus = 20, τminus = 20)
    for rule in (std, stdp)
        @test_throws "stored" Projection(syn(), conn; plasticity = rule)
    end
    nb = network(lif(), 32, 32; tspan = (0, 1))
    project!(nb, :E, syn(), Square(8); adjust = identity)
    @test_throws "stored" build(nb)
    nb = network(lif(), 32, 32; tspan = (0, 1))
    project!(nb, :E, syn(), Square(8))
    @test_throws ArgumentError start(build(nb))
    struct BadRow <: D.AbstractConnectivity
        post::Int
        weight::Float64
        delay::Int
    end
    D.npre(::BadRow) = 1
    D.npost(::BadRow) = 1
    D.for_each_post(f, c::BadRow, i) = f(c.post, c.weight, c.delay)
    for c in (BadRow(0, 1, 1), BadRow(2, 1, 1), BadRow(1, Inf, 1), BadRow(1, 1, 0))
        @test_throws ArgumentError D._prepare(CPU(), c, 0.1)
    end
    mutable struct MutableRow <: D.AbstractConnectivity
        post::Int
    end
    D.npre(::MutableRow) = 1
    D.npost(::MutableRow) = 1
    D.for_each_post(f, c::MutableRow, i) = f(c.post, 1.0, 1)
    @test_throws "isbits" D._prepare(Device(), MutableRow(1), 0.1)
end

@testitem "calculated neighbors within a cutoff agree with stored ones" setup = [CalculatedRows, RowDevice] begin
    # few candidates for a source take a thread for each spike, and many take a workgroup
    function near(wrap, arch, kernel; side = 24)
        nb = network(; arch, tspan = (0, 20))
        population!(nb, :E, lif(), side^2; positions = grid_positions(side, side))
        population!(nb, :I, lif(), 100; positions = random_positions(100, (side, side); seed = 2))
        rule = DistanceKernel(kernel; period = (side, side))
        project!(nb, :E => :all, syn(), wrap(rule); weight = by_distance(d -> 2.0f0 / (1 + Float32(d))), delay = by_distance(d -> 0.1 + 0.1d), seed = 4)
        return start(build(nb; input = collect(Float32, range(15, 40; length = side^2 + 100))))
    end
    for (kernel, few) in ((box_kernel(1.0), true), (Cutoff(gaussian_kernel(3.0), 6.0), false), (box_kernel(1.0e6; p = 0.3), false)), arch in (CPU(), Device())
        a, b = near(identity, arch, kernel), near(Calculated, arch, kernel)
        draw = only(b.syns).conn.conn.draw
        @test draw.near isa D._Cells && D._few(draw) == few
        @test D.nedges(only(a.syns).conn) == D.nedges(only(b.syns).conn) > 1000
        for _ in 1:60
            step!(a)
            step!(b)
        end
        @test sum(Array(a.spike_count)) > 200 && Array(a.spike_count) == Array(b.spike_count)
        @test Array(a.state.state.V) == Array(b.state.state.V)
        @test Array(only(a.syns).buf.slots) == Array(only(b.syns).buf.slots)
        row = only(b.syns).conn.conn
        visit(c) = @allocated D.for_each_post((post, weight, delay) -> nothing, c, 7)
        arch isa CPU && visit(row) ≥ 0 && @test visit(row) == 0
    end
end
