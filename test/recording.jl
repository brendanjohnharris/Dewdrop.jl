@testsnippet Recording begin
    using Statistics

    using Adapt

    using JLArrays

    using GPUArrays
end

# The monitor (recording) framework. `record = (name = spec, ...)` materialises a
# NamedTuple of monitors that stage into arch-resident window buffers flushed to host stores;
# `sol.record.<name>` holds the result. Specs: Trace (any state/synaptic/accumulator var),
# Spikes (raster), Aggregate (a scalar reduction per step), Probe (an arbitrary function), each
# optionally over a unit subset and/or strided. The `:record` slot runs after `:reset`, so
# traces are the post-reset state.
@testitem "monitor (recording) framework" setup = [Recording] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    dt, tend = 0.1, 100.0
    prob = DewdropNetwork(m, 4; input = 0.5, tspan = (0.0, tend))      # supra-rheobase
    nsteps = round(Int, tend / dt)

    sol = solve(prob, FixedStep(dt); record = (spikes = Spikes(), V = Trace(:V)))

    @testset "traces + spikes: shapes, parity, post-reset snapshot" begin
        @test size(sol.record.V.data) == (4, nsteps)
        @test size(sol.record.spikes.data) == (4, nsteps)
        @test eltype(sol.record.spikes.data) == Bool
        @test vec(sum(sol.record.spikes.data; dims = 2)) == sol.spike_count   # raster ⇔ counts
        @test all(v -> m.EL - 1.0e-6 ≤ v < m.Vθ, sol.record.V.data)             # post-reset, sub-θ
        @test sol.record.V.data[:, end] == sol.state.state.V                  # last column = final
    end

    @testset "default: nothing recorded except the spike count" begin
        sol0 = solve(prob, FixedStep(dt))
        @test sol0.record == NamedTuple()
        @test sol0.spike_count == sol.spike_count        # the count is always-on, recording-independent
    end

    @testset "raster over the spikes monitor" begin
        times, ids = raster(sol)
        @test length(times) == sum(sol.record.spikes.data)
        @test all(i -> 1 ≤ i ≤ 4, ids) && all(t -> 0 < t ≤ tend, times)
        @test_throws Exception raster(solve(prob, FixedStep(dt)))             # no spikes recorded
    end

    @testset "unit subset" begin
        sub = solve(prob, FixedStep(dt); record = (V = Trace(:V; of = [1, 3]),))
        @test size(sub.record.V.data) == (2, nsteps)
        @test sub.record.V.data == sol.record.V.data[[1, 3], :]
        @test sub.record.V.idx == [1, 3]
    end

    @testset "aggregates (scalar reduction per step)" begin
        agg = solve(
            prob, FixedStep(dt); record = (
                rate = Aggregate(Spikes(), sum), meanV = Aggregate(Trace(:V), :mean),
            )
        )
        @test size(agg.record.rate.data) == (1, nsteps)
        @test vec(agg.record.rate.data) == vec(sum(sol.record.spikes.data; dims = 1))
        @test vec(agg.record.meanV.data) ≈ vec(mean(sol.record.V.data; dims = 1))
    end

    @testset "stride" begin
        st = solve(prob, FixedStep(dt); record = (V = Trace(:V; every = 5),))
        @test size(st.record.V.data, 2) == cld(nsteps, 5)
        @test st.record.V.data == sol.record.V.data[:, 1:5:nsteps]
    end

    @testset "windowed flush across multiple windows" begin
        long = DewdropNetwork(m, 2; input = 0.5, tspan = (0.0, 130.0))   # 1300 steps > 1024 window
        ls = solve(long, FixedStep(dt); record = (V = Trace(:V),))
        @test size(ls.record.V.data, 2) == 1300
        @test ls.record.V.data[:, end] == ls.state.state.V             # final partial window flushed
        @test all(v -> m.EL - 1.0e-6 ≤ v < m.Vθ, ls.record.V.data)       # every window flushed correctly
    end

    @testset "other state vars, synaptic vars, and a probe" begin
        @test all(≥(-1.0e-9), solve(prob, FixedStep(dt); record = (r = Trace(:refrac),)).record.r.data)
        # a CUBA projection exposes a synaptic current column
        conn = fixed_prob(Dewdrop.CPU(), 4, 4, 0.5; weight = 1.0, delay = steps(2), seed = UInt64(1))
        cprob = DewdropNetwork(
            m, 4; input = 0.5, tspan = (0.0, tend),
            projection = Projection(CurrentSynapse(τ = 5.0), conn)
        )
        cs = solve(cprob, FixedStep(dt); record = (I = Trace(:Isyn; projection = 1),))
        @test size(cs.record.I.data) == (4, nsteps)
        # a probe records an arbitrary derived quantity (here the population mean V)
        pr = solve(prob, FixedStep(dt); record = (mV = Probe(integ -> [mean(integ.state.state.V)]; n = 1),))
        @test vec(pr.record.mV.data) ≈ vec(mean(sol.record.V.data; dims = 1))
    end

    # Time-axis reduction mirrors the unit axis: `every` SELECTS steps (a stride), `bin` REDUCES
    # them (events sum, signals average). Striding an event record is refused outright, since it
    # keeps the spike bit at one step in k and silently drops the rest.
    @testset "time-axis reduction: bin vs every" begin
        ref = solve(prob, FixedStep(dt); record = (s = Spikes(), v = Trace(:V), p = Aggregate(Spikes(), sum)))
        tot = sum(ref.record.s.data)
        @test tot > 10                                    # the fixture fires: nothing below is vacuous

        b1 = solve(prob, FixedStep(dt); record = (s = Spikes(bin = 1), v = Trace(:V; bin = 1)))
        @test b1.record.s.data == ref.record.s.data       # bin = 1 changes nothing
        @test b1.record.v.data == ref.record.v.data
        @test eltype(b1.record.s.data) === Bool

        for k in (2, 5, 20)
            r = solve(
                prob, FixedStep(dt);
                record = (s = Spikes(bin = k), p = Aggregate(Spikes(), sum; bin = k))
            )
            @test eltype(r.record.s.data) === UInt16      # Bool cannot hold a count
            @test size(r.record.s.data, 2) == fld(nsteps, k)      # complete windows only
            @test sum(r.record.s.data) == tot             # every spike survives binning
            @test sum(r.record.p.data) == tot
            @test r.record.s.data == UInt16.(Dewdrop.coarsegrain(ref.record.s.data, k))   # TimeseriesBase exports one too
            @test r.record.s.every == k && r.record.s.bin == k    # `every` = steps per column
        end

        # a neuron that fires in every step fills the widest bins
        always = DewdropNetwork(LIF(; τ = 20.0, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1.0, tref = 0.0), 1; input = 1.0e6, tspan = (0.0, 7000.0))
        for kw in ((;), (; batch = 2)), (bin, count) in (65_535 => UInt16(65_535), 65_536 => UInt32(65_536), 70_000 => UInt32(70_000))
            counts = solve(always, FixedStep(0.1); record = (s = Spikes(; bin),), progress = false, kw...).record.s.data
            @test unique(counts) == [count] && eltype(counts) === typeof(count)
        end

        bv = solve(
            prob, FixedStep(dt); record = (
                v = Trace(:V; bin = 10),
                a = Aggregate(Trace(:V), :mean; bin = 10),
            )
        )
        want = [
            mean(ref.record.v.data[i, ((c - 1) * 10 + 1):(c * 10)])
                for i in 1:size(ref.record.v.data, 1), c in 1:fld(nsteps, 10)
        ]
        @test bv.record.v.data ≈ want                     # a binned signal is the window mean
        @test vec(bv.record.a.data) ≈ vec(mean(want; dims = 1))

        sv = solve(prob, FixedStep(dt); record = (v = Trace(:V; every = 10),))
        @test sv.record.v.data == ref.record.v.data[:, 1:10:end]   # `every` still strides a signal

        @test_throws ArgumentError Spikes(every = 5)
        @test_throws ArgumentError Aggregate(Spikes(), sum; every = 5)
        @test_throws ArgumentError Spikes(every = 5, bin = 5)      # exclusive
        @test_throws ArgumentError Trace(:V; every = 5, bin = 5)
        @test_throws ArgumentError Aggregate(Trace(:V; bin = 2), :mean)   # inner knobs are ignored
        @test Aggregate(Trace(:V), :mean; every = 5) isa Aggregate        # signals may stride

        # `f` runs at the recorded steps alone, and sees the spikes of each
        calls = Ref(0)
        pr = solve(prob, FixedStep(dt); record = (p = Probe(i -> (calls[] += 1; i.spiked); n = 4, every = 5),))
        @test calls[] == cld(nsteps, 5) && pr.record.p.data == ref.record.s.data[:, 1:5:end]
        pb = solve(prob, FixedStep(dt); record = (p = Probe(i -> i.spiked; n = 4, bin = 5),))
        @test 5 * sum(pb.record.p.data) ≈ tot

        # Spike TIMES do not survive binning, so the statistics built on them refuse the record.
        rb = solve(prob, FixedStep(dt); record = (s = Spikes(bin = 10),))
        @test_throws ErrorException raster(rb)
        @test_throws ErrorException cv_isi(rb)
        @test !isempty(first(raster(ref; name = :s)))
        @test_throws "`record.v` holds no spikes" mua(ref; name = :v)     # a sum of voltages is no spike count
        @test_throws "`record.v` holds no spikes" susceptibility(ref; name = :v)

        # A probe or an aggregate may hold spikes, and any signal has a spectrum.
        ro = solve(prob, FixedStep(dt); record = (s = Spikes(), p = Probe(i -> i.spiked; n = 4), a = Aggregate(Spikes(), :sum), v = Trace(:V)))
        @test mua(ro; name = :p) == mua(ro; name = :a) == mua(ro; name = :s)
        @test susceptibility(ro; name = :p) == susceptibility(ro; name = :s)
        @test power_spectrum(ro; name = :p) == power_spectrum(ro; name = :s)
        @test power_spectrum(ro; name = :v) == power_spectrum(ro.record.v.data; dt = ro.dt)
        for name in (:p, :a, :v)
            @test_throws "holds no spikes" raster(ro; name)
        end
        @test_throws "holds no spikes" susceptibility(ro; name = :a)      # one row: the synchrony of the neurons is lost

        B = 3                                             # the batched path mirrors the scalar one
        ba = solve(
            prob, FixedStep(dt); batch = B, streams = fill(0, B),
            record = (s = Spikes(), p = Aggregate(Spikes(), sum))
        )
        bb = solve(
            prob, FixedStep(dt); batch = B, streams = fill(0, B),
            record = (s = Spikes(bin = 5), p = Aggregate(Spikes(), sum; bin = 5))
        )
        @test eltype(bb.record.s.data) === UInt16
        @test size(bb.record.s.data, 3) == fld(nsteps, 5)
        for col in 1:B
            @test sum(ba.record.s.data[:, col, :]) == sum(bb.record.s.data[:, col, :]) > 0
            @test sum(ba.record.p.data[col, :]) == sum(bb.record.p.data[col, :])
        end
    end

    @testset "GPU-safe under allowscalar(false): traces, spikes, in-kernel aggregate" begin
        GPUArrays.allowscalar(false)
        gpu = adapt(
            JLArray, init(
                prob, FixedStep(dt);
                record = (V = Trace(:V), spikes = Spikes(), rate = Aggregate(Spikes(), sum))
            )
        )
        @test gpu.monitors.V.buf.window isa JLArray
        for _ in 1:50
            step!(gpu)
        end
        Dewdrop._finalize_all!(gpu.monitors)
        @test gpu.monitors.rate.buf.flushed == 50         # one aggregate column per step reached the host store
        @test all(<(0), view(gpu.monitors.V.buf.store, :, 1:50))   # the 50 recorded columns hold real voltages

        some = (spikes = Spikes(of = [4, 2]),)            # the indices come back to the host with the record
        got = solve!(adapt(JLArray, init(prob, FixedStep(dt); record = some)))
        @test got.record.spikes.idx isa Vector
        @test raster(got) == raster(solve(prob, FixedStep(dt); record = some))
    end
end

# The reducer becomes a type parameter and the two paths disagree on an unsupported one: the CPU
# `_finalize` has no method (a MethodError mid-solve) while the GPU kernel tests only `R === :mean`,
# so anything else silently computes a SUM. Refuse it where it is written instead.
@testitem "Aggregate validates its reducer" tags = [:fast] setup = [Recording] begin
    @test Aggregate(Trace(:V), :sum).reducer === :sum
    @test Aggregate(Trace(:V), sum).reducer === :sum
    @test Aggregate(Trace(:V), :mean).reducer === :mean
    @test_throws ArgumentError Aggregate(Trace(:V), :median)
    @test_throws ArgumentError Aggregate(Trace(:V), maximum)
end

# The device aggregate is a real parallel reduction into a scratch slot, then a one-element fold into
# the open column. Sizes below and above one workgroup exercise both regimes, binned and not.
@testitem "device aggregate reduction matches the CPU reduction" setup = [Recording] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    rec() = (
        rate = Aggregate(Spikes(), sum), mv = Aggregate(Trace(:V), :mean),
        rb = Aggregate(Spikes(), sum; bin = 5), mb = Aggregate(Trace(:V), :mean; bin = 5),
    )
    for N in (7, 300, 5000)
        prob = DewdropNetwork(m, N; input = 0.35, tspan = (0.0, 60.0))
        ref = solve(prob, FixedStep(0.1); record = rec())
        got = solve!(adapt(JLArray, init(prob, FixedStep(0.1); record = rec())))
        @test Array(got.record.rate.data) == Array(ref.record.rate.data)   # integer sums: exact
        @test Array(got.record.rb.data) == Array(ref.record.rb.data)
        @test Array(got.record.mv.data) ≈ Array(ref.record.mv.data) rtol = 1.0e-4
        @test Array(got.record.mb.data) ≈ Array(ref.record.mb.data) rtol = 1.0e-4
    end
end

# The fused step keeps the accumulators in registers, so their array stores exist only for the
# monitors that read them back. Eliding those stores must not change what a recording sees.
@testitem ":itot/:gtot are materialised exactly when recorded" setup = [Recording] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    prob = DewdropNetwork(m, 64; input = 0.5, tspan = (0.0, 20.0))
    for bk in (Serial(), Fused(), Dewdrop.Auto())
        sol = solve(prob, FixedStep(0.1); backend = bk, record = (it = Trace(:itot), gt = Trace(:gtot)))
        @test all(≈(0.5), sol.record.it.data)     # the constant input, materialised
        @test all(iszero, sol.record.gt.data)     # no conductance synapses
    end
    @test Dewdrop._accum_sinks(init(prob, FixedStep(0.1); backend = Fused())) === (nothing, nothing)
    rec = init(prob, FixedStep(0.1); backend = Fused(), record = (it = Trace(:itot),))
    @test Dewdrop._accum_sinks(rec) === (rec.itot, rec.gtot)
    @test !Dewdrop._any_reads_accum(typeof(NamedTuple()))
    # a Probe's `f` is opaque, so it counts as reading them: `Probe(integ -> integ.itot)` recorded
    # zeros under Fused when the stores were elided on the monitor type alone.
    pr = (p = Probe(integ -> copy(integ.itot); n = 64),)
    @test Dewdrop._any_reads_accum(typeof(init(prob, FixedStep(0.1); record = pr).monitors))
    for bk in (Serial(), Fused(), Dewdrop.Auto())
        sol = solve(prob, FixedStep(0.1); backend = bk, record = pr)
        @test all(≈(0.5), sol.record.p.data)
    end
end

# `Aggregate` reduces over the units of a per-unit source. `Probe` carries `every`/`bin` too, so the
# stride check alone admitted it and it died later on `inner.of`, a field `Probe` does not have.
@testitem "Aggregate rejects a non-per-unit inner spec" tags = [:fast] setup = [Recording] begin
    @test_throws ArgumentError Aggregate(Probe(integ -> integ.itot; n = 1), :mean)
    @test Aggregate(Trace(:V), :mean) isa Aggregate          # the supported inners still construct
    @test Aggregate(Spikes(), :sum) isa Aggregate
end

# A monitor reads the state at the indices `of`, in a batch without a bounds check.
@testitem "a monitor selects neurons of the network" setup = [Recording] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    prob = DewdropNetwork(m, 4; input = 0.5, tspan = (0.0, 100.0))
    start(spec; kw...) = init(prob, FixedStep(0.1); record = (r = spec,), kw...)
    for of in ([5], [0, 1], 3:5)
        for spec in (Trace(:V; of), Spikes(; of), Aggregate(Trace(:V; of), :mean)), kw in ((;), (; batch = 2))
            @test_throws "must lie in 1:4" start(spec; kw...)
        end
        for spec in (Welch(:V; f_min = 20.0, of), MADev(:V; lags = [1, 2], of), SpikeRate(; of), Fano(; taus = [1.0], of))
            @test_throws "must lie in 1:4" start(spec; batch = 2)
        end
    end
    for kw in ((;), (; batch = 2))
        @test_throws "not a mask" start(Trace(:V; of = trues(4)); kw...)      # read as indices: neuron 1, four times
        @test start(Trace(:V; of = [4, 1]); kw...).n == 0
    end
end

# The stores are sized for the run at `init`. A step past its end is refused if one of them has no column for it.
@testitem "a step past the end needs room in the monitors" setup = [Recording] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    prob(tend) = DewdropNetwork(m, 4; input = 0.5, tspan = (0.0, tend))
    function take(k; kw...)                                  # `k` steps of a run of 10
        integ = init(prob(1.0), FixedStep(0.1); kw...)
        foreach(_ -> step!(integ), 1:k)
        return integ
    end
    for kw in ((;), (; batch = 2))
        for spec in (Trace(:V), Spikes(), Aggregate(Spikes(), sum), Trace(:V; bin = 3), Spikes(; bin = 5))
            full = take(10; record = (r = spec,), kw...)
            @test_throws "cannot take step 11: the run was set up for 10 steps" step!(full)
            @test full.n == 10
        end
        strided = take(12; record = (r = Trace(:V; every = 3),), kw...)        # columns for steps 1, 4, 7 and 10
        @test_throws "cannot take step 13" step!(strided)

        integ = take(12; kw...)                              # nothing is recorded: the run goes on
        longer = solve(prob(1.2), FixedStep(0.1); kw...)
        @test integ.state.state.V == longer.state.state.V
        sol = solve!(integ)
        @test sol.nsteps == 12
        @test sol.tspan[1] == 0.0 && sol.tspan[2] ≈ 1.2
    end
    probe = take(10; record = (r = Probe(integ -> integ.itot; n = 4),))
    @test_throws "cannot take step 11" step!(probe)
end

@testitem "a trace of a projection is checked at init" tags = [:fast] setup = [Recording] begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    conn = fixed_prob(Dewdrop.CPU(), 4, 4, 0.5; weight = 1.0, delay = steps(1), seed = 1)
    net = DewdropNetwork(m, 4; input = 0.0, tspan = (0.0, 1.0), projection = Projection(DeltaSynapse(), conn))
    for kw in ((;), (; batch = 2))
        start(record) = init(net, FixedStep(0.1); record, kw...)
        @test_throws "no `g`" start((; g = Trace(:g; projection = 1)))                     # a jump has no accumulator
        @test_throws "1 projection" start((; g = Aggregate(Trace(:g; projection = 2), :mean)))
    end
end
