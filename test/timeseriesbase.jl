# The TimeseriesBase labeling extension: recorded monitors wrapped as ToolsArrays with
# meaningful `Time`/`Neuron` dimensions, which are selected by name. Loading TimeseriesBase activates the ext.
@testitem "TimeseriesBase labeled outputs" begin
    using Statistics

    using TimeseriesBase

    let
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
        prob = DewdropNetwork(m, 8; input = 1.5, tspan = (0.0, 50.0))
        nsteps = 500
        sol = solve(prob, FixedStep(0.1); record = (spikes = Spikes(), V = Trace(:V)))

        @testset "trace → Time × Neuron Timeseries" begin
            vts = Timeseries(sol)                                     # defaults to the :V monitor
            @test vts isa TimeseriesBase.AbstractToolsArray
            @test size(vts) == (nsteps, 8)
            @test parent(vts) == permutedims(sol.record.V.data)      # data, time-first
            @test step(dims(vts, 𝑡)) ≈ 0.1                           # Time axis matches dt
            @test collect(val(dims(vts, :Neuron))) == collect(1:8)
        end

        @testset "subset monitor → Neuron axis carries the actual indices" begin
            vts = Timeseries(solve(prob, FixedStep(0.1); record = (V = Trace(:V; of = [2, 5, 7]),)))
            @test size(vts) == (nsteps, 3)
            @test collect(val(dims(vts, :Neuron))) == [2, 5, 7]
        end

        @testset "probe → Time × unit" begin
            pr = solve(prob, FixedStep(0.1); record = (p = Probe(integ -> integ.state.state.V[2:4]; n = 3),))
            pts = Timeseries(pr, :p)
            @test parent(pts) == permutedims(sol.record.V.data[2:4, :])
            @test collect(val(dims(pts, :Neuron))) == [1, 2, 3]
        end

        @testset "aggregate → univariate Time series" begin
            agg = solve(prob, FixedStep(0.1); record = (meanV = Aggregate(Trace(:V), :mean),))
            ts = Timeseries(agg, :meanV)
            @test ts isa TimeseriesBase.AbstractToolsArray
            @test size(ts) == (nsteps,)
            @test collect(parent(ts)) ≈ vec(agg.record.meanV.data)
        end

        @testset "spike raster → labeled Neuron × Time" begin
            st = spiketrain(sol)
            @test st isa TimeseriesBase.AbstractToolsArray
            @test size(st) == (8, nsteps)
            @test sum(st) == sum(sol.record.spikes.data)             # same spikes, now labeled
            @test collect(val(dims(st, :Neuron))) == collect(1:8)
            @test step(dims(st, 𝑡)) ≈ 0.1
        end

        @testset "errors when unrecorded" begin
            sol0 = solve(prob, FixedStep(0.1))
            @test_throws Exception Timeseries(sol0)
            @test_throws Exception spiketrain(sol0)
        end

        @testset "Population / Var labelled outputs (named subpopulations)" begin
            ei = DewdropNetwork(m, 8; input = 1.5, tspan = (0.0, 50.0), subpops = (E = 1:4, I = 5:8))
            sol = solve(ei, FixedStep(0.1); record = (spikes = Spikes(), V = Trace(:V)))

            # a trace restricted to a subpop: Time × Neuron over that subpop's indices
            vE = Timeseries(sol, :V; of = :E)
            @test size(vE) == (nsteps, 4)
            @test collect(val(dims(vE, :Neuron))) == [1, 2, 3, 4]
            @test parent(vE) == permutedims(sol.record.V.data[1:4, :])

            # a raster restricted to a subpop
            sI = spiketrain(sol; of = :I)
            @test size(sI) == (4, nsteps)
            @test collect(val(dims(sI, :Neuron))) == [5, 6, 7, 8]
            @test sum(sI) == sum(sol.record.spikes.data[5:8, :])

            # the bpsolve-style Population × Var nested array of per-population timeseries
            X = Timeseries(sol, [:E, :I]; vars = [:V])
            @test X isa TimeseriesBase.AbstractToolsArray
            @test size(X) == (2, 1)
            @test :Population in TimeseriesBase.name(dims(X))      # the Population axis (referenced by symbol)
            @test collect(val(dims(X, :Population))) == [:E, :I]
            @test collect(val(dims(X, Var))) == [:V]
            @test parent(X[1, 1]) == parent(vE)                  # the (E, V) cell is the E trace
            @test size(X[2, 1]) == (nsteps, 4)                   # the (I, V) cell
        end

        @testset "a record and a subpopulation are labelled as the solution is" begin
            ei = DewdropNetwork(m, 8; input = 30.0, tspan = (0.0, 50.0), subpops = (E = 1:4, I = 5:8))
            record = (spikes = Spikes(), V = Trace(:V; every = 5), some = Trace(:V; of = [7, 2]), mean = Aggregate(Trace(:V), :mean), rate = SpikeRate())
            sol = solve(ei, FixedStep(0.1); record)
            same(a, b) = a == b && all(val(x) == val(y) for (x, y) in zip(dims(a), dims(b)))
            r = sol.record
            @test same(Timeseries(r.V), Timeseries(sol, :V)) && same(Timeseries(r.mean), Timeseries(sol, :mean))
            @test TimeseriesBase.name(Timeseries(r.V; name = :potential)) == :potential
            @test same(Timeseries(sol[:I]), Timeseries(sol, :V; of = :I)) && same(Timeseries(sol[:I]; lazy = true), Timeseries(sol, :V; of = :I))
            @test collect(val(dims(Timeseries(sol[:E], :some), :Neuron))) == [2]
            @test same(spiketrain(r.spikes), spiketrain(sol)) && same(spiketrain(sol[:I]), spiketrain(sol; of = :I))
            @test val(dims(Timeseries(r.V), 𝑡)) == r.V.times
            batched = solve(ei, FixedStep(0.1); batch = 2, record).record
            for refused in (() -> Timeseries(r.rate), () -> spiketrain(r.V), () -> Timeseries(batched.V), () -> Timeseries(batched.mean), () -> Timeseries(sol[:E], :mean))
                @test_throws ArgumentError refused()
            end
        end

        @testset "input side: TimedArray from a RegularTimeseries" begin
            N = 6; dt = 0.1; nsteps2 = 300
            # a 1-D regular series → shared per-step current; must equal the same signal built from a plain vector
            vals = [22.0 + 6.0 * sin(0.05 * k) for k in 0:(nsteps2 - 1)]
            ts = ToolsArray(vals, (𝑡(0.0:dt:(dt * (nsteps2 - 1))),))
            @test ts isa TimeseriesBase.RegularTimeseries
            ta = TimedArray(ts)                                   # ext method: extracts the data
            @test ta isa Dewdrop.TimedArray
            p_ts = DewdropNetwork(m, N; input = 0.0, tspan = (0.0, dt * nsteps2), stimuli = ta)
            p_vec = DewdropNetwork(m, N; input = 0.0, tspan = (0.0, dt * nsteps2), stimuli = TimedArray(vals))
            @test solve(p_ts, FixedStep(dt)).spike_count == solve(p_vec, FixedStep(dt)).spike_count
            # a 2-D Time × Neuron series → per-neuron N × nsteps signal (transposed at construction)
            mat = [22.0 + 0.1 * i + 4.0 * sin(0.05 * k) for k in 0:(nsteps2 - 1), i in 1:N]
            ts2 = ToolsArray(mat, (𝑡(0.0:dt:(dt * (nsteps2 - 1))), Var(1:N)))
            ta2 = TimedArray(ts2)
            @test size(ta2.data) == (N, nsteps2)                 # (Time, Neuron) → (Neuron, Time)
            @test ta2.data == permutedims(mat)
        end
    end
end
