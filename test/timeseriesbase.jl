# The TimeseriesBase labeling extension: recorded monitors wrapped as ToolsArrays with
# meaningful `Time`/`Neuron` dimensions, which are selected by name. Loading TimeseriesBase activates the ext.
@testitem "TimeseriesBase labeled outputs" begin
    using Statistics

    using TimeseriesBase
    using TimeseriesBase.DimensionalData.Dates: DateTime, Millisecond
    using Unitful: @u_str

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
            @test Timeseries(batched.mean) == Timeseries(batched.mean; lazy = true) == repeat(Timeseries(r.mean), 1, 2)     # time × member
            @test collect(val(dims(Timeseries(batched.mean), :Member))) == [1, 2]
            for refused in (() -> Timeseries(r.rate), () -> spiketrain(r.V), () -> Timeseries(batched.V), () -> Timeseries(sol[:E], :mean))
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

        @testset "a time series keeps time with the run" begin
            dt, t0 = 0.5, 10.0
            net(stimuli; tspan = (t0, t0 + 5)) = DewdropNetwork(m, 2; input = 0.0, tspan, stimuli)
            series(period, start = t0; n = 20) = ToolsArray(collect(1.0:n), (𝑡(range(start; step = period, length = n)),))
            current(ta; kw...) = solve(net(ta; kw...), FixedStep(dt); record = (I = Trace(:itot),)).record.I.data[1, :]
            @test current(TimedArray(series(dt))) == current(TimedArray(series(dt, t0 + dt))) == 1:10
            @test current(TimedArray(collect(series(2.0, 99.0)))) == 1:10        # without its times
            @test_throws r"sample every 2.0 ms.*step every 0.5 ms.*plain array" current(TimedArray(series(2.0)))
            @test_throws r"sample every 0.505 ms" current(TimedArray(series(0.505)))
            @test_throws "sample every 0.50045 ms" current(TimedArray(series(0.50045)))
            for start in (0.0, t0 - dt, t0 + 0.25dt, t0 + 2dt)
                @test_throws r"starts at .* ms, but the run at 10.0 ms" current(TimedArray(series(dt, start)))
            end
            @test_throws r"starts at 10.0 ms, but the run at 20.0 ms" current(TimedArray(series(dt)); tspan = (20.0, 25.0))
            # also as a drive through a synapse, in a batch, and in single precision
            kick(ts) = SynapticInput(CurrentSynapse(; τ = 5.0), TimedArray(ts; as = :kick), 1:2)
            driven(ts) = DewdropNetwork(m, 2; input = 0.0, tspan = (t0, t0 + 5), projection = kick(ts))
            @test solve(driven(series(dt)), FixedStep(dt)) isa DewdropSolution
            @test_throws "sample every 2.0 ms" solve(driven(series(2.0)), FixedStep(dt))
            late = net(TimedArray(series(2.0)))
            @test_throws "sample every 2.0 ms" solve(late, FixedStep(dt); batch = 2)
            for mode in (:shared, :multirun, :block)
                @test_throws "sample every 2.0 ms" solve(batch([late, late]), FixedStep(dt); mode)
            end
            # the samples count, not where they come from, but each series keeps time
            plain, own, slow = TimedArray(collect(1.0:20)), TimedArray(series(dt)), TimedArray(series(2.0))
            sol = solve(batch([net(plain), net(own)]), FixedStep(dt); record = (I = Trace(:itot; of = 1:1),))
            @test sol.raw.record.I.data[1, 1, :] == sol.raw.record.I.data[1, 2, :] == 1:10
            @test_throws "sample every 2.0 ms" solve(batch([net(plain), net(slow)]), FixedStep(dt))
            single = convertfloat(Float32, net(TimedArray(series(0.1; n = 50))))
            @test solve(single, FixedStep(0.1f0)) isa DewdropSolution
            recorded = ToolsArray(collect(1.0:20), (𝑡((0.01:0.0005:0.0195)u"s"),))
            @test current(TimedArray(recorded)) == 1:10
            # times in a vector, by either constructor, and times that are not a grid
            listed(times) = ToolsArray(collect(1.0:length(times)), (𝑡(collect(times)),))
            @test current(TimedArray(listed(t0:dt:(t0 + 6)))) == 1:10
            @test current(TimedArray{:current}(series(dt))) == 1:10
            @test current(TimedArray(listed(Float32.(t0:dt:(t0 + 6))))) == 1:10
            @test_throws "sample every 2.0 ms" current(TimedArray(listed((t0:2:(t0 + 30)) .* u"ms")))
            @test_throws "sample every 2.0 ms" current(TimedArray{:current}(series(2.0)))
            @test_throws "irregular" TimedArray(listed([10.0, 10.5, 11.0, 13.0]))
            @test_throws r"DateTime.*Subtract the start" TimedArray(listed(DateTime(2020) .+ Millisecond.(0:3)))
            # only the steps of the run count, in the precision of the step
            long = ToolsArray(zeros(Float32, 13_000_000), (𝑡(range(0.0; step = 0.3, length = 13_000_000)),))
            @test init(convertfloat(Float32, net(TimedArray(long); tspan = (0.0, 1.2))), FixedStep(0.3)).nsteps == 4
        end

        @testset "a series has its time in either dimension" begin
            values = [1.0 2.0; 3.0 4.0]                       # time × neuron
            current(ta) = solve(DewdropNetwork(m, 2; input = 0.0, tspan = (0.0, 2.0), stimuli = ta), FixedStep(1.0); record = (I = Trace(:itot),)).record.I.data
            by_time(times) = ToolsArray(values, (𝑡(times), Var(1:2)))
            by_neuron(times) = ToolsArray(permutedims(values), (Var(1:2), 𝑡(times)))
            for series in (by_time, by_neuron)
                @test current(TimedArray(series(0.0:1.0:1.0))) == permutedims(values)
                @test_throws r"row per neuron and a column per step" current(TimedArray(series(0.0:2.0:2.0)))
                # other tables do not read the times
                @test_throws r"InhomogeneousPoisson.*one row per neuron" InhomogeneousPoisson(series(0.0:1.0:1.0); weight = 1.0)
            end
            @test_throws r"`permutedims\(collect\(series\)\)`" InhomogeneousPoisson(by_time(0.0:1.0:1.0); weight = 1.0)
            wiring = SparseCSR(Dewdrop.CPU(), [(1, 1, 1.0, steps(1)), (2, 2, 1.0, steps(1))]; npre = 2, npost = 2)
            replay(spikes) = DewdropNetwork(m, 2; input = 0.0, tspan = (0.0, 2.0), projection = SpikeSourceArray(DeltaSynapse(), wiring, spikes))
            @test_throws r"SpikeSourceArray.*one row per source.*`collect\(series\)`" init(replay(by_neuron(0.0:1.0:1.0) .> 2), FixedStep(1.0))
            @test init(replay(values .> 2), FixedStep(1.0)) isa Dewdrop.DewdropIntegrator
            # a labeled array without times is a plain table
            @test current(TimedArray(ToolsArray(values, (Var(1:2), Obs(1:2))))) == values
        end

        @testset "an aggregate of a batch is a series of each member" begin
            net(input) = DewdropNetwork(m, 2; input, tspan = (0.0, 4.0))
            record = (x = Aggregate(Trace(:itot), sum),)
            one = Timeseries(solve(net(1.0), FixedStep(1.0); record), :x)
            two = Timeseries(solve(batch([net(1.0), net(3.0)]), FixedStep(1.0); mode = :block, record).raw, :x)
            @test size(one) == (4,) && two == [2.0 6.0; 2.0 6.0; 2.0 6.0; 2.0 6.0] && times(two) == times(one)
        end
    end
end
