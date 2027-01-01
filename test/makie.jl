@testitem "Makie recipes" begin
    using CairoMakie

    using TimeseriesMakie, Unitful

    # The TimeseriesMakie extension: base neural recipes (spikeraster/psth/ratemap) live in TimeseriesMakie
    # and are specialised here for Dewdrop solutions; traceplot/phaseplane reuse traces/trajectory;
    # positionplot/connectivity are Dewdrop-only. The oracle is a full RENDER: each recipe is drawn into a
    # figure and saved (a recipe that merely builds but fails to draw is caught by `save`). Artifacts go to
    # the gitignored test/plots/ for visual inspection.

    const MPLOTDIR = joinpath(@__DIR__, "plots")

    isdir(MPLOTDIR) || mkpath(MPLOTDIR)

    _saved(fig, name) = (p = joinpath(MPLOTDIR, name); save(p, fig); isfile(p))

    dt = 0.1

    @testset "base recipes on plain arrays" begin
        times = [1.0, 2.0, 2.5, 5.0, 6.0]
        ids = [1, 2, 1, 3, 2]
        fig = Figure()
        spikeraster!(Axis(fig[1, 1]), times, ids)                     # flat (times, ids)
        spikeraster!(Axis(fig[1, 2]), [[1.0, 2.0], [3.0], Float64[]]) # vector-of-vectors
        @test _saved(fig, "unit_spikeraster.png")

        S = [rand() < 0.2 for _ in 1:8, _ in 1:50]                    # Neuron × Time Bool mask
        fig = Figure()
        spikeraster!(Axis(fig[1, 1]), S)                              # Bool matrix
        psth!(Axis(fig[1, 2]), times; binwidth = 1.0)
        ratemap!(Axis(fig[2, 1]), S; binwidth = 5)
        ratemap!(Axis(fig[2, 2]), collect(1:50) .* dt, S)             # (times, raster)
        @test _saved(fig, "unit_base_recipes.png")
    end

    @testset "spike/rate on a DewdropSolution" begin
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
        N, NE = 40, 30
        w(pre) = pre ≤ NE ? 0.6 : -1.2
        conn = fixed_prob(CPU(), N, N, 0.08; weight = w, delay = steps(1), seed = 0x01, allow_self = false)
        prob = DewdropNetwork(
            m, N; input = 25.0, tspan = (0.0, 300.0),   # suprathreshold (Vθ = 20)
            projection = Projection(DeltaSynapse(), conn), subpops = (E = 1:NE, I = (NE + 1):N)
        )
        sol = solve(prob, FixedStep(dt); record = (spikes = Spikes(), v = Trace(:V)))

        fig = Figure()
        spikeraster!(Axis(fig[1, 1]), sol)                            # L3 adapter
        spikeraster!(Axis(fig[1, 2]), sol; sortby = :rate)            # sorted
        psth!(Axis(fig[2, 1]), sol; binwidth = 5.0)                   # via pooled spike times
        ratemap!(Axis(fig[2, 2]), sol; binwidth = 10)                 # via the record
        @test _saved(fig, "sol_spike_rate.png")

        @test _saved(plot(sol).figure, "sol_plottype_raster.png")     # plottype → raster
        @test _saved(plot(sol.record.spikes).figure, "record_plottype_raster.png")
        for T in (TimeseriesMakie.SpikeRaster, TimeseriesMakie.PSTH, TimeseriesMakie.RateMap)
            @test Makie.convert_arguments(T, sol.record.spikes) == Makie.convert_arguments(T, sol)
            @test_throws ArgumentError Makie.convert_arguments(T, sol.record.v)     # not as a matrix without times
        end
        some = solve(prob, FixedStep(dt); record = (; s = Spikes(; of = [35, 2])))
        @test _saved(spikeraster(some.record.s).figure, "record_of_some_neurons.png") && _saved(spikeraster(some[:I]).figure, "subpop_of_some_neurons.png")
        @test _saved(traceplot(sol, :v).figure, "sol_traces.png")     # reuse `traces`

        fig = Figure()
        spikeraster!(Axis(fig[1, 1]), sol[:E])                        # SubSolution (E only)
        @test _saved(fig, "sol_subpop_raster.png")
    end

    @testset "phase plane (AdEx V-w)" begin
        m = AdEx(;
            C = 200.0, gL = 10.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -58.0,
            Vpeak = 0.0, a = 2.0, b = 60.0, τw = 120.0, tref = 2.0
        )
        sol = solve(
            DewdropNetwork(m, 3; input = 500.0, tspan = (0.0, 400.0)), FixedStep(dt);
            record = (V = Trace(:V), w = Trace(:w))
        )
        @test _saved(phaseplane(sol; vars = (:V, :w), neuron = 1).figure, "adex_phaseplane.png")
    end

    # The `!` forms return the plot they add to the axis, so the data it holds can be checked against values
    # known beforehand. With `τw = τ`, linear adaptation has the closed-form solution `spiral`: `(V, w)` turns
    # around its fixed point at angular frequency `κ/τ`, `κ = √(a·R)`, while closing in on it as `exp(-t/τ)`.
    @testset "traceplot! + phaseplane! hold the closed-form trajectory" begin
        τ, EL, R, a, I = 20.0, -60.0, 1.0, 4.0, [5.0, 20.0]
        m = AdaptLIF(; τ, EL, Vθ = 1.0e6, Vr = EL, R, tref = 2.0, a, b = 0.0, τw = τ)
        sol = solve(
            DewdropNetwork(m, 2; input = I, tspan = (0.0, 100.0), subpops = (A = 1:1, B = 2:2)), FixedStep(dt);
            record = (
                V = Trace(:V), w = Trace(:w), slow = Trace(:V; every = 10),
                probe = Probe(integ -> integ.state.state.V; n = 2),
            )
        )
        function spiral(i, t)
            κ = sqrt(a * R)
            x∞ = R * I[i] / (1 + κ^2)
            z = -x∞ * (1 + κ * im) * exp((-1 + κ * im) * t / τ)
            return Point2(EL + x∞ + real(z), a * x∞ + κ / R * imag(z))
        end
        near(A, B) = size(A) == size(B) && maximum(abs, A .- B) < 0.1             # mV; the split step is first order in dt
        ts = dt .* (1:1000)

        fig = Figure()
        axt, axp = Axis(fig[1, 1]), Axis(fig[1, 2])
        p = traceplot!(axt, sol)                                      # defaults: every unit of `V`
        @test p in axt.scene.plots
        @test p.x[] ≈ ts && p.y[] == 1:2                              # times, then the neuron ids that color the lines
        @test near(p.Z[], [spiral(i, t)[1] for t in ts, i in 1:2])
        p = traceplot!(axt, sol, :w; of = :B)
        @test p.y[] == [2] && near(p.Z[], [spiral(2, t)[2] for t in ts, _ in 1:1])
        p = traceplot!(axt, sol, :slow)                               # a strided record keeps its own time axis
        @test p.x[] ≈ ts[1:10:end] && near(p.Z[], [spiral(i, t)[1] for t in ts[1:10:end], i in 1:2])
        p = traceplot!(axt, sol, :probe)                              # a probe numbers its rows
        @test p.y[] == 1:2 && near(p.Z[], [spiral(i, t)[1] for t in ts, i in 1:2])

        drawn(p) = map(to_value, p.args[])
        @test drawn(traceplot!(axt, sol.record.w)) == drawn(traceplot!(axt, sol, :w))
        @test drawn(traceplot!(axt, sol[:B], :w)) == drawn(traceplot!(axt, sol, :w; of = :B))
        @test drawn(phaseplane!(axp, sol[:B])) == drawn(phaseplane!(axp, sol; neuron = 2))     # a part counts from its first neuron
        @test_throws ArgumentError phaseplane!(axp, sol[:B]; neuron = 2)
        @test_throws "different times" phaseplane!(axp, sol; vars = (:V, :slow))
        mixed = solve(DewdropNetwork(m, 2; input = I, tspan = (0.0, 10.0)), FixedStep(dt); record = (; V = Trace(:V), n = Aggregate(Spikes(), sum)))
        @test_throws "recording of each neuron" phaseplane!(axp, mixed; vars = (:n, :V))
        @test_throws ArgumentError traceplot!(axt, solve(DewdropNetwork(m, 2; input = 0.0, tspan = (0.0, 1.0)), FixedStep(dt); record = (; r = SpikeRate())), :r)

        p = phaseplane!(axp, sol)                                     # defaults: `(V, w)` of neuron 1
        @test p in axp.scene.plots
        @test near(stack(p[1][]), stack(spiral(1, t) for t in ts))
        p = phaseplane!(axp, sol; vars = (:w, :V), neuron = 2)
        @test near(stack(p[1][]), stack(reverse(spiral(2, t)) for t in ts))
        @test _saved(fig, "mutating_traces.png")
    end

    @testset "positionplot! holds the positions and their colors" begin
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 9.0)
        function run(positions)                                       # neuron 2 fires every tref + dt = 10, the others never
            net = DewdropNetwork(m, 3; input = [0.0, 1.0e6, 0.0], tspan = (0.0, 100.0), positions, subpops = (E = 1:2, I = 3:3))
            return solve(net, FixedStep(1.0))
        end
        flat = [(0.0, 0.0), (1.0, 0.5), (3.0, 4.0)]
        solid = [(0.0, 0.0, 1.0), (1.0, 0.5, 2.0), (3.0, 4.0, 3.0)]
        fig = Figure()
        ax, ax3 = Axis(fig[1, 1]), Axis3(fig[1, 2])
        sol = run(flat)
        p = positionplot!(ax, sol)
        @test p in ax.scene.plots
        @test p[1][] == Point2f.(flat)
        @test p.color[] ≈ [0.0, 0.1, 0.0]                             # rate: 10 spikes in 100 ms
        @test positionplot!(ax, sol; color = :type).color[] == [1, 1, 2]
        p = positionplot!(ax, sol[:I]; color = :type)
        @test p[1][] == Point2f.(flat[3:3]) && p.color[] == [2]
        @test positionplot!(ax, sol; color = [5.0, 6.0, 7.0]).color[] == [5.0, 6.0, 7.0]
        @test positionplot!(ax3, run(solid))[1][] == Point3f.(solid)
        @test _saved(fig, "mutating_positions.png")
        @test_throws ArgumentError positionplot!(ax, solve(DewdropNetwork(m, 3; input = 0.0, tspan = (0.0, 1.0)), FixedStep(1.0)))
    end

    @testset "a solution with units plots the same data" begin
        m = AdEx(; C = 281.0, gL = 30.0, EL = -70.6, VT = -50.4, ΔT = 2.0, Vr = -70.6, Vpeak = 20.0, a = 4.0, b = 80.5, τw = 144.0)
        nb = network(m, 6, 2; tspan = (0.0, 100.0))
        drive!(nb, PoissonDrive(; rate = 2.0, weight = 2.0, seed = 1))
        sol = solve(build(nb; input = 800.0), FixedStep(dt); record = (V = Trace(:V), w = Trace(:w), spikes = Spikes()))
        both = (sol, with_units(sol))
        for T in (TimeseriesMakie.SpikeRaster, TimeseriesMakie.PSTH, TimeseriesMakie.RateMap), part in (identity, s -> s[:E])
            a, b = map(s -> Makie.convert_arguments(T, part(s)), both)
            @test a == b && !isempty(first(a))
        end
        drawn(f) = map(s -> map(to_value, f(Axis(Figure()[1, 1]), s).args[]), both)
        for f in (traceplot!, (ax, s) -> traceplot!(ax, s, :w; of = :I), phaseplane!)
            a, b = drawn(f)
            @test a == b
        end
        fig = Figure()
        spikeraster!(Axis(fig[1, 1]), last(both))
        psth!(Axis(fig[1, 2]), last(both); binwidth = 5.0)
        traceplot!(Axis(fig[2, 1]), last(both))
        @test _saved(fig, "sol_with_units.png")
    end

    @testset "positions + connectivity" begin
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
        N = 60
        pos = random_positions(N, (1.0, 1.0); seed = UInt(7))            # per-dim side lengths
        conn = fixed_prob(CPU(), N, N, 0.05; weight = 0.5, delay = steps(1), seed = 0x02, allow_self = false)
        prob = DewdropNetwork(
            m, N; input = 1.2, tspan = (0.0, 100.0),
            projection = Projection(DeltaSynapse(), conn), positions = pos
        )
        sol = solve(prob, FixedStep(dt))
        @test _saved(positionplot(sol).figure, "positions_rate.png")          # color by rate
        @test _saved(positionplot(sol; color = :type).figure, "positions_type.png")

        fig = Figure()
        connectivity!(Axis(fig[1, 1]), conn)                          # SparseCSR
        connectivity!(Axis(fig[1, 2]), prob)                          # DewdropNetwork
        @test _saved(fig, "connectivity.png")
    end
end
