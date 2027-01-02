@testsnippet Stats begin
    # Statistical observables. The spectral measures transform through FFTW, so what is anchored here is
    # Dewdrop's own part: the frequency axis and the way each measure is assembled, the latter against a
    # direct O(N²) DFT. The measures themselves are checked on hand-constructed rasters with known values,
    # plus the sol-level wrappers on a small recorded network. (Exact agreement with the reference
    # stats.py/numpy is the separate cross-validation in test/simulator_comparisons/stats_validation/.)

    # the O(N²) definition, as an independent reference for the assembled spectrum
    _dft_ref(x) = [sum(x[j + 1] * cis(-2π * k * j / length(x)) for j in 0:(length(x) - 1)) for k in 0:(length(x) - 1)]
end

@testitem "frequency axis and the assembled spectrum" tags = [:fast] setup = [Stats] begin
    # `_fftfreq` follows numpy: the second argument is a sample spacing, not a sampling rate
    @test Dewdrop._fftfreq(8, 1.0) ≈ [0, 1, 2, 3, -4, -3, -2, -1] ./ 8
    @test Dewdrop._fftfreq(5, 0.5) ≈ [0, 1, 2, -2, -1] ./ (5 * 0.5)
    # the spectrum against a direct DFT of the same rows, at a power-of-two and an awkward length
    for T in (16, 30)
        S = [sinpi(0.3k + 0.1i) + 0.2cospi(0.07k) for i in 1:3, k in 0:(T - 1)]
        psd, freqs = power_spectrum(S; n_segments = 1, dt = 0.5)
        ref = zeros(Float64, T)
        for i in 1:3
            ref .+= abs2.(_dft_ref(Float64.(S[i, :]))) ./ T
        end
        @test psd ≈ ref ./ 3
        @test freqs ≈ Dewdrop._fftfreq(T, 0.5)
    end
end

@testitem "coarsegrain (time binning)" tags = [:fast] setup = [Stats] begin
    S = Bool[
        1 0 1 1 0 1
        0 0 1 0 1 1
    ]
    @test Dewdrop.coarsegrain(S, 2; dims = 2) == [1 2 1; 0 1 2]          # sum each 2-step bin per neuron
    @test Dewdrop.coarsegrain(S, 3; dims = 2) == [2 2; 1 2]
    @test size(Dewdrop.coarsegrain(S, 4; dims = 2), 2) == 1             # remainder discarded
end

@testitem "susceptibility (population synchrony variance)" tags = [:fast] setup = [Stats] begin
    # fully synchronous, half on / half off → χ = ⟨ρ²⟩ − ⟨ρ⟩² = 0.5 − 0.25 = 0.25
    Ssync = Bool[1 0 1 0; 1 0 1 0; 1 0 1 0; 1 0 1 0]
    @test susceptibility(Ssync) ≈ 0.25
    # perfectly asynchronous: exactly one of four active each step → ρ ≡ 0.25 → χ = 0
    Sasync = Bool[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]
    @test susceptibility(Sasync) ≈ 0.0 atol = 1.0e-12
end

@testitem "mua / temporal_average / grand_distribution / cv_isi" setup = [Stats] begin
    S = Bool[1 0 1; 1 1 0; 0 1 1]
    @test mua(S) == [2, 2, 2]                                   # population count per time step
    M = Float64[1 3; 2 6; 0 0]
    @test temporal_average(M) == [2.0, 4.0, 0.0]               # mean over time per neuron

    counts, centers = grand_distribution([0.0, 1.0, 2.0, 3.0], 2)
    @test counts == [2, 2]
    @test centers ≈ [0.75, 2.25]

    @test cv_isi([1.0, 2.0, 3.0, 4.0]) ≈ 0.0                   # regular train → CV 0
    @test cv_isi([0.0]) |> isnan                               # < 2 spikes
    @test cv_isi([1.0, 2.0, 4.0, 7.0]) ≈ sqrt(2 / 3) / 2      # isis [1,2,3]: popstd/mean
end

@testitem "power_spectrum peaks at the driving frequency" tags = [:fast] setup = [Stats] begin
    dt = 1.0
    T = 256
    f0 = 0.1                                                    # cycles per unit time
    sig = reshape(Float64[cos(2π * f0 * (t - 1) * dt) for t in 1:T], 1, T)
    psd, freqs = power_spectrum(sig; n_segments = 1, dt = dt)
    @test length(psd) == T
    kpos = 2:(T ÷ 2)                                            # positive non-DC frequencies
    kpk = kpos[argmax(psd[kpos])]
    @test freqs[kpk] ≈ f0 atol = 1 / T                         # spectral peak at f0
end

@testitem "efficiency (spatial coding)" tags = [:fast] setup = [Stats] begin
    # 4 neurons, 2 spatial bins of 2 neurons; uniform activity over both bins → maximal entropy
    S = Bool[1 1; 1 1; 1 1; 1 1]                                # all fire both steps
    bin_indices = reshape([[1, 2], [3, 4]], 2, 1)              # 2×1 spatial bins
    η = efficiency(S, bin_indices, 1.0; dt = 1.0)
    @test all(isfinite, η)
    @test length(η) == 2
end

@testitem "radial autocorrelation on a grid" setup = [Stats] begin
    pos = grid_positions(8, 8)                                  # 64 sites, evenly spaced
    # two frames of structured + random activity
    S = Bool[(i + t) % 3 == 0 for i in 1:64, t in 1:6]
    g_r, r_bins = radial_autocorrelation(S, pos; dr = 1.0)
    @test length(g_r) == length(r_bins)
    @test g_r[1] ≈ 1.0 atol = 1.0e-8                           # zero-lag autocorrelation normalised to 1
    @test all(isfinite, g_r)
    @test all(abs.(g_r) .≤ 1.0 + 1.0e-8)                       # normalised correlation magnitude ≤ 1
    # grid validation
    @test_throws Exception radial_autocorrelation(S, pos[1:60]; dr = 1.0)
end

@testitem "sol-level wrappers (addressor + positions)" setup = [Stats] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    pos = grid_positions(8, 8)
    prob = DewdropNetwork(
        m, 64; input = 30.0, tspan = (0.0, 200.0),
        subpops = (E = 1:32, I = 33:64), positions = pos
    )
    sol = solve(prob, FixedStep(0.1); v0 = (5.0, 19.0), record = (spikes = Spikes(),))

    @test susceptibility(sol) isa Float64
    @test susceptibility(sol; of = :E) == susceptibility(Array(sol.record.spikes.data)[1:32, :])
    @test mua(sol; of = :I) == vec(sum(Array(sol.record.spikes.data)[33:64, :]; dims = 1))
    @test mua(sol; bin = 5.0) |> length == sol.nsteps ÷ 50     # bin=5ms / dt=0.1 → 50-step bins
    psd, freqs = power_spectrum(sol; n_segments = 2)
    @test length(psd) == length(freqs)
    @test cv_isi(sol) ≈ 0 atol = 1.0e-12        # constant drive → perfectly regular firing
    g_r, r_bins = radial_autocorrelation(sol; dr = 1.0)        # uses sol.positions
    @test g_r[1] ≈ 1.0 atol = 1.0e-8
end

@testitem "a record, a subpopulation, and `name` with `of` give the same numbers" setup = [Stats] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    net = DewdropNetwork(
        m, 24; input = collect(range(18.0, 40.0; length = 24)), tspan = (0.0, 200.0), noise = WhiteNoise(3.0; seed = UInt64(1)),
        subpops = (E = 1:16, I = 17:24), positions = [grid_positions(4, 4); grid_positions(4, 2)]
    )
    record = (;
        V = Trace(:V), i = Spikes(; of = :I), all = Spikes(), some = Spikes(; of = [20, 3, 16, 9]), coarse = Trace(:V; every = 4),
        n = Aggregate(Spikes(), sum), p = Probe(g -> Float64.(g.spiked); n = 24), rate = SpikeRate(), binned = Spikes(; bin = 2),
    )
    sol = solve(net, FixedStep(0.1); record, progress = false)
    (; r, E) = (; r = sol.record, E = sol[:E])
    spikes = r.all.data

    for (statistic, kw) in (
            (mua, (;)), (mua, (; bin = 5.0)), (susceptibility, (; bin = 2.0)), (cv_isi, (;)), (power_spectrum, (; n_segments = 2)), (raster, (;)),
        )
        @test isequal(statistic(r.all; kw...), statistic(sol; name = :all, kw...))
        @test isequal(statistic(sol[:E]; kw...), statistic(sol; of = :E, kw...))
        @test isequal(statistic(sol[:I]; kw...), statistic(r.i; kw...)) != (statistic === raster)     # `raster` of a part counts from its first neuron
    end
    @test mua(r.all) == vec(sum(spikes; dims = 1)) == mua(r.n) == mua(r.p)
    @test mua(E) == vec(sum(spikes[1:16, :]; dims = 1))
    @test power_spectrum(r.coarse).freqs ≈ power_spectrum(r.coarse.data; dt = 0.4).freqs
    @test temporal_average(r.V) == temporal_average(sol) && temporal_average(E) == temporal_average(sol)[1:16] == temporal_average(E.record.V)
    @test radial_autocorrelation(E; dr = 1.0) == radial_autocorrelation(spikes[1:16, :], grid_positions(4, 4); dr = 1.0) ==
        radial_autocorrelation(E.record.all, E.positions; dr = 1.0)
    bins = [[1, 2, 3], [4, 5], [6], [7, 8, 9]] |> x -> reshape(x, 2, 2)
    @test isequal(efficiency(r.all, bins, 5.0), efficiency(spikes, bins, 5.0; dt = 0.1)) &&
        isequal(efficiency(r.all, bins, 5.0; dt = 0.2), efficiency(spikes, bins, 5.0; dt = 0.2))
    column(bins...) = reshape(collect(bins), :, 1)
    @test isequal(efficiency(r.some, column([3], [20], [9, 16]), 5.0), efficiency(spikes[[20, 3, 16, 9], :], column([2], [1], [4, 3]), 5.0; dt = 0.1))
    @test_throws "neurons [4] are not in this" efficiency(r.some, column([3], [4]), 5.0)
    @test_throws "outside of 1:24" efficiency(spikes, column([3], [25]), 5.0)
    swapped = [5, 2, 3, 4, 1, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]           # positions follow the recorded neurons
    lattice = solve(net, FixedStep(0.1); record = (; s = Spikes(; of = swapped)), progress = false)
    @test radial_autocorrelation(lattice; dr = 1.0).g_r ≈ radial_autocorrelation(E; dr = 1.0).g_r ≈ radial_autocorrelation(lattice[:E]; dr = 1.0).g_r

    # the recorded neurons of a subpopulation, with their numbers in the network
    @test sol[:E].record.some.neurons == [3, 16, 9] && mua(sol; name = :some, of = :E) == vec(sum(spikes[[3, 16, 9], :]; dims = 1))
    @test issubset(raster(sol[:I].record.all).ids, 17:24) && raster(sol[:I].record.all).ids .- 16 == raster(sol[:I]).ids
    @test raster(r.all).times == [c[2] * 0.1 for c in findall(spikes)] ≈ r.all.times[[c[2] for c in findall(spikes)]]

    for refused in (
            () -> mua(r.V), () -> mua(r.rate), () -> mua(r.binned), () -> susceptibility(r.n), () -> raster(r.p), () -> cv_isi(r.V), () -> temporal_average(r.rate),
            () -> power_spectrum(r.rate), () -> power_spectrum(r.binned), () -> mua(E; name = :n), () -> mua(E; name = :i), () -> mua(sol; name = :none), () -> temporal_average(sol, :w),
        )
        @test_throws ArgumentError refused()
    end
    two = solve(net, FixedStep(0.1); batch = 2, record = (; s = Spikes(), n = Aggregate(Spikes(), sum)), progress = false).record
    for f in (mua, raster, cv_isi, susceptibility, temporal_average, power_spectrum, s -> radial_autocorrelation(s, net.positions))
        @test_throws "one run" f(two.s)
    end
    @test_throws "one run" mua(two.n)
    @test_throws "one run" power_spectrum(two.n)
    @test temporal_average(two.n) == vec(sum(two.n.data; dims = 2)) ./ 2000      # one row per member
end

@testitem "only a spike monitor is selected by default" setup = [Stats] begin
    m = LIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0)
    net = DewdropNetwork(m, 1; input = 0.0, tspan = (0.0, 1.0))
    for (spec, statistic) in (
            (Probe(g -> [1.0]; n = 1), mua),
            (Aggregate(Spikes(), :sum), mua),
            (Trace(:V), power_spectrum),
        )
        sol = solve(net, FixedStep(1.0); record = (x = spec,))
        @test_throws "no spikes recorded" statistic(sol)
    end
end

# `temporal_average(sol, var)` used to stop at the FIRST trace in the record regardless of `var`, so
# asking for one variable silently returned another.
@testitem "temporal_average selects the requested variable" tags = [:fast] setup = [Stats] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    sol = solve(
        DewdropNetwork(m, 8; input = 15.0, tspan = (0.0, 50.0)), FixedStep(0.1);
        record = (V = Trace(:V), it = Trace(:itot)), progress = false
    )
    @test all(≈(15.0), temporal_average(sol, :itot))          # itot is the constant input
    @test all(<(15.0), temporal_average(sol, :V))             # V sits below it, and they differ
    @test temporal_average(sol) == temporal_average(sol, :V)  # the default is still :V
    # asking for something that was not recorded says so, and lists what was
    @test_throws ArgumentError temporal_average(sol, :refrac)
end

# `cv_isi(sol)` grouped spikes with `t[id .== n]` inside a loop over neurons, rescanning the whole
# raster once per neuron. The grouped form must give exactly the same number.
@testitem "cv_isi groups spikes in one pass" tags = [:fast] setup = [Stats] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    het = Heterogeneous(m; R = collect(range(1.0, 2.0; length = 40)))   # a spread of rates
    sol = solve(
        DewdropNetwork(het, 40; input = 15.0, tspan = (0.0, 400.0)), FixedStep(0.1);
        record = (spikes = Spikes(),), progress = false
    )
    t, id = raster(sol)
    @test !isempty(id)
    reference = let cvs = Float64[]                       # the original O(neurons × spikes) form
        for n in unique(id)
            ts = sort(t[id .== n])
            length(ts) ≥ 2 && push!(cvs, cv_isi(ts))
        end
        sum(cvs) / length(cvs)
    end
    @test cv_isi(sol) == reference
end

@testitem "sums of recorded counts do not overflow" tags = [:fast] begin
    counts = UInt16[40000 40000 1; 65535 65535 65535]
    @test Dewdrop.coarsegrain(counts, 2) == [80000; 131070;;]
    @test Dewdrop.coarsegrain(permutedims(counts), 2; dims = 1) == [80000 131070]
    @test Dewdrop.coarsegrain(Int8[100 100], 2) == [200;;]
    @test eltype(Dewdrop.coarsegrain(Float32[1 2], 2)) === Float32
    @test Dewdrop.coarsegrain(fill(typemax(UInt32), 1, 2), 2) == [2 * Int(typemax(UInt32));;]
    # the largest count of a record in `UInt16`: one spike per step
    eager = LIF(; τ = 1.0, EL = 0.0, Vθ = 0.5, Vr = 0.0, R = 1.0, tref = 0.0)
    bin = 65535
    sol = solve(DewdropNetwork(eager, 2; input = 5.0, tspan = (0.0, 2.0 * bin)), FixedStep(1.0); record = (s = Spikes(; bin),))
    record = sol.record.s.data
    @test eltype(record) === UInt16 && all(==(bin), record)
    @test Dewdrop.coarsegrain(record, 2) == reshape(sol.spike_count, :, 1) == fill(2bin, 2, 1)
end

@testitem "coarsegrain is unchanged by the traversal order" tags = [:fast] setup = [Stats] begin
    S = reshape(collect(1.0:60.0), 5, 12)
    reference = let bs = 4, nb = 3, out = zeros(5, 3)      # the original neuron-outer form
        for b in 1:nb, i in 1:5
            acc = 0.0
            for t in ((b - 1) * bs + 1):(b * bs)
                acc += S[i, t]
            end
            out[i, b] = acc
        end
        out
    end
    @test Dewdrop.coarsegrain(S, 4) == reference
    @test Dewdrop.coarsegrain(S .> 30, 4) == [count(>(30.0), S[i, ((b - 1) * 4 + 1):(b * 4)]) for i in 1:5, b in 1:3]
    @test eltype(Dewdrop.coarsegrain(S .> 30, 4)) === Int
    @test size(Dewdrop.coarsegrain(S, 5)) == (5, 2)        # the trailing remainder is discarded
end

@testitem "statistics take the sampling interval from the record" setup = [Stats] begin
    lif = LIF(; τ = 20.0, EL = -65.0, Vθ = 1.0e3, Vr = -65.0, R = 1.0, tref = 2.0)
    wave = FunctionalCurrent(t -> 5sinpi(2 * 0.01 * t))        # 10 Hz, with time in ms
    net = DewdropNetwork(lif, 2; input = 0.0, tspan = (0.0, 2000.0), stimuli = wave)
    spikes(every) = Probe(g -> fill(g.n % 20 == 0, 2); n = 2, every)       # both neurons, every 2 ms
    record = (; v = Trace(:V), v10 = Trace(:V; every = 10), a10 = Aggregate(Trace(:V), :mean; every = 10), p = spikes(1), p10 = spikes(10))
    sol = solve(net, FixedStep(0.1); record, progress = false)
    for name in (:v, :v10, :a10)
        psd, freqs = power_spectrum(sol; name)
        half = 2:(length(psd) ÷ 2)
        @test freqs[half[argmax(psd[half])]] ≈ 0.01
    end
    for name in (:p, :p10)
        bins = mua(sol; name, bin = 100.0)
        @test length(bins) == 20
        @test susceptibility(sol; name, bin = 100.0) == 0      # both neurons are active in every bin
    end
    @test_throws "shorter than the time between" mua(sol; name = :p10, bin = 0.1)
end

@testitem "mua counts a sum of spikes and refuses a mean or a sum of signals" setup = [Stats] begin
    lif = LIF(; τ = 1.0, EL = 0.0, Vθ = 0.5, Vr = 0.0, R = 1.0, tref = 0.0)
    net = DewdropNetwork(lif, 3; input = [0.25, 1.0, 0.0], tspan = (0, 4), subpops = (; E = 1:2))
    alg = FixedStep(1.0)
    record = (;
        s = Spikes(), count = Aggregate(Spikes(; of = :E), sum), fraction = Aggregate(Spikes(), :mean),
        voltage = Aggregate(Trace(:V), :sum), current = Aggregate(Trace(:itot), :mean),
        binned = Aggregate(Spikes(), sum; bin = 2),
    )
    sol = solve(net, alg; record)
    @test mua(sol; name = :count, bin = 2) == mua(sol; of = :E, bin = 2) == [2, 2]
    @test_throws "no `count` recorded for the neurons of `:E`" mua(sol; name = :count, of = :E)
    @test_throws "unbinned" mua(sol; name = :binned)
    for name in (:fraction, :voltage, :current)
        @test_throws "Aggregate(Spikes(), sum)" mua(sol; name)
        @test_throws ArgumentError susceptibility(sol; name)
        @test power_spectrum(sol; name) == power_spectrum(sol.record[name].data; dt = sol.dt)
    end

    members = batch([net, net])
    block = solve(members, alg; mode = :block, record = (; a = Aggregate(Spikes(; of = :member2), sum), record.voltage)).raw
    @test mua(block; name = :a) == mua(sol)
    both = solve(members, alg; mode = :block, record = (; n = Aggregate(Spikes(), sum))).raw.record.n       # a row per member
    @test both.monitor == Aggregate(Spikes(), sum) && both == repeat(sum(sol.record.s; dims = 1), 2)
    @test_throws "one run" mua(both)
    for run in (sol, block, solve(members, alg; mode = :multirun, record).raw...)
        @test_throws ArgumentError mua(run; name = :voltage)
    end
end
