# * Statistical observables (analysis layer): spatial-network measures,
# operating on the recorded traces of a `DewdropSolution`. Two layers: matrix-core functions over a
# Neuron×Time raster `S` (Dewdrop's recording orientation), and
# `sol`-based wrappers that pull the `Spikes`/`Trace` data, the time step, positions, and the
# named-subpopulation registry (`of = :E`) from the solution. These are host-side analysis, not engine
# work: pure functions of recorded output.

using FFTW: fft, ifft

# population mean / variance without a Statistics dependency (population variance, ÷N, the
# `mean(x²) − mean(x)²` form used by the susceptibility measure).
@inline _mean(x) = sum(x) / length(x)
@inline _popvar(x) = (μ = _mean(x); _mean(abs2.(x .- μ)))

# numpy `fftfreq(n, d)`: [0, 1, …, ⌈n/2⌉-1, -⌊n/2⌋, …, -1] / (n·d). Not `AbstractFFTs.fftfreq`, whose
# second argument is a sampling rate rather than a spacing.
function _fftfreq(n::Integer, d = 1.0)
    f = Vector{typeof(1.0 / (n * d))}(undef, n)          # with a unit if `d` has one
    half = (n - 1) ÷ 2 + 1                       # number of non-negative frequencies
    @inbounds for k in 0:(half - 1)
        f[k + 1] = k / (n * d)
    end
    @inbounds for (i, k) in enumerate(-(n ÷ 2):-1)
        f[half + i] = k / (n * d)
    end
    return f
end

# A named probe can supply a raster. Only its caller knows what the function returns.
_spike_raster(sol::DewdropSolution; kw...) = first(_sampled_raster(sol; kw...))
# The raster, and the time between its columns, which `every` makes longer than a step.
function _sampled_raster(sol::DewdropSolution; of = :all, name = nothing, kinds = (:spikes, :probe))
    res = _find_spikes(sol.record, name, kinds)
    res === nothing && throw(ArgumentError("no spikes recorded: pass `record = (spikes = Spikes(),)` to `solve`"))
    _require_unbinned(res, "this statistic")
    data = res.data                                   # (neuron × time), over the recorded set res.idx
    interval = res.every * sol.dt
    of === :all && return data, interval
    r = _subrange(sol.subpops, of)
    res.idx isa Colon || throw(ArgumentError("subpop slicing (`of = :$of`) needs a full `Spikes()` recording (idx = :all)"))
    return view(data, r, :), interval
end
# `bin` is in units of time. A bin holds at least one sample, so a finer one than the record allows is refused.
function _bin_samples(S, interval, bin)
    k = round(Int, to_time(bin) / to_time(interval))
    k ≥ 1 || throw(ArgumentError("`bin = $bin` is shorter than the time between recorded samples ($interval)"))
    return coarsegrain(S, k; dims = 2)
end

"""
    coarsegrain(S, binsize; dims=2) -> Matrix

Sum a matrix into non-overlapping bins of width `binsize` along `dims` (default the time axis, dim 2
for a Neuron×Time raster); the trailing remainder is discarded.
"""
function coarsegrain(S::AbstractMatrix, binsize::Integer; dims::Integer = 2)
    bs = Int(binsize)
    bs ≥ 1 || throw(ArgumentError("binsize must be ≥ 1 (got $bs)"))
    T = eltype(S) === Bool ? Int : eltype(S)
    if dims == 2
        nb = size(S, 2) ÷ bs
        out = zeros(T, size(S, 1), nb)
        # neuron-innermost: `S` is column-major, so accumulating a whole column at a time walks it
        # contiguously. Each `out[i, b]` still sums its bin's steps in ascending order.
        @inbounds for b in 1:nb, t in ((b - 1) * bs + 1):(b * bs), i in 1:size(S, 1)
            out[i, b] += S[i, t]
        end
        return out
    elseif dims == 1
        nb = size(S, 1) ÷ bs
        out = zeros(T, nb, size(S, 2))
        @inbounds for j in 1:size(S, 2), b in 1:nb
            acc = zero(T)
            for i in ((b - 1) * bs + 1):(b * bs)
                acc += S[i, j]
            end
            out[b, j] = acc
        end
        return out
    end
    throw(ArgumentError("dims must be 1 or 2 (got $dims)"))
end
# Not exported: TimeseriesBase exports a `coarsegrain` that means something else (take every second
# element and stack them into a new dimension), so exporting this would make the bare name ambiguous
# for anyone using both. Call it as `Dewdrop.coarsegrain`.

"""
    susceptibility(S) -> χ
    susceptibility(sol; bin=nothing, of=:all, name=nothing) -> χ

Population susceptibility `χ = ⟨ρ²⟩_t − ⟨ρ⟩_t²`, where `ρ(t)` is the fraction of active neurons at
time `t` of a Neuron×Time raster `S` (the variance of the population activity fraction: large in a
synchronous regime, small in an asynchronous one). `bin` (in time units) coarse-grains time first.
Use unbinned `Spikes()` or name a `Probe` that records spikes per neuron. An aggregate loses the neuron axis.
"""
function susceptibility(S::AbstractMatrix)
    nN, nt = size(S)
    ρ = Vector{Float64}(undef, nt)
    @inbounds for t in 1:nt
        c = 0
        for i in 1:nN
            c += (S[i, t] > 0)
        end
        ρ[t] = c / nN
    end
    return _popvar(ρ)
end
function susceptibility(sol::DewdropSolution; bin = nothing, of = :all, name = nothing)
    S, interval = _sampled_raster(sol; of = of, name = name)
    bin === nothing || (S = _bin_samples(S, interval, bin))
    return susceptibility(S)
end
export susceptibility

"""
    mua(S) -> Vector
    mua(sol; bin=nothing, of=:all, name=nothing) -> Vector

Multi-unit activity: the population spike count per time bin (sum over neurons of a Neuron×Time
raster). `bin` (in time units) coarse-grains time first. The default recording is the first `Spikes()`.
Use `name` to select a spike raster, `Aggregate(Spikes(), sum)`, or a `Probe` that returns spike counts.
Record with `bin = 1`. For a sum over a subpopulation, set `of` on the inner `Spikes`.
"""
mua(S::AbstractMatrix) = vec(sum(S; dims = 1))
function mua(sol::DewdropSolution; bin = nothing, of = :all, name = nothing)
    name === nothing || sol.record[name].kind !== :aggregate || sol.record[name].spike_reducer === :sum || throw(
        ArgumentError("`record.$name` does not hold spike counts. For `mua`, record `Spikes()` or `Aggregate(Spikes(), sum)`.")
    )
    S, interval = _sampled_raster(sol; of, name, kinds = (:spikes, :probe, :aggregate))
    bin === nothing || (S = _bin_samples(S, interval, bin))
    return mua(S)
end
export mua

"""
    temporal_average(M) -> Vector
    temporal_average(sol, var=:V; of=:all) -> Vector

Per-unit average over time of a Neuron×Time trace `M` (e.g. the mean membrane potential). The
`sol` form reads the recorded `var` trace (`Trace(var)`).
"""
temporal_average(M::AbstractMatrix) = vec(sum(M; dims = 2)) ./ size(M, 2)
function temporal_average(sol::DewdropSolution, var::Symbol = :V; of = :all)
    res = nothing
    for r in values(sol.record)
        (r.kind === :trace && r.var === var) && (res = r; break)
    end
    if res === nothing
        traced = [String(r.var) for r in values(sol.record) if r.kind === :trace]
        throw(
            ArgumentError(
                isempty(traced) ?
                    "no trace recorded: pass e.g. `record = (V = Trace(:$var),)` to `solve`" :
                    "no trace of :$var was recorded (recorded traces: $(join(traced, ", ")))"
            )
        )
    end
    data = res.data
    of === :all && return temporal_average(data)
    r = _subrange(sol.subpops, of)
    res.idx isa Colon || throw(ArgumentError("subpop slicing needs a full `Trace($var)` recording"))
    return temporal_average(@view data[r, :])
end
export temporal_average

"""
    grand_distribution(X, nbins) -> (counts, centers)

Histogram of all values in `X` into `nbins` equal-width bins spanning `[min, max]`; returns the bin
counts and bin centres.
"""
function grand_distribution(X, nbins::Integer)
    nbins ≥ 1 || throw(ArgumentError("nbins must be ≥ 1"))
    lo = float(minimum(X))                       # may have a unit, as do the centers
    hi = float(maximum(X))
    bw = (hi - lo) / nbins
    edges = range(lo, hi; length = nbins + 1)
    centers = [(edges[i] + edges[i + 1]) / 2 for i in 1:nbins]
    counts = zeros(Int, nbins)
    for x in X
        idx = iszero(bw) ? 1 : clamp(floor(Int, (x - lo) / bw) + 1, 1, nbins)
        counts[idx] += 1
    end
    return counts, centers   # `centers` is already a Vector from the comprehension
end
export grand_distribution

"""
    cv_isi(times) -> Float64
    cv_isi(sol; of=:all) -> Float64

Coefficient of variation of inter-spike intervals (population std ÷ mean of the ISIs). The `times`
form takes one neuron's sorted spike times; the `sol` form averages the per-neuron CV-ISI over
neurons in subpopulation `of` (neurons with < 2 spikes are skipped). NaN if undefined.
"""
function cv_isi(times::AbstractVector)
    length(times) < 2 && return NaN
    isis = diff(sort(times))
    μ = _mean(isis)
    iszero(μ) && return NaN
    return sqrt(_popvar(isis)) / μ
end
function cv_isi(sol::DewdropSolution; of = :all, name = nothing)
    t, id = raster(sol; of = of, name = name)
    isempty(id) && return NaN
    # Group by neuron in one pass. `t[id .== n]` inside a loop over neurons rescans the whole spike
    # list for every neuron, i.e. O(neurons × spikes); `unique` keeps the visiting order, so the mean
    # is taken over the same sequence as before.
    order = unique(id)
    groups = Dict(n => Float64[] for n in order)
    for k in eachindex(id)
        push!(groups[id[k]], to_time(t[k]))
    end
    cvs = Float64[]
    for n in order
        ts = groups[n]
        length(ts) ≥ 2 && push!(cvs, cv_isi(ts))    # `cv_isi(times)` sorts internally
    end
    return isempty(cvs) ? NaN : _mean(cvs)
end
export cv_isi

"""
    power_spectrum(S; n_segments=1, dt=1.0) -> (psd, freqs)
    power_spectrum(sol; n_segments=1, of=:all, name=nothing) -> (psd, freqs)

Bartlett-averaged power spectral density of a Neuron×Time raster: split time into `n_segments`
segments, form the periodogram `|FFT|²/seg` of each, average over segments and neurons. Returns the
PSD and the `fftfreq` frequency axis (from the segment length and `dt`). The `sol` form takes `dt` from the record,
so a stride (`every`) lowers the highest frequency but moves no peak. Use `name` to select an unbinned
`Trace`, `Spikes`, `Probe`, or `Aggregate` of any signal.

`dt` sets the frequency axis only; the periodogram is not scaled by it, so the values are per-bin
power rather than a density per unit frequency. This follows the reference `stats.py` (see
`test/simulator_comparisons/stats_validation`), against which this function is cross-validated.
"""
function power_spectrum(S::AbstractMatrix; n_segments::Integer = 1, dt = 1.0)
    to_time(dt)                                          # refuses another dimension
    one_S = oneunit(eltype(S))                           # a record with units gives their square
    nN, Tn = size(S)
    seg = Tn ÷ Int(n_segments)
    seg ≥ 1 || throw(ArgumentError("n_segments = $n_segments too large for $Tn time steps"))
    psd = zeros(Float64, seg)
    @inbounds for i in 1:nN, s in 1:n_segments
        F = fft(Float64.((@view S[i, ((s - 1) * seg + 1):(s * seg)]) ./ one_S))
        for k in 1:seg
            psd[k] += abs2(F[k]) / seg
        end
    end
    psd ./= (Int(n_segments) * nN)
    return psd .* one_S^2, _fftfreq(seg, dt)
end
function power_spectrum(sol::DewdropSolution; n_segments::Integer = 1, of = :all, name = nothing)
    S, interval = _sampled_raster(sol; of, name, kinds = (:spikes, :probe, :aggregate, :trace))
    return power_spectrum(S; n_segments = n_segments, dt = interval)
end
export power_spectrum

"""
    efficiency(S, bin_indices, tau; dt=1.0) -> Vector

Spatial coding efficiency per time bin: coarse-grain time by `tau`, group neurons into spatial bins
(`bin_indices[i,j]` is a vector of neuron indices in spatial bin `(i,j)`), form the spatial spike
distribution per time bin, its entropy `H`, and the energy cost `C` (total spikes); `η = n·H/C`
(`n` = neuron count).

`H` is the SUM over the second spatial axis of the entropies of each column, each normalised within
its own column; it is not the entropy of the joint 2D distribution. This follows the reference
`stats.py` (see `test/simulator_comparisons/stats_validation`), against which this function is
cross-validated.
"""
function efficiency(S::AbstractMatrix, bin_indices::AbstractMatrix{<:AbstractVector{<:Integer}}, tau; dt = 1.0)
    tbinned = coarsegrain(S, round(Int, to_time(tau) / to_time(dt)); dims = 2)        # neuron × n_tbins
    nbx, nby = size(bin_indices)
    ntb = size(tbinned, 2)
    xbinned = zeros(Float64, nbx, nby, ntb)
    @inbounds for i in 1:nbx, j in 1:nby, t in 1:ntb
        acc = 0.0
        for n in bin_indices[i, j]
            acc += tbinned[n, t]
        end
        xbinned[i, j, t] = acc
    end
    H = zeros(Float64, ntb)
    @inbounds for t in 1:ntb
        for j in 1:nby                                              # normalise over the first spatial axis (i)
            col = 0.0
            for i in 1:nbx
                col += xbinned[i, j, t]
            end
            for i in 1:nbx
                p = col == 0 ? 0.0 : xbinned[i, j, t] / col
                H[t] -= p * log(p + 1.0e-10)
            end
        end
    end
    C = vec(sum(tbinned; dims = 1))                                 # energy cost: total spikes per time bin
    n = size(S, 1)
    return n .* H ./ C
end
export efficiency

"""
    radial_autocorrelation(S, positions; dr=0.05) -> (g_r, r_bins)
    radial_autocorrelation(sol; dr=0.05, of=:all, name=nothing) -> (g_r, r_bins)

Radially-averaged spatial autocorrelation of a Neuron×Time raster on a rectangular lattice
(`positions` a flat list of `(x, y)` site coordinates). Each time frame is reshaped to the grid, its
2-D autocorrelation computed by FFT (`C = ifft2(|fft2(f₀)|²)/(XY)`, normalised to `C(0)=1`),
radially averaged into shells of width `dr`, then averaged over the variance-nonzero frames. Returns
the radial profile `g_r` (with `g_r[1] ≈ 1`) and the shell left-edges. Requires a full rectangular, evenly-spaced grid.
Use unbinned `Spikes()` or name an unbinned `Probe` with one row per site in grid order.
"""
function radial_autocorrelation(S::AbstractMatrix, positions; dr = 0.05)
    positions, dr = to_length(positions), to_length(dr)
    xs = sort(unique(first.(positions)))
    ys = sort(unique(last.(positions)))
    X, Y = length(xs), length(ys)
    X * Y == length(positions) || throw(ArgumentError("positions do not form a full rectangular grid"))
    dx = X > 1 ? xs[2] - xs[1] : 1.0
    dy = Y > 1 ? ys[2] - ys[1] : 1.0
    (X > 1 && !all(≈(dx), diff(xs))) && throw(ArgumentError("x coordinates are not evenly spaced"))
    (Y > 1 && !all(≈(dy), diff(ys))) && throw(ArgumentError("y coordinates are not evenly spaced"))
    xpos = Dict(x => i for (i, x) in enumerate(xs))
    ypos = Dict(y => j for (j, y) in enumerate(ys))
    ix = [xpos[p[1]] for p in positions]
    iy = [ypos[p[2]] for p in positions]

    # lag-space radial distance grid (fftfreq wrap-around), and the shell each lag belongs to
    lagx = _fftfreq(X) .* (X * dx)
    lagy = _fftfreq(Y) .* (Y * dy)
    dist = [sqrt(lagx[i]^2 + lagy[j]^2) for i in 1:X, j in 1:Y]
    flat_dist = vec(dist)
    maxr = maximum(flat_dist)
    r_bins = collect(0.0:dr:(maxr + dr))
    shell = [searchsortedlast(r_bins, d) for d in flat_dist]        # 1-based shell index (digitize)
    counts = zeros(Int, length(r_bins))
    for s in shell
        (1 ≤ s ≤ length(r_bins)) && (counts[s] += 1)
    end

    nN, Tn = size(S)
    nN == length(positions) || throw(ArgumentError("raster has $nN neurons but $(length(positions)) positions"))
    profiles = Vector{Vector{Float64}}()
    for t in 1:Tn
        grid = zeros(Float64, X, Y)
        @inbounds for k in 1:nN
            grid[ix[k], iy[k]] = S[k, t]
        end
        f0 = grid .- _mean(grid)
        var = _mean(abs2.(f0))
        var > 0 || continue                                         # skip empty / variance-zero frames
        F = fft(f0)
        C = real.(ifft(abs2.(F)))
        Cn = C ./ C[1, 1]                                           # normalise C(0) = 1
        flatC = vec(Cn)
        sums = zeros(Float64, length(r_bins))
        @inbounds for e in 1:length(flatC)
            s = shell[e]
            (1 ≤ s ≤ length(r_bins)) && (sums[s] += flatC[e])
        end
        push!(profiles, sums ./ max.(counts, 1))
    end
    isempty(profiles) && throw(ArgumentError("all frames were variance-zero: nothing to average"))
    g_r = [mean(getindex.(profiles, k)) for k in 1:length(r_bins)]
    return (; g_r, r_bins)
end
function radial_autocorrelation(sol::DewdropSolution; dr = 0.05, of = :all, name = nothing)
    sol.positions === nothing && throw(ArgumentError("the solution carries no positions: build with `positions = …`"))
    S = _spike_raster(sol; of = of, name = name)
    pos = of === :all ? sol.positions : sol.positions[_subrange(sol.subpops, of)]
    return radial_autocorrelation(S, pos; dr = dr)
end
export radial_autocorrelation
