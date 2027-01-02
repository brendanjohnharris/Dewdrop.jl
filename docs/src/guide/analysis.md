```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# Analysis and observables

Dewdrop separates two ways of computing statistics from a run:

- **Post-hoc host observables** ([`src/Stats.jl`](https://github.com/brendanjohnharris/Dewdrop.jl/blob/main/src/Stats.jl)):
  pure functions of a [`DewdropSolution`](@ref), a [`Record`](@ref), or a raw raster matrix that run on the host
  *after* the integration finishes, from the recorded [`Trace`](@ref)/[`Spikes`](@ref) data and the
  per-neuron positions.
- **Streaming device reducers** ([`MADev`](@ref), [`Welch`](@ref), [`SpikeRate`](@ref),
  [`Fano`](@ref)): monitors that fold each per-step sample into a fixed-size accumulator *during*
  the run, on whatever [architecture](backends.md) the state lives on, so the full trace is never
  materialised.

The first group is convenient and exact over an already-recorded trace; the second avoids storing a
trace at all, at the cost of fixing the statistic before the run.

## Host observables

These are the spatial-network measures ported from the reference `stats.py` and cross-validated
against it. Each takes a Neuron×Time raster `S` (Dewdrop's recording orientation), a record, which knows its time
step, or a solution:

```julia
sol = solve(prob, FixedStep(0.1); record = (spikes = Spikes(), V = Trace(:V)))    # see the guide to recording

mua(sol.record.spikes; bin = 1.0)     # a record
mua(sol; bin = 1.0)                   # the first `Spikes()` of the solution; `name = :spikes` picks one
mua(sol[:E]; bin = 1.0)               # a subpopulation, as with `of = :E`
```

In the table, `sol` stands for a solution, a subpopulation of it, or a record. `of` and `name` go with a solution.

| observable | computes | inputs → output |
|---|---|---|
| [`coarsegrain`](@ref) (`Dewdrop.coarsegrain`) | sums a matrix into non-overlapping bins of width `binsize` along `dims` (default the time axis); trailing remainder discarded | `(S, binsize; dims=2)` → `Matrix` |
| [`susceptibility`](@ref) | population susceptibility `χ = ⟨ρ²⟩_t − ⟨ρ⟩_t²` of the active fraction `ρ(t)` (large when synchronous, small when asynchronous) | `(sol; bin, of)` → scalar |
| [`mua`](@ref) | multi-unit activity: population spike count per time bin (sum over neurons) | `(sol; bin, of)` → `Vector` |
| [`temporal_average`](@ref) | per-unit time average of a trace (e.g. mean membrane potential) | `(sol, var=:V; of)` → `Vector` |
| [`grand_distribution`](@ref) | histogram of all values in `X` into `nbins` equal-width bins | `(X, nbins)` → `(; counts, centers)` |
| [`cv_isi`](@ref) | coefficient of variation of inter-spike intervals, averaged over neurons | `(sol; of)` → `Float64` |
| [`power_spectrum`](@ref) | Bartlett-averaged PSD of the raster (periodogram per segment, averaged over segments and neurons) | `(sol; n_segments, of)` → `(; psd, freqs)` |
| [`efficiency`](@ref) | spatial coding efficiency per time bin `η = n·H/C` (entropy of the spatial spike distribution over energy cost) | `(S, bin_indices, tau; dt)` or `(record, bin_indices, tau)` → `Vector` |
| [`radial_autocorrelation`](@ref) | radially-averaged 2-D spatial autocorrelation of each frame on a rectangular lattice | `(sol; dr, of)` or `(record, positions; dr)` → `(; g_r, r_bins)` |

The recording must be unbinned (`bin = 1`). A `Probe` can supply a custom
reduction. Its function determines what the values mean.

| Statistic | Recordings besides `Spikes()` |
|---|---|
| `mua` | `Aggregate(Spikes(), sum)` or a probe returning spike counts. A mean gives a fraction. |
| `susceptibility` | A probe returning spikes per neuron. The active fraction needs individual neurons in each bin. |
| `radial_autocorrelation` | A probe with one row per grid site in the order of the positions. |
| `power_spectrum` | Any trace, probe, or aggregate, including sums and means of voltages or spikes. |

A subpopulation has the neurons of it that were recorded, and no part of an aggregate or a probe. For a population
sum, select the neurons when recording, as in `Aggregate(Spikes(of = :E), sum)`.
`mua` and `susceptibility` take `bin` in time units to group the recorded samples.

```julia
chi = susceptibility(sol[:E]; bin = 1.0)         # bin in time units, excitatory subpop
m   = mua(sol; bin = 1.0)                        # population count per 1.0-unit bin
psd, f = power_spectrum(sol; n_segments = 8)     # Bartlett over 8 segments
```

The spectral measures ([`power_spectrum`](@ref), [`radial_autocorrelation`](@ref)) transform through
FFTW, the same dependency the streaming [`Welch`](@ref) reducer uses. They run on the host at analysis
time, so nothing about them reaches the step loop.

Several observables are plain functions of arrays, callable directly:

```jldoctest
julia> counts, centers = grand_distribution([1.0, 1.0, 2.0, 3.0, 3.0, 3.0], 3);

julia> counts
3-element Vector{Int64}:
 2
 1
 3

julia> cv_isi([1.0, 2.0, 3.0, 4.0, 5.0])   # perfectly regular ISIs -> CV 0
0.0
```

### Positions travel onto the solution

The spatial measures need geometry. Positions set on the [`DewdropNetwork`](@ref) (via `positions =`,
or laid out with [`grid_positions`](@ref) / [`random_positions`](@ref); see
[connectivity & space](connectivity.md)) are host-side metadata that travel onto the solution as
`sol.positions`, kept host-resident even on a GPU run. [`radial_autocorrelation`](@ref) reads them
directly:

```julia
net = network(; arch = CPU(), tspan = (0.0, 1000.0))
population!(net, :pop, FNSNeuron(), 64 * 64; positions = grid_positions(64, 64))
# ...
sol = solve(build(net), FixedStep(0.1); record = (spikes = Spikes(),))
g_r, r = radial_autocorrelation(sol; dr = 0.05)   # uses sol.positions; needs a full rectangular grid
```

[`radial_autocorrelation`](@ref) errors if the solution carries no positions, or if the sites do not
form a full, evenly-spaced rectangular grid. [`efficiency`](@ref) takes its spatial grouping
explicitly as a `bin_indices` matrix (each entry the neuron indices in one spatial bin) rather than
reading `sol.positions`.

## Streaming device reducers

The reducers ([`MADev`](@ref), [`Welch`](@ref), [`SpikeRate`](@ref), [`Fano`](@ref)) are temporal
statistics computed *during* the run. Each consumes one sample per recorded step and accumulates a
reduced result on-device in a fixed ring or segment buffer (`O(maxlag)` or `O(nfft)`). The samples are never
stored; only [`Fano`](@ref) keeps a table that grows with the run, of the steps at which its windows close (at most
one integer per step and timescale, and one more per step, for all neurons together). They are the on-device
analogues of the corresponding `TimeseriesTools` estimators, and run on CPU or GPU through the same code.

Use them when the trace itself is too large to store (a long run over many (neuron, member) cells)
and you only want the temporal statistic. Each result has one row per selected neuron and
one column per member. A single run keeps the same shape as a [batch](batching.md) of one
(`B = 1`). Lags, frequencies, or timescales occupy the last axis.

| reducer | computes | result |
|---|---|---|
| [`MADev`](@ref) | `p=1` mean-absolute-displacement of `var` at integer step `lags`, in the order given | `(n_out, B, nlags)` |
| [`Welch`](@ref) | Hann-windowed, 50%-overlap Welch power spectrum of `var` (mean removed), minimum frequency `f_min` | `(n_out, B, nfreq)` |
| [`SpikeRate`](@ref) | per-(neuron, member) mean firing rate (total spikes / observation time) | `(n_out, B)` |
| [`Fano`](@ref) | per-(neuron, member) Fano factor curve (variance/mean of spike counts in width-`τ` windows) at `taus` | `(n_out, B, ntau)` |

```julia
record = (
    md   = MADev(:V; lags = 1:50, transient = 100),
    psd  = Welch(:itot; f_min = 1.0),
    rate = SpikeRate(),
    ff   = Fano(taus = [1.0, 2.0, 4.0]),
)
```

Common keywords: `of` restricts to a subpopulation; `transient` skips the first N steps of the run.
`MADev` and `Welch` also take `every`, which records every Nth step (so the effective rate is
`fs = 1/(every·dt)`, which sets `Welch`'s `nfft`: `ceil(fs/f_min)`, rounded up to an even number).
`SpikeRate` and `Fano` refuse `every > 1`, since a stride drops spikes. `MADev` lags are in recorded-step counts.

`Fano` `taus` are in the same time units as `dt`, and each must be at least `dt`. Window `j = 0, 1, …`
of width `τ` holds the steps that start in `[jτ, (j+1)τ)`, timed from the first recorded step, so a `τ`
that is a multiple of `dt` gives windows of `τ/dt` steps. Every window that the run completes counts.

The FFT in `Welch` requires a `Float32` or `Float64` network.

The two groups answer different questions. Reach for the host observables when you have the trace and
want a spatial or population summary after the fact; reach for the reducers when storing the trace is
the bottleneck and a fixed temporal statistic is all you need.
