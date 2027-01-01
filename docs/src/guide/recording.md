```@meta
CurrentModule = Dewdrop
```

# Recording and outputs

Recording is opt-in: by default a run keeps only the final state and an always-on per-unit spike
count (so [`firing_rate`](@ref) costs nothing). Anything time-resolved is requested with the
`record` keyword to [`solve`](@ref) (or [`init`](@ref)), a NamedTuple mapping a name you choose to a
monitor:

```julia
sol = solve(prob, FixedStep(0.1); record = (V = Trace(:V), spikes = Spikes()))
sol.record.V             # a Neuron × Time matrix of membrane potentials
sol.record.spikes        # a Neuron × Time boolean raster
```

Each is a [`Record`](@ref), an array that also knows the time of each column and the neuron of each row:

```julia
using Statistics
(; V, spikes) = sol.record
mean(V; dims = 2)        # works as any other array
V.times, V.neurons       # the axes
mua(spikes; bin = 1.0)   # the analysis functions take the time step from it
V.data                   # the plain array, for example to multiply large matrices
```

## Recordings over time

Each of these monitors stores samples on the network's [architecture](backends.md).
On a [`GPU`](@ref) it copies a window of up to 1,024 columns to the host at a time.
The table gives the shapes for a single run.

| monitor | records | shape of `sol.record.<name>` |
|---|---|---|
| [`Trace`](@ref)`(var; of, projection, every, bin)` | a per-unit state, synaptic, or accumulator variable | `Neuron × Time` |
| [`Spikes`](@ref)`(; of, bin)` | the spike mask, or spike counts if `bin > 1` | `Neuron × Time` (`Bool`, `UInt16`, or `UInt32`) |
| [`Aggregate`](@ref)`(inner, reducer; every, bin)` | an inner monitor reduced over its units, one scalar per step | `1 × Time` |
| [`Probe`](@ref)`(f; n, every, bin)` | an arbitrary `f(integrator)` returning a length-`n` vector | `n × Time` |

[`Trace`](@ref) reads a state-variable column by symbol (`Trace(:V)`, `Trace(:refrac)`). The same
constructor reaches two other sources: the dense membrane accumulators with `Trace(:gtot)` /
`Trace(:itot)`, and a synaptic variable of projection `i` with `Trace(:g_decay; projection = i)`.
The synapse form of [`drive!`](@ref) appends a projection, which is recorded in the same way.
All backends can record these variables, including [`Differentiable`](@ref).

[`Aggregate`](@ref) wraps an inner [`Trace`](@ref) or [`Spikes`](@ref) and collapses its selected
units to one scalar per step. The `reducer` is `sum` (or `:sum`) or `:mean`.
For example,
`Aggregate(Spikes(), sum)` is the population spike count per step and `Aggregate(Trace(:V), :mean)`
the population mean voltage. Anything beyond sum/mean goes through [`Probe`](@ref).

In a [batch](batching.md) of `B` members, `Trace` and `Spikes` return `Neuron × B × Time` and
`Aggregate` returns `B × Time`. On the CPU each member sums the selected units in the same
order as its own run with the same `of`. A GPU sums in parallel in a different order, so the
last digits of a floating-point sum or mean can differ from the CPU.

[`Probe`](@ref) records a derived quantity in a single run, and is refused with `batch = B`.
`f(integrator)` must return a length-`n` vector each step. On a GPU use broadcasts or reductions
and avoid scalar indexing.

## Selecting units and stride

Use `of` to select neurons and either `every` or `bin` to coarsen the time axis.

- `of = :all` (the default) records every unit.
- `of = [1, 5, 9]` records an explicit vector of indices in `1:N` (for a Boolean mask, `findall(mask)`).
- `of = :E` records a named subpopulation; the symbol resolves against the registry built by the
  [network builder](networks.md), and an unknown name errors with the available names listed.
- `every = k` samples once every `k` steps, so the recorded array has `cld(nsteps, k)` columns. A stride
  drops spikes, so [`Spikes`](@ref) and an [`Aggregate`](@ref) of spikes refuse `every > 1`; a [`Probe`](@ref)
  that reads `spiked` sees the spikes of the sampled steps alone.
- `bin = k` reduces each complete window of `k` steps to one of `fld(nsteps, k)` columns: spikes are summed
  by [`Spikes`](@ref) and [`Aggregate`](@ref), and all other quantities are averaged.

```julia
sol = solve(prob, FixedStep(0.1);
    record = (Ve = Trace(:V; of = :E, every = 10),   # E voltages, downsampled 10×
              rate = Aggregate(Spikes(of = :E), sum),  # E spike count per step
              spikes = Spikes()))                      # full raster
```

## Temporal statistics

To keep a statistic without storing a trace, pass [`MADev`](@ref), [`Welch`](@ref),
[`SpikeRate`](@ref), or [`Fano`](@ref) in `record`. Each result keeps its member axis even
in a single run. For example, `SpikeRate()` returns an `N × 1` matrix for a single run and
an `N × B` matrix for a batch. See [streaming device reducers](analysis.md#Streaming-device-reducers)
for the other shapes and options.

## The solution

[`solve`](@ref) returns a [`DewdropSolution`](@ref). Its fields:

| field | meaning |
|---|---|
| `state` | the final SoA state (a `Population`) |
| `spike_count` | per-unit spike total (always recorded) |
| `nsteps`, `dt`, `tspan` | the fixed-step window: `tspan` runs from `t0` to `t0 + nsteps · dt` |
| `record` | a NamedTuple of the requested monitors' results, keyed by your names |
| `subpops` | the named-subpopulation registry |
| `positions` | per-neuron positions, or `nothing` |

Helpers read these without you indexing the raw arrays:

```julia
firing_rate(sol)            # spike_count ./ duration(sol), per unit
firing_rate(sol, :E)        # restricted to a named subpopulation
Dewdrop.duration(sol)       # nsteps · dt
times, ids = raster(sol)    # spike events from a Spikes() monitor
times, ids = raster(sol; of = :E)   # restricted to :E, ids rebased into 1:|E|
```

[`duration`](@ref) is the simulated time and [`firing_rate`](@ref) is per-unit rate in inverse units
of `dt`. [`raster`](@ref) flattens a recorded [`Spikes`](@ref) monitor into the parallel vectors `times` and `ids`;
with no `name` it uses the first spike monitor, `name` picks a specific one, and `of` restricts to a
subpopulation. [`with_units`](@ref) attaches `Unitful` units to a solution and so to what these functions return
(see [units](units.md)).

## Named subpopulations

Indexing a solution by a subpopulation symbol returns a [`SubSolution`](@ref), a lightweight view
(no copy) over that subpopulation's range:

```julia
sub = sol[:E]               # SubSolution over the E range
firing_rate(sub)            # per-unit rate of E
Dewdrop.duration(sub)       # same window as the parent
mua(sub; bin = 1.0)         # the same as mua(sol; of = :E, bin = 1.0)
sub.record.V                # the voltages of E
```

[`SubSolution`](@ref) holds the subpopulation's `state`, `spike_count`, and `positions`, and its
recorded neurons. The [analysis functions](analysis.md), the [plots](plotting.md), and `Timeseries` take it as they take a
solution.

- If a monitor recorded some of the neurons, as with `of = 1:5`, `sol[:E]` has those of them that are in `:E`.
- A record without a neuron of `:E` is left out, so `raster(sol[:E])` reads the first [`Spikes`](@ref) that has one.
- An [`Aggregate`](@ref) and a [`Probe`](@ref) are left out. Set `of` in the monitor inside the `Aggregate` instead.

## Labelled outputs (TimeseriesBase)

Loading TimeseriesBase activates an extension that wraps recorded arrays in `ToolsArray`s with real
axes (`Time`, `Neuron`), so traces and rasters plot with proper axes. Times and values have physical units if the
solution does ([`with_units`](@ref)):

```julia
using TimeseriesBase
Timeseries(sol, :V)             # a per-unit Trace → Time × Neuron
Timeseries(sol, :V; of = :E)    # restricted to subpopulation E, as is Timeseries(sol[:E], :V)
Timeseries(sol.record.V)        # a record knows its axes
Timeseries(sol, :rate)          # an Aggregate → a univariate Time series
spiketrain(sol, :spikes)        # a Spikes monitor → Neuron × Time, binary unless it has a `bin`
```

A `Population × Var` nested array (the WRCircuit `bpformat` shape) follows from passing a vector of
subpopulation names:

```julia
Timeseries(sol, [:E, :I]; vars = [:V])   # Population × Var of Time × Neuron cells
```

Select the dimensions `Neuron` and `Population` by name, as in `dims(X, :Population)` or `V[Neuron = At(3)]`.
