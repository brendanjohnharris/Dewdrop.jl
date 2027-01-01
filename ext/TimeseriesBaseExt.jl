module TimeseriesBaseExt

# Optional labeled outputs: wrap a `DewdropSolution`'s recorded arrays in TimeseriesBase
# `ToolsArray`s carrying meaningful dimensions (`Time`, `Neuron`), so traces and rasters display,
# plot and analyse with proper axes. The core stays plain-array; `using TimeseriesBase` activates
# this. Custom `Neuron`/`Synapse` dimensions follow the TimeseriesBase `Var`/`Obs` pattern (a
# `ToolsDim` subtype, so the results are proper `ToolsArray`s, not bare `DimArray`s).

# `import` (not `using`) Dewdrop so the local `Population` dimension below does not collide with
# Dewdrop's exported SoA-state `Population` struct; the ext refers to Dewdrop names qualified.
import Dewdrop
import Dewdrop: AnySolution, Record, RecordMatrix, Aggregate, Spikes
import TimeseriesBase: Timeseries, spiketrain, ToolsArray, ToolsDim, 𝑡, Var, RegularTimeseries
import DimensionalData

# Custom Dewdrop dimensions
abstract type NeuronDim{T} <: ToolsDim{T} end
DimensionalData.@dim Neuron NeuronDim "Neuron"
abstract type SynapseDim{T} <: ToolsDim{T} end
DimensionalData.@dim Synapse SynapseDim "Synapse"
abstract type PopulationDim{T} <: ToolsDim{T} end
DimensionalData.@dim Population PopulationDim "Population"

# * input side: TimedArray from a regularly-sampled series
"""
    TimedArray(ts::RegularTimeseries; as = :current)

Build a [`TimedArray`](@ref Dewdrop.TimedArray) input stimulus from a regularly-sampled TimeseriesBase series
(available once `TimeseriesBase` is loaded): a 1-D `Time` series → a shared per-step signal; a 2-D
`Time × Neuron` series → a per-neuron `N × nsteps` signal. The series' `samplingperiod` must equal the run
`dt` (the values are read one per step, in order); attach it via `DewdropNetwork(...; stimuli = TimedArray(ts))`.
"""
function Dewdrop.TimedArray(ts::RegularTimeseries; as::Symbol = :current)
    d = collect(ts)                                   # materialise in (Time) / (Time, Neuron) order
    data = ndims(ts) == 1 ? d : permutedims(d)        # → (nsteps,) shared, or (N, nsteps) per-neuron
    return Dewdrop.TimedArray(data; as = as)
end

"""
    Timeseries(record; lazy=false, kw...)
    Timeseries(sol, name=:V; of=:all, lazy=false)

A [`Record`](@ref Dewdrop.Record) as a labeled `Timeseries`: that of a per-unit `Trace`/`Probe` → `Time × Neuron`
(the `Neuron` axis carries the actual recorded indices); of an `Aggregate` → a univariate `Time`
series. A solution, or a subpopulation such as `sol[:E]`, gives its record `name`. `of` (a subpopulation symbol, e.g.
`:E`) restricts the `Neuron` axis to that subpopulation. `lazy = true` copies no values. Other keywords go to the array.
Use [`spiketrain`](@ref) for a `Spikes` monitor.
"""
function Timeseries(r::RecordMatrix; lazy::Bool = false, kw...)
    times = Dewdrop._times(r)
    # Stored as (unit, time); a proper Timeseries has time first. The lazy form serves `bpformat` over a large
    # population and a long run, where a copy would double the recorded data.
    data = lazy ? PermutedDimsArray(r.data, (2, 1)) : permutedims(r.data)
    return ToolsArray(data, (𝑡(times), Neuron(collect(Dewdrop._ids(r)))); kw...)
end
Timeseries(r::Record; kw...) = Dewdrop._refuse(r, "the recording of one run")
Timeseries(r::RecordMatrix{<:Aggregate}; lazy::Bool = false, kw...) =
    ToolsArray(vec(Dewdrop._one_run(r).data), 𝑡(Dewdrop._times(r)); kw...)
Timeseries(sol::AnySolution, name::Symbol = :V; of = :all, lazy::Bool = false) =
    Timeseries(Dewdrop._recorded(Dewdrop._restrict(sol, of), name); lazy, name)

"""
    Timeseries(sol::DewdropSolution, populations; vars=[:V])

The recorded traces as a `Population × Var` nested `ToolsArray`, each cell the per-population
`Time × Neuron` timeseries of one variable, matching the WRCircuit `bpsolve`/`bpformat` output
shape (the populations are named subpopulations, the variables recorded `Trace` monitor names).
"""
function Timeseries(sol::Dewdrop.DewdropSolution, populations::AbstractVector; vars = [:V])
    X = [Timeseries(sol, Symbol(v); of = Symbol(p)) for p in populations, v in vars]
    return ToolsArray(X, (Population(collect(Symbol.(populations))), Var(collect(Symbol.(vars)))))
end

# Extend TimeseriesBase's `spiketrain`, which builds a SpikeTrain from spike times.
"""
    spiketrain(record)
    spiketrain(sol, name=nothing; of=:all)

The [`Record`](@ref Dewdrop.Record) of a `Spikes` monitor as a labeled `Neuron × Time` timeseries, binary unless it was recorded with
a `bin`. It shares the recorded array. In a solution,
or a subpopulation such as `sol[:E]`, `name` picks one (default: the first spike monitor). `of` restricts the `Neuron`
axis to a named subpopulation.
"""
spiketrain(r::RecordMatrix{Spikes}) =
    ToolsArray(r.data, (Neuron(collect(r.neurons)), 𝑡(Dewdrop._times(r))); name = :spikes)
spiketrain(r::Record) = Dewdrop._refuse(r, "the `Spikes()` of one run")
spiketrain(sol::AnySolution, name = nothing; of = :all) = spiketrain(Dewdrop._recorded(Dewdrop._restrict(sol, of), name))

end # module TimeseriesBaseExt
