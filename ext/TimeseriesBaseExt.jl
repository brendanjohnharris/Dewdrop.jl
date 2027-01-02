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
import TimeseriesBase: Timeseries, spiketrain, ToolsArray, ToolsDim, 𝑡, Var
import DimensionalData

# Custom Dewdrop dimensions
abstract type NeuronDim{T} <: ToolsDim{T} end
DimensionalData.@dim Neuron NeuronDim "Neuron"
abstract type SynapseDim{T} <: ToolsDim{T} end
DimensionalData.@dim Synapse SynapseDim "Synapse"
abstract type PopulationDim{T} <: ToolsDim{T} end
DimensionalData.@dim Population PopulationDim "Population"

abstract type MemberDim{T} <: ToolsDim{T} end
DimensionalData.@dim Member MemberDim "Member"

# * input side: TimedArray from a time series
const _Labeled = DimensionalData.AbstractDimArray
_time_axis(x::_Labeled) = DimensionalData.dimnum(x, DimensionalData.TimeDim)

"""
    TimedArray(ts; as = :current)

Build a [`TimedArray`](@ref Dewdrop.TimedArray) from a time series of TimeseriesBase (available once `TimeseriesBase` is
loaded): one with a `Time` dimension alone is shared by all neurons, and one with `Time` and a further dimension, in
either order, has a signal for each neuron. The values are read one per step, in order, so a series with irregular times
is refused, and `init` refuses one whose sampling period is not the run `dt`, or that starts at another time than the
run. Times without a unit are in ms. Attach it via `DewdropNetwork(...; stimuli = TimedArray(ts))`.
"""
function Dewdrop.TimedArray(ts::_Labeled; as::Symbol = :current)
    plain = Array(parent(ts))
    DimensionalData.hasdim(ts, DimensionalData.TimeDim) || return Dewdrop.TimedArray(plain; as)
    ta = Dewdrop.TimedArray(ndims(ts) == 2 && _time_axis(ts) == 1 ? permutedims(plain) : plain; as)
    return Dewdrop.TimedArray{as}(ta.data, ta.given, _clock(parent(DimensionalData.lookup(ts, DimensionalData.TimeDim))))
end

# The start and the sampling period in ms.
function _clock(times)
    first(times) isa Number ||
        throw(ArgumentError("a TimedArray needs times in ms or with a unit of time, but this series has $(typeof(first(times))). Subtract the start of the run from them."))
    times isa AbstractRange && return Float64.(Dewdrop.to_time.((first(times), step(times))))
    t = Float64.(Dewdrop.to_time.(times))
    length(t) > 1 || return nothing                                  # a single sample has no period
    period = (last(t) - first(t)) / (length(t) - 1)
    regular = range(first(t); step = period, length = length(t))
    all(((a, b),) -> abs(a - b) ≤ period / 100 + 2 * eps(Float32(b)), zip(t, regular)) ||
        throw(ArgumentError("the times of this series are irregular, but a TimedArray plays one sample per step. Resample the series."))
    return first(t), period
end

Dewdrop._untimed(what, x::_Labeled) = DimensionalData.hasdim(x, DimensionalData.TimeDim) ? throw(
        ArgumentError(
            "$what does not read the times of a time series. Resample the series to the `dt` of the run, and pass a plain array " *
            "with one row per $(what == "SpikeSourceArray" ? "source" : "neuron") and one column per step, such as `$(_time_axis(x) == 1 ? "permutedims(collect(series))" : "collect(series)")`."
        )
    ) : x

"""
    Timeseries(record; lazy=false, kw...)
    Timeseries(sol, name=:V; of=:all, lazy=false)

A [`Record`](@ref Dewdrop.Record) as a labeled `Timeseries`: that of a per-unit `Trace`/`Probe` → `Time × Neuron`
(the `Neuron` axis carries the actual recorded indices); of an `Aggregate` → a univariate `Time`
series, or `Time × Member` for a batch. A solution, or a subpopulation such as `sol[:E]`, gives its record `name`.
`of` (a subpopulation symbol, e.g. `:E`) restricts the `Neuron` axis to that subpopulation. `lazy = true` copies no
values. Other keywords go to the array. Use [`spiketrain`](@ref) for a `Spikes` monitor.
"""
function Timeseries(r::RecordMatrix; lazy::Bool = false, kw...)
    times = Dewdrop._times(r)
    # Stored as (unit, time); a proper Timeseries has time first. The lazy form serves `bpformat` over a large
    # population and a long run, where a copy would double the recorded data.
    data = lazy ? PermutedDimsArray(r.data, (2, 1)) : permutedims(r.data)
    return ToolsArray(data, (𝑡(times), Neuron(collect(Dewdrop._ids(r)))); kw...)
end
Timeseries(r::Record; kw...) = Dewdrop._refuse(r, "the recording of one run")
function Timeseries(r::RecordMatrix{<:Aggregate}; lazy::Bool = false, kw...)
    time = 𝑡(Dewdrop._times(r))
    size(r, 1) == 1 && return ToolsArray(vec(r.data), time; kw...)
    data = lazy ? PermutedDimsArray(r.data, (2, 1)) : permutedims(r.data)
    return ToolsArray(data, (time, Member(axes(r, 1))); kw...)
end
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
