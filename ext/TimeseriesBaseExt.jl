module TimeseriesBaseExt

# Optional labeled outputs: wrap a `DewdropSolution`'s recorded arrays in TimeseriesBase
# `ToolsArray`s carrying meaningful dimensions (`Time`, `Neuron`), so traces and rasters display,
# plot and analyse with proper axes. The core stays plain-array; `using TimeseriesBase` activates
# this. Custom `Neuron`/`Synapse` dimensions follow the TimeseriesBase `Var`/`Obs` pattern (a
# `ToolsDim` subtype, so the results are proper `ToolsArray`s, not bare `DimArray`s).

# `import` (not `using`) Dewdrop so the local `Population` dimension below does not collide with
# Dewdrop's exported SoA-state `Population` struct; the ext refers to Dewdrop names qualified.
import Dewdrop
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

_times(res, sol) = Dewdrop._coltimes(res, sol.dt, sol.tspan[1])
_neurons(res) = res.idx isa Union{Colon, Nothing} ? collect(1:size(res.data, 1)) : collect(res.idx)

# rows of a per-unit monitor restricted to subpopulation `of` (and the global neuron indices they
# carry). `of = :all` keeps everything; a named subpop needs a full recording (idx = :all) so its
# range maps to rows directly.
function _sub_rows(sol, res, of)
    of === :all && return (Colon(), _neurons(res))
    r = Dewdrop._subrange(sol.subpops, of)
    res.idx isa Colon || throw(ArgumentError("subpop labelling (`of = :$of`) needs a full recording (idx = :all)"))
    return (r, collect(r))
end

"""
    Timeseries(sol::DewdropSolution, name=:V; of=:all)

The named recorded monitor as a labeled `Timeseries`: a per-unit `Trace`/`Probe` → `Time × Neuron`
(the `Neuron` axis carries the actual recorded indices); an `Aggregate` → a univariate `Time`
series, or `Time × Member` for a batch. `of` (a subpopulation symbol, e.g. `:E`) restricts the `Neuron` axis to that subpopulation.
Use [`spiketrain`](@ref) for a `Spikes` monitor.
"""
function Timeseries(sol::Dewdrop.DewdropSolution, name::Symbol = :V; of = :all, lazy::Bool = false)
    res = sol.record[name]
    if res.kind === :aggregate
        of === :all || throw(ArgumentError("aggregate monitors have no neuron axis to restrict with `of`"))
        time = 𝑡(_times(res, sol))
        size(res.data, 1) == 1 && return ToolsArray(vec(res.data), time; name)
        return ToolsArray(permutedims(res.data), (time, Member(axes(res.data, 1))); name)
    end
    rows, neurons = _sub_rows(sol, res, of)
    data = rows === Colon() ? res.data : (lazy ? view(res.data, rows, :) : res.data[rows, :])
    # per-unit: stored (unit, time); transpose to time-first so it is a proper Timeseries. `lazy = true`
    # keeps the transpose a `PermutedDimsArray` view (no copy of the whole trace): e.g. for `bpformat`
    # over a large population × long run, where an eager `permutedims` would double the (already large)
    # recorded data. The default stays an eager copy (a contiguous, standalone array).
    mat = lazy ? PermutedDimsArray(data, (2, 1)) : permutedims(data)
    return ToolsArray(mat, (𝑡(_times(res, sol)), Neuron(neurons)); name = name)
end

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

# Extend TimeseriesBase's `spiketrain` (which builds a SpikeTrain from spike times) with a
# DewdropSolution method: a `Spikes` monitor as a labeled, binary `Neuron × Time` timeseries.
"""
    spiketrain(sol::DewdropSolution, name=nothing; of=:all)

A recorded `Spikes` monitor as a labeled binary `Neuron × Time` timeseries (`name` picks one;
default: the first spike monitor). `of` restricts the `Neuron` axis to a named subpopulation.
"""
function spiketrain(sol::Dewdrop.DewdropSolution, name = nothing; of = :all)
    res = Dewdrop._find_spikes(sol.record, name)
    res === nothing && throw(ArgumentError("no spikes recorded; pass `record = (spikes = Spikes(),)` to `solve`"))
    rows, neurons = _sub_rows(sol, res, of)
    data = rows === Colon() ? res.data : res.data[rows, :]
    return ToolsArray(data, (Neuron(neurons), 𝑡(_times(res, sol))); name = :spikes)
end

end # module TimeseriesBaseExt
