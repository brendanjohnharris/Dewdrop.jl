module TimeseriesMakieExt

# Weak-dependency plotting layer. The base neural recipes (`spikeraster`/`psth`/`ratemap`) live in
# TimeseriesMakie; here we only specialise them for Dewdrop's solution types (via `convert_arguments`
# + `plottype`, so `plot(sol)` rasters) and provide the trace/phase/position/connectivity adapters
# declared in src/Plotting.jl. Triggered by `["TimeseriesMakie", "Makie"]`: loading TimeseriesMakie
# always loads Makie, so this activates whenever TimeseriesMakie is present.

import Dewdrop
import Dewdrop: AnySolution, DewdropSolution, SubSolution, Record, RecordMatrix, Trace, Spikes, Probe, DewdropNetwork, Projection, SparseCSR, to_time, to_rate, to_canonical
using Makie
import TimeseriesMakie
import TimeseriesMakie: SpikeRaster, PSTH, RateMap, traces, traces!, trajectory, trajectory!

# * L3: core recipe adapters
# The base recipes take the record of a `Spikes` monitor, or a solution or subpopulation that has one, as plain arrays:
# `raster` (times, ids), the Neuron × Time mask, and the time axis. No TimeseriesBase needed. The plots are in Dewdrop's
# units also for a solution that has units (`with_units`), which the recipes do not take.
# A record of another kind is refused, not drawn as a matrix without its times.
const Recorded = Union{AnySolution, RecordMatrix}
_spikes(sol::AnySolution) = Dewdrop._spikes(Dewdrop._recorded(sol, nothing))
_spikes(r::Record) = Dewdrop._spikes(r)
_events(x) = (r = Dewdrop.raster(x); (Float64.(to_time(r.times)), r.ids))

Makie.plottype(::Union{AnySolution, RecordMatrix{Spikes}}) = SpikeRaster       # bare `plot(sol)` → raster
Makie.convert_arguments(::Type{<:SpikeRaster}, x::Recorded) = _events(x)
Makie.convert_arguments(::Type{<:PSTH}, x::Recorded) = (first(_events(x)),)    # the pooled spike times
Makie.convert_arguments(::Type{<:RateMap}, x::Recorded) = (r = _spikes(x); (to_time(r.times), r.data))
# From TimeseriesMakie 0.3.1 on, a raster has a row for each row of a Boolean matrix. The neurons of a record have other numbers.
isdefined(TimeseriesMakie, :nneurons) && (TimeseriesMakie.nneurons(::RecordMatrix{Spikes}) = nothing)

# * traces (reuse TimeseriesMakie `traces`)
Dewdrop.traceplot(r::Record; kwargs...) = traces(_trace_args(r)...; kwargs...)
Dewdrop.traceplot!(ax, r::Record; kwargs...) = traces!(ax, _trace_args(r)...; kwargs...)
Dewdrop.traceplot(sol::AnySolution, name::Symbol = :V; of = :all, kwargs...) =
    Dewdrop.traceplot(Dewdrop._recorded(Dewdrop._restrict(sol, of), name); kwargs...)
Dewdrop.traceplot!(ax, sol::AnySolution, name::Symbol = :V; of = :all, kwargs...) =
    Dewdrop.traceplot!(ax, Dewdrop._recorded(Dewdrop._restrict(sol, of), name); kwargs...)

# (time vector, per-trace color values = neuron ids, time×unit matrix)
_trace_args(r::Record) = Dewdrop._refuse(r, "the `Trace` of one run")
_trace_args(r::RecordMatrix{<:Union{Trace, Spikes, Probe}}) =
    (collect(to_time(r.times)), collect(float.(Dewdrop._ids(r))), permutedims(to_canonical(r.data)))

# * phase plane (reuse TimeseriesMakie `trajectory`)
function Dewdrop.phaseplane(sol::AnySolution; vars = (:V, :w), neuron::Integer = 1, kwargs...)
    a, b = _phase_args(sol, vars, neuron)
    return trajectory(a, b; kwargs...)
end
function Dewdrop.phaseplane!(ax, sol::AnySolution; vars = (:V, :w), neuron::Integer = 1, kwargs...)
    a, b = _phase_args(sol, vars, neuron)
    return trajectory!(ax, a, b; kwargs...)
end
function _phase_args(sol, vars, neuron)
    length(vars) == 2 || throw(ArgumentError("`vars` must be a pair of record names, e.g. (:V, :w)"))
    a, b = map(name -> Dewdrop._recorded(sol, name), vars)
    Dewdrop._times(a) == Dewdrop._times(b) || throw(ArgumentError("`$(vars[1])` and `$(vars[2])` were recorded at different times"))
    return map(r -> _trace_row(r, neuron + Dewdrop._offset(sol)), (a, b))
end
_trace_row(r, neuron) = collect(to_canonical(r.data[only(Dewdrop._rows(r, [neuron])), :]))

# * positions
function Dewdrop.positionplot(sol::AnySolution; color = :rate, kwargs...)
    pts = _pos_points(sol)
    fig = Figure()
    ax = eltype(pts) <: Point3 ? Axis3(fig[1, 1]) : Axis(fig[1, 1])
    p = scatter!(ax, pts; color = _pos_color(sol, color), kwargs...)
    return Makie.FigureAxisPlot(fig, ax, p)
end
Dewdrop.positionplot!(ax, sol::AnySolution; color = :rate, kwargs...) =
    scatter!(ax, _pos_points(sol); color = _pos_color(sol, color), kwargs...)

function _pos_points(sol)
    pos = sol.positions
    pos === nothing && throw(ArgumentError("this network has no positions; build it with `positions = ...`"))
    return length(first(pos)) == 3 ? [Point3f(p...) for p in pos] : [Point2f(p...) for p in pos]
end
function _pos_color(sol, color)
    color === :rate && return to_rate(Dewdrop.firing_rate(sol))
    color === :type && return _subpop_index(sol)
    return color                                    # a per-neuron vector or a fixed color
end
# per-neuron integer subpopulation id (skipping the implicit `:all`), for `color = :type`
function _subpop_index(sol::DewdropSolution)
    idx = ones(Int, length(sol.spike_count))
    k = 0
    for (name, r) in pairs(sol.subpops)
        name === :all && continue
        k += 1
        idx[r] .= k
    end
    return idx
end
_subpop_index(ss::SubSolution) = _subpop_index(ss.parent)[ss.range]

# * connectivity
Dewdrop.connectivity(x; kwargs...) = heatmap(_weight_matrix(x); kwargs...)
Dewdrop.connectivity!(ax, x; kwargs...) = heatmap!(ax, _weight_matrix(x); kwargs...)

_weight_matrix(::Dewdrop.AbstractConnectivity) = Dewdrop._requires_stored("A weight matrix")
function _weight_matrix(proj::Projection)
    Dewdrop._wiring(proj) isa SparseCSR || Dewdrop._requires_stored("A weight matrix")
    return _dense_csr(proj.conn)
end
_weight_matrix(csr::SparseCSR) = _dense_csr(csr)
function _weight_matrix(net::DewdropNetwork)
    isempty(net.projections) && throw(ArgumentError("network has no projections to show"))
    Ms = [_weight_matrix(p) for p in net.projections]   # each binned onto the same grid
    shp = size(first(Ms))
    # Returning `first(Ms)` here would draw one projection while looking like the whole network: a plot
    # that silently omits connections is worse than no plot.
    all(size(M) == shp for M in Ms) || throw(
        ArgumentError(
            "connectivity(network): the projections bin to different shapes $(unique(size.(Ms))), so they " *
                "cannot be summed onto one grid. Plot a single projection instead, e.g. " *
                "`connectivity(net.projections[1])`."
        )
    )
    return reduce(+, Ms)
end

# Densify a CSR into a `post × pre` weight matrix, block-mean binned so neither dimension exceeds
# `maxdim`. Binning happens while walking the edges, so the full `npost × npre` dense form is never
# allocated (it is 8 GB at N = 32k). The trailing partial block is kept and divided by its true size,
# so no neuron is dropped from the edge of the plot.
function _dense_csr(csr::SparseCSR; maxdim::Integer = 2048)
    post, src, w = collect(csr.post), collect(csr.src), collect(csr.weight)
    r = max(cld(csr.npost, maxdim), 1)
    c = max(cld(csr.npre, maxdim), 1)
    nr, nc = cld(csr.npost, r), cld(csr.npre, c)
    M = zeros(float(eltype(w)), nr, nc)
    @inbounds for e in eachindex(post)
        M[cld(post[e], r), cld(src[e], c)] += w[e]
    end
    if r > 1 || c > 1
        @warn "connectivity: binning a $(csr.npost)×$(csr.npre) weight matrix to $(nr)×$(nc)" maxlog = 1
        for j in 1:nc, i in 1:nr        # divide by the block's true size (the last one is partial)
            @inbounds M[i, j] /= (min(i * r, csr.npost) - (i - 1) * r) * (min(j * c, csr.npre) - (j - 1) * c)
        end
    end
    return M
end

end # module TimeseriesMakieExt
