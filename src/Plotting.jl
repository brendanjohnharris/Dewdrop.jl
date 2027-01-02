# Plotting front-end. These names are declared here as stubs (so they exist and export before any
# Makie backend is loaded) and given methods by the weak-dependency `TimeseriesMakieExt`, activated by
# `using TimeseriesMakie` alongside a Makie backend (e.g. CairoMakie). The base neural recipes
# (`spikeraster`/`psth`/`ratemap`, plus `traces`/`trajectory`) live in TimeseriesMakie.jl; a
# `DewdropSolution` plots directly through them (`plot(sol)` rasters). See docs/src/guide/plotting.md.

"""
    traceplot(sol, name = :V; of = :all, kwargs...)
    traceplot(record; kwargs...)
    traceplot!(ax, …)

Recorded state traces of a [`Trace`](@ref) monitor (`name` is the record key) as stacked lines, one
per unit, over time; `of` restricts to a named subpopulation, as does `sol[:E]` in place of `sol`. Reuses TimeseriesMakie's `traces`
recipe. Requires a Makie backend and `TimeseriesMakie` loaded.
"""
function traceplot end

"""
    traceplot!(ax, sol, name = :V; of = :all, kwargs...)

Draw the lines of [`traceplot`](@ref) into the axis `ax`, and return the plot.
"""
function traceplot! end
export traceplot, traceplot!

"""
    phaseplane(sol; vars = (:V, :w), neuron = 1, kwargs...)
    phaseplane!(ax, sol; vars = (:V, :w), neuron = 1, kwargs...)

Phase-plane trajectory of one `neuron`'s two recorded state variables (`vars`, each a [`Trace`](@ref)
record key): e.g. the `(V, w)` plane of an [`AdEx`](@ref) unit. In a subpopulation, `sol[:E]`, neuron 1 is its first. Reuses TimeseriesMakie's `trajectory`
recipe. Requires a Makie backend and `TimeseriesMakie` loaded.
"""
function phaseplane end

"""
    phaseplane!(ax, sol; vars = (:V, :w), neuron = 1, kwargs...)

Draw the trajectory of [`phaseplane`](@ref) into the axis `ax`, and return the plot.
"""
function phaseplane! end
export phaseplane, phaseplane!

"""
    positionplot(sol; color = :rate, kwargs...)
    positionplot!(ax, sol; color = :rate, kwargs...)

Scatter the per-neuron positions of a spatial network (2-D or 3-D), colored by `color`: `:rate`
(firing rate), `:type` (named subpopulation index), a per-neuron vector, or a fixed color. Requires a
Makie backend and `TimeseriesMakie` loaded.
"""
function positionplot end

"""
    positionplot!(ax, sol; color = :rate, kwargs...)

Draw the points of [`positionplot`](@ref) into `ax`, and return the plot. `ax` is an `Axis` for 2-D
positions and an `Axis3` for 3-D ones.
"""
function positionplot! end
export positionplot, positionplot!

"""
    connectivity(x; kwargs...)
    connectivity!(ax, x; kwargs...)

Heatmap of a connection-weight matrix densified from a [`SparseCSR`](@ref), a [`Projection`](@ref),
or a [`DewdropNetwork`](@ref) (`post × pre`). Large connectomes are block-mean binned to keep the
image bounded. All connections must be stored. Requires a Makie backend and `TimeseriesMakie` loaded.
"""
function connectivity end

"""
    connectivity!(ax, x; kwargs...)

Draw the heatmap of [`connectivity`](@ref) into the axis `ax`, and return the plot.
"""
function connectivity! end
export connectivity, connectivity!

# Every method lives in the TimeseriesMakie extension. Without it, a call would be a bare MethodError
# that does not say what is missing, so each front end falls back to naming the package to load.
_plot_ext_error(f) = error(
    "`$f` needs the plotting extension: run `using TimeseriesMakie` and a Makie backend (e.g. CairoMakie)"
)
for f in (
        :traceplot, :traceplot!, :phaseplane, :phaseplane!,
        :positionplot, :positionplot!, :connectivity, :connectivity!,
    )
    @eval $f(args...; kwargs...) = _plot_ext_error($(QuoteNode(f)))
end
