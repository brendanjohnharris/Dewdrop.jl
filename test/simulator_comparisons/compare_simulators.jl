#! /bin/bash
#=
exec julia +1.12 --project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/test" "${BASH_SOURCE[0]}" "$@"
=#
# Read each simulator's CSVs, check its correctness run, then plot the size sweep.

using DelimitedFiles
using Printf
using CairoMakie
using Fathom
include("connectome.jl")

const HERE = @__DIR__
set_theme!(fathom())

struct Series
    sim::String; backend::String; device::String; Ns::Vector{Int}; wall::Vector{Float64}; mem::Vector{Float64}
end

function load_performance(dirs)
    series = Dict{Tuple{String, String, String}, Series}()
    for d in dirs
        raw = readdlm(joinpath(d, "out", "performance.csv"), ','; skipstart = 1)
        for i in 1:size(raw, 1)
            sim, bk, dev = string(raw[i, 1]), string(raw[i, 2]), string(raw[i, 3])
            N, w, m = Int(raw[i, 4]), Float64(raw[i, 5]), Float64(raw[i, 6])
            key = (sim, bk, dev)
            s = get!(series, key, Series(sim, bk, dev, Int[], Float64[], Float64[]))
            push!(s.Ns, N); push!(s.wall, w); push!(s.mem, m)
        end
    end
    for s in values(series)
        p = sortperm(s.Ns)
        s.Ns .= s.Ns[p]; s.wall .= s.wall[p]; s.mem .= s.mem[p]
    end
    return collect(values(series))
end

function load_values(dir)
    path = joinpath(dir, "out", "values.csv")
    isfile(path) || error("Missing $path. Run $(basename(dir)) again.")
    rows = readlines(path)
    length(rows) == 2 || error("Expected one correctness run in $path. Run $(basename(dir)) again.")
    header, row = rows
    header == "N,rate_hz,cv_isi,nedges,checksum" || error("Expected a checksum in $path. Run $(basename(dir)) again.")
    N, rate, cv, nedges, checksum = split(row, ',')
    return (; N = parse(Int, N), rate = parse(Float64, rate), cv = parse(Float64, cv), nedges = parse(Int, nedges), checksum)
end

function verify(dirs)
    N = SPEC["problem"]["N_correctness"]
    pre, post, weight = signed_edges(N, Float64)
    checksum = edge_checksum(pre, post, weight)
    println("Correctness run at N = $N. Expected signed edge checksum $checksum")
    @printf("%-12s %8s %16s %10s %8s\n", "simulator", "nedges", "checksum", "rate(Hz)", "CV-ISI")
    vals = load_values.(dirs)
    for (dir, v) in zip(dirs, vals)
        @printf("%-12s %8d %16s %10.3f %8.5f\n", basename(dir), v.nedges, v.checksum, v.rate, v.cv)
    end
    for (dir, v) in zip(dirs, vals)
        v.N == N || error("$(basename(dir)) ran at N = $(v.N), expected $N")
        v.nedges == length(pre) && v.checksum == checksum || error("Signed edges differ for $(basename(dir))")
    end
    low, high = extrema(v.rate for v in vals)
    (high - low) / max(high, eps()) < 0.1 || error("Rates differ by at least 10% ($low to $high Hz)")
    low, high = extrema(v.cv for v in vals)
    high - low < 0.1 || error("CV-ISI differs by at least 0.10 ($low to $high)")
    return println("Signed edge checksums, rates and CV-ISI agree.")
end

# One line per simulator, named at its end. Dewdrop comes last, so that it is drawn on top.
const SIMS = (
    (sim = "snn", label = "SNN.jl", color = Fathom.mesopelagic), (sim = "nest", label = "NEST", color = Fathom.seohae),
    (sim = "brainpy", label = "BrainPy", color = Fathom.qinghai), (sim = "genn", label = "GeNN", color = Fathom.baikal),
    (sim = "brian", label = "Brian2", color = Fathom.bermejo), (sim = "dewdrop", label = "Dewdrop", color = Fathom.ianthina),
)
const NAME_GLOW = (glowcolor = :white, glowwidth = 8)    # keeps names readable over the grid
const DEWDROP = "fused"                         # the default backend stands for Dewdrop
const TICKS = ([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
size_ticks(Ns) = (Ns[1:2:end], ["$(N ÷ 1000)k" for N in Ns[1:2:end]])

function scaling_axis(position, Ns; kw...)
    ax = Axis(position; xscale = log10, yscale = log10, xticks = size_ticks(Ns), yticks = TICKS, xgridvisible = true, ygridvisible = true, kw...)
    xlims!(ax, Ns[1] / 1.2, 8Ns[end])           # room for the names
    return ax
end

# Move names apart until neighbors are `gap` decades from each other.
function spread(y, gap)
    z, order = log10.(y), sortperm(y)
    for _ in 1:200, k in 2:length(order)
        lower, upper = order[k - 1], order[k]
        overlap = gap - (z[upper] - z[lower])
        overlap > 0 && (z[upper] += overlap / 2; z[lower] -= overlap / 2)
    end
    return exp10.(z)
end

function draw_named!(ax, curves, gap; bold, above = true)      # `above`: where a shorter line has its name
    last_N = maximum(c -> c.x[end], curves)
    full = filter(c -> c.x[end] == last_N, curves)
    for c in curves
        lines!(ax, c.x, c.y; c.color, linewidth = 3)
        c.x[end] == last_N || text!(ax, c.x[end], c.y[end]; text = c.label, c.color, fontsize = 13, NAME_GLOW..., align = (:center, above ? :bottom : :top), offset = (0, above ? 6 : -6))
    end
    for (c, y) in zip(full, spread([c.y[end] for c in full], gap))
        text!(ax, last_N, y; text = c.label, c.color, fontsize = 13, NAME_GLOW..., align = (:left, :center), offset = (7, 0), font = c.label == bold ? :bold : :regular)
    end
    return ax
end

function plot_simulators(series, Ns)
    fig = FourPanel()
    quantities = (
        (read = s -> s.wall, ylabel = "Simulation time (s)", range = (0.02, 200), gap = 0.33, above = true),
        (read = s -> s.mem ./ 1000, ylabel = "Peak memory (GB)", range = (0.008, 20), gap = 0.29, above = false),
    )
    for (i, q) in enumerate(quantities), (j, device) in enumerate(("cpu", "gpu"))
        ax = scaling_axis(fig[i, j], Ns; q.ylabel, xlabel = "Neurons", title = i == 1 ? uppercase(device) : "")
        ylims!(ax, q.range...)                  # the same for both devices
        curves = map(SIMS) do (; sim, label, color)
            k = findfirst(s -> s.sim == sim && s.device == device && (sim != "dewdrop" || s.backend == DEWDROP), series)
            isnothing(k) ? nothing : (; x = series[k].Ns, y = q.read(series[k]), label, color)
        end
        curves = filter(!isnothing, collect(curves))
        isempty(curves) || draw_named!(ax, curves, q.gap; bold = "Dewdrop", q.above)
        i == 1 && hidexdecorations!(ax; grid = false)
        j == 2 && hideydecorations!(ax; grid = false)
    end
    addlabels!(fig)
    return fig
end

function plot_backends(series, Ns)              # of Dewdrop, on the CPU
    fig = OnePanel()
    ax = scaling_axis(fig[1, 1], Ns; xlabel = "Neurons", ylabel = "Simulation time (s)")
    curves = [
        (; x = s.Ns, y = s.wall, label = uppercasefirst(s.backend), color = s.backend == DEWDROP ? Fathom.ianthina : :gray45)
            for s in series if s.sim == "dewdrop" && s.device == "cpu"
    ]
    isempty(curves) || draw_named!(ax, curves, 0.3; bold = uppercasefirst(DEWDROP))
    return fig
end

let
    dirs = filter(readdir(HERE; join = true)) do dir
        path = joinpath(dir, "out", "performance.csv")
        isfile(path) && countlines(path) > 1   # a device may be unavailable for the whole sweep
    end
    series = load_performance(dirs)
    isempty(series) && error("No performance data found in $HERE. Run each simulator first.")
    unknown = setdiff([s.sim for s in series], [s.sim for s in SIMS])
    isempty(unknown) || error("Give $(join(unknown, ", ")) a name and a color in SIMS.")
    verify(dirs)
    Ns = sort(unique(reduce(vcat, [s.Ns for s in series])))
    out = mkpath(joinpath(HERE, "out"))
    for (name, fig) in ("comparison" => plot_simulators(series, Ns), "backends" => plot_backends(series, Ns)), type in ("pdf", "png")
        save(joinpath(out, "$name.$type"), fig; px_per_unit = 2)
    end
    println("wrote comparison and backends (.pdf and .png) to $out")
end
