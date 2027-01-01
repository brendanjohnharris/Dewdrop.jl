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

# Plot scaling: wall time + memory vs N, log-log, CPU & GPU
const SIMCOLOR = Dict(
    "dewdrop" => Fathom.ianthina, "brian" => Fathom.bermejo,
    "brainpy" => Fathom.qinghai, "nest" => Fathom.seohae, "genn" => Fathom.baikal,
    "snn" => Fathom.mesopelagic
)
_color(sim) = get(SIMCOLOR, sim, Fathom.baikal)

# dewdrop's backends share its colour, so distinguish them by linestyle. On the CPU axis the BEST
# (fastest) backend, Turbo, is the solid purple line; Fused is dashed and Serial dotted. The GPU axis has a
# single dewdrop line (the Fused megakernel), drawn solid as the primary GPU path. Other sims stay solid.
const DEWSTYLE_CPU = Dict("turbo" => :solid, "fused" => :dash, "serial" => :dot)
function _linestyle(sim, backend, device)
    sim == "dewdrop" || return :solid
    device == "gpu" && return :solid
    return get(DEWSTYLE_CPU, backend, :solid)
end

# Apples-to-apples layout: legend across the top, CPU methods (time + memory) on row 2, GPU on row 3.
# Within a row every series is the same device, so colour = simulator; dewdrop is drawn thicker/opaque to
# stand out (others thinner/translucent), and its multiple CPU backends are further split by linestyle
# (Turbo solid, Fused dashed, Serial dotted). CPU and GPU never share an axis, so their very different
# scales don't squash.
function plot_scaling(series)
    fig = SixPanel()
    cpu = filter(s -> s.device != "gpu", series)
    gpu = filter(s -> s.device == "gpu", series)
    # row 1: CPU legend, row 2: CPU plots, row 3: GPU legend, row 4: GPU plots
    mkaxis(r, c, title, ylab) = Axis(
        fig[r, c]; xlabel = "Network size (N)", ylabel = ylab,
        xscale = log10, yscale = log10, title = title
    )
    axct = mkaxis(2, 1, "CPU: simulation time", "Simulation time (s)")
    axcm = mkaxis(2, 2, "CPU: peak memory", "Peak memory (MB)")
    axgt = mkaxis(4, 1, "GPU: simulation time", "Simulation time (s)")
    axgm = mkaxis(4, 2, "GPU: peak memory", "Peak memory (MB)")
    function draw!(axt, axm, ss)               # returns (handles, labels) for the legend
        handles, labels = Any[], String[]
        for s in sort(ss; by = x -> (x.sim, x.backend))
            length(s.Ns) ≥ 1 || continue
            lbl = s.backend == s.sim ? s.sim : "$(s.sim) $(s.backend)"
            isdew = s.sim == "dewdrop"          # dewdrop emphasised: thicker, fully opaque
            c = isdew ? _color(s.sim) : (_color(s.sim), 0.6)
            lw = isdew ? 7.0 : 3.6
            ls = _linestyle(s.sim, s.backend, s.device)   # dewdrop backends split by linestyle; others solid
            h = lines!(axt, s.Ns, s.wall; color = c, linewidth = lw, linestyle = ls)
            push!(handles, h); push!(labels, lbl)
            pos = s.mem .> 0
            any(pos) && lines!(axm, s.Ns[pos], s.mem[pos]; color = c, linewidth = lw, linestyle = ls)
        end
        return handles, labels
    end
    ch, cl = draw!(axct, axcm, cpu)
    gh, gl = draw!(axgt, axgm, gpu)
    isempty(ch) || Legend(fig[1, 1:2], ch, cl, "CPU methods"; orientation = :horizontal, nbanks = 2, framevisible = false)
    isempty(gh) || Legend(fig[3, 1:2], gh, gl, "GPU methods"; orientation = :horizontal, nbanks = 1, framevisible = false)
    addlabels!(fig)
    out = joinpath(HERE, "out", "comparison.pdf")
    mkpath(dirname(out))
    save(out, fig)                                           # vector, for docs
    save(replace(out, ".pdf" => ".png"), fig; px_per_unit = 2)   # raster, for quick preview
    println("wrote scaling plot → $out (+ .png)")
    return fig
end

let
    dirs = filter(readdir(HERE; join = true)) do dir
        path = joinpath(dir, "out", "performance.csv")
        isfile(path) && countlines(path) > 1   # a device may be unavailable for the whole sweep
    end
    series = load_performance(dirs)
    isempty(series) && error("No performance data found in $HERE. Run each simulator first.")
    verify(dirs)
    plot_scaling(series)
end
