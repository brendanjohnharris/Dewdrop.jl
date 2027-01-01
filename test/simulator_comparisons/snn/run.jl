#! /bin/bash
#=
exec julia +1.12 --project="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" "${BASH_SOURCE[0]}" "$@"
=#
# SpikingNeuralNetworks.jl (JuliaSNN) implementation of the shared simulator-comparison problem
# (../spec.toml). Standalone:
#     ./run.jl                # the (cpu) sweep → out/{values,performance}.csv
#     ./run.jl <N>            # a single throughput config (used internally per subprocess)
#     ./run.jl correctness    # the statistics (rate, CV-ISI) run
# Route signed currents through :glu. PostSpike keeps the threshold constant.
# JuliaSNN has a fixed 0 mV cutoff (the spec uses -40 mV).

import SpikingNeuralNetworks as SNN
import Distributions: Normal
using SparseArrays
using Random
include("../comparison.jl")

# JuliaSNN's step loop is single-threaded; cap the sweep so the largest CPU run stays ~minutes.
const MAXN = 128_000
const REPS = 3

# JuliaSNN uses W[post, pre].
function weight_matrix(N::Int)
    pre, post, w = signed_edges(N, Float32)
    return sparse(post .+ 1, pre .+ 1, w, N, N)
end

# build the AdEx E/I network from a prebuilt weight matrix; `record` monitors spikes (correctness only)
function make_net(W::SparseMatrixCSC, N::Int; record::Bool = false)
    nn, sy, nw = SPEC["neuron"], SPEC["synapse"], SPEC["network"]
    pop = SNN.AdEx(;
        N = N,
        param = SNN.AdExParameter(
            C = Float32(nn["C"]), gl = Float32(nn["gL"]), El = Float32(nn["EL"]),
            Vt = Float32(nn["VT"]), Vr = Float32(nn["Vr"]), ΔT = Float32(nn["dT"]),
            τw = Float32(nn["tauw"]), a = Float32(nn["a"]), b = Float32(nn["b"]),
        ),
        synapse = SNN.CurrentSynapse(τe = Float32(sy["tau"]), τi = Float32(sy["tau"])),
        spike = SNN.PostSpike(At = 0.0f0, τabs = 0.0f0),
    )
    rng = MersenneTwister(Int(nw["seed"]))
    pop.v .= Float32.(rand(rng, N) .* 20 .- 70)      # uniform(−70, −50), matching the other sims
    pop.I .= Float32(sy["I_ext"])                    # constant external drive
    delay = Float32(Int(sy["delay_steps"]) * SPEC["problem"]["dt"])
    syn = SNN.SpikingSynapse(pop, pop, :glu; conn = W, delay_dist = Normal(delay, 0.0f0))
    record && SNN.monitor!(pop, [:fire])
    return pop, syn
end

# Measure resident memory across the build. Loading JuliaSNN dominates the lifetime peak.
function run_single(N::Int)
    dt = Float32(SPEC["problem"]["dt"]); Tend = Float32(SPEC["problem"]["T"])
    GC.gc(); base = _rss_mb()
    W = weight_matrix(N)
    p, s = make_net(W, N)
    SNN.sim!([p], [s]; dt = dt, duration = Tend)          # warmup (compile) + realise runtime buffers
    GC.gc(); mem = max(_rss_mb() - base, 0.0)             # network footprint above the post-load baseline
    walls = Float64[]
    for _ in 1:REPS
        p, s = make_net(W, N)                             # fresh state per rep (build not timed)
        t0 = time_ns(); SNN.sim!([p], [s]; dt = dt, duration = Tend); push!(walls, (time_ns() - t0) / 1.0e9)
    end
    wall = minimum(walls)
    println("RESULT snn snn cpu $N $wall $mem")
    return nothing
end

# statistics at N_correctness → one CORR line
function run_correctness()
    N = Int(SPEC["problem"]["N_correctness"]); Tc = Float32(SPEC["problem"]["T_correctness"])
    dt = Float32(SPEC["problem"]["dt"])
    W = weight_matrix(N)
    p, s = make_net(W, N; record = true)
    SNN.sim!([p], [s]; dt = dt, duration = Tc)
    return report_values(SNN.spiketimes(p), s.J, s.I, s.W)
end

if isempty(ARGS)
    run_sweep((N,) for N in SPEC["problem"]["Ns"] if N ≤ MAXN)
elseif ARGS[1] == "correctness"
    run_correctness()
else
    run_single(parse(Int, ARGS[1]))
end
