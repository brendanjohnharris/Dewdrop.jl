#! /bin/bash
#=
exec julia +1.12 -t "${JULIA_NUM_THREADS:-auto}" --project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/test" "${BASH_SOURCE[0]}" "$@"
=#
# Dewdrop's implementation of the shared simulator-comparison problem (../spec.toml). Standalone:
#     ./run.jl                          # every backend × device → out/{values,performance}.csv
#     ./run.jl <backend> <device> <N>   # a single throughput config (used internally per subprocess)
#     ./run.jl correctness              # the statistics (rate, CV-ISI) run
# Each (backend, device, N) runs in a FRESH subprocess so its wall time and peak memory are clean.

using Dewdrop
using CUDA
using LoopVectorization     # activates the Turbo backend
include("../comparison.jl")

# build the AdEx E/I network from the spec
function build_prob(N::Int, arch, ::Type{T}, ::Type{IT}, tspan) where {T, IT}
    nn, sy = SPEC["neuron"], SPEC["synapse"]
    pre, post, weights = signed_edges(N, T)
    delay = steps(sy["delay_steps"]::Int)
    edges = [(pre[e] + 1, post[e] + 1, weights[e], delay) for e in eachindex(pre)]
    conn = SparseCSR(arch, edges; npre = N, npost = N, index_type = IT)
    m = AdEx(;
        C = T(nn["C"]), gL = T(nn["gL"]), EL = T(nn["EL"]), VT = T(nn["VT"]), ΔT = T(nn["dT"]),
        Vr = T(nn["Vr"]), Vpeak = T(nn["Vpeak"]), a = T(nn["a"]), b = T(nn["b"]), τw = T(nn["tauw"]), tref = T(nn["tref"])
    )
    return DewdropNetwork(
        m, N; input = T(sy["I_ext"]), tspan = tspan, arch = arch,
        projection = Projection(CurrentSynapse(τ = T(sy["tau"])), conn)
    )
end

# this process's GPU *device* memory (MB) via nvidia-smi: the network's GPU footprint, not host RSS
function _gpu_proc_mem_mb()
    try
        out = read(`nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`, String)
        for line in split(out, '\n')
            parts = strip.(split(line, ','))
            length(parts) == 2 && tryparse(Int, parts[1]) == getpid() &&
                return something(tryparse(Float64, parts[2]), NaN)
        end
    catch
    end
    return NaN
end

# a single throughput config: build, warm up, time, measure → one RESULT line
function run_single(backend::Symbol, device::Symbol, N::Int)
    bk = backend === :serial ? Serial() : backend === :fused ? Fused() : Turbo()
    arch = device === :gpu ? GPU() : CPU()
    T = Float32; IT = Int32
    dt = T(SPEC["problem"]["dt"]); Tend = T(SPEC["problem"]["T"])
    base = _rss_mb()
    prob = build_prob(N, arch, T, IT, (T(0), Tend))
    mk() = init(prob, FixedStep(dt); v0 = (T(-70), T(-50)), backend = bk)
    sync!(g) = device === :gpu ? CUDA.@sync(solve!(g)) : solve!(g)
    sync!(mk())                                          # warmup (compile)
    gmem = device === :gpu ? _gpu_proc_mem_mb() : 0.0    # GPU device memory, one network resident
    wall = minimum((g = mk(); t0 = time_ns(); sync!(g); (time_ns() - t0) / 1.0e9) for _ in 1:4)
    mem = device === :gpu ? gmem : max(Sys.maxrss() / 1.0e6 - base, 0.0)
    println("RESULT dewdrop $backend $device $N $wall $mem")
    return nothing
end

# statistics (Float64, CPU, Serial) at N_correctness → one CORR line
function run_correctness()
    N = Int(SPEC["problem"]["N_correctness"]); Tc = Float64(SPEC["problem"]["T_correctness"])
    prob = build_prob(N, CPU(), Float64, Int, (0.0, Tc))
    sol = solve(
        prob, FixedStep(Float64(SPEC["problem"]["dt"])); v0 = (-70.0, -50.0),
        backend = Serial(), record = (spk = Spikes(),)
    )
    times, ids = raster(sol; name = :spk)
    trains = [Float64[] for _ in 1:N]
    for (t, j) in zip(times, ids)
        push!(trains[j], t)
    end
    conn = only(prob.projections).conn
    return report_values(trains, conn.src, conn.post, conn.weight)
end

if isempty(ARGS)
    configs = [(:serial, :cpu), (:fused, :cpu), (:turbo, :cpu), (:fused, :gpu)]
    run_sweep((bk, dev, N) for (bk, dev) in configs for N in SPEC["problem"]["Ns"])
elseif ARGS[1] == "correctness"
    run_correctness()
else
    run_single(Symbol(ARGS[1]), Symbol(ARGS[2]), parse(Int, ARGS[3]))
end
