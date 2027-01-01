# Shared measurements and fresh-process size sweep for the Julia simulators.
include("connectome.jl")

_rss_mb() = parse(Int, split(read("/proc/self/statm", String))[2]) * 4096 / 1.0e6

function report_values(trains, pre, post, weight)
    N = SPEC["problem"]["N_correctness"]
    duration = SPEC["problem"]["T_correctness"]
    rate = sum(length, trains) / (N * duration / 1000.0)
    cvs = Float64[]
    for ts in trains
        length(ts) ≥ 3 || continue
        isi = diff(sort(ts))
        m = sum(isi) / length(isi)
        push!(cvs, sqrt(sum(x -> (x - m)^2, isi) / (length(isi) - 1)) / m)
    end
    cv = isempty(cvs) ? 0.0 : sum(cvs) / length(cvs)
    checksum = edge_checksum(pre .- 1, post .- 1, weight)
    println("CORR $N $rate $cv $(length(pre)) $checksum")
    return nothing
end

function run_config(cmd, tag, args)
    output = read(`$cmd $args`, String)
    line = only(filter(s -> startswith(s, tag * " "), split(output, '\n')))
    println(line)
    return join(split(line)[2:end], ',')
end

function run_sweep(configs)
    out = mkpath(joinpath(dirname(PROGRAM_FILE), "out"))
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -t $(Threads.nthreads()) $PROGRAM_FILE`
    open(joinpath(out, "performance.csv"), "w") do io
        println(io, "simulator,backend,device,N,wall_s,mem_mb")
        for args in configs
            try
                println(io, run_config(cmd, "RESULT", args))
            catch err
                @warn "config failed" args exception = err
            end
        end
    end
    open(joinpath(out, "values.csv"), "w") do io
        println(io, "N,rate_hz,cv_isi,nedges,checksum")
        println(io, run_config(cmd, "CORR", "correctness"))
    end
    return nothing
end
