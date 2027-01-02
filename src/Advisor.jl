# * Performance advisor
# Heuristic `@info` guidance toward the specialised GPU scatter/precision paths when a run's
# regime suggests one would help. It inspects the problem (architecture, float type, connectivity
# index width, mean degree) and the solution (firing fraction per step), and emits at most one
# message per distinct suggestion per session (so a parameter sweep is not spammed). Off by default:
# opt in with `Dewdrop.set_advice!(true)`, and suppress one call with `solve(...; advise = false)`.
# The advice is hedged: these are rules of thumb, not guarantees.

const _ADVISE = Ref(false)
const _ADVISED = Set{Symbol}()
const _ADVISED_LOCK = ReentrantLock()      # `solve` may be called from several threads at once
const _RUNTIME_DONE = Ref(false)   # runtime advice needs a device reduction; do it once per session

"""
    set_advice!(on::Bool)

Enable or disable the performance advisor (default `false`). When off it skips the device reduction
the runtime advice needs, so it costs nothing. Once enabled, suppress a single call with
`solve(prob, alg; advise = false)`.
"""
set_advice!(on::Bool) = (_ADVISE[] = on; on)
export set_advice!

# Re-arm the once-per-session dedup (used by the advisor's own tests).
reset_advice!() = (empty!(_ADVISED); _RUNTIME_DONE[] = false; nothing)

# Claim `key` for this session, returning false if another call already took it.
function _claim!(seen, key)
    lock(_ADVISED_LOCK)
    try
        key ∈ seen && return false
        push!(seen, key)
        return true
    finally
        unlock(_ADVISED_LOCK)
    end
end
function _claim_runtime!()
    lock(_ADVISED_LOCK)
    try
        _RUNTIME_DONE[] && return false
        _RUNTIME_DONE[] = true
        return true
    finally
        unlock(_ADVISED_LOCK)
    end
end

function _emit(key::Symbol, msg::AbstractString)
    (_ADVISE[] && _claim!(_ADVISED, key)) || return false
    @info "Dewdrop performance advisor: " * msg * "\n(silence with `Dewdrop.set_advice!(false)` or `solve(...; advise = false)`)"
    return true
end

# problem-side facts (no device reads)
_is_gpu(prob::DewdropNetwork) = prob.arch isa GPU
_conns(ps::Tuple) = (p.conn for p in ps if p.conn isa SparseCSR)
_conns(prob::DewdropNetwork) = _conns(prob.projections)
_total_edges(prob::DewdropNetwork) = sum(nedges, _conns(prob); init = 0)

# solution-side firing fraction per step (one device reduction; gated behind `advise`)
# Duck-typed over DewdropSolution / BatchedSolution (both carry `spike_count` + `nsteps`); for the
# batched case `length` counts all N×B cells, giving the per-cell-per-step fraction.
_firing_fraction(sol) =
    sol.nsteps == 0 ? 0.0 : sum(sol.spike_count) / (length(sol.spike_count) * sol.nsteps)

# Static suggestions (precision + index width): immediately actionable, no runtime info needed.
function _advise_static(prob::DewdropNetwork)
    _is_gpu(prob) || return nothing
    if float_type(prob.model) === Float64
        _emit(
            :float32,
            "running Float64 on the GPU. Float32 state (e.g. `LIF(; τ = 20.0f0, …)` with " *
                "`FixedStep(0.1f0)` and Float32 weights) runs ~1.1-1.4× faster, takes less memory, and matches " *
                "Float64 dynamics to within ~5%."
        )
    end
    for conn in _conns(prob)
        if eltype(conn.post) === Int && 0 < nedges(conn) < typemax(Int32)
            _emit(
                :int32,
                "connectivity uses 64-bit indices (nedges = $(nedges(conn))). Leave out `index_type`, or pass " *
                    "`Int32`, to halve the scatter's index bandwidth (~1.2-3.6×, bit-identical)."
            )
            break
        end
    end
    return nothing
end

# Runtime suggestions (regime-dependent): need the measured firing fraction. `scatter` is the scatter that the run
# asked for (`:auto` if unset), and `members` the size of its batch.
function _advise_runtime(prob::DewdropNetwork, frac::Real, scatter::Symbol = :auto, members::Integer = 1)
    _is_gpu(prob) || return nothing
    ne = _total_edges(prob)
    md = ne == 0 ? 0.0 : ne / prob.n   # reuse ne; avoids a second edge-count walk
    pct = round(frac * 100; digits = 2)
    # `:auto` picks the faster scatter, so suggest compaction only to a run that forced `:edge` against it
    if scatter === :edge && frac < 0.02 && _resolve_scatter(:auto, prob.arch, prob.projections, members) === :compacted
        _emit(
            :compaction,
            "sparse firing ($(pct)% of neurons per step) over a large network " *
                "(nedges = $ne): the scatter wastes most of its threads on silent synapses. The " *
                "compacted scatter (`solve(...; scatter = :compacted)`) processes only active " *
                "synapses: measured up to ~30× faster in this regime."
        )
    elseif md > 500 && frac > 0.05
        _emit(
            :gather,
            "dense connectivity (mean degree ≈ $(round(Int, md))) at high firing ($(pct)%/step): " *
                "the atomic edge-parallel scatter is contention-bound here."
        )
    elseif members == 1 && prob.n < 5000 && frac < 0.01
        _emit(
            :graphs,
            "a small, quiet network: the step is launch-bound, not compute-bound, so scatter " *
                "tuning will not help. For parameter sweeps, batching (`solve(...; batch = B)`) " *
                "amortises launches across instances."
        )
    end
    return nothing
end

# At 4,000 neurons Turbo already helps AdEx on one thread. With more threads
# Fused can catch up as the network grows, so size alone cannot pick a winner.
function _advise_cpu(prob::DewdropNetwork)
    prob.n ≥ 4000 && prob.schedule == default_schedule() || return nothing
    prob.model isa Union{LIF, AdEx} && float_type(prob.model) <: Union{Float32, Float64} || return nothing
    _has_noise_stim(prob) && return nothing
    _emit(
        :turbo_cpu,
        "The default `Fused` step can vectorize the voltage update and use several threads. " *
            "Try timing `backend = Turbo()` after `using LoopVectorization` for AdEx or for LIF " *
            "with a conductance synapse, especially on one thread. Turbo rounds differently."
    )
    return nothing
end

function _run_advisor(prob::DewdropNetwork, integ, sol, scatter::Symbol)
    _ADVISE[] || return nothing
    if _is_gpu(prob)
        _advise_static(prob)                             # GPU precision/index advice (free)
        # GPU firing-rate advice: one device reduction per session
        _claim_runtime!() && _advise_runtime(prob, _firing_fraction(sol), scatter, size(sol.spike_count, 2))
    elseif integ isa DewdropIntegrator && integ.backend isa Fused
        _advise_cpu(prob)
    end
    return nothing
end

# `solve` over a Dewdrop problem replicates the CommonSolve default (`solve! ∘ init`) and then runs
# the advisor for the resolved backend. `advise = false` disables it for this call (and skips the
# runtime device reduction); `kwargs` (record/v0/batch/…) flow to `init`.
CommonSolve.solve(prob::DewdropNetwork, alg::FixedStep; kwargs...) = _solve(prob, alg, true; kwargs...)

function _solve(prob::DewdropNetwork, alg::FixedStep, threaded::Bool; advise::Bool = true, kwargs...)
    integ = _init(prob, alg, threaded; kwargs...)
    sol = solve!(integ)
    advise && _run_advisor(prob, integ, sol, get(kwargs, :scatter, :auto))   # honour the run's actual scatter in the advice
    return sol
end
