# * Event-driven sparse scatter: the spike-propagation inner loop, written once as a
# KernelAbstractions kernel so the same source runs on CPU (`@threads`) and GPU (PTX/AIR).
# One thread per presynaptic neuron; spiking neurons walk their CSR row and deposit each
# synapse's weight into the delay ring buffer at (now + per-synapse delay), accumulating with
# `Atomix.@atomic` (several presynaptic spikes may hit the same target+slot in a step).
# Order-independent atomic accumulation also keeps the operator deterministic. Only spiking
# neurons do work, so cost scales with spikes, not with the synapse count (the BrainPy lesson).

using KernelAbstractions: @kernel, @index, @Const, get_backend, synchronize
import Atomix

# edge-parallel scatter: one thread per synapse, not per presynaptic neuron. Every synapse is an
# independent thread with uniform work (one conditional atomic), so the device saturates even when
# only a few neurons fire; a per-neuron thread would instead walk a whole row serially and leave
# most of the device idle. The presynaptic source is read from the materialised `src` array (sorted,
# so the idle-thread reads stay coalesced) rather than binary-searching rowptr per edge, whose
# O(log npre) work dominates at large nedges.
@kernel function _scatter_edge_kernel!(
        slots, @Const(spiked), @Const(src), @Const(post), @Const(weight), @Const(delay), now, L, scale
    )
    e = @index(Global)
    @inbounds begin
        pre = src[e]
        if spiked[pre]
            slot = mod(now + delay[e], L) + 1
            Atomix.@atomic slots[post[e], slot] += _fp_quantise(eltype(slots), weight[e], scale)
        end
    end
end

"""
    scatter!(buf, conn, spiked, now)

Scatter the spikes in `spiked` (a per-presynaptic-neuron mask) through connectivity `conn`
into the delay ring buffer `buf` at the current step `now`. Each spiking neuron's synapses
deposit their weight into the postsynaptic target's slot `(now + delay) mod L`. Runs on
whatever backend owns `buf.slots` (CPU or device) via `get_backend`; the device path is
edge-parallel (one thread per synapse), the CPU path a serial per-neuron walk.
"""
scatter!(buf::DelayBuffer, conn::SparseCSR, spiked, now::Integer; sync::Bool = true) =
    _scatter!(buf, conn, spiked, now, true; sync)

# Only the neurons in `rows` have connections. A device visits the connections themselves.
@inline _scatter_nosync!(buf, conn, spiked, integ; rows = axes(spiked, 1)) =
    _scatter!(buf, conn, spiked, integ.n, integ.threaded; sync = false, rows)

function _scatter!(buf::DelayBuffer, conn::SparseCSR, spiked, now::Integer, threaded::Bool; sync::Bool, rows = nothing)
    backend = get_backend(buf.slots)
    ne = nedges(conn)
    if ne > 0
        _scatter_edge_kernel!(backend)(
            buf.slots, spiked, conn.src, conn.post, conn.weight, conn.delay, Int(now), buf.L, buf.scale;
            ndrange = ne,
        )
    end
    # Some backends (e.g. the JLArrays reference backend) run kernels synchronously and
    # define no `synchronize`; only wait where the backend actually needs it (CPU, GPU). The
    # fused device step passes `sync = false` so steps pipeline on one stream; the
    # next deliver/read on the same stream still sees this scatter's writes.
    sync && applicable(synchronize, backend) && synchronize(backend)
    return nothing
end

# CPU fast path. The per-step KernelAbstractions launch + `synchronize` round-trip dominates
# the small-N regime (the launch-bound bottleneck); a plain serial walk over the spiking
# neurons' CSR rows removes it entirely. Serial accumulation visits each (target, slot) in a
# fixed presynaptic order, so it is deterministic and needs no atomics. Dispatched on plain
# `Array` storage; the device path keeps the kernel above. Result matches the kernel for any
# input (same set of additions).

# Threading costs a fixed `@threads` dispatch (~13 µs here, independent of the work), so it only pays
# once enough edges are deposited to amortise it. Below the threshold the serial walk wins, by up to
# 14x at the sparse end, where most rows are skipped and each thread gets almost nothing to do.
# Both the dispatch cost and the speedup scale with the thread count, so the threshold is per thread,
# as in `_TIGHT_MIN_PER_THREAD` for the dense loop. Measured crossover on 16 threads: serial ahead at
# ~4·10^3 deposits per step, threaded ahead at ~10^4, hence ~625 each. The work estimate is this step's
# spiking rows times the mean out-degree. Both branches leave the same ring contents (fixed-point
# counts, so integer addition is associative), so the choice changes speed and nothing else.
const _SCATTER_MIN_PER_THREAD = 625
# `size(spiked, 1)` is the presynaptic count for both a scalar `(N,)` mask and a batched `(N, B)` one,
# so the batched scatters (which thread over the member axis) use the same estimate and threshold.
# Only counts add up alike in any order, and atomically. Threads leave other rings (of dual numbers, or in Enzyme) alone.
@inline _adds_in_parallel(buf) = eltype(buf.slots) <: Integer
@inline _scatter_work(conn, spiked, rows = axes(spiked, 1)) = count(_of_rows(spiked, rows)) * (nedges(conn) ÷ max(length(rows), 1))
@inline _of_rows(spiked::AbstractVector, rows) = view(spiked, rows)
@inline _of_rows(spiked, rows) = view(spiked, rows, :)

function _scatter!(
        buf::DelayBuffer{<:Array},
        conn::SparseCSR{<:Array, <:Array, <:Array, <:Array},
        spiked::AbstractArray, now::Integer, threaded::Bool; sync::Bool, rows = axes(spiked, 1),
    )
    slots, L, scale = buf.slots, buf.L, buf.scale
    rowptr, post, weight, delay = conn.rowptr, conn.post, conn.weight, conn.delay
    n = Int(now)
    if !threaded || !_adds_in_parallel(buf) || Threads.nthreads() == 1 || _scatter_work(conn, spiked, rows) < Threads.nthreads() * _SCATTER_MIN_PER_THREAD
        # serial: no contention, so no atomics needed.
        @inbounds for pre in rows
            spiked[pre] || continue
            for e in rowptr[pre]:(rowptr[pre + 1] - 1)
                slots[post[e], mod(n + delay[e], L) + 1] += _fp_quantise(eltype(slots), weight[e], scale)
            end
        end
    else
        # partitioned over presynaptic neurons across threads; disjoint rows, but two threads may
        # hit the same (target, slot), so accumulate atomically. The ring holds fixed-point counts,
        # and integer addition is associative, so this is bit-identical to the serial branch above
        # and to the device kernel, whatever order the deposits land in.
        @inbounds Threads.@threads for pre in rows
            spiked[pre] || continue
            for e in rowptr[pre]:(rowptr[pre + 1] - 1)
                Atomix.@atomic slots[post[e], mod(n + delay[e], L) + 1] += _fp_quantise(eltype(slots), weight[e], scale)
            end
        end
    end
    return nothing
end
