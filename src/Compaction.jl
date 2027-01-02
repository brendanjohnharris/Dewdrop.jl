# * Compacted scatter (opt-in device fast path for the sparse-firing regime)
#
# The edge-parallel scatter (Scatter.jl) launches one thread per synapse and lets the idle ones
# (whose source did not spike) exit early. At realistic firing (rate*dt ≈ 0.1-1% of neurons per
# step) that is mostly wasted threads. The compacted scatter instead processes only active
# synapses, in two phases:
#   1. compactify: build a dense list `active` of the spiking neurons (atomic-append), with the
#      count in `na`. One pass over N; cheap at sparse firing.
#   2. a 2-level scatter: launch (maxdeg × na) threads, thread (j, a) handling the j-th edge of
#      active neuron `active[a]` (rows shorter than maxdeg early-exit). Every launched group maps
#      to a real spiking neuron, so the device does work proportional to active synapses, not all
#      synapses: measured up to ~30× over edge-parallel at high degree + sparse firing.
#
# Cost: the launch needs the active count `na` on the host (to size the 2-level grid), i.e. one
# device→host read per step. That reintroduces a per-step sync (which the fused device step removed):
# negligible when the step is scatter-bound (the regime where compaction is used), but a net
# loss in the launch-bound small-N regime, so this path is opt-in (`solve(...; scatter = :compacted)`)
# and the performance advisor only suggests it when the regime fits.

# Per-projection compaction is shared across a population's projections (they scatter the same
# spike mask), so the scratch lives on the integrator and `active`/`na` are filled once per step.
struct CompactionScratch{AV, NV}
    active::AV    # (npre,) device Int32: compacted spiking-neuron indices (only 1:na are valid)
    na::NV        # (1,) device Int: number of spiking neurons this step
    na_host::Vector{Int}
end
Adapt.adapt_structure(to, c::CompactionScratch) = CompactionScratch(adapt(to, c.active), adapt(to, c.na), c.na_host)

function CompactionScratch(arch, npre::Integer)
    return CompactionScratch(fill!(allocate(arch, Int32, Int(npre)), Int32(0)), fill!(allocate(arch, Int, 1), 0), zeros(Int, 1))
end

# Atomic-append the spiking neurons into `active`; `na[1]` holds the running (and final) count.
# `na` must be zeroed before launch. The atomic returns the post-increment value → a 1-based slot.
@kernel function _compactify_kernel!(active, na, @Const(spiked))
    i = @index(Global)
    @inbounds if spiked[i]
        j = Atomix.@atomic na[1] += 1
        active[j] = i % eltype(active)
    end
end

# 2-level compacted scatter: thread (j, a) deposits the j-th edge of spiking neuron active[a].
@kernel function _scatter_compacted_kernel!(
        slots, @Const(active), @Const(rowptr), @Const(post), @Const(weight), @Const(delay), now, L, scale
    )
    I = @index(Global, Cartesian)
    j = I[1]
    a = I[2]
    @inbounds begin
        pre = active[a]
        rs = rowptr[pre]
        if j ≤ rowptr[pre + 1] - rs                  # row may be shorter than maxdeg
            e = rs + (j - 1)
            slot = mod(now + delay[e], L) + 1
            Atomix.@atomic slots[post[e], slot] += _fp_quantise(eltype(slots), weight[e], scale)
        end
    end
end

# One bulk read into reused host storage, shared by every projection.
function _compact!(c::CompactionScratch, spiked)
    fill!(c.na, 0)
    isempty(spiked) || _compactify_kernel!(get_backend(spiked))(c.active, c.na, spiked; ndrange = length(spiked))
    na = only(copyto!(c.na_host, c.na))
    return (; c.active, na, most = na)
end

# Scatter only the active synapses into the ring (the compacted analogue of `scatter!`).
function compacted_scatter!(buf::DelayBuffer, conn::SparseCSR, active, na::Integer, now::Integer; sync::Bool = false)
    (na == 0 || conn.maxdeg == 0) && return nothing
    backend = get_backend(buf.slots)
    _scatter_compacted_kernel!(backend)(
        buf.slots, active, conn.rowptr, conn.post, conn.weight, conn.delay, Int(now), buf.L, buf.scale;
        ndrange = (conn.maxdeg, Int(na)),
    )
    sync && applicable(synchronize, backend) && synchronize(backend)
    return nothing
end

# The launch takes `maxdeg` threads for each of the `na` spikes. With a few hubs, or when most neurons fire at once, that
# exceeds the one thread per edge of the edge-parallel scatter, which then serves the projection for this step.
_compacts(conn::SparseCSR, na::Integer) = conn.maxdeg * na ≤ nedges(conn)
@inline function _compacted_propagate!(syn::AbstractSynapseState, active, na, integ)
    _adds_in_parallel(syn.buf) && _compacts(syn.conn, na) || return _propagate_nosync!(syn, integ)
    compacted_scatter!(syn.buf, syn.conn, active, na, integ.n; sync = false)
    return nothing
end
@inline _compacted_propagate_all!(s::Tuple, active, na, integ) =
    _foreach_tuple!(_compacted_propagate!, s, active, na, integ)

# The propagate step, dispatched on the integrator's compaction scratch: `nothing` → the
# edge-parallel scatter (no per-step sync); a `CompactionScratch` → compactify once, read `na`
# (the per-step device→host sync), then the 2-level compacted scatter for every projection.
@inline _propagate_step!(::Nothing, integ) = _propagate_all_nosync!(integ.syns, integ)
function _propagate_step!(c::CompactionScratch, integ)
    list = _compact!(c, integ.spiked)
    _compacted_propagate_all!(integ.syns, list.active, list.na, integ)
    return nothing
end
