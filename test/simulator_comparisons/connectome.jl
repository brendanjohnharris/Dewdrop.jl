# Zero-based, fixed in-degree wiring and signed edge checksum from spec.toml.
import TOML
const SPEC = TOML.parsefile(joinpath(@__DIR__, "spec.toml"))

@inline function _splitmix64(state::UInt64)
    state += 0x9e3779b97f4a7c15
    z = state
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31), state
end

"""Draw K distinct sources per target in stream order, excluding the target."""
function connectome(N::Int, K::Int, seed::Int)
    0 ≤ K < N || throw(ArgumentError("fixed in-degree requires 0 ≤ K < N"))
    pre = Vector{Int}(undef, N * K)
    post = similar(pre)
    seen = fill(-1, N)   # last target to choose each source
    for j in 0:(N - 1)
        state, _ = _splitmix64(UInt64(seed) + UInt64(j))
        seen[j + 1] = j
        e = j * K
        while e < (j + 1) * K
            z, state = _splitmix64(state)
            i = Int(z % UInt64(N))
            seen[i + 1] == j && continue
            seen[i + 1] = j
            e += 1
            pre[e] = i
            post[e] = j
        end
    end
    return pre, post
end

function signed_edges(N, ::Type{T}) where {T}
    nw, sy = SPEC["network"], SPEC["synapse"]
    pre, post = connectome(N, nw["K"], nw["seed"])
    ne = floor(Int, nw["ne_frac"] * N)::Int
    exc = T(sy["GE"])::T
    inh = -T(sy["GI"])::T
    return pre, post, [i < ne ? exc : inh for i in pre]
end

function edge_checksum(pre, post, weight)
    total = zero(UInt64)
    for e in eachindex(pre, post, weight)
        key = (UInt64(pre[e]) << 32) | (UInt64(post[e]) << 1) | (weight[e] < 0)
        total += first(_splitmix64(key))
    end
    return string(total; base = 16, pad = 16)
end
