# * Streaming temporal reducers (M-stream).
# A vector has an implicit second axis of length one. Both indexing and
# broadcasting therefore give one column per member, even for a single run.
# Consume one sample per step and accumulate a reduced temporal statistic on-device, so a
# long per-(neuron, member) trace is never materialised: not on the host, not on the device. This is
# the streaming analogue of running a windowed/lag estimator over a fully recorded trace; it needs a fixed
# ring/segment buffer (O(max lag) or O(nfft)), and only `Fano` a table of its window edges for the run. The
# `update!`/`result` pair is backend-generic (KernelAbstractions + AbstractFFTs), so the same code runs on
# CPU and GPU; only the small reduced result is brought to the host.

using KernelAbstractions: @kernel, @index, @Const, get_backend
using FFTW: rfft, plan_rfft
using LinearAlgebra: mul!

# StreamingMADev: p=1 mean absolute displacement at integer lags
# The streaming form of `TimeseriesTools.madev(x, lags; p = 1)` = `mean_t |x(t) − x(t+k)|` over the `n−k`
# valid pairs, per lag `k`. A ring of the last `maxlag + 1` samples per (n_out, B) lets each new sample
# x(s) accumulate `|x(s) − x(s−k)|` for every lag `k < s`; `result` divides by the pair count `nseen − k`.
struct StreamingMADev{RB, AC, LV}
    ring::RB     # (n_out, B, Lring), Lring = maxlag + 1: the last Lring samples, ring-indexed by step
    acc::AC      # (n_out, B, nlags): running Σ |x(s) − x(s−k)|
    lags::LV     # device vector of positive Int lags, in the order given (the order of the result)
    Lring::Int
end
Adapt.@adapt_structure StreamingMADev

function StreamingMADev(arch, ::Type{T}, n_out::Integer, B::Integer, lags) where {T}
    lagv = collect(Int, lags)
    all(>(0), lagv) || throw(ArgumentError("madev lags must be positive integers (got $lagv)"))
    Lring = maximum(lagv) + 1
    ring = fill!(allocate(arch, T, Int(n_out), Int(B), Lring), zero(T))
    acc = fill!(allocate(arch, T, Int(n_out), Int(B), length(lagv)), zero(T))
    return StreamingMADev(ring, acc, on_architecture(arch, lagv), Lring)
end

# Visit a column at a time on the CPU so each lag reads consecutive cells.
# A device thread owns one row of that column. No two threads share a cell.
@inline function _madev_update!(rows, b, m, xt, s)
    slot = mod(s - 1, m.Lring) + 1
    @inbounds for i in rows
        m.ring[i, b, slot] = xt[i, b]
    end
    @inbounds for li in eachindex(m.lags)
        k = m.lags[li]
        s > k || continue
        prev = mod(s - k - 1, m.Lring) + 1
        for i in rows
            m.acc[i, b, li] += abs(m.ring[i, b, slot] - m.ring[i, b, prev])
        end
    end
    return nothing
end

@kernel function _madev_update_kernel!(m, @Const(xt), s)
    i, b = @index(Global, NTuple)
    _madev_update!(i:i, b, m, xt, s)
end
function update!(m::StreamingMADev, xt::AbstractVecOrMat, s::Integer)
    isempty(xt) && return m      # a GPU cannot launch over an empty group
    _madev_update_kernel!(get_backend(m.acc))(m, xt, Int(s); ndrange = (size(xt, 1), size(xt, 2)))
    return m
end
function update!(m::StreamingMADev{<:Array}, xt::AbstractVecOrMat, s::Integer)
    for b in axes(xt, 2)
        _madev_update!(axes(xt, 1), b, m, xt, s)
    end
    return m
end

# Finalise to a host `(n_out, B, nlags)` array: each lag's running sum / its pair count `nseen − k`
# (0 where the lag never had a valid pair). Small (no nsteps axis), so the device→host copy is cheap.
function result(m::StreamingMADev, nseen::Integer)
    lagv = Array(m.lags)
    out = Array(m.acc)
    @inbounds for li in eachindex(lagv)
        np = nseen - lagv[li]
        @views out[:, :, li] .*= (np > 0 ? inv(float(eltype(out))(np)) : zero(eltype(out)))
    end
    return out
end

# StreamingWelch: averaged Welch periodogram (power spectrum)
# The streaming form of `TimeseriesTools.spectrum(x .- mean(x), f_min)` (a Hann-windowed, 50%-overlap Welch
# periodogram, Parseval-normalised). Segments complete at the same step for every (neuron, member), so each
# completed segment is transformed with one batched `rfft` along the time axis (FFTW on CPU, CUFFT on GPU).
#
# Global mean removal is not one-pass directly, but the rFFT is linear: with raw segment `r` and window `h`,
# `rfft((r − μ)·h) = rfft(r·h) − μ·rfft(h) = Yr − μ·H`. So we accumulate the raw windowed-segment transforms
# (`ΣYr` complex and `Σ|Yr|²` real) plus the raw moments `Σr, Σr²`, and apply the exact mean (μ = Σr/n) and
# Parseval normalisation analytically in `result`. This keeps the pass single and the result bit-equal to the
# batch reference (to FFT round-off). nfft / overlap / window / normalisation mirror `_periodogram` (padding 0).
mutable struct StreamingWelch{BUF, YS, AP2, AP1, SX, HW, HV, PL, T}
    const buf::BUF       # (nfft, n_out, B) sliding raw segment buffer (no mean removal)
    const seg::BUF       # (nfft, n_out, B) scratch: `buf` windowed; reused, so a segment allocates nothing
    const Yr::YS         # (nfreq, n_out, B) scratch: the segment transform, likewise reused
    const accP2::AP2     # (nfreq, n_out, B) real:    Σ_seg |Yr|²  (Yr = rfft(raw_seg .* hann))
    const accP1::AP1     # (nfreq, n_out, B) complex: Σ_seg  Yr
    const sumr::SX       # (n_out, B): Σ_t r(t)
    const sumr2::SX      # (n_out, B): Σ_t r(t)²
    const hann::HW       # (nfft,) device window
    const H::HV          # (nfreq,) host complex = rfft(hann); used for the mean correction in `result`
    const plan::PL       # batched rfft plan along dim 1 of an (nfft, n_out, B) array
    const nfft::Int
    const overlap::Int
    const nfreq::Int
    const A::T           # Σ hann²  (window power)
    const fs::T          # sampling rate (= 1/dt)
    fill::Int            # samples currently staged in `buf`
    nseg::Int            # completed segments transformed so far
end

# nfft from (fs, f_min), matching `_periodogram`: ceil(fs/f_min), forced even (padding = 0 here).
function _welch_nfft(fs::Real, f_min::Real)
    f_min > 0 || throw(ArgumentError("Welch f_min must be > 0 (got $f_min)"))
    nfft = ceil(Int, float(fs) / float(f_min))
    isodd(nfft) && (nfft += 1)
    # 4, not 2: the symmetric Hann window `0.5 - 0.5cos(2πj/(nfft-1))` is exactly [0, 0] at nfft = 2,
    # so the window power (and every normalisation derived from it) would be zero.
    nfft ≥ 4 || throw(ArgumentError("Welch nfft = $nfft < 4; lower f_min or raise fs"))
    return nfft
end

_welch_plan(buf) = isempty(buf) ? nothing : plan_rfft(buf, 1)   # CUFFT has no plan for an empty group

# The plan belongs to the destination device. Only the mean correction H stays on the host.
function Adapt.adapt_structure(to, m::StreamingWelch)
    buf = adapt(to, m.buf)
    return StreamingWelch(
        buf, adapt(to, m.seg), adapt(to, m.Yr), adapt(to, m.accP2), adapt(to, m.accP1),
        adapt(to, m.sumr), adapt(to, m.sumr2), adapt(to, m.hann), m.H, _welch_plan(buf),
        m.nfft, m.overlap, m.nfreq, m.A, m.fs, m.fill, m.nseg
    )
end

function StreamingWelch(arch, ::Type{T}, n_out::Integer, B::Integer, fs::Real, f_min::Real) where {T}
    T <: Union{Float32, Float64} || throw(ArgumentError("Welch requires Float32 or Float64 for the FFT (got $T)"))
    nfft = _welch_nfft(fs, f_min)
    overlap = nfft ÷ 2
    nfreq = nfft ÷ 2 + 1
    hann_h = T[0.5 - 0.5 * cos(2 * π * j / (nfft - 1)) for j in 0:(nfft - 1)]   # _periodogram window
    A = sum(abs2, hann_h)
    H = rfft(hann_h)                                                            # (nfreq,) host complex
    buf = fill!(allocate(arch, T, nfft, Int(n_out), Int(B)), zero(T))
    # The accumulators are Float64 whatever the state type: removing the mean analytically means
    # differencing operands that both scale with the raw signal, and for a membrane trace they agree to
    # ~8 significant digits. In Float32 that difference is round-off, which turns the variance negative
    # and leaves the removed mean as a DC peak bigger than the signal. `buf` (much the largest array
    # here) keeps the state type; only these reductions widen.
    accP2 = fill!(allocate(arch, Float64, nfreq, Int(n_out), Int(B)), 0.0)
    accP1 = fill!(allocate(arch, ComplexF64, nfreq, Int(n_out), Int(B)), zero(ComplexF64))
    sumr = fill!(allocate(arch, Float64, Int(n_out), Int(B)), 0.0)
    sumr2 = fill!(allocate(arch, Float64, Int(n_out), Int(B)), 0.0)
    hann = on_architecture(arch, hann_h)
    plan = _welch_plan(buf)
    seg = fill!(allocate(arch, T, nfft, Int(n_out), Int(B)), zero(T))
    Yr = fill!(allocate(arch, Complex{T}, nfreq, Int(n_out), Int(B)), zero(Complex{T}))
    return StreamingWelch(
        buf, seg, Yr, accP2, accP1, sumr, sumr2, hann, H, plan, nfft, overlap, nfreq, T(A), T(fs), 0, 0
    )
end

# Feed the s-th recorded sample `xt` ((n_out × B) view of the engine's selected state). Accumulate raw
# moments every step; on a full segment, batch-rFFT it and accumulate the windowed transform, then slide.
function update!(m::StreamingWelch, xt::AbstractVecOrMat, ::Integer = 0)
    m.sumr .+= xt
    m.sumr2 .+= abs2.(xt)
    m.fill += 1
    @inbounds @views m.buf[m.fill, :, :] .= xt
    if m.fill == m.nfft
        m.seg .= m.buf .* m.hann  # Hann-windowed raw segment (into scratch)
        isempty(m.seg) || mul!(m.Yr, m.plan, m.seg)      # (nfreq, n_out, B) complex, in place
        m.accP2 .+= abs2.(m.Yr)
        m.accP1 .+= m.Yr
        m.nseg += 1
        ov = m.overlap
        @inbounds @views m.buf[1:ov, :, :] .= m.buf[(m.nfft - ov + 1):m.nfft, :, :]   # slide: keep last `overlap`
        m.fill = ov
    end
    return m
end

# Finalise to a host `(n_out, B, nfreq)` power spectrum, applying the analytic global-mean correction and the
# `_periodogram`/`_powerspectrum`/`powerspectrum` Parseval normalisation. All host-side over small arrays.
function result(m::StreamingWelch, nseen::Integer)
    m.nseg ≥ 1 || throw(ArgumentError("StreamingWelch: no complete segments (nseen = $nseen < nfft = $(m.nfft))"))
    P2 = Array(m.accP2) ./ m.nseg                       # (nfreq, n_out, B)
    P1 = Array(m.accP1) ./ m.nseg                       # complex
    H = m.H                                             # (nfreq,) complex
    sr = Array(m.sumr); sr2 = Array(m.sumr2)            # (n_out, B)
    nfft, A, fs, nfreq = m.nfft, m.A, m.fs, m.nfreq
    df = fs / nfft
    duration = (nseen - 1) / fs                         # (last − first) time, = (n−1)·dt
    norm = nfft^2 * A
    n_out, B = size(sr)
    Tout = typeof(A)                                    # the state float type; accumulation is Float64
    out = Array{Tout}(undef, n_out, B, nfreq)
    meanS = Vector{Float64}(undef, nfreq)
    @inbounds for b in 1:B, i in 1:n_out
        μ = sr[i, b] / nseen
        sumx2 = sr2[i, b] - sr[i, b]^2 / nseen          # Σ (r − μ)²
        for f in 1:nfreq
            meanS[f] = (P2[f, i, b] - 2μ * real(P1[f, i, b] * conj(H[f])) + μ^2 * abs2(H[f])) / norm
        end
        scalar1 = (sum(meanS) - 0.5 * meanS[1]) * df
        # a channel that never moves (a silent neuron clamped at rest) has no variance and no spectrum,
        # so the variance-matching factor is 0/0; write the zero spectrum rather than propagate NaN
        if sumx2 ≤ 0 || scalar1 ≤ 0
            @views out[i, b, :] .= zero(Tout)
            continue
        end
        fac = 0.5 * (sumx2 / fs) / (scalar1 * duration)
        for f in 1:nfreq
            # The mean is removed analytically (`|Yr|² − 2μRe(Yr H̄) + μ²|H|²`), so a bin whose true power
            # is far below the transform's round-off can land a few ulps negative. Power is not, so floor it.
            out[i, b, f] = max(fac * meanS[f], zero(eltype(out)))
        end
    end
    return out
end

# StreamingRate: per-(neuron, member) mean firing rate
# Total spikes / observation time: a single (n_out, B) cumulative count, finalised as `count / (nseen·dt)`
# (the per-cell `firing_rate` convention, duration = nsteps·dt). `xt` is the per-step Bool spike slice.
struct StreamingRate{C, T}
    count::C     # (n_out, B): Σ_t spike(t)
    dt::T
end
Adapt.@adapt_structure StreamingRate

function StreamingRate(arch, ::Type{T}, n_out::Integer, B::Integer, dt::Real) where {T}
    count = fill!(allocate(arch, T, Int(n_out), Int(B)), zero(T))
    return StreamingRate(count, T(dt))
end

update!(m::StreamingRate, xt::AbstractVecOrMat, ::Integer = 0) = (m.count .+= xt; m)
result(m::StreamingRate, nseen::Integer) = Array(m.count) ./ (nseen * m.dt)   # (n_out, B) rate

# StreamingFano: per-(neuron, member) Fano factor curve over count windows
# The streaming form of `TimeseriesTools.fano_factor(spikes, τs)` = `var(counts; mean=m)/m` (Bessel-corrected)
# of spike counts in width-`τ` windows, per timescale `τ`. Windows are a fixed grid aligned to the recording
# start (origin 0): window j of τ is `[jτ, (j+1)τ)`. We keep a cumulative per-neuron count `cum`; when a
# sample's time crosses into a new window for τ (`floor(t/τ)` increments, ≤ 1 crossing/step since τ ≥ dt), the
# just-completed window's count `cum − cum_last` folds into Σcount / Σcount², and `cum_last ← cum`. Only
# complete windows are counted (the trailing partial is dropped), and `result` forms `(nb·Σc² − (Σc)²)/((nb−1)·Σc)`
# with `nb` the number of windows folded. (Origin 0 vs TimeseriesTools' per-neuron min-spike origin → agrees up to bin
# alignment, not bit-identical.)
struct StreamingFano{CU, AC, KV}
    cum::CU      # (n_out, B): cumulative Σ spike(t) up to (not incl.) the current step
    cum_last::AC # (n_out, B, ntau): cum at each τ's last window boundary
    sumc::AC     # (n_out, B, ntau): Σ window counts
    sumc2::AC    # (n_out, B, ntau): Σ window counts²
    close_k::KV  # device Int32 vector: the closing-τ indices for every recorded step, concatenated
    close_off::Vector{Int}  # host offsets (nrec+2): step s closes `close_k[close_off[s]+1 : close_off[s+1]]`
end
# Device arrays follow the run architecture; `close_off` stays a host Vector (it sizes each step's launch).
Adapt.adapt_structure(to, m::StreamingFano) = StreamingFano(
    adapt(to, m.cum), adapt(to, m.cum_last), adapt(to, m.sumc), adapt(to, m.sumc2),
    adapt(to, m.close_k), m.close_off,
)

# A time in Float64; `0.1f0` stands for 0.1.
_decimal(t) = Float64(t)
_decimal(t::Union{Float16, Float32}) = isfinite(t) ? Float64(rationalize(t)) : Float64(t)

# `nrec` upper-bounds the number of recorded samples (the `update!` step index `s ∈ 1:nrec`). Whether a window
# closes depends only on `(τ, s)`, not on the neuron or member, so we precompute, per step, exactly which
# timescales close a window. Each step then folds only its few closing τ's instead of launching a thread per
# (i,b,τ) that re-derives the identical test and mostly exits. An edge that falls on a step is decided by the
# last digit, so the windows are laid out in Float64, from `taus` and `dt` as given, whatever the state type `T`.
function StreamingFano(arch, ::Type{T}, n_out::Integer, B::Integer, taus, dt::Real, nrec::Integer) where {T}
    step = _decimal(dt)
    widths = map(taus) do τ                                  # in steps
        w = Float64(τ) / step
        isapprox(w, round(w); rtol = 2 * eps(Float32)) ? round(w) : w   # `taus` may have been Float32
    end
    all(≥(1), widths) || throw(
        ArgumentError("Fano timescales must be at least dt = $step (got $(taus[.!(widths .≥ 1)]))")
    )
    ntau = length(widths)
    nclosed = zeros(Int, ntau)
    close_k = Int32[]
    close_off = zeros(Int, Int(nrec) + 2)
    @inbounds for s in 1:(Int(nrec) + 1)                     # step s starts at (s - 1)·dt; the last closes the run
        for k in 1:ntau
            if s - 1 ≥ (nclosed[k] + 1) * widths[k] * (1 - 1.0e-12)   # tolerance: the product is rounded
                push!(close_k, Int32(k))
                nclosed[k] += 1
            end
        end
        close_off[s + 1] = length(close_k)
    end
    z3() = fill!(allocate(arch, T, Int(n_out), Int(B), ntau), zero(T))
    return StreamingFano(
        fill!(allocate(arch, T, Int(n_out), Int(B)), zero(T)), z3(), z3(), z3(),
        on_architecture(arch, close_k), close_off
    )
end

# Each width closes at most once per step. As for MADev, visit a column
# on the CPU or one cell per thread on a device.
@inline function _fano_fold!(rows, b, k, cum, cum_last, sumc, sumc2)
    @inbounds for i in rows
        c = cum[i, b] - cum_last[i, b, k]
        sumc[i, b, k] += c
        sumc2[i, b, k] += c * c
        cum_last[i, b, k] = cum[i, b]
    end
    return nothing
end

@kernel function _fano_fold_kernel!(@Const(cum), cum_last, sumc, sumc2, @Const(close_k), off)
    i, b, j = @index(Global, NTuple)
    @inbounds _fano_fold!(i:i, b, close_k[off + j], cum, cum_last, sumc, sumc2)
end
function _fold_windows!(m::StreamingFano, off, nc)
    _fano_fold_kernel!(get_backend(m.cum))(
        m.cum, m.cum_last, m.sumc, m.sumc2, m.close_k, off; ndrange = (size(m.cum)..., nc)
    )
    return nothing
end
function _fold_windows!(m::StreamingFano{<:Array}, off, nc)
    for j in (off + 1):(off + nc), b in axes(m.cum, 2)
        _fano_fold!(axes(m.cum, 1), b, m.close_k[j], m.cum, m.cum_last, m.sumc, m.sumc2)
    end
    return nothing
end

function update!(m::StreamingFano, xt::AbstractVecOrMat, s::Integer)
    off = m.close_off[s]
    nc = m.close_off[s + 1] - off
    nc > 0 && !isempty(xt) && _fold_windows!(m, off, nc)
    m.cum .+= xt       # the windows that just closed include only steps through s - 1
    return m
end

function result(m::StreamingFano, nseen::Integer)
    sumc = Array(m.sumc); sumc2 = Array(m.sumc2)
    n_out, B, ntau = size(sumc)
    nbs = zeros(Int, ntau)                                    # complete windows, counted as they were folded
    close_k = Array(m.close_k)
    foreach(k -> nbs[k] += 1, @view close_k[1:m.close_off[min(nseen + 1, end)]])
    if nseen + 2 ≤ length(m.close_off)                        # windows that end with the run: no later step folds them
        closing = @view close_k[(m.close_off[nseen + 1] + 1):m.close_off[nseen + 2]]
        if !isempty(closing)
            cum, cum_last = on_architecture.(Ref(CPU()), (m.cum, m.cum_last))    # no copy on the CPU
            for k in closing
                c = cum .- @view cum_last[:, :, k]
                sumc[:, :, k] .+= c; sumc2[:, :, k] .+= c .* c; nbs[k] += 1
            end
        end
    end
    out = Array{eltype(sumc)}(undef, n_out, B, ntau)
    nan = eltype(out)(NaN)
    @inbounds for k in 1:ntau
        nb = nbs[k]
        for b in 1:B, i in 1:n_out
            sc = sumc[i, b, k]; sc2 = sumc2[i, b, k]
            out[i, b, k] = (nb < 2 || sc == 0) ? nan : (nb * sc2 - sc^2) / ((nb - 1) * sc)
        end
    end
    return out
end

# Temporal monitors keep the member axis, with B = 1 for a single run.
# These hook the per-step recording loop and fold each sample into a streaming reducer, so the long trace is
# never stored. `lags` count recorded samples and `transient` steps of the run (the caller converts physical
# time); `Welch.f_min` is a frequency resolved against the recorded rate fs = 1/(every·dt).
"""
    MADev(var; of=:all, lags, transient=0, every=1)

Stream the p=1 mean-absolute-displacement of `var` (`:itot`, `:V`, …) at integer step `lags`, skipping the
first `transient` steps of the run. On-device analogue of `TimeseriesTools.madev`; result is `(n_out, B, nlags)`,
with the lags in the order given. A single run has `B = 1`.
"""
struct MADev
    var::Symbol
    of::Any
    lags::Vector{Int}
    transient::Int
    every::Int
end
MADev(var::Symbol; of = :all, lags, transient::Integer = 0, every::Integer = 1) =
    MADev(var, of, collect(Int, lags), Int(transient), Int(every))

"""
    Welch(var; of=:all, f_min, transient=0, every=1)

Stream the Hann-windowed, 50%-overlap Welch power spectrum of `var` (mean removed), with minimum resolved
frequency `f_min` (window `nfft = ceil(fs/f_min)`, `fs = 1/(every·dt)`), skipping the first `transient`
steps of the run. On-device analogue of `TimeseriesTools.spectrum(x .- mean(x), f_min)`; result is `(n_out, B, nfreq)`.
A single run has `B = 1`. The FFT requires a `Float32` or `Float64` network.
"""
struct Welch
    var::Symbol
    of::Any
    f_min::Float64
    transient::Int
    every::Int
end
Welch(var::Symbol; of = :all, f_min, transient::Integer = 0, every::Integer = 1) =
    Welch(var, of, Float64(to_rate(f_min)), Int(transient), Int(every))

const _NO_STRIDE = "Omit `every`: the result has no time axis, so a stride saves no memory."

"""
    SpikeRate(; of=:all, transient=0)

Stream the per-(neuron, member) mean firing rate (total spikes / observation time) of the selected units,
skipping the first `transient` steps of the run. Result is `(n_out, B)`, with `B = 1` for a single run.
`every > 1` is refused because a stride drops spikes.
"""
struct SpikeRate
    of::Any
    transient::Int
    every::Int
end
function SpikeRate(; of = :all, transient::Integer = 0, every::Integer = 1)
    _check_reduction(Int(every), 1, true, "SpikeRate", _NO_STRIDE)
    return SpikeRate(of, Int(transient), Int(every))
end

"""
    Fano(; of=:all, taus, transient=0)

Stream the per-(neuron, member) Fano factor curve (variance/mean of spike counts in width-`τ` windows) at
timescales `taus` (same time units as `dt`, each at least `dt`), skipping the first `transient` steps of the run.
On-device analogue of `TimeseriesTools.fano_factor(spikes, taus)` (fixed grid aligned to the recording start).
Result is `(n_out, B, ntau)`, with `B = 1` for a single run. `every > 1` is refused because a stride drops spikes.

Window `j = 0, 1, …` holds the steps that start in `[jτ, (j+1)τ)`, timed from the first recorded step, so a `τ`
that is a multiple of `dt` gives windows of `τ/dt` steps. The last one counts if it is complete.
"""
struct Fano
    of::Any
    taus::Vector{Float64}
    transient::Int
    every::Int
end
function Fano(; of = :all, taus, transient::Integer = 0, every::Integer = 1)
    _check_reduction(Int(every), 1, true, "Fano", _NO_STRIDE)
    return Fano(of, Float64[_decimal(τ) for τ in to_time(taus)], Int(transient), Int(every))
end

export MADev, Welch, SpikeRate, Fano

const StreamingReducer = Union{MADev, Welch, SpikeRate, Fano}

mutable struct TemporalMonitor{P, R, S, I}
    const spec::P
    const reducer::R
    const src::S
    const idx::I
    k::Int               # number of recorded samples
end
Adapt.@adapt_structure TemporalMonitor

Base.@constprop :aggressive function _materialize(spec::StreamingReducer, ::Type{T}, dims, ctx) where {T}
    idx, n = _selection(spec.of, dims, ctx)
    reducer, src = _streaming_reducer(spec, T, n, ctx)
    return TemporalMonitor(spec, reducer, src, idx, 0)
end

function _streaming_reducer(spec::MADev, T, n, ctx)
    return StreamingMADev(ctx.arch, T, n, ctx.members, spec.lags), _srcof(spec.var)
end
function _streaming_reducer(spec::Welch, T, n, ctx)
    fs = 1 / (T(ctx.dt) * spec.every)
    return StreamingWelch(ctx.arch, T, n, ctx.members, fs, spec.f_min), _srcof(spec.var)
end
function _streaming_reducer(spec::SpikeRate, T, n, ctx)
    return StreamingRate(ctx.arch, T, n, ctx.members, float(ctx.dt)), SpikeSrc()
end
function _streaming_reducer(spec::Fano, T, n, ctx)
    return StreamingFano(ctx.arch, T, n, ctx.members, spec.taus, float(ctx.dt), ctx.nsteps), SpikeSrc()
end

@inline function record!(m::TemporalMonitor, integ)
    # Step zero is the first sample unless a transient is skipped.
    (; transient, every) = m.spec
    integ.n >= transient && (integ.n - transient) % every == 0 || return nothing
    m.k += 1
    update!(m.reducer, _selected(m, integ), m.k)
    return nothing
end
_finalize!(::TemporalMonitor) = nothing   # no window to flush
_step_limit(::TemporalMonitor{Fano}, nsteps) = nsteps   # window edges are tabulated for the run
function Record(m::TemporalMonitor, integ)
    data = result(m.reducer, m.k)
    neurons = _numbers(m.idx, size(data, 1))
    return Record(data, m.spec, neurons, nothing, integ.t0, _source_unit(m.src, integ, neurons))
end
