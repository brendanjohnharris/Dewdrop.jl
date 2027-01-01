```@meta
CurrentModule = Dewdrop
```

# Turbo & model specialization

[`Turbo`](@ref) uses a model-specific `@turbo` loop for the voltage, threshold, reset and spike count
on one CPU thread. Its exponential rounds differently from Julia's `exp`. In the tests the spike counts
match those of [`Serial`](@ref), but a rounding difference near threshold can change a spike.

```julia
using Dewdrop
using LoopVectorization          # activates the DewdropLoopVectorizationExt extension

solve(prob, FixedStep(0.1); backend = Turbo())
```

The compiler also vectorizes the loop of [`Fused`](@ref), which gives the bits of `Serial` and divides the neurons
among threads. In our [benchmarks](../benchmarks.md) `Turbo` is up to 3 times faster on one thread, for `AdEx` and for
`LIF` with a conductance synapse, and slower than `Fused` on four threads with 64,000 neurons. Time both on your network.

## Which built-in models support Turbo

A model supports `Turbo` iff it provides a [`turbo_kernel`](@ref) specialization (registered by the
extension). Requesting `Turbo()` for an unsupported model errors at `init` with a clear message.

| model | Turbo specialization | notes |
|---|:--:|---|
| [`LIF`](@ref) | ✅ | CUBA & COBA (reads `gtot`) |
| [`AdEx`](@ref) | ✅ | the exponential-IF membrane; CUBA & COBA |
| `AdaptLIF` | ❌ | not yet; use `Fused` (contributions welcome) |
| `FNSNeuron` | ❌ | not yet; use `Fused` |
| `Heterogeneous` / `MultiModel` | ❌ | use `Fused` |
| `@neuron` models | ❌ by default | add a specialization (below) |

Constraints for the `Turbo` backend (checked at `init`): the **canonical schedule**, **no
`WhiteNoise`** (the SIMD kernel is deterministic), and the CPU architecture. A `Float16` network runs the loop of
[`Fused`](@ref) instead of the kernel.

## Adding a Turbo specialization to a model

A model author opts in by defining one method: [`turbo_kernel`](@ref) returns a function that runs the
SIMD dense update for that model type. The orchestration (deliver / accumulate / decay / scatter)
stays in the core; you write only the per-neuron membrane/threshold/reset kernel.

The kernel receives the integrator. Read the accumulated current/conductance from `integ.itot` /
`integ.gtot` (filled by the core before the kernel runs), and write the SoA state. Keep the body
**branch-free** (`ifelse`, `min`/`max`) so `@turbo` can vectorize it, and follow the same order of operations
as the model.

```julia
using LoopVectorization
import Dewdrop: turbo_kernel, _refrac_arm, _steps_per

# register it
turbo_kernel(::Type{<:MyLIF}) = _turbo_mylif!

function _turbo_mylif!(integ)
    st = integ.state.state
    V, refrac, spiked, spk = st.V, st.refrac, integ.spiked, integ.spike_count
    itot, gtot, dt = integ.itot, integ.gtot, integ.dt
    m = integ.model::MyLIF
    z = zero(eltype(V))
    tref, idt = _refrac_arm(m.tref, dt), _steps_per(dt)    # the timer counts whole steps
    @turbo for i in eachindex(V)
        v = V[i]; r = refrac[i]; it = itot[i]; gt = gtot[i]
        denom = 1 + m.R * gt
        V∞  = (m.EL + m.R * it) / denom
        v_adv = V∞ + (v - V∞) * exp(-dt * denom / m.τ)     # the exact propagator
        v1 = ifelse(r > z, m.Vr, v_adv)                    # refractory clamp
        k = round(r * idt) - 1                             # steps left
        r1 = ifelse(k ≤ z, z, dt * k)
        s  = (r1 ≤ z) & (v1 ≥ m.Vθ)                        # threshold
        V[i]      = ifelse(s, m.Vr, v1)
        refrac[i] = ifelse(s, tref, r1)
        spiked[i] = s
        spk[i]   += s                                      # always-on spike count
    end
    return nothing
end
```

For a model with an auxiliary state variable (like AdEx's `w`), advance it inside the same loop in the
engine's order (the "w-first" split for the adaptation models). See the built-in `AdEx`/`LIF` kernels
in `ext/DewdropLoopVectorizationExt.jl` as templates.

Validate by comparing to the `Serial` baseline: the spike counts must match exactly and `V` to a
small tolerance (`test/brian/turbo_check.jl`).

```@docs
turbo_kernel
```
