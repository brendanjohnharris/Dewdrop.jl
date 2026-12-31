```@meta
CurrentModule = Dewdrop
```

# Choosing a backend

Dewdrop separates two orthogonal choices:

- **Architecture** (`arch = CPU()` / `GPU()`, set on the [`DewdropNetwork`](@ref)): *where* the
  state lives.
- **Execution backend** (`backend = …`, passed to `solve`/`init`): *how* each step runs.

```julia
solve(prob, FixedStep(0.1); backend = Fused())
```

The backends differ in speed and in whether the result is bit-reproducible. For training, choose
`Differentiable()` to keep real spikes, or `Differentiable(; smooth = true)` for fractional spikes.

`Auto` is the one backend that is not exported, because Makie exports a layout type of the same name
and `using Dewdrop, CairoMakie` is the documented plotting setup. Write `Dewdrop.Auto()` on the rare
occasion you need to name it; being the default, you usually do not.

## The backends at a glance

| backend | what it does | bit-reproducible? | needs | use when |
|---|---|---|---|---|
| [`Auto`](@ref) | picks the best available (see below) | inherits the chosen one | none | the default; almost always |
| [`Serial`](@ref) | one phase at a time, single-threaded dense phases | **yes**, allocation-free | none | small nets, exact reproducibility, debugging |
| [`Fused`](@ref) | one fused pass/step: a tight threaded CPU loop, or the GPU megakernel | **yes** (bit-identical to `Serial`) | none | large CPU nets, `Heterogeneous`, `MultiModel` and GPU runs |
| [`Turbo`](@ref) | SIMD-vectorised dense step | no (spike-identical) | `using LoopVectorization` + a model with a Turbo specialization | maximum CPU throughput on supported, dense-dominated models |
| [`Differentiable`](@ref) | real spikes with a logistic derivative | same as `Fused` on plain numbers | CPU, canonical schedule, static projections | [training](@ref "4. Training a connected network"), including `Heterogeneous` and `MultiModel` |

## How `Auto` chooses

[`Auto`](@ref) (the default) resolves to:

- `Fused` for the default [`Schedule`](@ref), on the CPU and the GPU and at every network size. On the CPU it
  threads over the neurons once that is faster: from 256 neurons per thread, or, for [`LIF`](@ref) neurons without
  random input, from between 1,000 and 50,000 neurons, depending on their synapses and the number of threads. On a
  single thread it takes about as long as `Serial`;
- `Serial` for any other schedule on the CPU. On a GPU, too, such a schedule runs phase by phase.

`Turbo` is never chosen automatically (it is not bit-identical); request it explicitly.

## Performance

Measured on the recurrent E/I AdEx benchmark (`test/brian/`), N = 16000, 5000 steps, Float32, vs
Brian2's compiled-C++ standalone (CPU×1 = 0.347 s):

| backend | N = 16000 | note |
|---|--:|---|
| `Serial` (1 thread) | ~2.0 s | the multi-pass baseline |
| `Fused` (16 threads) | **~0.38 s** | bit-identical; ≈ Brian2's compiled C++ (1.1×) |
| `Turbo` (SIMD) | ~0.55 s (1 thread) | spike-identical; wins big on dense-dominated nets |
| Dewdrop `Fused` GPU | ~0.09 s | 1.7× faster than brian2cuda |

The `Fused` backend brings Dewdrop's CPU throughput to near-parity with hand-tuned compiled C++ with
no dependency and **no change in results**; `Turbo` trades the `exp` ULP for SIMD and is fastest where
the per-neuron compute dominates the sparse scatter.

## Reproducibility

- On the CPU, `Serial` and `Fused` give **the same bits** in `Float32` and `Float64` at any thread count.
  Both sum the voltage jumps of the synapses, add that sum to the starting voltage, then add the sum of
  the kicks. Every kick reads the starting voltage. The two backends also sum currents, conductances and
  noise in the same order. The delay ring sums integers, so the order of the threads does not matter.
  The last bit can differ if Julia compiled the package for a CPU without fused multiply-add
  (`JULIA_CPU_TARGET=generic`) and runs on one that has it.
- A `Float32` network computes its steps in `Float32`, whatever the number type of its parameters: `Float64`
  coefficients of a synapse and values of a stimulus are rounded before they enter the step.
- In a `Float16` network, a stimulus can return a wider number. `Serial` stores the voltage and conductance
  in `Float16` between phases. A value that `Fused` keeps at higher precision can round or overflow there.
- `Differentiable()` runs the cell step of `Fused` on one thread. With ForwardDiff dual numbers,
  the delay ring sums weights directly to retain their derivatives. The ordinary ring sums integer counts.
  In 200 ms runs of 60 recurrent LIF neurons with current synapses, 1 ms delays, a 0.1 ms step and either
  0 or 2 ms of refractory time, every spike matched. The largest absolute voltage difference over all neurons
  and steps was 3.82e-6 mV in `Float32` and 1.43e-14 mV in `Float64` (rounded up). These are measurements.
  A rounding difference near threshold can change a spike and the rest of a recurrent run.
- `Turbo` is **spike-identical** but not bit-identical: SIMD `exp` (SLEEF) differs from scalar `libm`
  `exp` at the ULP level (`max|ΔV|` ~ 1e-5 to 1e-1 over a run).

## GPU spike scatter (`scatter = :auto`)

On the GPU the synaptic scatter has two strategies, selected automatically by `scatter = :auto` (the
default):

- **`:edge`**: one thread per synapse. Saturates the device at small/medium sizes, but reads a source
  index for *every* edge each step (Θ(nedges) memory traffic regardless of firing), so once the
  connectome's index arrays spill the L2 cache the step becomes bandwidth-bound and a very large network
  degrades superlinearly.
- **`:compacted`**: processes only the out-edges of neurons that actually spiked (work ∝ spikes, for the
  usual sparse firing), at the cost of one per-step device→host sync. Far faster on large networks, a
  small loss on small ones (the sync dominates when the step is launch-bound). Its launch takes the largest
  out-degree times the number of spikes; a step in which that exceeds the number of edges scatters by edge.

`:auto` switches from `:edge` to `:compacted` once the connectome's index footprint exceeds about half
the device L2 (the measured crossover), keeping the GPU step on the lower envelope at every size. In a
[batch](batching.md) of two or more members, the edge scatter visits every edge once per member, so
`:compacted` also takes over beyond 1e7 visits per step plus 1e6 per projection: with 5e5 edges in one
projection, from 23 members. A projection in which one neuron reaches more than 10 times the mean number of
targets does not count, since the compacted scatter is then the slower of the two at high firing rates (from about
5% of the neurons in a step). On the CPU `:auto` always selects `:edge`. Use `scatter = :edge` or
`scatter = :compacted` to force a mode. Plastic projections (STDP, STD) and `Differentiable` require
`:edge`. During training even a silent neuron can contribute to the gradient.

## Guidance (the advisor)

The performance advisor emits a one-off `@info` hint when a run could use a faster backend (e.g. a
large CPU network that would benefit from `Turbo`). It is off by default; enable it with
`Dewdrop.set_advice!(true)`, and suppress a single call with `solve(...; advise = false)`.

## Deprecated `step` keyword

The older `step = :auto | :serial | :fused | :turbo` keyword still works and maps onto the
corresponding backend; prefer `backend = …`.

```@docs
SimBackend
Auto
Serial
Fused
Turbo
```
