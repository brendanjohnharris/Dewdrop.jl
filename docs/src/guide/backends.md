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
| [`Turbo`](@ref) | SIMD-vectorised dense step | no (spike-identical) | `using LoopVectorization` + a model with a Turbo specialization | `AdEx`, or `LIF` with a conductance synapse, on one thread |
| [`Differentiable`](@ref) | real spikes with a logistic derivative | same as `Fused` on plain numbers | CPU, canonical schedule, static projections | [training](@ref "4. Training a connected network"), including `Heterogeneous` and `MultiModel` |

## How `Auto` chooses

[`Auto`](@ref) (the default) resolves to:

- `Fused` for the default [`Schedule`](@ref), on the CPU and the GPU and at every network size. On the CPU it
  starts threads only if a step has enough work: with four threads and a constant input, from 28,000 `LIF` or 4,667
  `AdEx` neurons without synapses, and from 5,186 `LIF` neurons with a conductance synapse. With random input, or a
  model written by hand, it takes 256 neurons per thread. All members of a batch count together, and each group of a
  `MultiModel` by itself;
- `Serial` for any other schedule on the CPU. On a GPU, too, such a schedule runs phase by phase.

`Turbo` is never chosen automatically (it is not bit-identical); request it explicitly.

## Performance

On the CPU, the compiler vectorizes the loop of `Fused` over the neurons for all built-in and [`@neuron`](@ref)
models, with the same bits as `Serial`. Random input and functions of your own can prevent this.

On one thread, a step of 4,000 `Float32` neurons without synapses took 0.6 ns per `LIF` neuron on both `Fused` and
`Turbo`, and 2.6 and 0.9 ns per `AdEx` neuron. Only `Fused` divides the neurons among threads: with four of them and
64,000 `AdEx` neurons, it took 0.8 ns and `Turbo` 1.0 ns. The [benchmarks](../benchmarks.md) include synapses.

![Simulation time of Serial, Turbo, and Fused against the number of neurons.](../assets/backends.png)

The figure shows 500 ms of the recurrent `AdEx` network of the
[simulator comparison](../benchmarks.md#Comparison-with-other-simulators), on 16 cores. The line of `Fused` bends where
it starts to use threads.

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
- `Turbo` uses a different approximation to `exp`. The spike counts per neuron match `Serial` in
  the tests. The last digits of a voltage can differ, which can change a spike near threshold.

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

The performance advisor is off by default. Enable it with `Dewdrop.set_advice!(true)` and suppress
it for one call with `solve(...; advise = false)`. Each hint appears once per session. For a single
CPU run with at least 4,000 `LIF` or `AdEx` neurons, it can suggest comparing `Fused` with `Turbo`.

## Deprecated `step` keyword

The older `step = :auto | :serial | :fused | :turbo` keyword maps onto the corresponding backend, and is removed in
Dewdrop 0.2. Use `backend = …`. Giving both is an error.

```@docs
SimBackend
Auto
Serial
Fused
Turbo
```
