```@meta
CurrentModule = Dewdrop
```

# Design philosophy

Dewdrop simulates networks of spiking neurons, from a single unit to spatial networks of many populations. The same
description of a network can be simulated on a CPU or a GPU, repeated in batches, and trained.

Two principles shape every part of the package: **calls are intuitive but precise**, and **models are expressive but
well-defined**. This page says what they mean, what each scale of a model must offer, and how to change the package
without losing either.

## Core principles

1. **Calls are intuitive but precise.** A call reads like the sentence that describes the model in a paper, and has
   one meaning. Names, units, and defaults follow common usage in neuroscience: times are in ms, and populations have
   names such as `:E`. Every reasonable form of a call is accepted, and an ambiguous one is refused before the run
   starts, with a message that says what to change.

2. **Models are expressive but well-defined.** A model is a Julia struct with a few short methods, so any point neuron
   that can be written as an update of its state can be simulated. The methods define the model completely: its state,
   its step, its threshold, and its reset. Built-in models and [`@neuron`](@ref) use the same methods as a model
   written by hand. Dewdrop assumes nothing else, such as the name of a field.

3. **Features combine.** Each scale below is independent of the others: any neuron model, with any distribution of
   parameters, in any population, with any wiring, on any device. A combination that does not work yet is refused by
   name, and listed as a gap.

4. **How a network runs does not change what it is.** The network, the time step, and the seeds define an experiment.
   The device, backend, threads, batch mode, and monitors only decide how Dewdrop runs the experiment.

This network uses most of the scales at once:

```julia
using Dewdrop, Random
rng = Xoshiro(1)

exc = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0)
exc = Heterogeneous(exc; Vθ = -50.0 .+ randn(rng, 800))                  # thresholds vary between neurons
inh = AdEx(; C = 281.0, gL = 30.0, EL = -70.6, VT = -50.4, ΔT = 2.0, Vr = -70.6,
           Vpeak = -40.0, a = 4.0, b = 0.0805, τw = 144.0)

net = network(; tspan = (0.0, 200.0))                                    # `arch = GPU()` for a GPU
population!(net, :E, exc, 800; input = 25.0, positions = random_positions(800, (1.0, 1.0); seed = 1))
population!(net, :I, inh, 200; input = 500.0, positions = random_positions(200, (1.0, 1.0); seed = 2))
nearby = gaussian_kernel(0.1; pmax = 0.5)                                # probability of a connection
project!(net, :E => :I, ConductanceSynapse(; τ = 5.0, Erev = 0.0); kernel = nearby, weight = 1.0, delay = 1.5, seed = 3)
project!(net, :I => :E, ConductanceSynapse(; τ = 5.0, Erev = -80.0); kernel = nearby, weight = 0.05, delay = 1.5, seed = 4)

sol = solve(build(net), FixedStep(0.1))
firing_rate(sol, :E)                                                     # 0.032 spikes per ms on average; 0.038 without the wiring
```

## Capabilities by scale

A change may extend this table, but not take anything out of it.

| Scale | What a user can do | Design principle |
|---|---|---|
| Neuron | Choose a built-in model, declare one with `@neuron`, or write its methods | The equations are in one place, and run unchanged on every device |
| Synapse | Choose how a spike acts (voltage, current, or conductance), with a weight and a delay for each connection | Kinetics, wiring, and plasticity are separate choices |
| Population | Give neurons one value of a parameter, or a value each, from any distribution or from data | A distribution is drawn once, from a seed, and stored, so it can be inspected and repeated |
| Groups | Build any number of named populations, of any sizes and models, and connect any pair | A name means the same neurons when wiring, driving, recording, and analyzing |
| Space | Place neurons at positions, and connect them by distance, with or without periodic boundaries | Positions belong to the neurons, and remain in the solution for analysis |
| Input | Drive neurons with currents, conductances, noise, Poisson events, or recorded spikes, or any function of time | All inputs are stimuli, and add up |
| Learning | Let weights change with activity ([`STDP`](@ref), [`STD`](@ref)), or train weights and parameters by gradient descent | Any network that can be simulated should be trainable, and a trained network is checked with an ordinary run |
| Experiment | Run many seeds, parameters, or different networks as one batch | Each member gives the result of its own run |
| Computer | Use one CPU thread, many, or a GPU, in `Float64` or `Float32` | The choice is one argument, and the model does not mention it |

### Gaps to close

These gaps break principle 2 or 3.

- **Training with plasticity or on a GPU.** [`Differentiable`](@ref) trains networks with distributed parameters
  and several neuron models. It requires a single CPU run with the default schedule and static projections.
  It refuses both `STDP` and `STD`.
- **Learning in a shared batch.** The keyword `batch = B` and the modes `:shared` and `:fused` refuse `STDP`; the
  other modes of [`batch`](guide/batching.md) accept it.
- **Calculated connections.** A spiking source can recover its own targets with [`FixedProbability`](@ref)
  or [`DistanceKernel`](@ref). Plasticity, training, changing or plotting weights, and batches in the `:block` mode need stored connections.

### Planned scale: areas

A network of several brain areas, each with its own populations, is a future plan. Today such a network is built from
populations with names such as `:V1_E`, since nothing groups populations into an area. Until areas exist, a change
should not assume that a network is a single area: for example, that it has one `:E` and one `:I`, or one sheet of
positions.

## Priorities

When two aims conflict, the earlier one wins.

1. **Meaning.** Simulate the network that the user wrote, from a call that others can read.
2. **Expressiveness.** Keep every scale above, and their combinations.
3. **Speed,** on one CPU thread, many threads, or a GPU.
4. **Size.** One maintainer can understand the whole code base.
5. **New features** beyond these scales.

[`Turbo`](@ref) trades some accuracy for speed. [`Differentiable`](@ref) approximates the derivative of a
spike and keeps the spike itself. Only `smooth = true` replaces spikes with fractions for finite difference
checks. [`Auto`](@ref), the default, selects `Fused` or `Serial`.

## Promises

[`Serial`](@ref) on the CPU is the reference: the plainest code, and the run to compare with.

| Comparison | Promise |
|---|---|
| A run and its repeat on the same device | Same bits |
| `Serial` and `Fused`, with any number of threads | Same bits, except for [fused multiply-add on some CPUs](guide/backends.md#Reproducibility) |
| A batch member and its own solve, with the same inputs and random stream | Same spikes. On the CPU, the same bits for an `Aggregate` with the same unit selection |
| `Turbo` and `Serial` | Same number of spikes per neuron in the tests; voltages differ in the last digits |
| [`Calculated`](@ref) and stored connections | Same spikes for the same draws, weights, and delays. Device arithmetic can change a distance test or the result of a user function. |
| CPU and GPU | Same wiring and random numbers, up to the rounding of `exp`, `log`, and sums over neurons; a long run can diverge, with a similar number of spikes |
| `Differentiable` and `Serial` (or `Fused` for varied models) | Same spikes and state bits with plain numbers, or the last digits differ if [projections share a synapse](guide/networks.md#Many-projections). With dual numbers the [delay sum can round differently](guide/backends.md#Reproducibility). The optional `smooth = true` changes the dynamics. |
| Two releases | Same spikes, unless the changelog says otherwise |

## Rules for changing the package

The numbers continue from the core principles.

5. **State each fact once.** The physics of a synapse, the fields of a network, and the length of a refractory period
   each have one definition, which every path uses. Write a second version only for a measured gain in speed, with a
   test that compares both.

6. **Every random number has an address.** The seed, process, step, neuron, and batch member determine a draw; the
   order of execution does not. Processes are independent unless the user shares a seed on purpose.

7. **Count time in steps.** Derive every time in ms from the step number, and convert a duration to whole steps once.

8. **Design the rounding.** A step computes in the number type of the network, whatever the types of the parameters.
   Where the order of a sum can vary, sum integers.

9. **Measure speed on both sides of a threshold.** Threads, scatter, and batch modes are chosen from measurements, and
   an unused feature costs nothing.

10. **A record says what it holds.** Count spikes, and average signals. Neurons, projections, and members keep the
    user's numbers, however they are stored.

11. **Extend before adding.** A new idea is first tried as a new model, stimulus, synapse, or monitor. CUDA, units,
    SIMD, labeled arrays, and plots stay in extensions.

## Before merging

- Name the principles and rules that the change could break, and the tests that would notice.
- For a new feature, test it with each scale above, or refuse the combination and list it under the
  [gaps](#Gaps-to-close).
- For a new check, test the nearest calls that must still work.
- Compare every neuron, and every batch member with its own run. Include a model that converts its arguments, `dt =
  0.1`, and a long run in `Float32`.
- For each repair, add a test that fails without the repair.
- If a result changes, say which one and why in the changelog.

## Faults behind the rules

| Rule | Fault, with the pull request or commit that repaired it | Tests today |
|---|---|---|
| 1 | A short input vector was read past its end ([#6](https://github.com/brendanjohnharris/Dewdrop.jl/pull/6)). Later checks also refused valid calls: a `1×N` input, an unsigned parameter, a keyword set to `nothing` ([#8](https://github.com/brendanjohnharris/Dewdrop.jl/pull/8)) | "another form of a call means the same" (`regressions.jl`) |
| 2 | Batching applied a constructor twice, which turned a percentage into a fraction of a fraction ([#8](https://github.com/brendanjohnharris/Dewdrop.jl/pull/8)). Models without a field `EL` failed ([#7](https://github.com/brendanjohnharris/Dewdrop.jl/pull/7)) | "members keep their models, although the constructor changes its arguments" (`blockbatch.jl`) |
| 3 | Plasticity knew a source of replayed spikes that batching did not, which silenced all members but the first (`8973104`) | "a member is the same in every mode, whatever drives it" (`blockbatch.jl`); no test covers every pair of scales |
| 4 | Batch members after the first ran with the synapses, wiring, or random draws of the first (`18dcf35`, [#7](https://github.com/brendanjohnharris/Dewdrop.jl/pull/7)) | "a network gives its spikes, however it is run" (`regressions.jl`), "a member is the same in every mode, whatever drives it" (`blockbatch.jl`) |
| 5 | Ten state types for synapses became two (`66f9acf`) | "every synapse model is classified" (`blockbatch.jl`); recordings of each member are checked in `recording.jl` and `temporal_reducers.jl` |
| 6 | Noise and Poisson drive shared a random word (`8973104`). Drives without a seed shared their wiring and spikes ([#7](https://github.com/brendanjohnharris/Dewdrop.jl/pull/7)) | Domain and stream tests (`rng.jl`) |
| 7 | Refractory periods were a step too long ([#7](https://github.com/brendanjohnharris/Dewdrop.jl/pull/7) and [#8](https://github.com/brendanjohnharris/Dewdrop.jl/pull/8)), and pulses switched a step late ([#8](https://github.com/brendanjohnharris/Dewdrop.jl/pull/8)) | Step counts (`behavior.jl`, `stimuli.jl`) |
| 8 | A difference in the last bit moved a spike 3.4 s into a run of 25 s, and the rest of the run changed (`0ccb00a`). Room for large weights rounded small ones away ([#8](https://github.com/brendanjohnharris/Dewdrop.jl/pull/8)) | `reproducibility.jl`, "a parameter counts by its value, whatever its number type" (`regressions.jl`) |
| 9 | The advisor suggested a scatter that was 2.7 times slower ([#8](https://github.com/brendanjohnharris/Dewdrop.jl/pull/8)). Batches started threads inside threads ([#8](https://github.com/brendanjohnharris/Dewdrop.jl/pull/8)) | "costs" (`regressions.jl`), which counts allocated bytes |
| 10 | `every = 5` on a spike statistic returned a fifth of the firing rate ([#7](https://github.com/brendanjohnharris/Dewdrop.jl/pull/7)). Records of a batch numbered the projections of all members together ([#8](https://github.com/brendanjohnharris/Dewdrop.jl/pull/8)) | `recording.jl`, `temporal_reducers.jl` |
| 11 | `input`, `drive`, and `noise` were three mechanisms (`3ca5d4d`). `Auto` clashed with the `Auto` of Makie (`8973104`) | `aqua.jl` for dependencies; none for names |

## Non-goals for now

- Neurons with a shape, such as dendrites or compartments (see NEURON)
- Networks spread over several computers (see NEST)
- Models written as text equations (see Brian2)
- Adaptive time steps
