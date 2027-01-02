```@meta
CurrentModule = Dewdrop
```

# Synaptic plasticity

Use [`STDP`](@ref) to change weights as a function of spike timing or [`STD`](@ref) for
[short-term depression](@ref "Short-term depression"). Both rules work on connections between
neurons and on [external inputs](@ref "External inputs"). Choose the synapse that delivers the
spikes independently of the rule.

## Spike-timing-dependent plasticity

Each source has a presynaptic trace `x_pre` (time constant `τplus`) and each neuron a
postsynaptic trace `x_post` (`τminus`). Both decay exponentially between spikes.

- A presynaptic spike transmits the current weight and decreases it by `Aminus·x_post[post]`.
- A postsynaptic spike increases the weight by `Aplus·x_pre[pre]`.

The rule clamps the result to `[wmin, wmax]` and then adds the spikes to the traces.
Spikes in the same step do not pair with each other. For a single pair separated by `Δt`,
the change is `Aplus·exp(-|Δt|/τplus)` if the source fires first and
`-Aminus·exp(-|Δt|/τminus)` if the target fires first. The source spike counts at emission,
regardless of transmission delay. `Aplus`, `Aminus`, `wmin`, and `wmax` take the unit of the
weights, including [`Unitful` quantities](units.md).

The bounds are infinite by default, but the delay ring of the projection has a fixed range. [`init`](@ref)
therefore narrows wider bounds to the largest weight that the ring can hold on all synapses of a neuron at
once: at least `2^19` (5e5) times the larger of `Aplus` and `Aminus`, and `2^9` (5e2) times the largest weight at
the start. Bounds close to the expected weights give the ring a finer resolution.

| parameter | meaning |
|---|---|
| `Aplus` | potentiation amplitude (post-after-pre) |
| `Aminus` | depression amplitude (pre-after-post) |
| `τplus` | presynaptic trace time constant |
| `τminus` | postsynaptic trace time constant |
| `wmin`, `wmax` | weight clamp bounds (default `-Inf`, `Inf`) |

## Attaching a rule

With the [builder](networks.md), pass `plasticity =` to [`project!`](@ref):

```julia
using Dewdrop

nb = network(; arch = CPU(), tspan = (0.0, 1000.0))
population!(nb, :E, LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0), 800)
project!(nb, :E => :E, ConductanceSynapse(; τ = 5.0, Erev = 0.0);
         p = 0.1, weight = 0.01, delay = 1.5, seed = 1,
         plasticity = STDP(Aplus = 0.005, Aminus = 0.006, τplus = 20.0, τminus = 20.0,
                           wmin = 0.0, wmax = 0.05))
prob = build(nb)
```

At the lower level, the same keyword sits on [`Projection`](@ref):

```julia
conn = fixed_prob(CPU(), 800, 800, 0.1; weight = 0.01, delay = steps(15), seed = 0x1234 % UInt64)
proj = Projection(ConductanceSynapse(; τ = 5.0, Erev = 0.0), conn;
                  plasticity = STDP(Aplus = 0.005, Aminus = 0.006,
                                    τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 0.05))
prob = DewdropNetwork(LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0), 800;
                      input = 0.0, tspan = (0.0, 1000.0), projection = proj)
```

## Reading the learned weights

The [`DewdropSolution`](@ref) returned by [`solve`](@ref) holds the final state and the recorded
monitors, but not the synaptic state. To inspect the weights after learning, keep the integrator:
run [`init`](@ref) then [`solve!`](@ref), and read the projection's state from `integ.syns`. For a
plastic projection that state is the plastic wrapper, whose `weight` field is the per-edge weight
array (in the projection's CSR edge order).

```julia
integ = init(prob, FixedStep(0.1); backend = Serial())
solve!(integ)

w = integ.syns[1].weight        # learned per-edge weights (device array on a GPU; Array(w) to copy)
x_pre = integ.syns[1].x_pre     # final presynaptic eligibility traces
```

`integ.syns` follows the order of the projections, including drives. Static projections that
[share a synapse](networks.md#Many-projections) have no current of their own there. Each run has its own
weights and traces. On a [`GPU`](@ref) these are device arrays. The [`SparseCSR`](@ref)
connectome retains the starting weights.

## External inputs

In this [competition example](https://github.com/brian-team/brian2/blob/a37bee9869b4fca06f0f241dfbaa7c023761c43d/examples/synapses/STDP.py),
1,000 Poisson sources fire at 15 Hz onto one neuron. Use `p` or a positional connection
rule to choose the edges and `plasticity` to choose how they learn. The same `seed` gives
the same Poisson spikes with or without plasticity.

```julia
using Dewdrop, Random

m = LIF(; τ = 10.0, EL = -74.0, Vθ = -54.0, Vr = -60.0, R = 1.0, tref = 0.0)
syn = ConductanceSynapse(; τ = 5.0, Erev = 0.0)
rule = STDP(; Aplus = 1e-4, Aminus = 1.05e-4, τplus = 20.0, τminus = 20.0,
            wmin = 0.0, wmax = 0.01)
rng = Xoshiro(1)
w0 = [0.01 * rand(rng) for _ in 1:1000]
nb = network(; tspan = (0.0, 100_000.0))
population!(nb, :out, m, 1)
drive!(nb, :out, syn; rate = 15.0, n_ext = 1000, p = 1.0, seed = 1,
       weight = i -> w0[i], delay = steps(1), plasticity = rule)
net = build(nb)
ext = net.projections[1].synapse.extconn
record = (; weights = Probe(g -> g.syns[1].weight; n = length(ext.weight), every = 10_000))
integ = init(net, FixedStep(0.1); record)
sol = solve!(integ)
w = integ.syns[1].weight
edges = collect(zip(Array(ext.src), Array(ext.post), Array(w)))
```

After 100 seconds the weights cluster near the two bounds. For edge `e`, `edges[e]` gives
the source row, the target's index in the network, and the final weight. The [`Probe`](@ref)
records that weight once per simulated second in `sol.record.weights.data[e, :]`. In a [`batch`](@ref), use
`mode = :multirun` with such a probe, since the `:block` mode stacks the projections of all members in `g.syns`.

To replay spikes, give [`drive!`](@ref) a Boolean matrix in place of `rate` and `n_ext`.
Rows are sources and columns are steps. Here two sources each fire once in a 1 ms run.

```julia
nb = network(; tspan = (0.0, 1.0))
population!(nb, :out, m, 1)
spikes = [n == t for t in (2, 7), n in 1:10]
drive!(nb, :out, syn, FixedProbability(1.0); spikes, weight = 0.005,
       delay = steps(1), plasticity = rule)
sol = solve(build(nb), FixedStep(0.1))
```

With a connectome of your own, pass `plasticity` to [`PoissonSource`](@ref) or
[`SpikeSourceArray`](@ref) and use the source as the `projection` of a [`DewdropNetwork`](@ref).
[`SynapticInput`](@ref) has no individual connections to learn on.

## Short-term depression

```julia
STD(; U = 0.2, τD = 400.0)
```

[`STD`](@ref) is Tsodyks-Markram depression. Each presynaptic neuron or virtual source has
one resource `x` for all its targets. It starts at 1. A spike transmits `w·x` and then
depletes the resource, `x ← (1 - U)·x`. Between spikes it recovers as
`ẋ = (1 - x)/τD`. For Poisson spikes at rate `ν`, the mean transmitted weight is `w/(1 + U·ν·τD)`.

| parameter | meaning |
|---|---|
| `U` | fraction of the resource used by a spike |
| `τD` | recovery time constant (ms, or a `Unitful` time) |

Attach it with the same `plasticity =` keyword. Here depression lowers the mean firing rate (Hz) of a
recurrent excitatory network:

```@example std
using Dewdrop, Statistics

m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 3.0)
conn = fixed_prob(CPU(), 400, 400, 0.1; weight = 0.3, delay = steps(15), seed = 0x1)

function rate(plasticity)
    proj = Projection(DeltaSynapse(), conn; plasticity)
    prob = DewdropNetwork(m, 400; input = 18.0, noise = WhiteNoise(2.0; seed = 2),
                          tspan = (0.0, 2000.0), projection = proj)
    return 1000 * mean(firing_rate(solve(prob, FixedStep(0.1))))
end

(static = rate(nothing), depressing = rate(STD(U = 0.2, τD = 400.0)))
```

The weights never change, so `STD` also runs in an [ensemble batch](batching.md) (`batch = B`), where each
member has its own resources. In a single run, `integ.syns[1].x_pre` holds the resource of each source.

## Backends and reproducibility

Plasticity works on every [backend](backends.md) except [`Differentiable`](@ref). Both rules
require `scatter = :edge`, which `:auto` selects. The compacted scatter can miss a weight
update when only the target fires. On the CPU the scatter visits edges in a fixed order.
On a GPU one thread updates each weight.

`STDP` needs separate weights for each member of a [batch](batching.md). Use `mode = :block`
or `mode = :multirun`. The modes `:shared` and `:fused` and the keyword `batch = B` share
weights, so they refuse `STDP`.
