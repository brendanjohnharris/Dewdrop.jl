```@meta
CurrentModule = Dewdrop
```

# Connectivity and spatial networks

A connectome maps presynaptic spikes onto postsynaptic targets. Dewdrop stores it as a single
sparse type, [`SparseCSR`](@ref), and gives you constructors that build one from a rule: a fixed
edge probability, a fixed number of inputs per neuron, or a distance kernel over neuron positions. Each edge carries its own weight and
its own conduction delay, so heterogeneous wiring costs the same per-step traffic as a uniform one.
For networks that are too large to store, see [Calculated connections](#Calculated-connections).

Connectivity is usually reached through `project!(...)` in the [builder](networks.md); the
constructors below are what `project!` calls, and you can build a [`SparseCSR`](@ref) directly when
you need one outside a network spec.

## The storage: `SparseCSR`

[`SparseCSR`](@ref) is compressed-sparse-row over *presynaptic* neurons: the out-edges of neuron `i`
occupy a contiguous slice, so the event-driven scatter touches only a spiking neuron's own row and
never materialises a dense `[post × pre]` matrix. Parallel arrays hold, per edge, the postsynaptic
target, the weight, and the delay. You rarely build it by hand; the rules below return one.

| field | meaning |
|---|---|
| weight | per-synapse weight (its sign sets excitatory/inhibitory; for a conductance synapse, `Erev` does) |
| delay | per-synapse conduction delay; ms (`Float64`), or a number of steps (integer) if it was given with [`steps`](@ref) |

(The other fields are bookkeeping for the CSR layout: `rowptr`, `post`, `src`, `maxdeg`, `npre`,
`npost`.) The indices take 32 bits each, as do delays in steps, unless the network has more than about 2.1 billion
neurons or connections. A `Float32` connection then takes 16 bytes with its delay in steps. Every rule also takes the keyword
`index_type`, such as `Int64`, which gives the same connections and the same run.

A [`Projection`](@ref) in a network of `N` neurons needs an `N × N` connectome: [`init`](@ref) refuses any
other size, and any index outside `1:N`.

## Random connectivity: `fixed_prob`

[`fixed_prob`](@ref) is Erdos-Renyi: each ordered `(pre, post)` pair is an edge with probability
`p`, sampled reproducibly from the counter-based RNG so a given `seed` yields a fixed, copyable
connectome.

```julia
using Dewdrop

conn = fixed_prob(CPU(), 1000, 1000, 0.02;
                  weight = 0.5, delay = 1.5, seed = 0x1234,
                  allow_self = false)
```

Each of `weight` and `delay` takes a number, a function `f(pre)` of the source, or a function
`f(pre, post)` of both neurons. For example, the source alone sets the sign of these weights.

```julia
NE = 800
w(pre) = pre ≤ NE ? 0.4 : -1.8          # first NE neurons excitatory, rest inhibitory
conn = fixed_prob(CPU(), 1000, 1000, 0.05; weight = w, delay = 1.0, seed = 0x1)
```

`sources` and `targets` restrict the presynaptic and postsynaptic sets (contiguous global-index
ranges), which is how a named-subpopulation projection such as `:E => :I` is wired; flat `pre`/`post`
indices stay absolute. `allow_self = false` drops self-edges.

## A fixed number of inputs: `fixed_indegree`

With [`fixed_prob`](@ref) the number of inputs varies from neuron to neuron. [`fixed_indegree`](@ref) instead gives
every target exactly `k` inputs, drawn at random from the sources:

```julia
conn = fixed_indegree(CPU(), 1000, 1000, 20; weight = 0.5, delay = 1.5, seed = 0x1234)
```

A neuron draws each source at most once, so `k` cannot exceed the number of sources. `replace = true` draws
with replacement, so that a source can connect to the same neuron more than once; their weights add up. In
the builder, pass `indegree = k` to [`project!`](@ref) in place of `p`.

## Weights and delays per connection

All four constructors call `f(pre, post)` once per connection, including repeats, in the order of
`zip(conn.src, conn.post)`. For example, draw a weight for each connection and give connections
from excitatory to inhibitory neurons a shorter delay.

```julia
using Random

conn = let rng = Xoshiro(4)
    fixed_indegree(CPU(), 1000, 1000, 20; seed = 1,
                   weight = (pre, post) -> 0.1 + 0.01 * randn(rng),
                   delay = (pre, post) -> pre ≤ 800 < post ? 1.0 : 1.5)
end
```

`seed = 1` repeats the wiring and `Xoshiro(4)` repeats the weights. Dewdrop evaluates the pair
functions after the source functions, first all weights and then all delays. A function
that accepts both one and two indices gets the source alone. Use `(i, j) -> f(i, j)` to select
the two-argument method.

In [`project!`](@ref), both indices refer to the whole network. For the virtual sources of
[`drive!`](@ref), `pre` runs from 1 to `n_ext` and `post` is the target's index in the network.

## Positions and kernels

Spatial connectivity is positions plus a kernel. A position layout returns a vector of coordinate
tuples; a kernel maps distance to a probability in `[0, 1]`.

Layouts:

| function | geometry |
|---|---|
| [`line_positions`](@ref) | `n` points evenly spaced on a line |
| [`grid_positions`](@ref) | `nx × ny` rectangular grid (`centered = true` for a periodic box) |
| [`ring_positions`](@ref) | `n` points on a circle (wraparound built into the geometry) |
| [`random_positions`](@ref) | `N` uniform-random points in a box, reproducible from `seed` |

Kernels (each maps a distance to a probability):

| function | shape |
|---|---|
| [`gaussian_kernel`](@ref) | `pmax·exp(-d²/2σ²)` |
| [`exponential_kernel`](@ref) | `pmax·exp(-d/λ)` |
| [`box_kernel`](@ref) | `p` within radius `r`, else 0 (local neighborhood) |
| [`Cutoff(kernel, r)`](@ref Cutoff) | `kernel` within radius `r`, else 0 |

## Distance-dependent connectivity

[`distance_prob`](@ref) connects each ordered pair with probability `kernel(distance(pre, post))`,
seed-reproducible. The edge count is random (per-pair Bernoulli).

```julia
pos  = grid_positions(40, 40; spacing = 1.0, centered = true)
conn = distance_prob(CPU(), pos;
                     kernel = gaussian_kernel(3.0; pmax = 0.5),
                     weight = 0.2, delay = 1.0, seed = 0x7,
                     period = (40.0, 40.0))          # periodic box
```

`period` (a tuple of per-dimension side lengths) enables periodic boundaries via the minimum-image
convention; pair it with `centered = true` from [`grid_positions`](@ref). [`ring_positions`](@ref)
already encodes its wraparound, so a ring needs no `period`.

[`distance_fixed_count`](@ref) instead samples an *exact* total `count` of edges without replacement,
each chosen with probability proportional to `kernel(distance)`, via a Gumbel-max top-k draw. Use it
where a per-pair Bernoulli's random count would not do; the degrees of the neurons still vary.

```julia
conn = distance_fixed_count(CPU(), pos;
                            kernel = exponential_kernel(2.0),
                            count = 8000,
                            weight = 0.2, delay = 1.0, seed = 0x7)
```

Both take the same `weight`, `delay`, `sources`, `targets`, `allow_self`, and `index_type` keywords
as [`fixed_prob`](@ref). Pairs with zero kernel probability are never selected.

Since sampling is without replacement, `count` cannot exceed the number of pairs the kernel and the
source/target sets admit, and a request that does is an error rather than a smaller connectome. Reading
it as a per-target in-degree, `count = K * length(targets)` needs `K ≤ length(sources)`.

### Kernels with a cutoff

A rule tests every pair of neurons, unless its kernel has a cutoff. It then tests only neurons that are near each other, and
the time to build a network grows with the number of neurons instead of its square. The connections are the same.

[`box_kernel`](@ref) has a cutoff, its radius. [`Cutoff`](@ref) gives one to any other kernel:

```julia
conn = distance_prob(CPU(), pos; kernel = Cutoff(gaussian_kernel(3.0), 12.0),
                     weight = 0.2, delay = 1.0, seed = 0x7, period = (40.0, 40.0))
```

| On one CPU core | Every pair | With a cutoff |
|---|---:|---:|
| Four neighbors, `box_kernel(1.0)`, 40,000 neurons | 47 s | 0.02 s |
| Four neighbors, 1 million neurons | about 8 h | 0.5 s |
| A Gaussian of 56 connections per neuron, 40,000 neurons | 40 s | 1.1 s |

`Cutoff` removes the connections beyond its radius. In two dimensions a Gaussian loses 1.1% of its connections at `3σ`, and
0.03% at `4σ`.

A kernel of your own is a subtype of [`Dewdrop.AbstractCutoffKernel`](@ref) with a method for [`Dewdrop.cutoff`](@ref):

```@example cutoff
using Dewdrop
struct Ring <: Dewdrop.AbstractCutoffKernel    # connects neurons at a distance between two radii
    inner::Float64
    outer::Float64
end
(k::Ring)(d) = k.inner ≤ d ≤ k.outer ? 1.0 : 0.0
Dewdrop.cutoff(k::Ring) = k.outer

ring = distance_prob(CPU(), grid_positions(100, 100); kernel = Ring(3.0, 4.0), period = (100, 100),
                     weight = 0.2, delay = 1.0, seed = 1)
@assert length(ring.post) == 24 * 10^4 # hide
length(ring.post) / 10^4
```

Each neuron has 24 others between 3 and 4 units away.

### Weights and delays by distance

[`by_distance(f)`](@ref by_distance) gives `f` the distance used by the kernel, including any
periodic boundaries. On this line of neurons, weights decay with distance and a spike takes
1 ms plus the travel time at 0.3 mm/ms.

```julia
pos = line_positions(100; spacing = 0.05)    # mm
strength(d) = 0.2 * exp(-d / 0.5)
lag(d) = 1.0 + d / 0.3
conn = distance_prob(CPU(), pos; kernel = box_kernel(1.0), period = (5.0,),
                     weight = by_distance(strength), delay = by_distance(lag), seed = 1)
```

In [`project!`](@ref), `by_distance(f)` uses the positions of the populations with every rule. Give it the
positions when calling [`fixed_prob`](@ref) or [`fixed_indegree`](@ref) yourself, since those
constructors have none. With these two, give `by_distance` the period as well.

```julia
conn = fixed_indegree(CPU(), 100, 100, 10; weight = 0.2,
                      delay = by_distance(lag, pos; period = (5.0,)), seed = 1)
```

## Calculated connections

Wrap [`FixedProbability`](@ref) or [`DistanceKernel`](@ref) in [`Calculated`](@ref) when storing
the connections would take too much memory. A neuron then draws its targets again each time it
spikes. The rule and the seed always give it the same ones, so the spikes are those of the stored network:

```@example calculated
using Dewdrop
cell = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
function spikes(rule)
    nb = network(cell, 80, 20; tspan = (0.0, 50.0))
    project!(nb, :E => :all, CurrentSynapse(; τ = 5.0), rule; weight = 4.0, delay = 1.5, seed = 1)
    return solve(build(nb; input = 30.0), FixedStep(0.1); v0 = (0, 20)).spike_count
end
spikes(Calculated(FixedProbability(0.1))) == spikes(FixedProbability(0.1))
```

[`init`](@ref) visits every connection once to size the delay buffer, on the GPU for a GPU run. The
memory does not depend on the number of connections.

With one million neurons and 1,000 targets per neuron on average, storing the connections
took 16.2 GB of GPU memory for the run. Calculating them took 0.2 GB. On an L40S a step
took 66 μs with stored connections and 98 μs with calculated connections, with about 0.06%
of the neurons spiking per step. With 10,000 targets per neuron, calculated connections
still took 0.2 GB and a step took 395 μs.

On a CPU the draws cost more. Delivering 200 spikes to 1,000 targets each took 14 ms instead of 1.5 ms on one thread,
and 2.4 ms instead of 1.2 ms on eight.

These measurements use `FixedProbability`, which skips directly to the next target.
`DistanceKernel` tests the neurons within the [cutoff of its kernel](#Kernels-with-a-cutoff), and every neuron if it has none.
On an L40S, one million neurons with 78 connections each, drawn from a Gaussian with a cutoff, took 1.2 ms for a step with
calculated connections and 0.07 ms with stored ones. The stored connections took 1.3 GB and 70 s to build, and the
calculated ones 0.02 GB and 0.04 s.

Give `weight` and `delay` as numbers, `f(pre)`, `f(pre, post)` or [`by_distance(f)`](@ref by_distance),
with the same units as for stored connections. Functions must be pure and return one concrete
type each. A function that advances a random generator would give different values on every spike.
On a GPU the functions must run on the device, with `isbits` captures after Adapt moves them.
A last-bit difference in device distance or kernel arithmetic can change a pair, about one
in 10¹⁶ for a one-digit change in a `Float64` probability.

For a regular network, give [`project!`](@ref) your own [`AbstractConnectivity`](@ref).
This square lattice wraps at the boundaries. Each spike reaches four neighbors one step later.

```@example calculated
struct Square <: Dewdrop.AbstractConnectivity
    side::Int
end
Dewdrop.npre(c::Square) = c.side^2
Dewdrop.npost(c::Square) = c.side^2
function Dewdrop.for_each_post(f::F, c::Square, pre) where {F}
    y, x = divrem(pre - 1, c.side)
    for (i, j) in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
        f(1 + mod(i, c.side) + c.side * mod(j, c.side), 2.0, 1)
    end
end

grid = network(cell, 64, 0; tspan = (0.0, 50.0))
project!(grid, :E, CurrentSynapse(; τ = 5.0), Square(8))
sum(solve(build(grid; input = 30.0), FixedStep(0.1); v0 = (0, 20)).spike_count)
```

Both sizes count all neurons of the network. Call `f(post, weight, delay)` with indices in the named
populations, a finite weight in the unit of the synapse, and a positive whole number of steps.

[`drive!`](@ref) also accepts `Calculated(FixedProbability(p))` for virtual sources. There are no indices to store, so
`index_type` is refused.
Use stored connections for [`FixedIndegree`](@ref) and [`DistanceFixedCount`](@ref), whose draws do not belong to a
source, and for plasticity, training, `adjust`, `correlate_weights!`, matrix plots, and `batch` in the `:block` mode.

## Delays: milliseconds versus steps

A delay is a physical time by default (the same units as `dt` and every other quantity), so its
meaning is independent of the solve step. A bare number is milliseconds, resolved to an integer step
count at `init` once `dt` is known (`round(ms / dt)`, clamped to at least one step). For an exact
step count, wrap it with [`steps`](@ref):

```julia
delay = 1.5          # 1.5 ms; becomes 15 steps at dt = 0.1, 3 steps at dt = 0.5
delay = 2            # 2 ms: a whole number is a time too
delay = steps(5)     # exactly 5 steps regardless of dt
```

The same holds for the delays in a list of edges given to [`SparseCSR`](@ref).

With `Unitful` loaded, a delay may also be a quantity, such as `1500u"μs"` (see [units](units.md)).

[`steps`](@ref) requires `n ≥ 1`: the fixed-step engine delivers no earlier than the next step, so it
cannot represent a within-step delay. A delay in steps that is less than 1 when the run starts, for instance since
`adjust` set it to 0, stops with an error. Internally the connectome holds the delay as given (Float ms or
Int steps, but not a mixture) and the scatter always reads resolved integer steps; the delivery uses a ring
buffer, so arbitrarily distinct per-synapse delays cost the same O(1) delivery as a single global one.

## Adjusting weights after building

[`correlate_weights!`](@ref) rescales a connectome's weights in place to in-degree-normalised values,
the standard balanced-network `1/√k` scaling: each edge into a target with in-degree `k` gets a mean
weight proportional to `1/√k` plus a reproducible relative Gaussian `jitter`. If every target has an input, the
mean weight over all edges is `J`, and equal in-degrees give every edge the mean weight `J`. `targets` selects the post
sub-population the in-degrees are counted over, so a sub-population projection normalises against the
right set.

```julia
correlate_weights!(conn, 0.05; seed = 0xABCD, jitter = 0.05)
```

[`correlate_weights`](@ref) is the curried form for the builder's `adjust` hook, which supplies the
projection's resolved destination range automatically:

```julia
lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0)
net = network(lif, 800, 200; tspan = (0.0, 100.0))
project!(net, :E => :I, DeltaSynapse(); p = 0.05, weight = 1.0, delay = 1.5, seed = 1,
         adjust = correlate_weights(0.05; seed = 0xABCD))
```

`count_empty` selects the zero-in-degree convention (default `true` reproduces BrainPy's `√max(k,1)`;
`false` excludes isolated targets, the more principled form). The two agree when every target is
wired.
