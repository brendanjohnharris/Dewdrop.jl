```@meta
CurrentModule = Dewdrop
```

# Building networks

A Dewdrop simulation is a [`DewdropNetwork`](@ref): a flat struct-of-arrays population plus a tuple
of synaptic [`Projection`](@ref)s. You rarely construct one by hand. The builder accumulates
named populations, projections and an external drive, then [`build`](@ref) assembles them into a
single concretely-typed network. This page covers the builder, the named-subpopulation addressor, the
automatic model merge, and the deferred network spec.

## The builder

Begin with [`network`](@ref), add populations with [`population!`](@ref), connect them with
[`project!`](@ref), then [`build`](@ref). Here the two projections use the same connection
rule with different synapses, weights, and seeds.

```julia
using Dewdrop

nb = network(; arch = CPU(), tspan = (0.0, 1000.0))
adex = AdEx(; C = 281.0, gL = 30.0, EL = -70.6, VT = -50.4, ΔT = 2.0, Vr = -70.6,
            Vpeak = -40.0, a = 4.0, b = 0.0805, τw = 144.0)
population!(nb, :E, adex, 8000)
population!(nb, :I, adex, 2000)
rule = FixedProbability(0.02)
project!(nb, :E => :I, ConductanceSynapse(τ = 5.0, Erev = 0.0), rule; weight = 0.3, delay = 1.5, seed = 1)
project!(nb, :I => :E, ConductanceSynapse(τ = 5.0, Erev = -80.0), rule; weight = 1.2, delay = 1.5, seed = 2)
prob = build(nb)
sol = solve(prob, FixedStep(0.1))
```

The builder is mutating; each verb returns the builder, so calls can also be chained. `arch` (where
the state lives, [`CPU`](@ref) / [`GPU`](@ref)) and `tspan` are fixed when the builder is created; the
execution backend is chosen later, at [`solve`](@ref) (see [choosing a backend](backends.md)).

For the common excitatory/inhibitory case, the three-argument [`network`](@ref) is sugar that adds an
`:E` population of `NE` and an `:I` population of `NI`, both of the same model:

```julia
nb = network(AdEx(; C = 281.0, gL = 30.0, EL = -70.6, VT = -50.4, ΔT = 2.0, Vr = -70.6,
                   Vpeak = -40.0, a = 4.0, b = 0.0805, τw = 144.0), 8000, 2000; tspan = (0.0, 1000.0))
```

### Populations

[`population!`](@ref) takes a `name`, a neuron `model` (see [neuron models](models.md)), and a count
`N`. `input` is a per-population constant current (a scalar, or a length-`N` vector); `positions`
(optional, but for all populations or none) are consumed by distance-kernel projections (see
[connectivity & space](connectivity.md)). The
name `:all` is reserved: it always denotes the whole network.

```julia
nb = network(; tspan = (0.0, 1000.0))
lif = LIF(; τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -65.0, R = 1.0, tref = 2.0)
population!(nb, :E, lif, 4000; input = 0.2, positions = random_positions(4000, (1.0, 1.0); seed = 1))
population!(nb, :I, lif, 1000; positions = random_positions(1000, (1.0, 1.0); seed = 2))
```

### Projections

[`project!`](@ref) connects two populations, `src => dst`, through a synapse. A single
name `src` means `src => :all`. The fourth argument chooses which pairs to connect.

| Rule | Connections | Short form |
|---|---|---|
| [`FixedProbability(0.02)`](@ref FixedProbability) | Each pair connects with probability 0.02 | `p = 0.02` |
| [`FixedIndegree(k)`](@ref FixedIndegree) | Each target receives `k` inputs | `indegree = k` |
| [`DistanceKernel(f)`](@ref DistanceKernel) | Each pair connects with probability `f(distance)` | `kernel = f` |
| [`DistanceFixedCount(f, n)`](@ref DistanceFixedCount) | Draw `n` pairs in total without replacement, in proportion to `f(distance)` | `kernel = f, count = n` |

The four rules exclude self-connections unless you pass `allow_self = true` to the rule.
With `FixedIndegree(k; replace = true)` a source can connect to a target more than once.
Both distance rules need [positions](connectivity.md#Positions-and-kernels)
and take `period` for periodic boundaries. For a large network, use a
[kernel with a cutoff](connectivity.md#Kernels-with-a-cutoff).

Give [`project!`](@ref) the `weight` in the unit of the synapse, the `delay` in ms or
[`steps`](@ref), and a `seed` for the draw. See [connectivity](connectivity.md) for
weights and delays given as functions.

```julia
nearby = DistanceKernel(gaussian_kernel(0.1); period = (1.0, 1.0))
project!(nb, :E => :I, DeltaSynapse(), nearby; weight = 0.2, delay = 1.5, seed = 3)
```

In the short form, omit the fourth argument and give the rule and its options as keywords.
[`project!`](@ref) refuses unused keywords and treats `nothing` as omitted. For example,
the following call uses `FixedIndegree(20; replace = true)`.

```julia
project!(nb, :I => :E, DeltaSynapse(); indegree = 20, replace = true, weight = -0.2, delay = 1.5, seed = 4)
```

For connections you already have, pass a [`SparseCSR`](@ref) as the fourth argument or as
`connectivity`. The connectome has one row and one column per neuron in the whole network.
Every edge must run from `src` to `dst`. Give the weights, delays, and index type when
constructing the connectome.

```julia
conn = SparseCSR(CPU(), [(1, 4001, 0.3, 1.5)]; npre = 5000, npost = 5000)
project!(nb, :E => :I, DeltaSynapse(), conn)
```

With a rule or a prebuilt connectome, `plasticity` attaches [`STDP`](@ref) or [`STD`](@ref).
The `adjust` function acts on the new connectome or a copy of a prebuilt one. Here
[`correlate_weights`](@ref) rescales the weights by the number of inputs to each target.

```julia
project!(nb, :E => :E, ConductanceSynapse(τ = 5.0, Erev = 0.0), FixedProbability(0.02);
    weight = 0.3, delay = 1.5, seed = 0x01, adjust = correlate_weights(0.3; seed = 0x01))
```

### Many projections

Write one `project!` for each pair of populations. The inputs through a synapse add up, so projections with the same
synapse model and parameters share one synaptic current and one delay buffer for each neuron. The cost of a step then
depends on the number of different synapses, connections, and spikes, and hardly on the number of projections. On a
GPU each projection still adds about 4 µs to a step. Stored and [calculated connections](connectivity.md#Calculated-connections)
can share the same buffer.

Each projection keeps its number and its own connections. `Trace(:Isyn; projection = 3)` records the current of the
third alone, and recording it does not change the run. These have a current of their own:

- projections with [`STDP`](@ref) or [`STD`](@ref), and external sources
- projections whose synapse differs in any parameter, or that `syn_overrides` gives values for each member
- a synapse model of your own, since its response may saturate
- projections with weights that are integers, or very different in size from those of the others
- all projections in training with [`Differentiable`](@ref)

### External drive

[`drive!`](@ref) attaches an external input. With a [`PoissonDrive`](@ref) it sets a per-neuron
background drive (every neuron receives independent external spikes each step):

```julia
drive!(nb, PoissonDrive(rate = 10.0, weight = 0.1))
```

With a synapse and a stimulus, `drive!` delivers the events of the stimulus to a `target` subpopulation through that
synapse, drawn anew for every neuron (a [`SynapticInput`](@ref)). Arrays and functions of the stimulus are indexed by
the neuron in the whole network:

```julia
drive!(nb, :E, ConductanceSynapse(τ = 5.0, Erev = 0.0), PoissonDrive(rate = 2.4, weight = 0.4))   # 2.4 events per ms
```

With a synapse and a connection rule, [`drive!`](@ref) connects `n_ext` virtual Poisson
sources to the target population. Each source fires at `rate` Hz. Here each neuron
receives inputs from 20 distinct sources out of 1000.

```julia
drive!(nb, :E, ConductanceSynapse(τ = 5.0, Erev = 0.0), FixedIndegree(20);
    rate = 8.0, n_ext = 1000, weight = 0.4)
```

For a probability per pair, use `FixedProbability(0.02)` or the short form `p = 0.02`.
A virtual source and a neuron with the same index are distinct. Virtual sources have
no positions, so neither distance rule applies.

Several such drives are independent: without a `seed`, each gets its own from its position among the
drives. Give two the same `fire_seed` and `rate` to make them a shared common-mode source: the same external
spikes, independent fan-out.

Beyond `drive!`, any input (constant current, time-varying / functional waveforms, tabulated
[`TimedArray`](@ref)s, [`InhomogeneousPoisson`](@ref)) is an `AbstractStimulus` passed via
`stimuli =` on [`DewdropNetwork`](@ref). See the [Inputs & stimuli](@ref) guide.

### A custom connection rule

Define a subtype of [`AbstractConnectionRule`](@ref) and one method of
[`Dewdrop.connectome`](@ref connectome). The builder supplies the sizes of the
connectome and the ranges of source and target indices. For example, this rule
pairs neurons in order and takes a constant weight and delay.

```julia
struct OneToOne <: Dewdrop.AbstractConnectionRule end
function Dewdrop.connectome(::OneToOne, neurons; weight, delay, seed, index_type)
    (; sources, targets, npre, npost) = neurons
    length(sources) == length(targets) || throw(DimensionMismatch("OneToOne needs as many sources as targets"))
    edges = [(i, j, weight, delay) for (i, j) in zip(sources, targets)]
    return SparseCSR(CPU(), edges; npre, npost, index_type)
end

paired = network(lif, 3, 3; tspan = (0.0, 10.0))
project!(paired, :I => :E, DeltaSynapse(), OneToOne(); weight = -0.5, delay = 1.0, seed = 1)
drive!(paired, :I, DeltaSynapse(), OneToOne(); rate = 8.0, n_ext = 3)
build(paired)
```

The projection connects neurons 4, 5, and 6 to neurons 1, 2, and 3. The drive connects
virtual sources 1, 2, and 3 to neurons 4, 5, and 6. Every rule receives a `seed`,
even though `OneToOne` makes no random draws.

### Assembling

[`build`](@ref) concatenates the populations into one flat SoA (recording each subpopulation's range),
merges the models and inputs, and materialises the projections. `input` overrides every
per-population input with a single global value; `schedule` sets the within-step phase order.

## Named subpopulations and the addressor

Each population's name addresses it both in [`project!`](@ref) and on the solution. The registry
always carries an implicit `:all` spanning the whole network. On a [`DewdropSolution`](@ref):

- `sol[:E]` returns a [`SubSolution`](@ref): a lightweight view (no copy) over the subpopulation's
  range, with its state, spike counts, positions, and [records](recording.md#Named-subpopulations). The functions that
  read a solution take it too, as in `mua(sol[:E])`.
- `firing_rate(sol, :E)` gives the per-unit firing rate of that subpopulation (see
  [`firing_rate`](@ref)).
- `raster(sol; of = :E)` restricts recorded spike events to the subpopulation and rebases the neuron
  ids into `1:|E|` (see [`raster`](@ref); needs a `Spikes()` monitor).

```julia
sol = solve(prob, FixedStep(0.1); record = (spikes = Spikes(),))
re = firing_rate(sol, :E)        # excitatory rates
te, ie = raster(sol; of = :E)    # excitatory spike times and (rebased) ids
```

## Automatic model merge

[`build`](@ref) merges the per-group models into one engine model, choosing the cheapest representation
that fits (see [neuron models](models.md)):

| populations | merged model | path |
|---|---|---|
| one shared model (or several identical) | the bare model | homogeneous fast path |
| one type with parameters that can share arrays | [`Heterogeneous`](@ref) | per-neuron override arrays |
| different types or groups that must stay separate | [`MultiModel`](@ref) | one launch per group |

For example, two [`LIF`](@ref) populations with different thresholds share a model. A
[`LIF`](@ref) population and an [`AdEx`](@ref) population stay separate. So do groups whose
parameters would change type when combined, or whose constructor changes its arguments and
has no [`Dewdrop.rebuild`](@ref) method. A population may itself be [`Heterogeneous`](@ref),
with one value per neuron of that population.

## Deferred network specs

A builder can be frozen into a reusable, run-parameter-free spec that materialises into a network only
at solve time, when `dt`/`tspan` are known. [`freeze`](@ref) snapshots a builder into an immutable
[`AbstractNetworkSpec`](@ref); [`solve`](@ref) and [`init`](@ref) accept the spec directly:

```julia
spec = freeze(nb)
sol  = solve(spec, FixedStep(0.1))                 # uses the builder's default tspan
sol2 = solve(spec, FixedStep(0.1); tspan = (0.0, 5000.0))   # override per solve
```

[`defer`](@ref) captures an arbitrary constructor `f` and its kwargs as a spec, materialised by calling
`f(; kw…, tspan, dt)`: for constructors whose assembly genuinely needs `dt` (e.g. a streaming
spatial drive). Put `seed`/`arch` in the captured kwargs; do not put `tspan`/`dt` there (they are
injected at materialise time). [`materialize`](@ref) is the explicit `(spec, run-params) -> network`
seam if you want to inspect the built network without solving.

## The low-level constructor

For a single homogeneous population the builder is overkill; construct a [`DewdropNetwork`](@ref)
directly:

```julia
prob = DewdropNetwork(LIF(; τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -65.0, R = 1.0, tref = 2.0),
                      1000; input = 0.3, tspan = (0.0, 1000.0))
sol  = solve(prob, FixedStep(0.1))
```

Pass a recurrent [`Projection`](@ref) via `projection = …` (or several via `projections = (…,)`). The
builder is the multi-population, named-subpopulation front-end to this same type.
