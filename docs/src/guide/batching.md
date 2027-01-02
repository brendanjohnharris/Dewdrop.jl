```@meta
CurrentModule = Dewdrop
```

# Batching and ensembles

Running many networks at once amortises launch overhead and keeps the device busy. Dewdrop has two
batch modes, chosen by what varies across members:

- **Ensemble (tensor) batch**: one network *shape*, `B` independent members on a trailing batch
  axis. Same connectome, varied input/seed/parameters. One fused pass over an `(N, B)` state.
- **Block-diagonal batch**: `B` possibly *different* networks stacked into one larger network with
  no cross-member edges, solved in a single scalar pass.

The ensemble batch is memory-optimal (one shared connectome, `O(edges)`) but requires identical
connectivity *structure* and delays; the block-diagonal batch handles distinct topology, models, or
weights at the cost of `O(B·edges)` memory.

## Ensemble (tensor) batch

Pass `batch = B` to [`solve`](@ref) (or [`init`](@ref)). The per-neuron state gains a trailing
column per member; the connectome is broadcast read-only across all `B`. The result is a
[`BatchedSolution`](@ref) whose fields are `(N, B)`.

```julia
conn = fixed_prob(CPU(), 1000, 1000, 0.02; weight = 0.3, delay = steps(1), seed = 0x1)

prob = DewdropNetwork(LIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 5.0), 1000;
                      input = 0.0, tspan = (0.0, 1000.0),
                      projections = (Projection(CurrentSynapse(; τ = 5.0), conn),),
                      drive = PoissonDrive(; rate = 20.0, weight = 0.5, seed = 0x1))

sol = solve(prob, FixedStep(0.1); batch = 64)

firing_rate(sol)        # (N, B) per-cell rate, one column per member
sol.spike_count         # (N, B) per-cell counts
sol.record              # NamedTuple of the requested recordings
```

With [recording](recording.md), `Trace` and `Spikes` store `(units, B, time)` and `Aggregate`
stores `(B, time)`. Each temporal statistic has one column per member. A run with `batch = B`
refuses `Probe`.

Each member draws its drive and SDE noise from an independent, bit-reproducible counter-based stream
(see [reproducibility](#Reproducibility)). A [`SynapticInput`](@ref) also draws anew for every member.
The virtual sources of a [`PoissonSource`](@ref) follow its seed alone and fire together in all members.

The batch uses the cell step of [`Fused`](@ref), so `backend` does not apply. The architecture of the
network selects a CPU loop or a GPU kernel. Each model group runs once across all members. For enough
cells, the CPU divides the work among threads, even when the batch has fewer members than threads.

### Per-member variation

| keyword | shape | varies |
|---|---|---|
| `streams` | length-`B` `Int` vector (default `0:(B-1)`) | the per-member RNG stream index |
| `input` | scalar, `(N,)` vector, or `(N, B)` matrix | the external current per member |
| `v0` | scalar, `(lo, hi)`, `(N,)` vector, or `(N, B)` matrix | the initial voltage per member |
| `model_overrides` | `NamedTuple` of length-`B` (per member) or `(N, B)` (per neuron and member) arrays | neuron-model fields |
| `syn_overrides` | `Dict` from projection index to `(; field = vec)`, or a (named) tuple of these in projection order, with length-`B` vectors | synapse parameters |

A time-varying input differs between members through a function `f(i, t, b)` of the neuron, the time, and the member,
in a [`FunctionalCurrent`](@ref), [`FunctionalKick`](@ref), [`FunctionalConductance`](@ref), or as the rate of an
[`InhomogeneousPoisson`](@ref).

An unknown field or projection, and an array of another size, are refused at `init`. So is a sweep in
which the rise and decay times of a dual-exponential synapse become equal.

A parameter sweep is just an override array. To sweep an external current over members:

```julia
inputs = reduce(hcat, [fill(I, prob.n) for I in range(0.0, 2.0; length = 64)])  # (N, B)
sol = solve(prob, FixedStep(0.1); batch = 64, input = inputs)
rates = vec(sum(firing_rate(sol); dims = 1)) ./ prob.n                          # mean rate per member
```

`model_overrides` reaches any neuron-model field. An `(N, B)` override sets a field per neuron *and*
member (e.g. an adaptation strength applied to one subpopulation only), a length-`B` override sets it
per member:

```julia
sol = solve(prob, FixedStep(0.1); batch = 8,
            model_overrides = (; τ = collect(range(10.0, 30.0; length = 8))))
```

`(lo, hi)` initial voltages draw an independent uniform per `(neuron, member)`, so the columns start
from distinct conditions; useful for noise/realisation ensembles.

### Limitations

The shared-connectome design rejects what cannot be tensorised over a single CSR:

- connectivity *structure* and per-synapse *delays* must be identical across the batch;
- `model_overrides` does not reach the groups of a [`MultiModel`](@ref), as a field name does not say which group is
  meant; use a multi-run (`mode = :multirun` of [`batch`](@ref));
- [`STDP`](@ref) is not supported, as each member would need its own weights; run `B` sequential
  solves, or the block batch. [`STD`](@ref) keeps the weights fixed and is supported;
- a [`Schedule`](@ref) other than the default is not supported; use a multi-run (`mode = :multirun` of
  [`batch`](@ref)).

[`Heterogeneous`](@ref) and [`MultiModel`](@ref) networks *are* supported; each group of the latter has its own kernel
launch.

## Reproducibility

Member `b` draws from stream `streams[b]`. The default `streams = 0:(B-1)` means the first column uses
stream `0`, which reproduces the scalar (non-batched) path bit-for-bit: a member with stream `0` and a
given input/`v0` equals a scalar [`solve`](@ref) with that same input/`v0`. The other streams are
collision-free and bit-reproducible regardless of architecture or thread count, because the draw is a
pure function of `(seed, step, entity, stream)`. The CPU scatters spikes by member. Each member
writes to its own column of the delay ring, so the result is the same at any thread count.

On the CPU an [`Aggregate`](@ref) of a member gives the same bits as its own run with the
same inputs, stream and unit selection. A GPU sums in a different order from the CPU,
so floating-point sums and means can differ in the last digits.

## Block-diagonal batch

[`batch`](@ref) builds a [`NetworkBatch`](@ref) from members that may differ in model, weights,
delays, or topology. Solving stacks them into one block-diagonal [`DewdropNetwork`](@ref), or picks a
cheaper mode if they share a connectome, and returns a [`BatchSolution`](@ref); per-member results are
addressed by index.

```julia
nb = batch([net1, net2, net3])              # explicit members (networks or specs)
nb = batch(net; τ = [10.0, 20.0, 30.0])     # parameter sweep over a built network
nb = batch(net; input = Is, τ = τs, cartesian = true)  # Cartesian product of the sweeps
nb = batch(spec; seed = 1:8)                # sweep a keyword of a deferred spec
nb = batch((b, i) -> perturb(b, i), base; n = 16)     # generator: member i is f(base, i)

nmembers(nb)                                 # B

bs = solve(nb, FixedStep(0.1); tspan = (0.0, 1000.0))
bs[2]                 # member 2's (N₂,) spike counts
firing_rate(bs)       # Vector of per-member per-cell rates
firing_rate(bs, 2)    # member 2's rates
```

A sweep over a built network sets `input` or a parameter of its neuron model for every neuron.
An input sweep keeps the model already on the device. A parameter sweep uses the values
stored in the fields. If a constructor changes its arguments or derives a field, define
[`Dewdrop.rebuild`](@ref) as in [changing fields of a custom model](models.md#Changing-fields-of-a-custom-model),
or build each member with a generator. Use a generator to vary one population of several or
a frozen builder.

`solve(::NetworkBatch, …; mode = :auto)` routes by what varies (force a mode with `mode = …`):

| mode | when | how |
|---|---|---|
| `:shared` | same model + connectome, vary input | the fused `(N, B)` ensemble above |
| `:multirun` | shared connectome, and members that differ in model *type*, subpopulations, or a [`Heterogeneous`](@ref) model, or that have a [`MultiModel`](@ref) (`mode = :shared` also takes equal ones); any schedule other than the default | `B` scalar solves sharing the connectome array (threaded over members) |
| `:fused` | shared connectome, uniform plain model *type*, per-member params | one fused `(N, B)` launch with per-member overrides |
| `:block` | distinct topology, or [`STDP`](@ref) | block-diagonal stack, one scalar solve |

The realised mode is `bs.mode`; the underlying solution(s) are in `bs.raw` for full access (e.g. the
block solution exposes `memberB` subpopulations via `bs.raw[:member2]`). A monitor of the block network selects a
member in the same way, and numbers the projections as the member does: `Trace(:Isyn; of = :member2, projection = 1)`
records the first projection of member 2. One monitor can record several members only if they share that projection.
An [`Aggregate`](@ref) over all neurons gives one row per member, as in the other modes. [`Trace`](@ref) and
[`Spikes`](@ref) hold the neurons of all members in turn: those of member 2 are the rows `bs.raw.subpops[:member2]`.
To reduce over the whole stack, select its neurons by their indices, as in `Spikes(; of = 1:N)`. The sums of the
members also add up to that of the stack, but their means do not.

A member gives the same result in every mode. Its stimuli see its own neuron indices, and it draws its
random input and a `(lo, hi)` `v0` from the stream `streams[b]`, as in the ensemble batch: member 1
equals its own [`solve`](@ref), and `streams = zeros(Int, B)` gives all members the same draws. Besides
the forms above, `v0` may be one vector over the neurons of all members in a row.

Members may have inputs of different number types. In a sweep, keep the types in a tuple, as in
`input = (0.0f0, 16777217)`: Julia itself rounds the integer in the vector `[0.0f0, 16777217]`.

The members must have the same drive, noise, stimuli, schedule, and time window (`tspan` sets it for all
of them). A forced mode refuses members that it cannot hold, such as different connectomes in `:shared`.

In the block network, equal neuron models stay one model. Models of one type can share
a [`Heterogeneous`](@ref) with their stored fields. Groups that need different types or their
own parameter updates keep separate launches in a [`MultiModel`](@ref).

## When to use which

- **Parameter sweeps** over a fixed connectome: ensemble batch (or `batch(base; param = values)`).
- **Simulation-based inference**: ensemble batch over a `(N, B)` parameter grid, one solve per call.
- **Noise / initial-condition realisations**: ensemble batch with default `streams` (independent per
  member) and a `(lo, hi)` `v0`.
- **Heterogeneous topology / STDP**: block-diagonal [`batch`](@ref).

See also [building networks](networks.md) and [choosing a backend](backends.md).
