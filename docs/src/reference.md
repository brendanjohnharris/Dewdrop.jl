```@meta
CurrentModule = Dewdrop
```

# Reference

The complete public API, grouped by role. The execution backends
([`Auto`](@ref)/[`Serial`](@ref)/[`Fused`](@ref)/[`Turbo`](@ref)) and [`turbo_kernel`](@ref) are
documented in [Choosing a backend](guide/backends.md) and [Turbo & model
specialization](guide/turbo.md).

```@docs
Dewdrop
```

## Architecture

`arch` selects *where* the state lives; the [backend](guide/backends.md) selects *how* each step runs.

```@docs
CPU
GPU
array_type
```

## Building & solving

```@docs
DewdropNetwork
FixedStep
Projection
PoissonDrive
solve
init
step!
solve!
```

## The network builder

Assemble multi-population networks with named subpopulations; see [building
networks](guide/networks.md).

```@docs
network
population!
project!
drive!
stimulate!
build
Dewdrop.NetworkBuilder
```

### Connection rules

```@docs
Calculated
FixedProbability
FixedIndegree
DistanceKernel
DistanceFixedCount
AbstractConnectionRule
connectome
```

## Deferred network specs

A network described once and materialised at solve time; see [building networks](guide/networks.md).

```@docs
AbstractNetworkSpec
freeze
defer
materialize
```

## Neuron models

The model zoo and per-neuron / multi-type populations; see [neuron & synapse models](guide/models.md)
and [custom models](guide/neuron-macro.md).

```@docs
LIF
AdaptLIF
AdEx
FNSNeuron
Heterogeneous
per_neuron
MultiModel
convertfloat
@neuron
```

### Model interface (for model authors)

The hooks a custom neuron model provides (directly or via [`@neuron`](@ref)).

```@docs
AbstractNeuronModel
statevars
float_type
rebuild
asymptote
propagator_decay
subthreshold_step
membrane_step
step_state
spike_state
state_unit
threshold
reset_value
refractory
```

## Synapses

```@docs
AbstractSynapseModel
synapse_decay
CurrentSynapse
DeltaSynapse
ConductanceSynapse
DualExpSynapse
FrozenDualExpSynapse
```

## Connectivity

```@docs
AbstractConnectivity
npre
npost
for_each_post
SparseCSR
fixed_prob
fixed_indegree
steps
correlate_weights
correlate_weights!
```

## Positions & distance kernels

```@docs
line_positions
grid_positions
ring_positions
random_positions
gaussian_kernel
exponential_kernel
box_kernel
Cutoff
Dewdrop.AbstractCutoffKernel
Dewdrop.cutoff
by_distance
distance_prob
distance_fixed_count
```

## Inputs, drive & noise

See the [Inputs & stimuli](@ref) guide for the unified stimulus API.

```@docs
AbstractStimulus
stim_point
ConstantCurrent
FunctionalCurrent
FunctionalKick
FunctionalConductance
TimedArray
ramp
step_input
sinusoid
pulses
InhomogeneousPoisson
PoissonSource
SpikeSourceArray
SynapticInput
WhiteNoise
```

## Scheduling

```@docs
Schedule
```

## Plasticity

See [synaptic plasticity](guide/plasticity.md).

```@docs
STDP
STD
```

## Differentiable backend

See [training a connected network](@ref "4. Training a connected network") for a fit with real
spikes and [reproducibility](guide/backends.md#Reproducibility) for rounding with dual numbers.

```@docs
Differentiable
threshold_voltage
```

## Recording

The `record = (...)` monitors; see [recording & outputs](guide/recording.md).

```@docs
Trace
Spikes
Aggregate
Probe
Record
```

### On-device temporal reducers

Streaming temporal statistics computed during the run and fused into recording.

```@docs
MADev
Welch
SpikeRate
Fano
```

## Solutions & outputs

```@docs
DewdropSolution
SubSolution
firing_rate
raster
with_units
duration
Population
```

## Batching

Ensemble (tensor) and block-diagonal batching; see [batching & ensembles](guide/batching.md).

```@docs
batch
NetworkBatch
nmembers
BatchedSolution
BatchSolution
```

## Statistical observables

Host-side spatial-network analysis; see [analysis & observables](guide/analysis.md).

```@docs
Dewdrop.coarsegrain
susceptibility
mua
temporal_average
grand_distribution
cv_isi
power_spectrum
efficiency
radial_autocorrelation
```

## Plotting

Weak-dependency Makie recipes; see [plotting](guide/plotting.md). Base recipes (`spikeraster`, `psth`,
`ratemap`) live in [TimeseriesMakie](https://github.com/brendanjohnharris/TimeseriesMakie.jl) and are
specialised for `DewdropSolution` here; the functions below are Dewdrop-specific. Requires a Makie
backend and `TimeseriesMakie` loaded.

```@docs
traceplot
traceplot!
phaseplane
phaseplane!
positionplot
positionplot!
connectivity
connectivity!
```

## Performance advisor

```@docs
set_advice!
```
