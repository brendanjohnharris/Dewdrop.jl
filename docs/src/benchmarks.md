```@meta
CurrentModule = Dewdrop
```

# Benchmarks

## Time per neuron on the CPU

Time in ns per neuron and step on one thread, for 4,000 neurons with a current of their own. The projection is one
[`ConductanceSynapse`](@ref) with four targets per neuron, including its delay and scatter. Each time is the minimum
of six runs of 340 steps, on an Intel Xeon 6730P with Julia 1.13. All four models run on `Fused`; `Turbo` has kernels for two.

| Precision | Model | `Fused`, no synapse | `Turbo`, no synapse | `Fused`, conductance | `Turbo`, conductance |
|---|---|---:|---:|---:|---:|
| `Float32` | `LIF` | 0.58 | 0.56 | 3.6 | 2.1 |
| `Float32` | `AdaptLIF` | 0.86 | | 3.7 | |
| `Float32` | `AdEx` | 2.6 | 0.88 | 5.0 | 2.4 |
| `Float32` | `FNSNeuron` | 2.2 | | 3.8 | |
| `Float64` | `LIF` | 0.61 | 1.2 | 4.1 | 3.0 |
| `Float64` | `AdaptLIF` | 0.87 | | 4.2 | |
| `Float64` | `AdEx` | 3.3 | 1.8 | 6.1 | 3.7 |
| `Float64` | `FNSNeuron` | 2.8 | | 4.3 | |

`Fused` divides the neurons among threads, and `Turbo` does not. With four threads and 64,000 neurons:

| Precision | Model | `Fused`, no synapse | `Turbo`, no synapse | `Fused`, conductance | `Turbo`, conductance |
|---|---|---:|---:|---:|---:|
| `Float32` | `LIF` | 0.36 | 0.61 | 2.2 | 2.9 |
| `Float32` | `AdEx` | 0.79 | 0.96 | 2.5 | 3.3 |
| `Float64` | `LIF` | 0.42 | 1.6 | 2.4 | 4.4 |
| `Float64` | `AdEx` | 0.94 | 2.3 | 2.8 | 5.1 |

## Comparison with other simulators

Seven simulators run the same recurrent network of excitatory and inhibitory [`AdEx`](@ref) neurons, with 100 sources
per neuron and current-based exponential synapses. Each is checked to build the same connections, and to give the same
firing rate and CV of the interspike intervals, before its time counts.

![Simulation time and peak memory against the number of neurons, for seven simulators on the CPU and the GPU.](assets/comparison.png)

The lines show the time to simulate 500 ms and the peak memory. Dewdrop runs its default backend, [`Fused`](@ref);
[choosing a backend](guide/backends.md#Performance) compares the others. NEST and Brian2 on the GPU are NEST GPU and
Brian2CUDA, and SNN.jl is SpikingNeuralNetworks.jl, which runs up to 128,000 neurons.

**CPU**

| Simulator | Threads | 2,000 neurons | 16,000 neurons | 512,000 neurons | Memory, 512,000 neurons |
|---|--:|--:|--:|--:|--:|
| Dewdrop | 16 | 0.052 s | 0.23 s | 3.8 s | 4.1 GB |
| Brian2 (C++) | 1 | 0.030 s | 0.30 s | 16.8 s | 3.7 GB |
| BrainPy | up to 16 | 0.57 s | 1.3 s | 24.8 s | 4.2 GB |
| NEST | 12 | 0.23 s | 1.8 s | 66.4 s | 9.5 GB |
| SpikingNeuralNetworks.jl | 1 | 0.35 s | 3.7 s | | |

**GPU**

| Simulator | 2,000 neurons | 16,000 neurons | 512,000 neurons | Memory, 512,000 neurons |
|---|--:|--:|--:|--:|
| Dewdrop | 0.056 s | 0.054 s | 0.18 s | 1.3 GB |
| BrainPy | 0.26 s | 0.27 s | 0.42 s | 6.6 GB |
| Brian2CUDA | 0.14 s | 0.14 s | 0.67 s | 2.7 GB |
| NEST GPU | 0.27 s | 0.32 s | 1.5 s | 1.7 GB |
| GeNN | 0.035 s | 0.081 s | 2.8 s | 1.0 GB |

- **Large networks.** With 512,000 neurons, Dewdrop is the fastest on both devices: 4.4 times as fast as Brian2, 6.6 as
  BrainPy, and 18 as NEST on the CPU, and 2.3 times as fast as BrainPy, 3.6 as Brian2CUDA, 8 as NEST GPU, and 15 as
  GeNN on the GPU.
- **Small networks.** Brian2 is faster on the CPU up to 8,000 neurons, and GeNN on the GPU up to 8,000.
- **Threads.** The C++ code of Brian2 runs on one thread here. In a separate test on another computer, 12 threads made it
  15% faster with 512,000 neurons, and 70% slower with 16,000. On one thread, Dewdrop's [`Turbo`](@ref) takes 17.5 s for
  512,000 neurons, about as long as Brian2.
- **Memory.** GeNN needs the least on the GPU, and Dewdrop is second from 8,000 neurons on. On the CPU, Dewdrop,
  Brian2, and BrainPy need about the same for large networks, and NEST more than twice as much.

Measured on 16 cores of an Intel Xeon Gold 6548N, shared with other jobs, and an NVIDIA L40S, with Julia 1.12.7, CUDA
12.9, Brian2 2.8.0, Brian2CUDA 1.0a7, BrainPy 2.8.0, NEST 3.10.0, GeNN 5.4.0, and SpikingNeuralNetworks.jl 1.2.0.

## Methodology

The shared problem (one `spec.toml` consumed by every simulator):

- **Network.** Recurrent E/I [`AdEx`](@ref), 80% excitatory, fixed in-degree K=100, CUBA exponential
  synapses with a constant external drive: the sparse-scatter-dominated regime.
- **Connectome.** Each target starts its stream at the output of splitmix64 applied to the seed
  plus its zero-based index. It draws distinct sources, excluding itself.
- **Run.** `dt = 0.1` ms, 500 ms for the throughput scan (one network size per octave from 2k to
  512k), 1000 ms for the correctness run that checks firing rate and CV-ISI agree.
- **Measured.** End-to-end wall time of the integration and peak resident memory, per simulator, per
  size, on CPU and (where supported) GPU. Absolute timings are machine-dependent; the scaling slopes
  and the relative ordering are the reproducible result.

At 8,000 neurons, `compare_simulators.jl` checks the edge count and an order-independent 64-bit
checksum of sources, targets and signs against the graph generated in Julia. Runners read the
built connections. GeNN uses its host indices and the constant weight supplied for each projection.
The checksum does not cover weight magnitudes, delays, transfers to the GPU or the timed runs.
The rate spread must be below 10% of the largest rate and the CV-ISI spread below 0.10.

To add a simulator, put its runner in `test/simulator_comparisons/<sim>/`. Reuse `connectome.jl`
or `connectome.py` and the corresponding `comparison` helpers. For another language, implement
the algorithm and check the reference checksum in `spec.toml`. Write `out/values.csv` and
`out/performance.csv` as described in the comparison README. The plotter discovers both files.

## Reproducing

From the package's `test/simulator_comparisons/` directory, run each simulator's runner and then the
aggregator (see that directory's `README.md` and `run_all.sh`):

```bash
./run_all.sh                 # all configured simulators, checks and figure
./run_all.sh dewdrop brian   # run just these two, then compare all available results
```
