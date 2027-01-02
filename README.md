# Dewdrop

[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://brendanjohnharris.github.io/Dewdrop.jl/dev/)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22911168.svg)](https://doi.org/10.5281/zenodo.22911168)

[![Build Status](https://github.com/brendanjohnharris/Dewdrop.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/brendanjohnharris/Dewdrop.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/brendanjohnharris/Dewdrop.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/brendanjohnharris/Dewdrop.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)


A spiking neural network simulator for Julia with a focus on speed and GPU compatibility.

Dewdrop ports and consolidates ideas from gold-standard simulators ([Brian2](https://github.com/brian-team/brian2), [NEST](https://github.com/nest/nest-simulator), [BrainPy](https://github.com/brainpy/BrainPy)) into a fast, fully Julia engine.

## Quick start

```julia
using Dewdrop

# a leaky integrate-and-fire model
m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)

# 64 units driven by a constant current
prob = DewdropNetwork(m, 64; input = 0.5, tspan = (0.0, 1000.0))
sol  = solve(prob, FixedStep(0.1))
firing_rate(sol)
```

A connected network adds a `Projection` (synapse model + connectivity) and, optionally, an
external `PoissonDrive`:

```julia
N, NE, J, g = 1000, 800, 0.1, 5.0      # 800 E, 200 I; inhibition g× stronger
conn  = fixed_prob(CPU(), N, N, 0.1; weight = pre -> pre ≤ NE ? J : -g*J, delay = 1.5, seed = UInt64(1))
prob  = DewdropNetwork(m, N; input = 0.0, tspan = (0.0, 600.0),
                       projection = Projection(DeltaSynapse(), conn),
                       drive = PoissonDrive(; rate = 10.0, weight = J, seed = UInt64(2)))
sol   = solve(prob, FixedStep(0.1); record = (spikes = Spikes(),))
times, ids = raster(sol)
```

## Progress bars

`solve` reports progress as [ProgressLogging](https://github.com/JuliaLogging/ProgressLogging.jl) log
records; render them as a bar by making a progress-aware logger active:

```julia
using Logging, TerminalLoggers
global_logger(TerminalLogger())
```

On the GPU there is a world-age pitfall: a *custom* global logger (like `TerminalLogger`) can crash the
first kernel compilation with `min_enabled_level ... method too new`. Avoid it either by registering the
logger **early** (in `startup.jl`, before the GPU stack loads) or by keeping a stdlib `ConsoleLogger`
global and scoping the progress logger with `with_logger(TerminalLogger()) do … end`. See
[Running on the GPU](https://brendanjohnharris.github.io/Dewdrop.jl/dev/guide/gpu) for the mechanism and
both recipes.

## Status

Experimental, but broad. Implemented and tested:

- **Neurons**: LIF (exact subthreshold propagator), AdaptLIF, AdEx, FNSNeuron; per-neuron
  `Heterogeneous` parameters and mixed-type `MultiModel` populations; custom models via the
  `@neuron` macro.
- **Synapses**: current-based (CUBA), delta (voltage-jump), conductance-based (COBA),
  dual-exponential COBA, and a frozen-current COBA variant; per-synapse heterogeneous delays.
- **Connectivity**: fixed-probability and spatial (distance-kernel / top-k) connectomes over
  point positions, with periodic boundaries. `Calculated` rules draw the connections again at
  each spike and store none, for networks larger than the memory.
- **Drive & noise**: counter-based (reproducible) RNG, per-neuron Poisson drive, streaming
  Poisson sources, and an exact Ornstein-Uhlenbeck `WhiteNoise` SDE term.
- **Plasticity**: event-driven STDP (mutable weights + traces) and short-term depression.
- **Engine**: fixed-step `CommonSolve` interface with pluggable execution backends
  (`Auto` chooses `Fused` or `Serial`), optional SIMD with `Turbo`, a CUDA GPU path via a fused
  megakernel, and ensemble + block-diagonal batching.
- **Training** with `backend = Differentiable()` on the CPU uses real spikes and a logistic derivative.
  Fit connection weights and neuron parameters. Each neuron can have its own parameters or share them
  with a group, even when groups use different models.
  Use `Differentiable(; smooth = true)` for fractional spikes and checks by finite differences.
- **Outputs**: opt-in windowed monitors (`Trace`/`Spikes`/`Aggregate`/`Probe`), named
  subpopulations (`sol[:E]`), `Unitful` inputs and results, labelled
  `TimeseriesBase` outputs, and host-side statistical observables.

Currently validated against the analytic LIF f-I curve and the Brunel (2000) and Vogels-Abbott regimes, and
cross-checked spike-for-spike against Brian2/brian2cuda, NEST/NEST-GPU, GeNN, and BrainPy. The
design is CPU-first with GPU-readiness enforced in CI (via `JLArrays` + `allowscalar(false)`); the
test suite is Aqua- and JET-clean.

See the [documentation](https://brendanjohnharris.github.io/Dewdrop.jl/dev) for a full guide, and the
[design philosophy](https://brendanjohnharris.github.io/Dewdrop.jl/dev/philosophy) before changing the package.

## Tests

```julia
using Pkg
Pkg.test("Dewdrop")                           # everything
Pkg.test("Dewdrop"; test_args = ["fast"])     # the test items with the tag `:fast`
```

In a session of the `test` environment, `include("test/run.jl")` defines `runtests`: `runtests("fast")` runs the fast
items, `runtests("stats")` one file, and `runtests()` everything. Tag an item `:fast` if it takes at most about a second.

## Benchmarks

On the same recurrent network of AdEx neurons, Dewdrop is the fastest of seven simulators for large networks: with
512,000 neurons, it takes 3.8 s on 16 CPU cores and 0.18 s on a GPU for 500 ms, against 16.8 s for Brian2 (one core)
and 0.42 s for BrainPy, the next fastest. Brian2 on the CPU and GeNN on the GPU are faster up to 8,000 neurons. See
the [benchmarks](https://brendanjohnharris.github.io/Dewdrop.jl/dev/benchmarks) for the method and all numbers.

![Simulation time and peak memory versus network size, on CPU and GPU, across simulators.](docs/src/assets/comparison.png)