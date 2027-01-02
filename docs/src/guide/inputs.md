```@meta
CurrentModule = Dewdrop
```

# Inputs & stimuli

Every external input to a network (a constant current, a Poisson background drive, membrane noise, a
time-varying waveform) is an [`AbstractStimulus`](@ref) applied at one [point](@ref stim_point) in the per-neuron step; only [inputs through a
synapse](#Inputs-through-a-synapse) and [replayed spikes](#Spike-replay) arrive through a projection. The three
most common stimuli are keywords of [`DewdropNetwork`](@ref); the others are passed through `stimuli =`. A builder
takes stimuli with the `input` of [`population!`](@ref), [`drive!`](@ref), and [`stimulate!`](@ref).

| Kwarg | Lowers to | Point |
|:---|:---|:---|
| `input =` | [`ConstantCurrent`](@ref) | current (`itot`) |
| `drive =` | [`PoissonDrive`](@ref) | voltage kick |
| `noise =` | [`WhiteNoise`](@ref) | membrane noise |
| `stimuli =` | any [`AbstractStimulus`](@ref) (or a tuple) | its own point |

Stimuli of the current kind sum into `itot`; kicks add to `V` after the synaptic currents have been accumulated and before the membrane advance, so a voltage-dependent synaptic current sees the start-of-step `V` (the BrainPy and Brian2 convention); noise adds under the refractory
gate. All families run identically on every execution backend (Serial, Fused-CPU, GPU megakernel, batched),
and are byte-identical to the hand-written path for the three legacy inputs.

## Constant current

`input =` is a time-invariant current: a shared scalar, or a per-neuron vector.

```julia
m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 3.0)   # used by every example below
DewdropNetwork(m, 100; input = 0.3, tspan = (0.0, 1.0))          # shared
DewdropNetwork(m, 100; input = range(0, 0.5; length = 100), tspan = (0.0, 1.0))  # per-neuron
```

`input =` is shorthand for a [`ConstantCurrent`](@ref). Pass another one in `stimuli =` to add to it:

```julia
extra = zeros(100); extra[1:20] .= 5.0
DewdropNetwork(m, 100; input = 18.0, tspan = (0.0, 500.0),
               stimuli = ConstantCurrent(extra))         # 23 into neurons 1 to 20, which fire; 18 into the rest
```

## Poisson drive and membrane noise

[`PoissonDrive`](@ref) gives every neuron an independent background of external spikes each step (a voltage
kick `weight · Poisson(rate · dt)`); [`WhiteNoise`](@ref) adds an exact Ornstein-Uhlenbeck membrane
increment. Both draw from the reproducible counter-based RNG.

```julia
DewdropNetwork(m, 100; input = 0.0, tspan = (0.0, 1.0),
               drive = PoissonDrive(rate = 10.0, weight = 0.1, seed = 1),
               noise = WhiteNoise(2e-3; seed = 2))
```

Give [`WhiteNoise`](@ref) one strength in mV/√ms or a vector with one strength per neuron.
Zero turns off the noise for that neuron. Changing one strength leaves every other neuron's draws unchanged.

```julia
DewdropNetwork(m, 3; input = 0.0, tspan = (0.0, 100.0), noise = WhiteNoise([0.67, 0.95, 0.0]))
```

Both [`drive!`](@ref) and [`stimulate!`](@ref) take a population name for `WhiteNoise` and
`PoissonDrive`. Omit the name or use `:all` for the whole network. Repeated calls add their inputs.

```julia
nb = network(m, 80, 20; tspan = (0.0, 100.0))
drive!(nb, :E, WhiteNoise(0.67))
stimulate!(nb, :I, WhiteNoise(0.95))
sol = solve(build(nb), FixedStep(0.1))
```

A strength vector for `:I` here has 20 entries. A function for `σ` takes the arguments of a
[`FunctionalCurrent`](@ref), with `i` counting from 1 in the target population. For example, use
`WhiteNoise((i, t) -> 0.1 * i)` for a gradient or `WhiteNoise((i, t, b) -> 0.5 * b)` for a different
strength per [batch member](batching.md). A function of one argument gets the time in ms.

The draw uses the neuron's index in the whole network. In a builder, an input without a `seed` draws independently of
all others of its kind: `WhiteNoise`, `PoissonDrive`, or `InhomogeneousPoisson`. Give two of one kind the same seed to
share draws on neurons they have in common.
Inputs listed in `stimuli` of a [`DewdropNetwork`](@ref) keep the seeds they have, so give those different ones.
Noise and Poisson events are independent even with the same seed.

## Time-varying inputs

A time-varying stimulus lets the network *respond* to a signal. Below, a single [`sinusoid`](@ref)
current drives a population of LIF neurons (with a little membrane noise): one neuron's membrane
follows the drive and fires near each peak (b), and the whole population entrains to the input, its
raster (c) and rate (d) tracking the stimulus (a).

```@setup inputs
using Dewdrop, CairoMakie, TimeseriesMakie, Fathom
set_theme!(fathom())
```

```@example inputs
m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 3.0)
stim = sinusoid(amplitude = 11.0, freq = 0.012, offset = 13.0)
prob = DewdropNetwork(m, 200; input = 0.0, tspan = (0.0, 400.0),
                      stimuli = stim, noise = WhiteNoise(3.0; seed = UInt64(4)))
sol = solve(prob, FixedStep(0.1); record = (spikes = Spikes(), v = Trace(:V)))

fig = FourPanel()
tt = range(0, 400; length = 800)
lines!(Axis(fig[1, 1]; xlabel = "Time (ms)", ylabel = "Input current (a.u.)", title = "Stimulus"),
       tt, @. 13.0 + 11.0 * sin(2π * 0.012 * tt); color = Fathom.seohae)
axv = Axis(fig[1, 2]; xlabel = "Time (ms)", ylabel = "Membrane potential (mV)", title = "Single neuron")
lines!(axv, sol.record.v.times, sol.record.v[1, :]; color = Fathom.baikal)
hlines!(axv, [20.0]; color = Fathom.abyad, linestyle = :dash)                       # threshold
spikeraster!(Axis(fig[2, 1]; xlabel = "Time (ms)", ylabel = "Neuron", title = "Population raster"), sol)
psth!(Axis(fig[2, 2]; xlabel = "Time (ms)", ylabel = "Rate (per ms per neuron)", title = "Population rate"),
      sol; binwidth = 8.0, nneurons = 200)
addlabels!(fig)
fig
```

### Functional (live `f(t)`)

[`FunctionalCurrent`](@ref) evaluates a pure function at every step: `f(t)` (space-uniform), `f(i, t)` (per
neuron `i` at simulation time `t`), or `f(i, t, b)` (also per member `b` of a [batch](@ref "Batching and ensembles");
1 in a single run). With untyped arguments, Dewdrop picks the first available form in the order `f(i, t)`, `f(t)`,
`f(i, t, b)`. A function with an optional third argument or with any number of arguments gets no member.

The time has the number type of the network. A `Float32` network passes a `Float32` even if you write
`FixedStep(0.1)`. It accepts `f(t::Float32)`, `f(t::AbstractFloat)`, or `f(t::Real)`. A function that accepts only
`t::Float64` raises a `MethodError` at the first step. Training passes a plain time too.

The function is stateless and may use numbers and arrays. On the GPU it can only use those that it
captures, which the network copies to the device when it is built. A function does not capture global variables, so
write it in a `let` block or inside another function. For random values, call [`Dewdrop.draw_uniform`](@ref) or
[`Dewdrop.draw_normal`](@ref) with the number of the step and the neuron: the same arguments always give the same draw.

```julia
DewdropNetwork(m, 100; input = 0.0, tspan = (0.0, 1.0),
               stimuli = FunctionalCurrent(t -> 0.3 + 0.2 * sin(2π * 5 * t)))
DewdropNetwork(m, 100; input = 0.0, tspan = (0.0, 1.0),
               stimuli = FunctionalCurrent((i, t) -> 0.1 * i))          # per-neuron gradient
staggered = let onset = [0.2, 0.4, 0.6]                                 # one per member: solve with batch = 3
    FunctionalCurrent((i, t, b) -> t < onset[b] ? 0.0 : 25.0)
end
DewdropNetwork(m, 100; input = 0.0, tspan = (0.0, 1.0), stimuli = staggered)
```

[`FunctionalKick`](@ref) applies `f` as a voltage kick (the deterministic analogue of a drive);
[`FunctionalConductance`](@ref) applies a prescribed conductance `g(t)` with a reversal potential, adding
the current `g·(Erev - V)`:

```julia
inhibition = FunctionalConductance(t -> 200 < t < 300 ? 0.5 : 0.0; Erev = 0.0)
DewdropNetwork(m, 100; input = 25.0, tspan = (0.0, 500.0), stimuli = inhibition)   # silent from 200 to 300 ms
```

Common analytic shapes build a `FunctionalCurrent` directly:

```julia
ramp(t1 = 0.5, to = 0.4)                    # linear 0 → 0.4 over [0, 0.5], flat after
step_input(amplitude = 0.3, t0 = 0.2)       # step to 0.3 at t = 0.2
sinusoid(amplitude = 0.2, freq = 5, offset = 0.3)
pulses(amplitude = 0.5, period = 0.1, width = 0.02)
```

`step_input`, `pulses`, and a `ramp` of zero width switch in the step that starts at the given time. The time of a step
is rounded, so a function of your own that switches at `t_on` should compare with a margin (`t > t_on - dt / 2`);
`t ≥ t_on` can be a step late.

!!! note "Functional vs. tabulated"
    Use a `FunctionalCurrent` for closed-form / analytic signals (no memory, evaluated live). For recorded or
    precomputed data, use a [`TimedArray`](@ref): it reads a device array by step index rather than
    calling a function.

### Tabulated (`TimedArray`)

[`TimedArray`](@ref) reads a precomputed signal by step index: a length-`nsteps` vector (shared) or an
`N × nsteps` matrix (per neuron). Apply it as a current (default) or a kick with `as =`.

```julia
signal = [0.3 + 0.2sin(0.05k) for k in 0:(nsteps - 1)]
DewdropNetwork(m, 100; input = 0.0, tspan = tspan, stimuli = TimedArray(signal))
```

With `TimeseriesBase` loaded, a time series can be passed directly, with time as either dimension. Its times must be
those of the run: one sample every `dt`, from the start of the run or one step after it. Any other series is refused. A
plain array has no times, and plays one sample per step. An [`InhomogeneousPoisson`](@ref) and a
[`SpikeSourceArray`](@ref) take plain tables alone, and refuse a time series.

```julia
using TimeseriesBase
ts = ToolsArray(signal, (𝑡(0:dt:(dt * (nsteps - 1))),))
DewdropNetwork(m, 100; input = 0.0, tspan = tspan, stimuli = TimedArray(ts))
```

## Inhomogeneous Poisson

[`InhomogeneousPoisson`](@ref) generalises [`PoissonDrive`](@ref) to a rate that varies over space and/or
time: a scalar, a per-neuron vector `rate[i]`, an `N × nsteps` matrix `rate[i, n]`, or a live function
`rate(t)` / `rate(i, t)` / `rate(i, t, b)`, as for a `FunctionalCurrent`. A per-neuron vector that is zero outside a
subpopulation targets the drive to that subpopulation.

```julia
rate = zeros(N); rate[1:100] .= 50.0                                   # drive only the first 100 neurons
DewdropNetwork(m, N; input = 0.0, tspan = tspan,
               stimuli = InhomogeneousPoisson(rate; weight = 0.1, seed = 7))
DewdropNetwork(m, N; input = 0.0, tspan = tspan,
               stimuli = InhomogeneousPoisson(t -> 20 + 80t; weight = 0.1, seed = 8))  # ramping rate
```

Where the `sinusoid` above drives every cycle deterministically, an `InhomogeneousPoisson` with a
rising rate drives the population *stochastically*: each neuron's spikes are random, but the population
rate (d) follows the rate profile (a).

```@example inputs
ratefn = t -> 1.5 + 0.06 * t                       # rate ramps up over the run
prob = DewdropNetwork(m, 200; input = 0.0, tspan = (0.0, 400.0),
                      stimuli = InhomogeneousPoisson(ratefn; weight = 0.25, seed = UInt64(11)))
sol = solve(prob, FixedStep(0.1); record = (spikes = Spikes(), v = Trace(:V)))

fig = FourPanel()
tt = range(0, 400; length = 800)
lines!(Axis(fig[1, 1]; xlabel = "Time (ms)", ylabel = "Rate λ (a.u.)", title = "Poisson rate"),
       tt, ratefn.(tt); color = Fathom.qinghai)
axv = Axis(fig[1, 2]; xlabel = "Time (ms)", ylabel = "Membrane potential (mV)", title = "Single neuron")
lines!(axv, sol.record.v.times, sol.record.v[1, :]; color = Fathom.baikal)
hlines!(axv, [20.0]; color = Fathom.abyad, linestyle = :dash)
spikeraster!(Axis(fig[2, 1]; xlabel = "Time (ms)", ylabel = "Neuron", title = "Population raster"), sol)
psth!(Axis(fig[2, 2]; xlabel = "Time (ms)", ylabel = "Rate (per ms per neuron)", title = "Population rate"),
      sol; binwidth = 8.0, nneurons = 200)
addlabels!(fig)
fig
```

## Inputs through a synapse

The stimuli above act on the membrane directly. [`SynapticInput`](@ref) delivers any of those that kick the voltage
through a synapse model instead, so that each event opens a conductance or a current with its own decay and reversal
potential. In a builder, give [`drive!`](@ref) the synapse and the stimulus:

```julia
ampa = ConductanceSynapse(τ = 5.0, Erev = 0.0)
drive!(nb, :E, ampa, PoissonDrive(rate = 2.4, weight = 0.5))                     # 2.4 events per ms, 0.5 nS each
drive!(nb, :I, ampa, InhomogeneousPoisson((i, t) -> 1 + sin(t / 50); weight = 0.5, seed = 2))
```

Without a builder, it is a projection of the network:

```julia
background = SynapticInput(ampa, PoissonDrive(rate = 2.4, weight = 0.5), 1:N)    # onto neurons 1 to N
DewdropNetwork(m, N; input = 0.0, tspan = tspan, projection = background)
```

Every neuron draws its own events, and so does every member of a batch. Rates are in events per ms, and weights in
the unit of the synapse's weights, here nS. Arrays and functions are indexed by the neuron in the whole network, so an
array has a row for every neuron, targeted or not.

Two inputs whose stimuli have the same type and seed draw from one stream. At equal rates they deliver the same events,
for example one release that opens two kinds of receptor; at different rates, a neuron receives no more events in a step
from the slower than from the faster. Give independent inputs different seeds. `drive!` does so for a Poisson stimulus
without a `seed`, from the position of its input in the builder; a `SynapticInput` made by hand keeps the seed it has.

[`PoissonSource`](@ref), the form of [`drive!`](@ref) with `rate`, `n_ext` and `p`, differs in three ways: its virtual
sources each reach several neurons and so correlate them, their spikes are the same for all members of a batch, and
its rate is in Hz.

## Spike replay

[`SpikeSourceArray`](@ref) replays a fixed spike pattern (an `n_ext × nsteps` boolean matrix) through virtual
sources wired by an `n_ext × N` connectome, delivering through any synapse model with per-edge delays (the
deterministic sibling of [`PoissonSource`](@ref)). It routes through the same scatter/delay pipeline as real
spikes, so the postsynaptic kinetics are exactly the wrapped synapse's.

```julia
extconn = Dewdrop.SparseCSR(arch, [(1, 5, 0.5, 1.5)]; npre = 1, npost = N)   # source 1 → neuron 5, after 1.5 ms
spikes = fill(false, 1, nsteps); spikes[1, 100:100:end] .= true
DewdropNetwork(m, N; input = 0.0, tspan = tspan,
               projection = SpikeSourceArray(DeltaSynapse(), extconn, spikes))
```

## Combining stimuli

`stimuli =` accepts one stimulus or an iterable of them; they compose with `input`/`drive`/`noise`:

```julia
DewdropNetwork(m, N; input = fill(0.1, N), tspan = tspan,
               drive = PoissonDrive(rate = 20.0, weight = 0.1, seed = 3),
               stimuli = (ramp(t1 = 0.8, to = 0.2), TimedArray(signal)))
```

## Notes

- **Reproducibility.** The stochastic stimuli (drive, noise, inhomogeneous Poisson) draw from the counter-based
  RNG keyed by `(seed, step, neuron)`, so a run is bit-for-bit reproducible across threads, backends and
  devices. In a [batched](@ref "Batching and ensembles") run each column draws from its own stream (independent
  ensemble members); a shared stream reproduces the draws of the scalar run exactly.
- **GPU.** Array-backed stimuli (vector `ConstantCurrent` and `WhiteNoise`, `TimedArray`, matrix/vector
  `InhomogeneousPoisson`, `SpikeSourceArray`) move to the run architecture automatically, as do the arrays captured by
  the function of a `FunctionalCurrent` and its like. The device gets a copy, so later changes to the host array have no
  effect; on the CPU the function keeps the array itself.
- **Validation.** Shapes are checked against `(N, nsteps)` at `init`, so a too-short `TimedArray`, or a
  current, noise, or rate array of the wrong size, raises a clear error before the run. So does a [`PoissonDrive`](@ref) or
  [`InhomogeneousPoisson`](@ref) with a mean, `rate · dt`, of 700 or more events per step, unless its rate is a
  function.
