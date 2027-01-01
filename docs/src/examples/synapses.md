```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# Synaptic responses

How does a spike change the membrane potential of its target? We simulate the responses in
the Brian2 tutorial [Introduction to Brian part 2: Synapses](https://brian2.readthedocs.io/en/stable/resources/tutorials/2-intro-to-brian-synapses.html),
a [NEST test of a neuron with four synaptic time constants](https://github.com/nest/nest-simulator/blob/a91a7024506593d22dffdd45fbf0052ad4b1d1c1/testsuite/pytests/neurons/test_iaf_psc_exp_multisynapse.py),
and NEST's [Example of the `tsodyks2_synapse` in NEST](https://nest-simulator.readthedocs.io/en/stable/auto_examples/evaluate_tsodyks2_synapse.html).

We build each [`DewdropNetwork`](@ref) from leaky integrate-and-fire neurons ([`LIF`](@ref)).
[`solve`](@ref) advances the network in steps of `dt = 0.1` ms, and a [`Trace`](@ref) records
the voltage `V` of each neuron at the end of each step.

```@example synapses
using Dewdrop, CairoMakie, Fathom
set_theme!(fathom())
dt = 0.1    # ms
nothing # hide
```

## 1. A voltage jump

The [Brian2 tutorial](https://brian2.readthedocs.io/en/stable/resources/tutorials/2-intro-to-brian-synapses.html)
uses dimensionless voltages and inputs. A constant input of 2 drives neuron 0, whose membrane
time constant `τ` is 10 ms. Neuron 1 has no external input and a time constant of 100 ms.
Both neurons rest at `EL = 0`, fire at a threshold of `Vθ = 1`, and reset to `Vr = 0`.
We set the resistance `R` to 1 and the refractory period `tref` to 0 ms.

A [`DeltaSynapse`](@ref) adds its weight directly to the target voltage when a spike arrives.
Brian2 delivers spikes without a delay in the first two examples, while Dewdrop requires
at least one time step ([`FixedStep`](@ref)).

[`Heterogeneous`](@ref) sets `τ` per neuron. A [`Projection`](@ref) pairs the synapse model
with a [`SparseCSR`](@ref) built on the [`CPU`](@ref) from `(source, target, weight, delay)`
tuples. Julia counts from 1, so neuron 0 has index 1 and target `j` has index `j + 1`.

```@example synapses
function jumps(weights; delays = fill(dt, length(weights)), duration = 50.0)
    N = length(weights) + 1
    m = LIF(; τ = 10.0, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1.0, tref = 0.0)
    neurons = Heterogeneous(m; τ = [10.0; fill(100.0, N - 1)])
    edges = [(1, j + 1, weights[j], delays[j]) for j in eachindex(weights)]
    conn = SparseCSR(CPU(), edges; npre = N, npost = N)
    proj = Projection(DeltaSynapse(), conn)
    prob = DewdropNetwork(neurons, N; input = [2.0; zeros(N - 1)],
                          tspan = (0.0, duration), projection = proj)
    return solve(prob, FixedStep(dt); record = (V = Trace(:V),))
end

pair = jumps([0.2]; duration = 100.0)
nothing # hide
```

Plot one row of the voltage trace per neuron, keeping the neuron numbers from Brian2.

```@example synapses
function voltages!(panel, sol; title = "")
    ax = Axis(panel; title, xlabel = "Time (ms)", ylabel = "Voltage (dimensionless)",
              xticks = range(0, sol.tspan[2]; length = 6), yticks = 0:0.2:1)
    colors = (Fathom.chernoe, Fathom.baikal, Fathom.qinghai)
    t = (1:sol.nsteps) .* sol.dt
    for (i, v) in enumerate(eachrow(sol.record.V.data))
        lines!(ax, t, v; color = colors[i], label = "Neuron $(i - 1)", linewidth = 2)
    end
    return ax
end

fig = Figure(size = (720, 280))
ax = voltages!(fig[1, 1], pair)
Legend(fig[0, 1], ax; orientation = :horizontal)
rowgap!(fig.layout, 4)
fig
```

Neuron 0 fires every 7 ms. Neuron 1 loses little voltage between jumps of 0.2, so the sixth
spike brings it to threshold. Dewdrop records the reset voltage on that step, whereas Brian2
shows the jump above threshold.

## 2. Synaptic weights

Add a second target and give target `j` a weight of `0.2j`. Count the spikes of the three
neurons over 50 ms.

```@example synapses
targets = 1:2
weights = 0.2 .* targets
weighted = jumps(weights)
Tuple(weighted.spike_count)
```

Of the seven spikes from neuron 0, the sixth makes neuron 1 fire. With twice the weight
(0.4), neuron 2 fires on every third spike.

## 3. Conduction delays

Keep the weights from the previous run (a) and delay each spike by `2j` ms on the way to
target `j` (b).

```@example synapses
delayed = jumps(weights; delays = 2 .* targets)

fig = TwoPanel()
ax1 = voltages!(fig[1, 1], weighted; title = "One-step delay")
ax2 = voltages!(fig[1, 2], delayed; title = "Delays of 2 and 4 ms")
addlabels!(fig)
Legend(fig[0, 1:2], ax1; orientation = :horizontal)
rowgap!(fig.layout, 4)
fig
```

Both targets first respond at 7.1 ms in (a). In (b) the same spike reaches neuron 1 at 9 ms
and neuron 2 at 11 ms.

## 4. Four synaptic currents

In NEST's [`test_iaf_psc_exp_multisynapse.py`](https://github.com/nest/nest-simulator/blob/a91a7024506593d22dffdd45fbf0052ad4b1d1c1/testsuite/pytests/neurons/test_iaf_psc_exp_multisynapse.py),
a source fires once at 0.1 ms and sends the spike through four synapses to one neuron.
Each [`CurrentSynapse`](@ref) adds its weight `w` (pA) to a current `I` (pA) that decays
exponentially with time constant `τs` (ms). We extend the run from 8 to 100 ms to see the decay.

The membrane time constant `τ` (ms) and capacitance `C` (pF) give the resistance
`R = τ/C` (GΩ). The neuron starts at rest (0 mV), with a threshold of 1,500 mV to prevent firing.

```@example synapses
τ, C = 15.0, 250.0
m = LIF(; τ, EL = 0.0, Vθ = 1500.0, Vr = 0.0, R = τ/C, tref = 2.0)
τs = [2.0, 20.0, 60.0, 100.0]      # ms
delays = [7.0, 5.0, 2.0, 1.0]      # ms
weights = [30.0, 50.0, 20.0, 10.0] # pA

t = dt:dt:100.0
spike = falses(1, length(t))
spike[1, 1] = true
nothing # hide
```

[`SpikeSourceArray`](@ref) replays the spike from a Boolean matrix with one row per source
and one column per time step. To record each current separately with `Trace(:itot)`, send
input `j` to neuron `j` and all four inputs to neuron 5.

```@example synapses
function replay(synapse, weight, delay, targets; N)
    edges = [(1, i, weight, delay) for i in targets]
    conn = SparseCSR(CPU(), edges; npre = 1, npost = N)
    return SpikeSourceArray(synapse, conn, spike)
end

inputs = [replay(CurrentSynapse(; τ = τs[j]), weights[j], delays[j], (j, 5); N = 5)
          for j in 1:4]
prob = DewdropNetwork(m, 5; input = 0.0, tspan = (0.0, 100.0), projections = inputs)
sol = solve(prob, FixedStep(dt); record = (I = Trace(:itot), V = Trace(:V)))
nothing # hide
```

At time ``t`` (ms) after a spike arrives, a single current ``w \exp(-t/\tau_s)`` produces
a voltage change (mV) of

```math
V(t) = \frac{w}{C(1/\tau_s - 1/\tau)}
       \left(e^{-t/\tau} - e^{-t/\tau_s}\right).
```

Panel (a) shows the four currents, labeled by decay time. Since the membrane equation is
linear below threshold, we sum the four responses to predict the voltage of neuron 5
(thin line in b).

```@example synapses
function response(t, w, τs, τ, C)
    t < 0 && return 0.0
    return w * (exp(-t/τ) - exp(-t/τs)) / (C * (1/τs - 1/τ))
end
exact = sum(response.(t .- t[1] .- delays[j], weights[j], τs[j], τ, C) for j in 1:4)

fig = TwoPanel()
ax1 = Axis(fig[1, 1]; title = "Synaptic currents",
           xlabel = "Time (ms)", ylabel = "Current (pA)", yticks = 0:10:50)
colors = (Fathom.baikal, Fathom.qinghai, Fathom.ianthina, Fathom.seohae)
for j in 1:4
    lines!(ax1, t, sol.record.I.data[j, :]; color = colors[j], label = "$(Int(τs[j])) ms")
end
axislegend(ax1; position = :rt)
ax2 = Axis(fig[1, 2]; title = "Combined response",
           xlabel = "Time (ms)", ylabel = "Voltage (mV)", yticks = 0:0.5:2.5)
lines!(ax2, t, sol.record.V.data[5, :]; color = Fathom.baikal, label = "Simulation")
lines!(ax2, t, exact; color = Fathom.chernoe, linewidth = 1, label = "Formula")
axislegend(ax2; position = :rt)
addlabels!(fig)
fig
```

The 2 ms current has fallen almost to zero by the time the voltage peaks at 2.50 mV
(23.6 ms). Dewdrop holds the current constant during each step of length ``\Delta t`` (ms),
increasing the total charge by a factor of ``(\Delta t/\tau_s)/(1-e^{-\Delta t/\tau_s})``.
For the 2 ms current the factor is 1.025.

For one synapse, the peak voltage increases by nearly the same factor. We check the peak
for `w = 1` pA and `τs = 5` ms in a neuron with `τ = 20` ms and `R = 1` GΩ.
The continuous response peaks where `V = R * I`, at 0.15749 mV.

```jldoctest
julia> let dt = 0.1, τ = 20.0, τs = 5.0
           m = LIF(; τ, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1.0, tref = 0.0)
           conn = SparseCSR(CPU(), [(1, 1, 1.0, dt)]; npre = 1, npost = 1)
           spike = falses(1, 200)
           spike[1, 1] = true
           source = SpikeSourceArray(CurrentSynapse(; τ = τs), conn, spike)
           prob = DewdropNetwork(m, 1; input = 0.0, tspan = (0.0, 20.0), projection = source)
           sol = solve(prob, FixedStep(dt); record = (V = Trace(:V),))
           tpeak = log(τ/τs) / (1/τs - 1/τ)
           peak = exp(-tpeak/τs)
           factor = (dt/τs) / (1 - exp(-dt/τs))
           isapprox(maximum(sol.record.V.data), peak * factor; rtol = 1e-4)
       end
true
```

## 5. Conductance and rise time

We choose our own excitatory parameters to compare four responses to the same spike.
A [`ConductanceSynapse`](@ref) opens a conductance `g` (nS), so the current `g * (Erev - V)`
falls as the voltage approaches the reversal potential `Erev` (0 mV).
A [`DualExpSynapse`](@ref) adds a rise time `τr` of 1 ms to the decay time `τd` of 5 ms.

```@example synapses
rest = -65.0
m = LIF(; τ, EL = rest, Vθ = -50.0, Vr = rest, R = τ/C, tref = 2.0)
synapses = (DeltaSynapse(), CurrentSynapse(; τ = 5.0),
            ConductanceSynapse(; τ = 5.0, Erev = 0.0),
            DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0))
weights = (1.0, 50.0, 1.0, 1.0)    # mV, pA, nS, nS
inputs = [replay(synapses[j], weights[j], 5.0, (j,); N = 4) for j in 1:4]
prob = DewdropNetwork(m, 4; input = 0.0, tspan = (0.0, 100.0), projections = inputs)
sol = solve(prob, FixedStep(dt); record = (V = Trace(:V),))

fig = FourPanel()
panels = (fig[1, 1], fig[1, 2], fig[2, 1], fig[2, 2])
titles = ("Voltage jump", "Current", "Conductance", "Dual exponential")
for j in 1:4
    panel = Axis(panels[j]; title = titles[j], xlabel = "Time (ms)",
                 ylabel = "Fraction of peak", limits = (0, 40, -0.05, 1.05))
    ΔV = sol.record.V.data[j, :] .- rest
    lines!(panel, t, ΔV ./ maximum(ΔV); color = Fathom.baikal)
end
addlabels!(fig)
fig
```

Each trace shows the voltage above rest divided by its peak. The voltage peaks on arrival
in (a). The current (b) and conductance (c) give nearly identical responses here, since
the voltage stays far below the reversal potential. The rise time in (d) delays the peak.

## 6. Short-term depression

In the [NEST depression experiment](https://nest-simulator.readthedocs.io/en/stable/auto_examples/evaluate_tsodyks2_synapse.html),
neuron 1 drives neuron 2 through a synapse that weakens with repeated use. We use one
[`STD`](@ref) rule in place of the two NEST models and omit the facilitation experiment,
since `STD` models depression only.

The fraction `x` of synaptic resources available for release starts at 1. Each spike uses
a fraction `U = 0.67` of what remains, and `x` recovers toward 1 with a time constant
`τD` of 450 ms. NEST transmits `U * x * w` and Dewdrop transmits `x * w`, so we set the
weight to `0.67 × 250 = 167.5` pA. The delay is 1 ms and the current decays with a time
constant of 3 ms.

```@example synapses
U = 0.67
τ, C = 10.0, 250.0
m = LIF(; τ, EL = -70.0, Vθ = -55.0, Vr = -70.0, R = τ/C, tref = 2.0)
conn = SparseCSR(CPU(), [(1, 2, U * 250.0, 1.0)]; npre = 2, npost = 2)
proj = Projection(CurrentSynapse(; τ = 3.0), conn; plasticity = STD(; U, τD = 450.0))
nothing # hide
```

A [`FunctionalCurrent`](@ref) supplies 376 pA to neuron 1 for 500 ms, stops for 500 ms,
and supplies 376 pA for another 500 ms. We sample the voltage of neuron 2 every millisecond.

```@example synapses
drive = FunctionalCurrent((i, t) -> i == 1 && (t < 500 || t ≥ 1000) ? 376.0 : 0.0)
prob = DewdropNetwork(m, 2; input = 0.0, tspan = (0.0, 1500.0),
                      stimuli = drive, projection = proj)
sol = solve(prob, FixedStep(dt); record = (V = Trace(:V),))

fig = Figure(size = (720, 280))
ax = Axis(fig[1, 1]; xlabel = "Time (ms)", ylabel = "Voltage of neuron 2 (mV)")
lines!(ax, 1:1500, sol.record.V.data[2, 10:10:end]; color = Fathom.baikal)
fig
```

The first spike raises the voltage by 1.22 mV. Later spikes arrive before the synapse
has recovered, so the responses shrink. After the pause the first spike raises the
voltage by 0.90 mV.

## Next steps

- See [Neuron and synapse models](../guide/models.md) for the equations and the effect of the time step.
- Use [spike replay](../guide/inputs.md#Spike-replay) to send a second spike through the four synapses.
- Halve `τD` and check how much the synapse recovers during the pause (see
  [short-term depression](../guide/plasticity.md#Short-term-depression)).
