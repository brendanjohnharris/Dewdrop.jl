```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# Firing patterns of the AdEx neuron

Which firing patterns can one neuron model produce under constant current? We simulate
the adaptive exponential integrate-and-fire neuron ([`AdEx`](@ref)), following the Brian2
example [`Naud_et_al_2008_adex_firing_patterns`](https://brian2.readthedocs.io/en/stable/examples/frompapers.Naud_et_al_2008_adex_firing_patterns.html)
by Sebastian Schmitt and Sebastian Billaudelle. P. Müller adjusted the parameters to
reproduce the eight patterns in Figure 4 of
[Naud, Marcille, Clopath, and Gerstner (2008)](https://doi.org/10.1007/s00422-008-0264-7).

We use [`Heterogeneous`](@ref) to simulate all eight patterns in one run, with a different
set of parameters for each neuron.

```@example patterns
using Dewdrop, CairoMakie, Fathom
set_theme!(fathom())
nothing # hide
```

## 1. Membrane potential and adaptation current

The membrane potential ``V`` (mV) depends on the difference between the applied current
``I`` (pA) and the adaptation current ``w`` (pA). In turn, ``w`` depends on ``V``.
With time ``t`` in ms, the two equations are

```math
\begin{aligned}
C \frac{dV}{dt} &= -g_L(V - E_L) + g_L \Delta_T \exp\!\left(\frac{V - V_T}{\Delta_T}\right) + I - w, \\
\tau_w \frac{dw}{dt} &= a(V - E_L) - w.
\end{aligned}
```

The capacitance ``C`` (pF) sets how fast the voltage responds to a current, and the leak
conductance ``g_L`` (nS) draws ``V`` toward the leak potential ``E_L`` (mV). Near the threshold
potential ``V_T = -50`` mV, the exponential term drives the rapid rise of the spike.
Each increase in voltage by the slope factor ``\Delta_T = 2`` mV multiplies this term by ``e``.

Between spikes, ``w`` approaches ``a(V - E_L)`` with time constant ``\tau_w`` (ms). The
conductance ``a`` (nS) sets how strongly ``w`` responds to voltage. When ``V`` reaches
the peak `Vpeak = 0` mV, the neuron fires, resets ``V`` to ``V_r`` (mV), and adds ``b`` (pA)
to ``w``.

Start with the parameters for tonic spiking. The refractory period defaults to 0 ms.

```@example patterns
tonic = AdEx(; C = 200, gL = 10, EL = -70, VT = -50, ΔT = 2, Vr = -58,
             Vpeak = 0, a = 2, b = 0, τw = 30)
nothing # hide
```

## 2. One set of parameters per neuron

Pass `Heterogeneous` a vector for each parameter that varies across neurons. Neuron `i`
takes entry `i` of each vector and keeps `VT`, `ΔT`, and `Vpeak` from `tonic`.
Each column below gives one neuron's parameters and the constant current `I[i]` it
receives in the [`DewdropNetwork`](@ref).

```@example patterns
patterns = ["Tonic spiking", "Adaptation", "Initial burst", "Regular bursting",
            "Delayed accelerating", "Delayed regular bursting", "Transient spiking",
            "Irregular spiking"]

C  = [200, 200, 130, 200, 200, 100, 100, 100]   # pF
gL = [ 10,  12,  18,  10,  12,  10,  10,  12]   # nS
EL = [-70, -70, -58, -58, -70, -65, -65, -60]   # mV
a  = [  2,   2,   4,   2, -10, -10,  10, -11]   # nS
τw = [ 30, 300, 150, 120, 300,  90,  90, 130]   # ms
b  = [  0,  60, 120, 100,   0,  30, 100,  30]   # pA
Vr = [-58, -58, -50, -46, -58, -47, -47, -48]   # mV
I  = [500, 500, 400, 210, 300, 110, 180, 160]   # pA

neurons = Heterogeneous(tonic; C, gL, EL, a, τw, b, Vr)
prob = DewdropNetwork(neurons, length(patterns); input = I, tspan = (0, 600))
nothing # hide
```

## 3. Voltages, currents, and spike counts

Dewdrop evaluates the exponential term at the start of each step, so we use a
[`FixedStep`](@ref) of 0.01 ms to reduce the delay in spike times at Brian2's 0.1 ms step.

Run the eight unconnected neurons for 600 ms with [`solve`](@ref). Each starts at its
leak potential (`v0 = EL`) with zero adaptation current. Two [`Trace`](@ref) monitors
record `V` and `w`, and [`Spikes`](@ref) marks the steps on which each neuron fires.

```@example patterns
dt = 0.01   # ms
monitors = (V = Trace(:V), w = Trace(:w), spikes = Spikes())
sol = solve(prob, FixedStep(dt); v0 = EL, record = monitors)
Tuple(sol.spike_count)
```

The adapting neuron (b) and the neuron with an initial burst (c) both fire 12 times.
The intervals between spikes distinguish the two patterns.

### A check on the time step

Turn off adaptation in the tonic neuron (`a = 0` nS and `b = 0` pA), so ``w`` stays at zero.
Separating variables in the voltage equation gives the time ``T`` (ms) to the first spike,

```math
T = \int_{E_L}^{0}
    \frac{C\,dV}{-g_L(V - E_L) + g_L \Delta_T \exp((V - V_T)/\Delta_T) + I}.
```

For ``I = 500`` pA, summing at the midpoints of 0.01 mV intervals gives 14.07 ms.
Check that the first spike time from [`raster`](@ref) is within 1% of the integral.

```jldoctest
m = AdEx(; C = 200, gL = 10, EL = -70, VT = -50, ΔT = 2, Vr = -58,
         Vpeak = 0, a = 0, b = 0, τw = 30)
input = 500
cell = DewdropNetwork(m, 1; input, tspan = (0, 20))
single = solve(cell, FixedStep(0.01); record = (spikes = Spikes(),))
times, _ = raster(single)
drive(V) = -m.gL * (V - m.EL) + m.gL * m.ΔT * exp((V - m.VT) / m.ΔT) + input
dV = 0.01
T = sum(m.C * dV / drive(V) for V in (m.EL + dV/2):dV:m.Vpeak)
isapprox(first(times), T; rtol = 0.01)

# output
true
```

## 4. Time traces and phase planes

Each recording has one row per neuron and one column per step, starting at `t = dt`.
Brian2 records just before the reset and Dewdrop just after, so at each spike we plot
the peak at 0 mV and subtract the jump `b[i]` from the recorded current.
Divide by 1,000 to plot ``w`` in nA.

```@example patterns
t = (1:sol.nsteps) .* dt
spikes = sol.record.spikes.data
V = copy(sol.record.V.data)
V[spikes] .= tonic.Vpeak
w = (sol.record.w.data .- b .* spikes) ./ 1000
nothing # hide
```

Plot ``V`` and ``w`` against time on the left and ``w`` against ``V`` on the right. In the
phase plane, follow each reset from the peak back to ``V_r``. The line is horizontal
in (a), where ``b = 0``, and slopes up to the left in (b–d), where ``b > 0``.

```@example patterns
function plot_patterns(indices)
    fig = Figure(size = (1200, 400 * length(indices)))
    for (j, i) in enumerate(indices)
        r = 2j - 1
        axV = Axis(fig[r, 1]; title = patterns[i], ylabel = "V (mV)", yticks = -60:20:0)
        axw = Axis(fig[r + 1, 1]; xlabel = "Time (ms)", ylabel = "w (nA)")
        phase = Axis(fig[r:r+1, 2]; xlabel = "V (mV)", ylabel = "w (nA)",
                     yaxisposition = :right, xticks = -70:10:0)
        voltage, current = V[i, :], w[i, :]
        lines!(axV, t, voltage)
        lines!(axw, t, current)
        lines!(phase, voltage, current)
        hidexdecorations!(axV)
        rowgap!(fig.layout, r, 14)
    end
    colsize!(fig.layout, 1, Auto(2.25))
    panels = [fig[2j - 1, 1] for j in eachindex(indices)]
    addlabels!(panels, fig, ["($c)" for c in "abcdefgh"[indices]])
    return fig
end

plot_patterns(1:4)
```

In the next four patterns, look for the fall in ``w`` before the first spike in (e), (f),
and (h), and the rise in (g).

```@example patterns
plot_patterns(5:8)
```

## 5. The effects of adaptation and reset

- **Tonic spiking and adaptation (a, b).** Both neurons receive 500 pA. In (a),
  ``b = 0`` and the spikes soon settle into a regular rhythm. In (b), each spike adds
  60 pA to ``w``, which decays slowly (``\tau_w = 300`` ms), so the interval between
  spikes grows from 11 to 76 ms.
- **Bursting (c, d).** Both neurons start with a burst of three spikes. In (c), each
  spike adds 120 pA to ``w``, so from the third reset onward the voltage falls before
  rising again, and single spikes follow about 64 ms apart. In (d), the voltage rises
  immediately after some resets to ``-46`` mV and falls after others, giving pairs
  of spikes separated by long pauses.
- **Delayed firing (e, f).** With ``a = -10`` nS, depolarization slowly drives ``w``
  below zero, increasing ``I - w``. In (e), the neuron fires after 34 ms and the
  intervals shorten as ``w`` continues to fall (``b = 0``). In (f), firing starts
  after 57 ms and each spike adds 30 pA to ``w``, ending each burst after four spikes.
- **Transient spiking (g).** With ``a = 10`` nS, ``w`` rises too slowly to prevent
  the first spike. The spike adds 100 pA to ``w``, and the voltage settles near
  ``-56`` mV even though the input continues.
- **Irregular spiking (h).** After a reset to ``-48`` mV, the voltage sometimes rises
  immediately and sometimes falls first. The intervals vary even with a constant
  input and no noise. The spike times and count are sensitive to the time step.

## Next steps

- Set `b[2] = 0` before calling `Heterogeneous` and repeat the run. How do the intervals
  in (b) change?
- See [Per-neuron parameters](../guide/models.md#Per-neuron-parameters) for other ways
  to vary a parameter across neurons.
- [Select the bursting neurons](../guide/recording.md#Selecting-units-and-stride) with
  `Trace(:V; of = [3, 4, 6])`.
- See [section 6.2 of *Neuronal Dynamics*](https://neuronaldynamics.epfl.ch/online/Ch6.S2.html)
  for the effect of the reset on the trajectory in the phase plane.
