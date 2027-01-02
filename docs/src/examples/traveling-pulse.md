```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# A traveling pulse

How fast does activity spread along a line of neurons, and when does it move in jumps?
We simulate a pulse in the excitatory network of
[Golomb and Ermentrout (2000)](https://doi.org/10.1088/0954-898X_11_3_304), following
[Figs. 1 and 2(A) of their paper](https://sites.pitt.edu/~phase/bard/pubs/network11.pdf).

We set the weight and delay of each connection from the distance between the two neurons,
then measure the speed of the pulse from the spike times.

```@example pulse
using Dewdrop, Statistics, CairoMakie, Fathom
set_theme!(fathom())
nothing # hide
```

## 1. The neuron and the synapse

Each leaky integrate-and-fire neuron ([`LIF`](@ref)) rests at 0 mV. We set the firing
threshold to ``V_T = 1`` mV and the refractory period `tref` to 2,000 ms, longer than
any run, so each neuron fires at most once.

The membrane time constant is ``\tau_0 = 30`` ms and the resistance is ``R = 1`` GΩ.
An incoming spike at a [`CurrentSynapse`](@ref) raises the current instantaneously
(rise time ``\tau_1 = 0`` ms). The current then decays exponentially with time constant
``\tau_2 = 2`` ms.

```@example pulse
τ0, τ2 = 30.0, 2.0    # ms
VT = 1.0              # mV
m = LIF(; τ = τ0, EL = 0.0, Vθ = VT, Vr = 0.0, R = 1.0, tref = 2000.0)
syn = CurrentSynapse(; τ = τ2)
nothing # hide
```

To convert the coupling strength ``g_{\mathrm{syn}}`` (mV) to a current, consider the
membrane equation ``\tau_0\,dV/dt = -V + RI``, with voltage ``V`` in mV, time ``t`` in ms,
and current ``I`` in pA.

Golomb and Ermentrout use a current waveform of unit area (Eqs. 2–4), so the synaptic
term in ``dV/dt`` integrates to ``g_{\mathrm{syn}}`` before we account for distance.
Dewdrop uses an exponential of unit peak. A peak current ``G`` (pA) gives an area of
``G\tau_2`` under the current, so ``g_{\mathrm{syn}} = R G \tau_2/\tau_0``.

```@example pulse
peak_current(gsyn) = gsyn * τ0 / (m.R * τ2)
G = peak_current(10 * VT)
```

The coupling ``g_{\mathrm{syn}}/V_T = 10`` in Fig. 1 gives ``G = 150`` pA.

## 2. Weights and delays along the line

Connection strength falls by a factor of ``e`` over one synaptic footprint length
``\sigma`` (Eq. 5). We place ``\rho = 50`` neurons per footprint, spaced
``\Delta x = \sigma/\rho`` apart. Neuron `i` is at position ``x_i = (i-1)\,\Delta x``.
Replacing the integral in Eq. 3 by a sum gives the weight (pA) from neuron `i` to neuron `j`,

```math
G\,\Delta x\,\frac{e^{-|x_i-x_j|/\sigma}}{2\sigma}.
```

We measure distance `d` in units of ``\sigma`` and axonal conduction speed `c` in
``\sigma``/ms. The delay (ms) is the sum of a fixed delay ``\tau_d`` and the travel
time `d / c` (Eq. 1). We start with 5,000 neurons, `c = 0.2` (5 ms per footprint length), and
``\tau_d = 10`` ms. The caption of Fig. 1 gives `c` as 5 per ms, but the pulses in the figure travel
as with 5 ms per footprint length.

Start with an empty [`network`](@ref), and add the neurons with [`population!`](@ref) under the name `:E`,
at the positions of [`line_positions`](@ref). Then [`project!`](@ref) connects `:E` to itself. The
[`DistanceKernel`](@ref) of a [`box_kernel`](@ref) connects every pair within ``10\sigma``, and no neuron to
itself. [`by_distance`](@ref) computes the weight and the delay of each connection from the distance.
Finally, [`build`](@ref) makes the network that we can run.

```@example pulse
const ρ = 50    # neurons per footprint length
function line(N; G, τd, c = Inf, T = 1600.0)
    nb = network(; tspan = (0.0, T))
    population!(nb, :E, m, N; positions = line_positions(N; spacing = 1 / ρ))
    rule = DistanceKernel(box_kernel(10 + 0.5 / ρ))    # Cut off halfway between two neurons
    project!(nb, :E => :E, syn, rule; weight = by_distance(d -> G * exp(-d) / (2ρ)),
             delay = by_distance(d -> τd + d / c), seed = 1)
    return build(nb)
end

@assert isconst(@__MODULE__, :ρ)    # a global that is not constant slows every weight # hide
@assert [p[1] for p in line_positions(3; spacing = 1 / ρ)] ≈ (0:2) ./ ρ    # the x of the text # hide
net10 = line(5000; G, τd = 10, c = 0.2)
```

Each neuron has up to 500 targets on each side, with fewer near the ends of the line.
The kernel gives a probability of 0 or 1, so the `seed` has no effect here.

## 3. Starting the pulse

Golomb and Ermentrout inject current over at least one footprint length at the left end
of the line. We start the first 100 neurons (two footprint lengths) above threshold by
passing their initial voltages `v0` to [`solve`](@ref).

We run for 1,600 ms with a [`FixedStep`](@ref) of `dt = 0.1` ms. From the [`Spikes`](@ref)
recording, [`raster`](@ref) gives a time (ms) and a neuron index for each spike. We store
each time at the corresponding index, leaving `NaN` for neurons that never fire.

```@example pulse
function pulse(net; dt = 0.1)
    v0 = zeros(net.n)
    v0[1:2ρ] .= 2VT
    sol = solve(net, FixedStep(dt); v0, record = (spikes = Spikes(),))
    t, ids = raster(sol)
    times = fill(NaN, net.n)
    times[ids] .= t
    return times
end

t10 = pulse(net10)
@assert all(isfinite, t10) && allequal(t10[1:2ρ]) # hide
count(isfinite, t10)
```

The first 100 neurons fire together at 0.1 ms and excite their neighbors. All 5,000
neurons fire, so the pulse reaches the right end of the line.

## 4. Continuous and lurching pulses

For this coupling, the paper gives a critical delay of 11.15 ms. Increase ``\tau_d``
from 10 ms (a) to 12 ms (b), keeping the time step at 0.1 ms. As in Fig. 1, plot every
fifth neuron over the last ten footprint lengths.

```@example pulse
net12 = line(5000; G, τd = 12, c = 0.2)
t12 = pulse(net12)
neurons = 4501:5:5000

fig = TwoPanel()
for (i, τd, t, start) in ((1, 10, t10, 1180), (2, 12, t12, 1340))
    ax = Axis(fig[1, i]; title = "Fixed delay $τd ms", xlabel = "Time (ms)",
              ylabel = "Position x/σ", limits = (start, start + 170, 90, 100))
    scatter!(ax, t[neurons], (neurons .- 1) ./ ρ; markersize = 4)
end
addlabels!(fig)
fig
```

At 10 ms the spikes fall along a straight line (a). The pulse is *continuous*, traveling
at constant speed. At 12 ms the pulse *lurches* (b). Neighboring neurons fire in quick
succession, with a pause between groups.

To check that the pauses persist at a finer time step, repeat (b) at 0.05 ms. Measure the
longest interval (ms) between spikes of adjacent neurons, including those omitted from the plot.

```@example pulse
t12fine = pulse(net12; dt = 0.05)
longest_gap(t) = maximum(diff(t[4500:5000]))
@assert round.(longest_gap.((t10, t12, t12fine)); digits = 2) == (0.3, 4.9, 5.8) # hide
round.(longest_gap.((t10, t12, t12fine)); digits = 2)
```

The longest gap grows from 0.3 to 4.9 ms as we increase the delay. At the finer step,
the longest gap in the lurching pulse spans 116 steps (5.80 ms).

## 5. Pulse velocity

For a continuous pulse, the firing time increases linearly with position. With no axonal
travel time (`c = Inf`), the velocity ``\nu_\infty`` (``\sigma``/ms) satisfies Eq. 18,

```math
\frac{(\tau_0\nu_\infty+\sigma)(\tau_2\nu_\infty+\sigma)}
     {\tau_0\nu_\infty\sigma}
\exp\left(\frac{\tau_d\nu_\infty}{\sigma}\right)
= \frac{g_{\mathrm{syn}}}{2V_T}.
```

At finite `c`, the axonal travel time adds to the time per unit distance, so the pulse
velocity ``\nu`` obeys ``1/\nu = 1/\nu_\infty + 1/c`` (Eq. 47).

Fit a straight line to firing time against position away from both ends of the network.
The slope is the time per footprint length, so its reciprocal gives ``\nu/\sigma`` (ms⁻¹).
For the lurching pulse the fit estimates the mean speed over many groups.

```@example pulse
function speed(t, neurons)
    x = neurons ./ ρ
    var(x) / cov(x, t[neurons])
end

@assert round.((speed(t10, 2500:4500), speed(t12, 2500:4500)); digits = 3) == (0.074, 0.066) # hide
round.((speed(t10, 2500:4500), speed(t12, 2500:4500)); digits = 3)
```

The continuous pulse travels at ``0.074\sigma``/ms and the lurching pulse averages
``0.066\sigma``/ms. Dewdrop holds the synaptic current constant within a step, increasing
the total charge by 2.5% at `dt = 0.1` ms. We reduce the step to 0.01 ms for the remaining
runs, bringing the excess to 0.25%.

For a check, set ``g_{\mathrm{syn}}/V_T = 4`` (``G = 60`` pA), `c = Inf`, and
``\tau_d = 0`` ms. Equation 18 becomes a quadratic with fast solution
``\nu_\infty/\sigma = (7+\sqrt{34})/30 \approx 0.428`` ms⁻¹. Dewdrop rounds a zero
delay up to one step. We allow 1% for the time step and neuron spacing, measuring the
travel time over ``8\sigma`` between neurons 400 and 800.

```jldoctest
let N = 1000, ρ = 50
    m = LIF(; τ = 30.0, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1.0, tref = 2000.0)
    nb = network(; tspan = (0.0, 50.0))
    population!(nb, :E, m, N; positions = line_positions(N; spacing = 1 / ρ))
    project!(nb, :E => :E, CurrentSynapse(; τ = 2.0), DistanceKernel(box_kernel(10 + 0.5 / ρ));
             weight = by_distance(d -> 60 * exp(-d) / (2ρ)), delay = 0.0, seed = 1)
    v0 = [fill(2.0, 2ρ); zeros(N - 2ρ)]
    record = (spikes = Spikes(of = [400, 800]),)
    sol = solve(build(nb), FixedStep(0.01); v0, record)
    t, _ = raster(sol)
    isapprox(8 / (t[2] - t[1]), (7 + sqrt(34)) / 30; rtol = 0.01)
end

# output
true
```

## 6. Velocity against coupling strength

We follow the curves for instantaneous rise (``\tau_1 = 0`` ms) in Fig. 2(A), with
`c = Inf`. For each speed ``v = \nu/\sigma`` (ms⁻¹), solve Eq. 18 for the horizontal
coordinate ``V_T/g_{\mathrm{syn}}``. As ``v`` increases, the curve doubles back, giving
two speeds for the same coupling.

```@example pulse
ratio(v, τd) = τ0 * v * exp(-τd * v) / (2 * (1 + τ0 * v) * (1 + τ2 * v))
nothing # hide
```

For the simulation points, use 1,000 neurons and the same 0.01 ms step as in the check,
and build a network for each ratio `q` of threshold to coupling strength.

```@example pulse
function speeds(ratios, τd)
    return map(ratios) do q
        net = line(1000; G = peak_current(VT / q), τd, T = 200.0)
        speed(pulse(net; dt = 0.01), 350:850)
    end
end

q0 = 0.24:0.01:0.31
q10 = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
nothing # hide
```

Solid lines denote stable pulses and dashed lines unstable pulses. Follow the fast
branch to the right as the coupling weakens. At zero delay the pulse loses stability
at the turn, ``v = 1/\sqrt{\tau_0\tau_2}``. At 10 ms the pulse loses stability before
the turn, at ``v \approx 0.084`` ms⁻¹ (Eqs. 22–24).

```@example pulse
fig = OnePanel()
ax = Axis(fig[1, 1]; xlabel = "Threshold / coupling", ylabel = "Speed ν/σ (ms⁻¹)",
          xticks = 0:0.1:0.3, yticks = 0:0.1:0.5, limits = (0, 0.36, 0, 0.5))
cases = ((0, q0, 1 / sqrt(τ0 * τ2)), (10, q10, 0.08384))
for (i, (τd, q, critical)) in enumerate(cases)
    stable = range(critical, 0.5; length = 200)
    unstable = range(0, critical; length = 200)
    lines!(ax, ratio.(stable, τd), stable)
    lines!(ax, ratio.(unstable, τd), unstable; color = Cycled(i), linestyle = :dash)
    scatter!(ax, q, speeds(q, τd); markersize = 11)
end
text!(ax, 0.04, 0.28; text = "10 ms")
text!(ax, 0.30, 0.35; text = "0 ms")
fig
```

For both delays the simulated speeds follow the fast branch, where stronger coupling
makes the pulse travel faster. The slow branch is unstable at every coupling.

## Next steps

- Double `c` in step 2 and repeat step 3. Use `speed` to check how much less time the pulse
  takes to travel one footprint length (Eq. 47).
- [Connectivity and spatial networks](../guide/connectivity.md) describes how Dewdrop rounds
  delays to time steps.
- [Neuron and synapse models](../guide/models.md#Accuracy-of-the-time-step) explains how the
  time step affects the total synaptic charge.
