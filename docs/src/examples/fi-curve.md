```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# Firing rate against input current

How fast does a neuron fire for a given constant current? We follow the example
[`IF_curve_LIF`](https://brian2.readthedocs.io/en/stable/examples/IF_curve_LIF.html) from the
Brian2 documentation. To measure the whole curve in one run, we simulate 1,000 unconnected
leaky integrate-and-fire neurons, each with a different current.

```@example fi
using Dewdrop, CairoMakie, Fathom
set_theme!(fathom())
nothing # hide
```

## 1. The membrane equation

Brian2 specifies the input as the voltage ``v_0`` (mV) that the membrane potential ``V`` (mV)
approaches outside the refractory period. With time ``t`` in ms and a membrane time constant
``\tau = 10`` ms, the equation is

```math
\tau \frac{dV}{dt} = v_0 - V.
```

For a [`LIF`](@ref) neuron with resting potential `EL = 0` mV, ``v_0 = RI``. We set the
membrane resistance ``R`` to 1 GΩ so the input current ``I`` in pA has the same numerical
value as ``v_0`` in mV.

```@example fi
m = LIF(; τ = 10.0, EL = 0.0, Vθ = 10.0, Vr = 0.0, R = 1.0, tref = 5.0)
nothing # hide
```

The neuron starts at rest and fires when ``V`` reaches the threshold ``V_\theta = 10`` mV.
After each spike, ``V`` stays at the reset potential `Vr = 0` mV for the refractory period
``t_{\mathrm{ref}} = 5`` ms.

## 2. One current per neuron

We space the values of ``v_0`` evenly from 0 to 20 mV and pass the corresponding currents
to [`DewdropNetwork`](@ref) as a vector.

```@example fi
N = 1000
v0 = collect(range(0.0, 20.0; length = N))
current = v0 ./ m.R
tspan = (0.0, 1000.0)
prob = DewdropNetwork(m, N; input = current, tspan)
nothing # hide
```

Neuron `i` receives `current[i]` throughout the run. Since Julia counts from 1, `v0[i]` is
`20 * (i - 1) / 999` mV.

## 3. Spike counts and firing rates

Run [`solve`](@ref) for 1 s with a [`FixedStep`](@ref) of `dt = 0.1` ms. Dewdrop counts spikes
for each neuron, so [`firing_rate`](@ref) works without a monitor. We use [`Spikes`](@ref)
to record the spike times for the comparison in step 6.

```@example fi
sol = solve(prob, FixedStep(0.1); record = (spikes = Spikes(),))
rate_hz = 1000 .* firing_rate(sol)   # spikes per ms to Hz
findfirst(>(0), rate_hz)
```

Neuron 501 has the smallest input above threshold (``v_0 \approx 10.01`` mV).

## 4. The firing rate curve

For ``v_0 \leq 10`` mV, ``V`` never reaches threshold and the neuron stays silent.
Above 10 mV, a stronger current brings ``V`` to threshold sooner, so the rate rises
to 83 Hz at 20 mV.

```@example fi
fig = OnePanel()
ax = Axis(fig[1, 1]; xlabel = "Input v₀ (mV)", ylabel = "Firing rate (Hz)")
lines!(ax, v0, rate_hz; color = Fathom.baikal, linewidth = 1.6)
fig
```

## 5. The interval between spikes

At time ``t`` after the refractory period ends, ``V(t) = v_0(1 - e^{-t/\tau})``. For
``v_0 > V_\theta``, solving for the time to threshold and adding the refractory period
gives the interval ``T`` (ms) between spikes,

```math
T = t_{\mathrm{ref}} + \tau \log\!\left(\frac{v_0}{v_0 - V_\theta}\right).
```

The predicted rate is ``1000/T`` Hz. To see the steps in the curve, plot the prediction
(line) over the simulated rates (points) from 18 to 20 mV.

```@example fi
high = v0 .>= 18
v = v0[high]
T = @. m.tref + m.τ * log(v / (v - m.Vθ))

fig = OnePanel()
ax = Axis(fig[1, 1]; xlabel = "Input v₀ (mV)", ylabel = "Firing rate (Hz)",
          yticks = 76:84)
scatter!(ax, v, rate_hz[high]; color = Fathom.baikal, markersize = 3.5)
lines!(ax, v, 1000 ./ T; color = Fathom.chernoe, linewidth = 1.2)
fig
```

The steps are 1 Hz apart since the spike count in 1 s is a whole number.

At ``v_0 = 20`` mV, the rise to threshold takes ``10\log 2 \approx 6.93`` ms. Dewdrop uses
the exact solution for ``V`` but checks for spikes at the end of each step, so the first
spike occurs at 7.0 ms. Adding the 5 ms refractory period gives 12.0 ms between spikes.

We can check the interval with one neuron. [`raster`](@ref) returns the spike times (ms)
and neuron indices, so we take the difference between the first two times.

```jldoctest
lif = LIF(; τ = 10.0, EL = 0.0, Vθ = 10.0, Vr = 0.0, R = 1.0, tref = 5.0)
cell = DewdropNetwork(lif, 1; input = 20.0, tspan = (0.0, 1000.0))
dt = 0.1
single = solve(cell, FixedStep(dt); record = (spikes = Spikes(),))
t, _ = raster(single)
t[2] - t[1] ≈ 5 + dt * ceil(10 * log(2) / dt)

# output
true
```

## 6. The same neuron from its equation

Brian2 takes the differential equation as text. With [`@neuron`](@ref), we specify the voltage
that the membrane approaches (`@asymptote`) and the time constant (`@timeconstant`).
The state variables are `V` and the time left in the refractory period (`refrac`, in ms).

```@example fi
@neuron MyLIF begin
    @parameters   τ=10.0 R=1.0 Vθ=10.0 tref=5.0
    @state        V refrac
    @asymptote    R * I
    @resistance   R
    @timeconstant τ
    @threshold    V ≥ Vθ
    @reset        0.0
    @refractory   tref
end

other = DewdropNetwork(MyLIF(), N; input = current, tspan)
custom = solve(other, FixedStep(0.1); record = (spikes = Spikes(),))
raster(custom) == raster(sol)
```

Both models give the same spike times and neuron indices across all 1,000 inputs.

## Next steps

- Double `tref` and repeat steps 1–4. Which rates change most?
- [Record the membrane potential](../guide/recording.md) to see the rise to threshold.
- Add a bias current as in [Custom models with `@neuron`](../guide/neuron-macro.md).
