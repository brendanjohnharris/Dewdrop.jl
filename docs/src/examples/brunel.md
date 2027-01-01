```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# A balanced random network + units

We simulate [Nicolas Brunel's network](https://doi.org/10.1023/A:1008925309027) of excitatory and
inhibitory neurons, following the NEST Initiative's
[Random balanced network (delta synapses)](https://nest-simulator.readthedocs.io/en/stable/auto_examples/brunel_delta_nest.html).
The last step uses Sebastian Schmitt's [Brian2 example](https://brian2.readthedocs.io/en/stable/examples/frompapers.Brunel_2000.html)
to reproduce the four states in Figure 8 of Brunel (2000).

Can the population oscillate while individual neurons fire irregularly? We vary the strength
of inhibition and the rate of external input, then plot the spikes of individual neurons
above the population firing rate.

Every quantity on this page has a unit, from the parameters to the axes of the figures. The units come from
[Unitful](https://github.com/JuliaPhysics/Unitful.jl), where `20.0u"ms"` is 20 ms. Dewdrop converts
each quantity to its [own units](../guide/units.md) as it builds the network, so the run itself
uses plain numbers.

```@example brunel
using Dewdrop, Statistics, CairoMakie, Fathom, Unitful
set_theme!(fathom())
nothing # hide
```

## 1. Set the simulation parameters

Set the time step `dt`, duration `T`, and synaptic delay. Any unit of time will do, so we give
the duration in seconds. The ratio `g` gives the strength
of an inhibitory synapse relative to an excitatory one, `η` gives the external rate relative
to the threshold rate, and `p` is the share of each population that connects to a neuron.

```@example brunel
dt = 0.1u"ms"
T = 1.0u"s"
delay = 1.5u"ms"

g = 5.0
η = 2.0
p = 0.1
nothing # hide
```

## 2. Count neurons and inputs

As in NEST, `order` sets the number of inhibitory neurons (`NI`). We use four times as many
excitatory neurons (`NE`) and record from `nrec` neurons in each population.

```@example brunel
order = 2500
NE, NI = 4 * order, order
N = NE + NI
nrec = 50

CE, CI = p * NE, p * NI
(; NE, NI, N, CE, CI)
```

Every neuron receives `CE` = 1,000 excitatory and `CI` = 250 inhibitory inputs from the network.

## 3. Define the neurons and synaptic weights

Both populations use the same leaky integrate-and-fire model ([`LIF`](@ref)). Between inputs,
the voltage decays toward its initial value, the resting potential `EL = 0` mV, with time
constant `τ`. At threshold `θ`, the neuron fires and holds the reset voltage
`Vr` (here 0 mV) for a refractory period of 2 ms. The membrane resistance `R` scales input
currents and has no effect here, since all inputs are voltage jumps.

```@example brunel
τ, θ = 20.0u"ms", 20.0u"mV"
neuron(Vr) = LIF(; τ, EL = 0.0u"mV", Vθ = θ, Vr, R = 1.0u"GΩ", tref = 2.0u"ms")

J = 0.1u"mV"
(J, -g * J)
```

An excitatory spike raises the target voltage by `J` and an inhibitory spike lowers it by
`g * J`. Since excitatory inputs outnumber inhibitory inputs four to one, their mean effects
balance at `g = 4` if the populations fire at the same rate. At `g = 5`, inhibition dominates
the recurrent input.

## 4. Calculate the external rate

Each neuron also receives `CE` independent Poisson spike trains. If each train has the rate
``\nu``, the external input raises the voltage at the mean rate ``J C_E \nu``.
At threshold, the leak lowers the voltage at the rate ``\theta / \tau``. Equating the two gives the
threshold rate `νth` per train in the absence of recurrent input and resets. The result is in
1/ms, and `uconvert` turns it into Hz.

```@example brunel
νth = θ / (J * CE * τ)
external_rate(η) = η * νth * CE
uconvert.(u"Hz", (νth, η * νth, external_rate(η)))
```

The threshold rate is 10 Hz. At `η = 2`, each train supplies 20 Hz, for a total of 20,000 Hz
per neuron, or two spikes per time step on average.

## 5. Drive the two populations

Start a builder with [`network`](@ref) and name the populations `:E` and `:I` with
[`population!`](@ref). The sum of independent Poisson trains is itself Poisson, so we use
[`drive!`](@ref) to give each neuron an independent [`PoissonDrive`](@ref) at the total rate.

```@example brunel
function populations(η, Vr, T)
    nb = network(; tspan = (zero(T), T))
    m = neuron(Vr)
    population!(nb, :E, m, NE)
    population!(nb, :I, m, NI)
    drive!(nb, PoissonDrive(; rate = external_rate(η), weight = J, seed = 14))
    return nb
end
nothing # hide
```

The drive acts from the first step, whereas NEST delivers the external spikes after the synaptic delay.

## 6. Connect the network

Use [`project!`](@ref) to connect each population to the whole network (`:all`). With `indegree`,
every neuron gets the same number of inputs, drawn at random. As in NEST, a neuron can connect to
itself (`allow_self`) and to the same target more than once (`allow_repeats`).
A [`DeltaSynapse`](@ref) delivers the voltage jump after a delay of 1.5 ms
(15 steps). [`build`](@ref) draws the connections using a separate seed for each projection.

```@example brunel
equal(k) = (; indegree = k, allow_repeats = true)

function brunel(g, η; Vr, T, E = equal(CE), I = equal(CI))
    nb = populations(η, Vr, T)
    project!(nb, :E => :all, DeltaSynapse();
             E..., weight = J, delay, seed = 11, allow_self = true)
    project!(nb, :I => :all, DeltaSynapse();
             I..., weight = -g * J, delay, seed = 12, allow_self = true)
    return build(nb)
end

prob = brunel(g, η; Vr = 0.0u"mV", T)
nothing # hide
```

## 7. Run the network and record spikes

Record spikes from the first 50 neurons of each population with two [`Spikes`](@ref) monitors.
The builder numbers the neurons consecutively, so the first inhibitory neuron has index
`NE + 1`. [`solve`](@ref) runs the full second with a [`FixedStep`](@ref) of 0.1 ms. It returns
plain numbers in Dewdrop's units, to which [`with_units`](@ref) attaches the units.

```@example brunel
monitors = (exc = Spikes(of = 1:nrec), inh = Spikes(of = NE .+ (1:nrec)))
sol = with_units(solve(prob, FixedStep(dt); record = monitors))
nothing # hide
```

## 8. Measure firing rates and count connections

Divide the spike count in each sample by the number of recorded neurons and the duration, and
round the result in Hz. Since `sol.spike_count` holds a count for every neuron, [`firing_rate`](@ref)
also gives us the individual rates across each population.

Each [`Projection`](@ref) stores one weight per connection. Counting the weights gives the
number of recurrent synapses, excluding the external drive and the monitors.

```@example brunel
for (pop, events) in ((:E, sol.record.exc), (:I, sol.record.inh))
    sample = round(u"Hz", sum(events.data) / (nrec * T); digits = 2)
    overall = round(u"Hz", mean(firing_rate(sol, pop)); digits = 2)
    println("$pop   $sample in the sample, $overall overall")
end

synE, synI = map(proj -> length(proj.conn.weight), prob.projections)
println("$N neurons, $(synE + synI) recurrent synapses ($synE excitatory, $synI inhibitory)")
```

Both populations fire at about 32 Hz. The number of synapses is exact, since every neuron has the same
number of inputs.

### A smaller network

Reducing `order` to 500 brings `CE` down to 200. The threshold rate per train rises fivefold,
so the total external rate stays at 20 kHz. With fewer recurrent inputs, inhibition
offsets less of the external drive.

Brunel's mean-field equations (20 and 21) predict a mean rate of 53.1 Hz for the smaller
network. We can check the prediction without recording spike times, using the three-argument
form of `network` to add both populations.

```jldoctest
using Statistics, Unitful
order = 500
m = LIF(; τ = 20.0u"ms", EL = 0.0u"mV", Vθ = 20.0u"mV", Vr = 0.0u"mV", R = 1.0u"GΩ", tref = 2.0u"ms")
nb = network(m, 4 * order, order; tspan = (0.0u"s", 1.0u"s"))
drive!(nb, PoissonDrive(; rate = 20.0u"kHz", weight = 0.1u"mV", seed = 4))
links = (; delay = 1.5u"ms", allow_self = true, allow_repeats = true)
project!(nb, :E, DeltaSynapse(); links..., indegree = 200, weight = 0.1u"mV", seed = 1)
project!(nb, :I, DeltaSynapse(); links..., indegree = 50, weight = -0.5u"mV", seed = 2)
s = with_units(solve(build(nb), FixedStep(0.1u"ms")))
isapprox(mean(firing_rate(s)), 53.1u"Hz"; rtol = 0.02)

# output
true
```

## 9. Plot the excitatory spikes

[`raster`](@ref) gives the time and neuron index of each recorded spike (a). For the histogram
(b), [`mua`](@ref) counts spikes from the same 50 excitatory neurons in 5 ms bins. Divide by
the number of neurons and the bin width to get the mean firing rate per neuron.

Makie also understands units. We fix the unit of each axis, and quantities in any other unit of the
same kind are converted to it.

```@example brunel
t, ids = raster(sol; name = :exc)
bin = 5.0u"ms"
counts = mua(sol; name = :exc, bin)
rate = counts ./ (nrec * bin)

axis_unit(unit) = Makie.UnitfulConversion(unit; units_in_label = false)
time_axis = (xlabel = "Time (ms)", dim1_conversion = axis_unit(u"ms"), xticklabelpad = 11)
rate_axis = (ylabel = "Rate (Hz)", dim2_conversion = axis_unit(u"Hz"))

fig = Figure(size = (800, 460))
ax1 = Axis(fig[1, 1]; time_axis..., ylabel = "Excitatory neuron", yticks = [1, 10, 20, 30, 40, 50])
scatter!(ax1, t, ids; color = Fathom.baikal, markersize = 4, rasterize = 2)
ylims!(ax1, 0, nrec + 1)
hidexdecorations!(ax1)
ax2 = Axis(fig[2, 1]; time_axis..., rate_axis..., xticks = 0:200:1000)
barplot!(ax2, bin/2:bin:T, rate; gap = 0, color = Fathom.baikal,
         strokecolor = Fathom.chernoe, strokewidth = 0.4)
ylims!(ax2, 0u"Hz", 1.05 * maximum(rate))
xlims!.((ax1, ax2), zero(T), T)
rowsize!(fig.layout, 1, Auto(3.5))
addlabels!(fig)
fig
```

The first peak in the histogram coincides with a nearly vertical band of spikes in the raster.
The neurons all start at rest, but their firing times spread out after the first volley.

## 10. Reproduce the four states of Figure 8

Following the Brian2 example, raise the reset voltage to 10 mV, vary `g` and `η`, and connect each
pair of neurons with probability `p`, which gives the same numbers of inputs on average.
The seeds keep the connections fixed across the four runs; other seeds move the peaks and change
their heights. Each raster shows the first
50 excitatory neurons, while the rate now includes all 12,500 neurons. [`Aggregate`](@ref)
sums their spikes at each step, giving one count per 0.1 ms bin.

```julia
function state!(fig, row, col, g, η, xticks, yticks)
    window = extrema(xticks) .* u"ms"
    prob = brunel(g, η; Vr = 10.0u"mV", T = last(window), E = (; p), I = (; p))
    monitors = (exc = Spikes(of = 1:nrec), total = Aggregate(Spikes(), sum))
    sol = with_units(solve(prob, FixedStep(dt); record = monitors))
    t, ids = raster(sol; name = :exc)
    rate = mua(sol; name = :total) ./ (N * dt)

    ax = Axis(fig[row, col]; time_axis..., title = "g = $g, η = $η",
              ylabel = "Excitatory neuron", yticks = [])
    scatter!(ax, t, ids; color = Fathom.baikal, marker = :vline, markersize = 10)
    ylims!(ax, 0, nrec + 1)
    hidexdecorations!(ax)
    ar = Axis(fig[row + 1, col]; time_axis..., rate_axis..., xticks, yticks, yticklabelsize = 12)
    lines!(ar, dt:dt:last(window), rate; color = Fathom.ianthina, linewidth = 1.3)
    ylims!(ar, (extrema(yticks) .* u"Hz")...)
    xlims!.((ax, ar), window...)
    rowsize!(fig.layout, row, Auto(4))
    rowgap!(fig.layout, row, 0)
end

states = Figure(size = (960, 1100))
state!(states, 1, 1, 3,   2,   500:20:600,   0:1000:6000)
state!(states, 1, 2, 6,   4,   1000:50:1200, 0:100:400)
state!(states, 3, 1, 5,   2,   1000:50:1200, 0:50:200)
state!(states, 3, 2, 4.5, 0.9, 1000:50:1200, 0:50:250)
panels = [states[1, 1], states[1, 2], states[3, 1], states[3, 2]]
addlabels!(panels, states, ["A", "B", "C", "D"])
save("brunel-states.png", states; px_per_unit = 2)
```

![Spike rasters and population rates for the four states of Brunel's Figure 8](../assets/brunel-states.png)

The figure was generated with the code above and is not redrawn when the documentation is built.

- **A. Synchronous regular.** Two groups alternate, producing a peak every 1.5 ms. A peak
  of 5,000 Hz means that half the neurons fired in one 0.1 ms bin.
- **B. Synchronous irregular, fast oscillations.** Each neuron skips cycles of the population
  rhythm at random, leaving irregular intervals between spikes.
- **C. Asynchronous irregular.** The neurons fire irregularly and the population rate fluctuates
  without a sustained rhythm.
- **D. Synchronous irregular, slow oscillations.** The neurons fire rarely, in volleys separated
  by long intervals of near silence.

## Next steps

- [Units](../guide/units.md) lists the units that Dewdrop uses for plain numbers.
- [Building networks](../guide/networks.md) covers named populations and projections.
- [Recording and outputs](../guide/recording.md) describes the spike and aggregate monitors.
- Try changing the [synaptic delay](../guide/connectivity.md) in panel B. How does the spacing
  between peaks change?
