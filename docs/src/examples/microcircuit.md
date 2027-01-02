```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# A cortical microcircuit

Can the wiring of a cortical column explain why its layers and cell types fire at different
rates? We simulate the microcircuit of
[Potjans and Diesmann (2014)](https://doi.org/10.1093/cercor/bhs358), following the
[INM-6 reference implementation](https://github.com/INM-6/microcircuit-PD14-model)
in [PyNEST](https://microcircuit-pd14-model.readthedocs.io/en/latest/pynest_implementation.html).

We give all eight populations the same neuron model, draw connections from a table of
probabilities, and plot the spikes and firing rates in each layer.

```@example microcircuit
using Dewdrop, Random, Statistics, CairoMakie, Fathom
set_theme!(fathom())
nothing # hide
```

## 1. Network size and simulation time

The full network has 77,169 neurons under 1 mm² of cortical surface. Each layer has an
excitatory (E) and an inhibitory (I) population, with layers 2 and 3 treated as one (L2/3).
At full size, `Nfull` gives the number of neurons in each population and `Kext` the
number of external inputs per neuron. To run on the [`CPU`](@ref), we set `scale` to
0.1 for both the number of neurons and the number of inputs per neuron.

```@example microcircuit
pops = [:L23E, :L23I, :L4E, :L4I, :L5E, :L5I, :L6E, :L6I]
Nfull = [20683, 5834, 21915, 5479, 4850, 1065, 14395, 2948]
Kext = [1600, 1500, 2100, 1900, 2000, 1900, 2900, 2100]
νext = 8.0                         # Hz per external input
dt = 0.1                           # ms per step
warmup, T = 300.0, 1000.0          # ms to discard and ms to analyze

scale = 0.1
sizes(scale) = round.(Int, scale .* Nfull)
sum(sizes(scale))
```

## 2. The eight populations

The membrane time constant `τ` (ms) and capacitance `C` (pF) of a leaky integrate-and-fire
neuron ([`LIF`](@ref)) give the resistance `R = τ/C` (GΩ). At threshold (`Vθ` = −50 mV)
the neuron fires and holds the reset voltage `Vr` for a refractory period `tref` of 2 ms.
Both `Vr` and the resting potential `EL` are −65 mV.

Each spike through a [`CurrentSynapse`](@ref) adds a current that decays exponentially
with time constant `τs` (ms). We use [`convertfloat`](@ref) for single precision.

```@example microcircuit
τ, C, τs = 10.0, 250.0, 0.5        # ms, pF, ms
R = τ / C
m = LIF(; τ, EL = -65.0, Vθ = -50.0, Vr = -65.0, R, tref = 2.0)
cell = convertfloat(Float32, m)
syn = CurrentSynapse(; τ = Float32(τs))
nothing # hide
```

Start a builder with [`network`](@ref) and add `n[i]` neurons to population `i` with
[`population!`](@ref). In the same order, draw the starting voltages `v0` from normal
distributions with means `μ` and standard deviations `σ` (mV). Step 3 gives the constant
current `dc` (pA) for each population.

```@example microcircuit
function populations(n, dc; arch)
    nb = network(; arch, tspan = (0.0, warmup + T))
    μ = [-68.28, -63.16, -63.33, -63.45, -63.11, -61.66, -66.72, -61.43]
    σ = [5.36, 4.57, 4.74, 4.94, 4.94, 4.55, 5.46, 4.48]
    rng = Xoshiro(2)
    v0 = Float32[]
    for i in eachindex(n)
        population!(nb, pops[i], cell, n[i]; input = dc[i])
        append!(v0, μ[i] .+ σ[i] .* randn(rng, n[i]))
    end
    return nb, v0
end
nothing # hide
```

We use the Poisson option for external input, since only layer 6 sustains firing at
this size with the PyNEST default of constant current. Independent Poisson rates add,
so we give [`InhomogeneousPoisson`](@ref) the combined rate in spikes per ms for each
neuron `i`. The rate is zero until time `t` reaches the external delay of 1.5 ms.

```@example microcircuit
function background(n, scale, weight)
    inputs = round.(Int, scale .* Kext)
    rates = Float32[νext * inputs[i] / 1000 for i in eachindex(n) for _ in 1:n[i]]
    rate(i, t) = t < 1.5f0 ? 0f0 : rates[i]
    return InhomogeneousPoisson(rate; weight = Float32(weight), seed = 5)
end
nothing # hide
```

## 3. Connections

### From voltage to current

At full size, one external spike raises the voltage of a resting neuron by 0.15 mV
at the peak. The [response to an exponential current](synapses.md#4.-Four-synaptic-currents)
peaks `tpeak` ms after arrival, when the leak balances the remaining current.
The voltage above rest is then ``R J \exp(-t_{\mathrm{peak}}/\tau_s)``, so the
initial current `J` must be 87.8 pA.

```@example microcircuit
tpeak = log(τ/τs) / (1/τs - 1/τ)
J = 0.15 * exp(tpeak/τs) / R
round(J; digits = 1)
```

Dewdrop [holds the current constant within a step](../guide/models.md#Accuracy-of-the-time-step),
so with just five steps per synaptic time constant each spike delivers 1.1033 times
the intended charge. We divide both recurrent and external weights by this factor.

```@example microcircuit
charge_factor = (dt / τs) / (1 - exp(-dt / τs))
round(charge_factor; digits = 4)
```

Check the peak to within 2% by sending a single spike through the synapse.
[`drive!`](@ref) passes the weight from a [`FunctionalKick`](@ref) to the synapse in
the first step. We [`build`](@ref) the network and [`solve`](@ref) it with a
[`FixedStep`](@ref) of 0.1 ms, recording the voltage with [`Trace`](@ref).

```jldoctest
julia> let dt = 0.1, τ = 10.0, τs = 0.5
           R = τ / 250
           tpeak = log(τ/τs) / (1/τs - 1/τ)
           J = 0.15 * exp(tpeak/τs) / R
           w = J * (1 - exp(-dt/τs)) / (dt/τs)
           m = LIF(; τ, EL = -65.0, Vθ = -50.0, Vr = -65.0, R, tref = 2.0)
           nb = network(; tspan = (0.0, 5.0))
           population!(nb, :cell, m, 1)
           spike = FunctionalKick(t -> iszero(t) ? w : 0.0)
           drive!(nb, :cell, CurrentSynapse(; τ = τs), spike)
           sol = solve(build(nb), FixedStep(dt); record = (V = Trace(:V),))
           isapprox(maximum(sol.record.V.data) - m.EL, 0.15; rtol = 0.02)
       end
true
```

### Number of synapses

Entry `P[i, j]` is the probability of at least one connection from a given neuron in
population `j` (column) to a given neuron in population `i` (row).

```@example microcircuit
P = [0.1009 0.1689 0.0437 0.0818 0.0323 0.0000 0.0076 0.0000
     0.1346 0.1371 0.0316 0.0515 0.0755 0.0000 0.0042 0.0000
     0.0077 0.0059 0.0497 0.1350 0.0067 0.0003 0.0453 0.0000
     0.0691 0.0029 0.0794 0.1597 0.0033 0.0000 0.1057 0.0000
     0.1004 0.0622 0.0505 0.0057 0.0831 0.3726 0.0204 0.0000
     0.0548 0.0269 0.0257 0.0022 0.0600 0.3158 0.0086 0.0000
     0.0156 0.0066 0.0211 0.0166 0.0572 0.0197 0.0396 0.2252
     0.0364 0.0010 0.0034 0.0005 0.0277 0.0080 0.0658 0.1443]
nothing # hide
```

We draw pairs with replacement, allowing repeated connections and self-connections.
With `M` possible pairs, the probability that `S` draws miss a given pair is
``(1 - 1/M)^S = 1 - P``.
Solve for `S` at full size, then multiply by `scale` twice, once for the number of targets
and once for the number of inputs per target.

```@example microcircuit
M = Nfull * Nfull'
S = log.(1 .- P) ./ log.((M .- 1) ./ M)
counts(scale) = round.(Int, S .* scale^2)
sum(counts(scale))
```

### Synaptic weights and mean input

The matrix `W` holds the mean weights (pA) at full size. An inhibitory connection has
mean weight `-4J`, four times the usual excitatory weight with the opposite sign.
The projection from L4E to L2/3E has twice the usual excitatory weight.

Dividing each row of `S` by the number of targets gives the mean number of inputs per
neuron `K`. To estimate the mean current `Imean` (pA), use the firing rates `ν` (Hz)
that INM-6 supplies for the full network. Each spike contributes its weight times
`τs` to the integrated current, so we convert `τs` to seconds.

```@example microcircuit
W = [isodd(j) ? J : -4J for i in 1:8, j in 1:8]
W[1, 3] = 2J
ν = [0.903, 2.965, 4.414, 5.876, 7.569, 8.633, 1.105, 7.829]
K = S ./ Nfull
Imean = (τs / 1000) .* ((K .* W) * ν + J * νext * Kext)
nothing # hide
```

With fewer independent inputs, increasing the weights by `1 / sqrt(scale)` preserves
the variance of the input current at the same firing rates. The mean falls to
`sqrt(scale)` times its original value, so we supply the missing current as `dc`.

### Weights and delays of individual synapses

We draw weights and delays from normal distributions, with standard deviations of
10% of the mean weight magnitude and 50% of the mean delay `d` (1.5 ms for excitation
and 0.75 ms for inhibition). Redraw a weight if it changes sign and a delay if it
would round to less than one step.

```@example microcircuit
function draw(rng, μ, σ, lower)
    while true
        x = μ + σ * randn(rng)
        x ≥ lower && return x
    end
end
nothing # hide
```

None of the built-in [connection rules](../guide/networks.md#Projections) draws a given number of pairs
with replacement, so we [define one](../guide/networks.md#A-custom-connection-rule). A
[`SparseCSR`](@ref) takes a list of `(source, target, weight, delay)` tuples, with weights in pA and
delays in ms. The rule draws the two neurons from the ranges of their populations, then a weight and a delay around
the means that it is given.

```@example microcircuit
struct FixedTotal <: Dewdrop.AbstractConnectionRule
    count::Int
end

function Dewdrop.connectome(rule::FixedTotal, neurons; weight::Real, delay::Real, seed, index_type)
    rule.count ≥ 0 || throw(ArgumentError("FixedTotal needs a count of 0 or more"))
    (; sources, targets, npre, npost) = neurons
    rng = Xoshiro(seed)
    edges = map(1:rule.count) do _
        source, target = rand(rng, sources), rand(rng, targets)
        w = Float32(weight * draw(rng, 1.0, 0.1, 0.0))
        d = Float32(draw(rng, delay, delay / 2, dt / 2))
        return (source, target, w, d)
    end
    return SparseCSR(CPU(), edges; npre, npost, index_type)
end
refuses(E, count; weight = 1.0) = try Dewdrop.connectome(FixedTotal(count), (; sources = 1:1, targets = 2:2, npre = 2, npost = 2); weight, delay = 1.5, seed = 1, index_type = Int); false catch e; e isa E end # hide
@assert refuses(ArgumentError, -1) && refuses(TypeError, 1; weight = pre -> 1.0) && !refuses(Any, 0) # hide
nothing # hide
```

Connect each pair of populations with [`project!`](@ref). All recurrent connections use the same synapse model, so
they [share one synaptic current](../guide/networks.md#Many-projections). The external drive has one of its own.

```@example microcircuit
function microcircuit(scale; arch)
    n = sizes(scale)
    dc = (1 - sqrt(scale)) .* Imean
    nb, v0 = populations(n, dc; arch)
    factor = sqrt(scale) * charge_factor
    drive!(nb, :all, syn, background(n, scale, J / factor))
    count = counts(scale)
    for i in 1:8, j in 1:8
        project!(nb, pops[j] => pops[i], syn, FixedTotal(count[i, j]); seed = 8i + j, index_type = Int32,
                 weight = W[i, j] / factor, delay = isodd(j) ? 1.5 : 0.75)
    end
    return build(nb), v0
end

prob, v0 = microcircuit(scale; arch = CPU())
@assert count(s -> s isa Dewdrop.SharedSyn ? s.lead !== nothing : true, init(prob, FixedStep(dt); v0).syns) == 2 # hide
nothing # hide
```

## 4. Simulation

Run the network for 1,300 ms, allowing 300 ms for the effect of the initial voltages to
subside. [`Spikes`](@ref) records spikes from a sample of 4,000 evenly spaced neurons,
while [`SpikeRate`](@ref) measures the rate of every neuron over the last 1,000 ms.
The `transient` argument counts steps, so we divide the time to discard by `dt`.

```@example microcircuit
function simulate(prob, v0)
    N = length(v0)
    sample = round.(Int, range(1, N; length = min(4000, N)))
    transient = round(Int, warmup / dt)
    record = (spikes = Spikes(; of = sample), rate = SpikeRate(; transient))
    return solve(prob, FixedStep(dt); v0, record)
end

sol = simulate(prob, v0)
nothing # hide
```

## 5. Spikes by layer

Plot the spikes from 600 to 800 ms. [`raster`](@ref) gives the time (ms) and neuron
index of each spike. We look up the population of each neuron using the last index
of each population in `sol.subpops`.

```@example microcircuit
function layerplot!(panel, sol)
    t, ids = raster(sol)
    ends = [last(sol.subpops[p]) for p in pops]
    centers = [(first(sol.subpops[pops[i]]) + ends[i + 1]) / 2 for i in 1:2:7]
    ax = Axis(panel; xlabel = "Time (ms)", ylabel = "Cortical layer",
              xticks = 600:25:800, yticks = (centers, ["L2/3", "L4", "L5", "L6"]),
              yreversed = true)
    group = searchsortedfirst.(Ref(ends), ids)
    for kind in (isodd, iseven)
        keep = (600 .≤ t .≤ 800) .& kind.(group)
        scatter!(ax, t[keep], ids[keep]; markersize = 3, rasterize = 2)
    end
    return ax
end

fig = OnePanel()
layerplot!(fig[1, 1], sol)
fig
```

Each dot marks one spike. In each layer the excitatory neurons (odd populations) lie
above the inhibitory neurons (even populations). The excitatory band is dense in
layers 4 and 5 and sparse in layers 2/3 and 6.

## 6. Firing rates by population

The population names work with [`firing_rate`](@ref), but `firing_rate(sol, :L4E)`
includes the first 300 ms. For the last second, take the rates from `SpikeRate` and
multiply by 1,000 to convert spikes per ms to Hz. The mean includes silent neurons.

```@example microcircuit
labels = [replace(string(p), "23" => "2/3") for p in pops]

function rates(sol)
    return [1000 .* sol.record.rate.data[sol.subpops[p], 1] for p in pops]
end

r = rates(sol)
for (label, values) in zip(labels, r)
    println("$label  $(round(mean(values); digits = 2)) Hz")
end
```

Each box spans the middle half of the single-neuron rates, with a vertical line at the
median and a diamond at the mean. Plus signs mark outliers.

```@example microcircuit
function rateplot!(panel, r)
    ax = Axis(panel; xlabel = "Firing rate (Hz)", ylabel = "Population",
              yticks = (1:8, labels), yreversed = true)
    for group in (1:2:7, 2:2:8)
        y = [i for i in group for _ in r[i]]
        boxplot!(ax, y, vcat(r[group]...); orientation = :horizontal, width = 0.7,
                 whiskerwidth = 0.5, marker = :+, markersize = 7)
    end
    scatter!(ax, mean.(r), 1:8; marker = :diamond, markersize = 9, color = Cycled(3))
    return ax
end

fig = OnePanel()
rateplot!(fig[1, 1], r)
fig
```

Excitatory neurons fire less often on average than inhibitory neurons in each layer.
L2/3E and L6E fire least, with at least half the neurons in each population silent
for the entire second.

## 7. The full network on a GPU

Set `scale` to 1 to restore all 77,169 neurons and about 299 million recurrent synapses.
With [`GPU`](@ref), `build` copies the connections to the device. The raster (a)
again samples 4,000 neurons, and the rate distributions (b) include every neuron.
The run needs about 13 GB of memory on the host and 11 GB on the GPU.

```julia
using CUDA

full, initial = microcircuit(1.0; arch = GPU())
solution = simulate(full, initial)

fig = TwoPanel()
layerplot!(fig[1, 1], solution)
rateplot!(fig[1, 2], rates(solution))
addlabels!(fig)
save("microcircuit-full.png", fig; px_per_unit = 2)
```

![Spikes and firing rates in the full microcircuit](../assets/microcircuit-full.png)

The figure was generated with the code above and is not redrawn when the documentation is built.

## Next steps

- [Building networks](../guide/networks.md) shows how to address populations by name.
- [Inputs through a synapse](../guide/inputs.md#Inputs-through-a-synapse) covers external spikes.
- [Running on the GPU](../guide/gpu.md) covers single precision and memory use.
- Set `W[1, 3] = J` and recalculate `Imean`. How does the firing rate of L2/3E change?
