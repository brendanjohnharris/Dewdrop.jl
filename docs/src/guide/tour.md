```@meta
CurrentModule = Dewdrop
```

# A full tour

This page walks through the majority of Dewdrop in one narrative: build a network, simulate and record
it, sweep parameters as a batched ensemble, and train a connected network by gradient descent. Every
figure below is generated live by the code shown (run during the docs build), using
[CairoMakie](https://docs.makie.org) with the [Fathom](https://github.com/brendanjohnharris/Fathom.jl)
theme:

```@setup tour
using Dewdrop
```

```@example tour
using Dewdrop, ForwardDiff, Statistics
using CairoMakie, Fathom
set_theme!(fathom())
nothing # hide
```

## 1. Build a network

The builder assembles a network from named subpopulations and typed projections. Here is a
balanced excitatory/inhibitory network with conductance-based ([`ConductanceSynapse`](@ref), COBA)
synapses, wired with random [`fixed_prob`](@ref) connectivity and sustained by an external
[`PoissonDrive`](@ref). The four projections give the classic Vogels-Abbott recurrent structure.

```@example tour
NE, NI = 320, 80
E = LIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 5.0)

nb = network(; tspan = (0.0, 600.0))
population!(nb, :E, E, NE; input = 0.0)
population!(nb, :I, E, NI; input = 0.0)
project!(nb, :E => :E, ConductanceSynapse(; τ = 5.0,  Erev = 0.0);   p = 0.02, weight = 0.9, delay = 1.0, seed = 0x01)
project!(nb, :E => :I, ConductanceSynapse(; τ = 5.0,  Erev = 0.0);   p = 0.02, weight = 0.9, delay = 1.0, seed = 0x02)
project!(nb, :I => :E, ConductanceSynapse(; τ = 10.0, Erev = -80.0); p = 0.02, weight = 6.7, delay = 1.0, seed = 0x03)
project!(nb, :I => :I, ConductanceSynapse(; τ = 10.0, Erev = -80.0); p = 0.02, weight = 6.7, delay = 1.0, seed = 0x04)
drive!(nb, :all, PoissonDrive(; rate = 6.0, weight = 0.1, seed = 0x07))

prob = build(nb)
nothing # hide
```

`build` returns a [`DewdropNetwork`](@ref). The named subpopulations `:E` and `:I` become contiguous
ranges the solution can address symbolically (`sol[:E]`, `firing_rate(sol, :E)`); see
[building networks](networks.md).

## 2. Simulate and record

[`solve`](@ref) runs the whole window. Ask for a [`Spikes`](@ref) monitor to record the raster, then
[`raster`](@ref) unpacks the events and [`firing_rate`](@ref) gives the per-neuron rate.

```@example tour
sol = solve(prob, FixedStep(0.1); record = (spikes = Spikes(),))
t, ids  = raster(sol)                        # spike times (ms) and neuron ids
rate_hz = 1000 * mean(firing_rate(sol))      # population mean rate in Hz (dt in ms)
round(rate_hz; digits = 1)
```

The network settles into an asynchronous-irregular state at ≈ 60 Hz. Plotting the raster (excitatory
neurons in blue, inhibitory in red) over the population rate:

```@setup tour
# population rate over time (5 ms bins)
edges = 0:5.0:600.0
counts = zeros(length(edges) - 1)
for tk in t
    b = clamp(searchsortedlast(edges, tk), 1, length(counts))
    counts[b] += 1
end
poprate = counts ./ ((NE + NI) * step(edges) / 1000)   # Hz per neuron
bincentres = (edges[1:(end - 1)] .+ edges[2:end]) ./ 2
```

```@example tour
fig = TwoPanel()
ax1 = Axis(fig[1, 1]; ylabel = "Neuron", title = "Asynchronous-irregular COBA network")
isE = ids .<= NE
scatter!(ax1, t[isE] ./ 1000,   ids[isE];   color = Fathom.baikal,  markersize = 2)   # E blue
scatter!(ax1, t[.!isE] ./ 1000, ids[.!isE]; color = Fathom.bermejo, markersize = 2)   # I red
hidexdecorations!(ax1; grid = false)
ax2 = Axis(fig[2, 1]; xlabel = "Time (s)", ylabel = "Population rate (Hz)")
lines!(ax2, bincentres ./ 1000, poprate; color = Fathom.ianthina)
rowsize!(fig.layout, 1, Relative(0.66))
addlabels!(fig)
fig
```

## 3. Batching: parameter sweeps

An **ensemble** co-executes `B` network instances over one shared connectome in a single fused solve,
`O(edges)` in memory. Pass `syn_overrides` (or `model_overrides`) to vary a parameter per member:
**physical parameters go in directly** and Dewdrop derives the per-member coefficients, so any synapse
or neuron parameter can be swept with no boilerplate. Here we sweep the excitatory synaptic time
constant `τ` across twelve members of a smaller single-population network:

```@setup tour
# a smaller single-population base network for the sweep
base = build(let nb = network(; tspan = (0.0, 400.0))
    population!(nb, :E, E, 200; input = 0.0)
    project!(nb, :E => :E, ConductanceSynapse(; τ = 2.0, Erev = 0.0); p = 0.05, weight = 1.2, delay = 1.0, seed = 0x11)
    drive!(nb, :all, PoissonDrive(; rate = 12.0, weight = 0.12, seed = 0x17))
    nb
end)
```

```@example tour
τ_sweep = collect(range(2.0, 12.0, length = 12))
B = length(τ_sweep)

bs = solve(base, FixedStep(0.1); batch = B, syn_overrides = Dict(1 => (; τ = τ_sweep)))
sweep_rate = [1000 * mean(bs.spike_count[:, m]) / (bs.nsteps * bs.dt) for m in 1:B]

fig = OnePanel()
ax = Axis(fig[1, 1]; xlabel = "Excitatory synaptic τ (ms)", ylabel = "Population rate (Hz)")
scatterlines!(ax, τ_sweep, sweep_rate; color = Fathom.qinghai, markersize = 10)
fig
```

The whole sweep is one launch: slower excitatory synapses integrate more input, so the rate rises with
`τ`. For distinct-topology sweeps and the `batch(base; param = values)` front-end, see
[batching & ensembles](batching.md).

## 4. Training a connected network

[`Differentiable`](@ref) uses the model's own spikes. It takes their derivatives from a logistic curve
centered at [`threshold_voltage`](@ref). [Custom models](neuron-macro.md#Training-a-custom-model) declared
with [`@neuron`](@ref) supply this method for direct comparisons such as `V ≥ Vθ`.
Each synapse transmits `weight * spike`, so even when a presynaptic neuron
falls just short of threshold, its voltage can affect the gradient. The refractory timer counts whole
steps and has no derivative. Use `spike_count` or `Aggregate(Spikes(), sum)` for a loss that depends on
spikes. Individual spike rasters store only the events.

The voltage resets exactly to `Vr`, with the derivative of `v - s * (v - Vr)` for spike `s`.
Including the spike derivative gave weight gradients closer to finite differences of population
counts in a test of 1,024 feedforward pairs over 100 steps (199.5 versus 180, compared with 2,493
when the reset ignored the spike derivative).

Here we fit a shared weight in a recurrent network of 40 neurons. Build the network inside the loss
at the number type of `w` so that ForwardDiff can carry derivatives through the state and the delays.
The steepness `β` affects the gradient alone. We use a shallow curve because gradients can grow very
large over many recurrent steps.

```@example tour
function training_net(w::T) where {T}
    m = LIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(0), R = T(1), tref = T(0))
    conn = fixed_prob(CPU(), 40, 40, 0.3; weight = w, delay = steps(1), seed = 1, allow_self = false)
    return DewdropNetwork(m, 40; input = T(22), tspan = (0.0, 250.0),
                          projection = Projection(DeltaSynapse(), conn))
end

function netrate(w, backend = Differentiable(; β = 0.3))
    s = solve(training_net(w), FixedStep(0.1); backend)
    return 1000 * mean(firing_rate(s))     # Hz
end

target = 28.0
w, η = 0.25, 3.0e-5
hist, whist = [netrate(w)], [w]
for _ in 1:30
    g = ForwardDiff.derivative(ww -> (netrate(ww) - target)^2, w)
    global w = w - η * g
    push!(hist, netrate(w))
    push!(whist, w)
end
netrate(w, Dewdrop.Serial())
```

```@example tour
fig = OnePanel()
ax = Axis(fig[1, 1]; xlabel = "Gradient descent step", ylabel = "Population rate (Hz)")
lines!(ax, 0:(length(hist) - 1), hist; color = Fathom.seohae, label = "rate")
hlines!(ax, [target]; color = Fathom.chernoe, linestyle = :dash, label = "target")
axislegend(ax; position = :rb)
fig
```

The rate rises from 20 Hz to 28 Hz as the weight increases from 0.25 to about 0.59.
The flat stretches are expected. The weight can change for several updates before the network
adds a spike. At updates 0, 12 and 25, the rasters from `Serial` contain 200, 240 and 280 spikes.

```@example tour
function netraster(w)
    return raster(solve(training_net(w), FixedStep(0.1); backend = Dewdrop.Serial(), record = (spikes = Spikes(),)))
end

picks = [argmin(abs.(whist .- w)) for w in range(whist[1], whist[end]; length = 3)]   # steps spanning the weight's rise
fig = Figure(size = (900, 280))
for (k, s) in enumerate(picks)
    local t, id = netraster(whist[s])
    local ax = Axis(fig[1, k]; xlabel = "Time (ms)", ylabel = k == 1 ? "Neuron" : "",
              title = "step $(s - 1),  w = $(round(whist[s]; digits = 2))")
    scatter!(ax, t, id; color = Fathom.baikal, markersize = 5)
    xlims!(ax, 0, 250)
    k > 1 && hideydecorations!(ax; grid = false)
end
addlabels!(fig)
fig
```

Finite differences of a single run cannot check a surrogate gradient because the number of spikes
changes in jumps. For a numerical check, use `Differentiable(; β = 0.3, smooth = true)` for both
the derivative and the finite differences. This mode uses fractional spikes and a partial reset.
Set `tref = 0` for this check because a fractional spike starts the refractory timer too.

### One threshold per neuron

Two excitatory `AdaptLIF` neurons drive an inhibitory `LIF` neuron that feeds back to both.
We want them to fire six, six and seven times in 100 ms. Give every group the number type
of the thresholds, including the base model of [`Heterogeneous`](@ref). Its array spans the
whole network, so the excitatory group reads `θ[1]` and `θ[2]`. The inhibitory neuron uses `θ[3]`.

```@example tour
function ei_counts(θ, backend = Differentiable(; β = 0.3))
    T = eltype(θ)
    base = AdaptLIF(; τ = 10, EL = 0, Vθ = T(20), Vr = 0, R = 1, tref = 0, a = 0, b = 1, τw = 30)
    exc = Heterogeneous(base; Vθ = θ)
    inh = LIF(; τ = 8, EL = 0, Vθ = θ[3], Vr = 0, R = 1, tref = 0)
    cells = MultiModel((exc, inh), (2, 1))
    edges = [(1, 3, T(1), 0.5), (2, 3, T(1), 0.5), (3, 1, T(-1), 0.5), (3, 2, T(-1), 0.5)]   # 0.5 ms, one step
    conn = SparseCSR(CPU(), edges; npre = 3, npost = 3)
    net = DewdropNetwork(cells, 3; input = [24, 26, 22], tspan = (0, 100),
                         projection = Projection(DeltaSynapse(), conn))
    return solve(net, FixedStep(0.5); backend).spike_count
end

ei_loss(θ) = sum(abs2, ei_counts(θ) - [6, 6, 7])
θ = fill(20.0, 3)
losses = [ei_loss(θ)]
for _ in 1:2
    θ .-= 0.5 .* ForwardDiff.gradient(ei_loss, θ)
    push!(losses, ei_loss(θ))
end
losses, ei_counts(θ, Fused())
```

The loss falls from 9 to 1 to 0. The ordinary run gives `[6, 6, 7]`.
For many parameters, use Enzyme in reverse mode as below, with tuples for `MultiModel`,
wiring built outside the loss and a local `copy` of any fixed weight array inside it.

### One weight per connection

Enzyme computes the gradient for all 479 weights in one reverse pass. Reuse the wiring and call
`solve` inside the loss so the delay buffer carries derivatives. With Julia 1.13.1 and Enzyme
0.13.236, `project!`, `build` and the `SparseCSR` constructor that takes an edge list can fail
during differentiation. For a builder network with one projection, set `net = build(nb)` and
`wiring = only(net.projections).conn` outside the loss. Pass `advise = false` to `solve` to avoid
an LLVM debug location error in the advisor.

```julia
using Dewdrop, Enzyme, ForwardDiff

const wiring = fixed_prob(CPU(), 40, 40, 0.3; weight = 0.25, delay = steps(1),
                          seed = 1, allow_self = false)

function rate(w, backend = Differentiable(; β = 0.3))
    T = eltype(w)
    m = LIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(0), R = T(1), tref = T(0))
    c = wiring
    conn = SparseCSR(c.rowptr, c.post, w, c.delay, c.src, c.maxdeg, c.npre, c.npost)
    net = DewdropNetwork(m, 40; input = T(22), tspan = (0, 250),
                         projection = Projection(DeltaSynapse(), conn))
    sol = solve(net, FixedStep(0.1); backend, advise = false)
    return 1000 * sum(sol.spike_count) / (40 * Dewdrop.duration(sol))
end
loss(w) = (rate(w) - 28)^2
grad(w) = only(Enzyme.gradient(Enzyme.Reverse, loss, w))

w = copy(wiring.weight)
@assert grad(w) ≈ ForwardDiff.gradient(loss, w)
for _ in 1:5
    w .-= 0.075 .* grad(w)
end
@show rate(w, Serial())
```

Five updates raised the `Serial` rate from 20 to 28 Hz. On one CPU thread, a `Serial` run took
3.0 ms and a gradient for all 479 weights took 80 ms with Enzyme or 1.58 s with ForwardDiff
(medians of 11 calls after compilation).

## Where to go next

- [Building networks](networks.md): the builder, named subpopulations, and spatial layouts.
- [Neuron & synapse models](models.md): the model zoo, [`Heterogeneous`](@ref) parameters, and [`@neuron`](@ref).
- [Batching & ensembles](batching.md): parameter sweeps, distinct-topology batches, and analysis.
- [Recording & outputs](recording.md): monitors, on-device reducers, and labelled outputs.
- [Running on the GPU](gpu.md): flip `arch = GPU()` and run the same code on the device.
