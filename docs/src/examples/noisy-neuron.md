```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# A neuron driven by noise

How does noise affect the rate and regularity of firing? We simulate a leaky integrate-and-fire
neuron following [section 8.3, Fig. 8.7](https://neuronaldynamics.epfl.ch/online/Ch8.S3.html)
and [section 8.4.3, Fig. 8.11](https://neuronaldynamics.epfl.ch/online/Ch8.S4.html#SS3) of
*Neuronal Dynamics* by Gerstner, Kistler, Naud, and Paninski (2014).

We use [`PoissonDrive`](@ref) to add excitatory and inhibitory spikes to a constant current,
then [`WhiteNoise`](@ref) to study the limit of many small voltage jumps.

```@example noisy
using Dewdrop, Statistics
using CairoMakie, Fathom
set_theme!(fathom())
nothing # hide
```

## 1. Firing without noise

We measure voltage in units of the firing threshold. The [`LIF`](@ref) neuron starts at rest
(0), fires at 1, and resets to 0 with no refractory period. The membrane time constant is
``\tau = 10\,\mathrm{ms}``.

Without a threshold, a constant current ``I`` would bring the voltage to ``u_\infty = R I``,
where ``R`` is the membrane resistance. We read ``R I_a = 1.4`` and ``R I_b = 0.8`` from the
dashed curves in Fig. 8.7. With `R = 1.0` we can pass these values directly to
[`DewdropNetwork`](@ref).

For each current, [`solve`](@ref) runs the neuron for 200 ms with a [`FixedStep`](@ref) of
0.05 ms. [`Trace`](@ref) records the voltage and [`Spikes`](@ref) records the spikes.

```@example noisy
τ = 10.0
m = LIF(; τ, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1.0, tref = 0.0)
currents = (1.4, 0.8)
dt = 0.05

function trial(I; stimuli = (), T = 200.0, record = (V = Trace(:V), spikes = Spikes()))
    prob = DewdropNetwork(m, 1; input = I, tspan = (0.0, T), stimuli)
    solve(prob, FixedStep(dt); record)
end

quiet = trial.(currents)
map(sol -> only(sol.spike_count), quiet)
```

The neuron fires regularly with ``I_a`` (superthreshold) and stays silent with ``I_b``
(subthreshold). After a reset the voltage rises as ``u_\infty(1-e^{-t/\tau})``, where ``t`` is
the time since reset in ms. The time to reach 1 gives the interspike interval (Eq. 8.34),
infinite for ``u_\infty \leq 1``.

```@example noisy
interval(u) = u > 1 ? τ * log(u / (u - 1)) : Inf
round.(interval.(currents); digits = 1)
```

## 2. Firing with Poisson input

Each excitatory spike raises the voltage by ``w = 0.05`` threshold units, and each inhibitory
spike lowers it by the same amount. Both inputs have a rate of 1600 Hz (1.6 spikes per ms),
so their mean contributions cancel.

Different seeds give independent excitatory and inhibitory spike trains. Reusing `kicks`
in both runs gives the neuron the same sequence of input spikes at each current.

```@example noisy
w, rate = 0.05, 1.6
kicks = (PoissonDrive(; rate, weight =  w, seed = 11),
         PoissonDrive(; rate, weight = -w, seed = 12))

noisy = trial.(currents; stimuli = kicks)
map(sol -> only(sol.spike_count), noisy)
```

With ``I_a`` the noise shifts the spike times, but firing remains nearly regular.
With ``I_b`` the neuron now fires irregularly, whenever a fluctuation brings the voltage
to threshold.

## 3. Interspike intervals

For a larger sample of intervals, repeat each noisy run for 250,000 ms, recording only spikes.
[`raster`](@ref) returns spike times in ms and neuron indices. Pass the times of one neuron
to `diff` for the intervals and to [`cv_isi`](@ref) for their coefficient of variation (CV),
the standard deviation divided by the mean.

```@example noisy
times = map(currents) do I
    sol = trial(I; stimuli = kicks, T = 250_000.0, record = (spikes = Spikes(),))
    first(raster(sol))
end
isi = diff.(times)
means = round.(mean.(isi); digits = 1)
cvs = round.(cv_isi.(times); digits = 2)
nothing # hide
```

Plot the voltage without noise (a, b) and with noise (c, d). Vertical lines mark spikes,
the horizontal line marks the threshold, and the dashed curve shows the voltage without noise
or a threshold. For the histograms (e, f), we convert the counts from [`grand_distribution`](@ref)
to probability densities and join the heights at the bin centers.

```@example noisy
fig = Figure(size = (720, 810))
t = 0:dt:200
for (col, I) in enumerate(currents)
    free = @. I * (1 - exp(-t / τ))
    for (row, sol) in enumerate((quiet[col], noisy[col]))
        title = row == 1 ? "RI = $I, without noise" : "RI = $I, with noise"
        ax = Axis(fig[row, col]; title, xlabel = "Time (ms)",
                  ylabel = "Voltage (threshold units)", limits = (0, 200, -0.5, 2.2))
        lines!(ax, [0, 200], [1, 1]; color = Fathom.abyad, linewidth = 1.5)
        voltage = [0; sol.record.V.data[1, :]]    # Trace starts at the end of the first step
        lines!(ax, t, voltage; color = Fathom.baikal, linewidth = 1.3)
        lines!(ax, t, free; color = Fathom.seohae, linestyle = :dash, linewidth = 1.8)
        for spike in first(raster(sol))
            lines!(ax, [spike, spike], [1, 2]; color = Fathom.baikal, linewidth = 1.5)
        end
    end
    ax = Axis(fig[3, col]; title = "Mean $(means[col]) ms, CV $(cvs[col])",
              xlabel = "Interspike interval (ms)", ylabel = "Density (ms⁻¹)",
              yticks = 0:0.05:0.1, limits = (0, 200, 0, col == 1 ? 0.14 : 0.10))
    counts, centers = grand_distribution(isi[col], 100)
    width = centers[2] - centers[1]
    density = counts ./ (sum(counts) * width)
    lines!(ax, centers, density; color = Fathom.baikal, linewidth = 1.5)
end
addlabels!(fig)
fig
```

During the 75 ms between the third and fourth spikes in (d), the neuron in (c) fires six
times. With ``I_a`` the intervals cluster near the noise-free interval of 12.5 ms (e).
With ``I_b`` the distribution has a long right tail (f) and the CV nearly doubles.

## 4. From spikes to white noise

Many small, frequent jumps approximate white noise. To preserve the voltage variance as the
jumps shrink, hold the noise amplitude ``\sigma`` (in threshold units) fixed. Each input
contributes ``\tau w^2 r`` to ``\sigma^2``, where ``r`` is the rate in spikes per ms (Eq. 8.42).
The variances add because the two spike trains are independent.

```@example noisy
σ_kicks = sqrt(τ * 2 * w^2 * rate)
round(σ_kicks; digits = 3)
```

Without a threshold, the steady-state voltage has standard deviation ``\sigma/\sqrt{2}``
(0.2 here, Eq. 8.52). For `WhiteNoise(a)` the variance is ``a^2\tau/2``, so we pass
``a = \sigma/\sqrt{\tau}`` in threshold units per ``\sqrt{\mathrm{ms}}``.

```@example noisy
white(σ; seed) = WhiteNoise(σ / sqrt(τ); seed)
nothing # hide
```

## 5. Firing rate against input

Siegert's formula (Eq. 8.54) gives the mean interval ``\langle s\rangle`` in ms for a
constant input ``h_0 = R I`` and white noise. Measuring voltage ``u`` relative to ``h_0`` in
units of ``\sigma``, we integrate from reset to threshold.

```math
\langle s\rangle = \tau\sqrt{\pi}\int_{-h_0/\sigma}^{(1-h_0)/\sigma}
    e^{u^2}\left[1+\operatorname{erf}(u)\right]\,du.
```

We sum the integrand at the midpoints of 1000 equal bins, using `erfcx(-u)` to evaluate the
product accurately when the error function ``\operatorname{erf}(u)`` is close to ``-1``. At
zero noise we use the interval from step 1. In both cases, 1000 divided by the mean interval
gives the rate in Hz.

```@example noisy
using SpecialFunctions: erfcx

function siegert(h, σ; nbins = 1000)
    σ == 0 && return 1000 / interval(h)
    lo, hi = -h / σ, (1 - h) / σ
    du = (hi - lo) / nbins
    midpoints = range(lo + du / 2; step = du, length = nbins)
    integral = du * sum(erfcx(-u) for u in midpoints)
    1000 / (τ * sqrt(π) * integral)
end

round.(siegert.(currents, σ_kicks); digits = 2)
```

At ``\sigma^2 = 0.08`` the predicted rate for ``I_b`` is 24.13 Hz. Check the mean over 100
independent neurons for 2 s, multiplying [`firing_rate`](@ref) by 1000 to convert spikes per ms
to Hz. We allow 5% for sampling error and the time step. A spike goes undetected if the
voltage crosses threshold and falls back below it within one step, biasing the rate downward.

```jldoctest
julia> using Statistics

julia> m = LIF(; τ = 10.0, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1.0, tref = 0.0);

julia> noise = WhiteNoise(sqrt(0.08) / sqrt(10); seed = 3);

julia> prob = DewdropNetwork(m, 100; input = 0.8, noise, tspan = (0.0, 2000.0));

julia> sol = solve(prob, FixedStep(0.01));

julia> isapprox(1000 * mean(firing_rate(sol)), 24.13; rtol = 0.05)
true
```

Use one network per noise level in Fig. 8.11, with 20 neurons per current. Repeating
each current 20 times in `input` lets us reshape the rates into one column per current
and average down the columns.

```@example noisy
levels = (1.0, 0.5, 0.2, 0.1, 0.0)
inputs = -1.0:0.2:2.0
n = 20
input = repeat(inputs; inner = n)

rates = map(enumerate(levels)) do (i, σ)
    noise = white(σ; seed = 20 + i)
    prob = DewdropNetwork(m, length(input); input, noise, tspan = (0.0, 1000.0))
    sol = solve(prob, FixedStep(0.02))
    by_input = reshape(firing_rate(sol), n, :)
    1000 .* vec(mean(by_input; dims = 1))
end
nothing # hide
```

Plot the simulated rates as points and Siegert's formula as lines.

```@example noisy
fig = OnePanel()
ax = Axis(fig[1, 1]; xlabel = "Input RI (threshold units)", ylabel = "Firing rate (Hz)",
          limits = (-1, 2, 0, 200))
colors = (Fathom.bermejo, Fathom.seohae, Fathom.qinghai, Fathom.baikal, Fathom.chernoe)
h = -1.0:0.005:2.0
for (i, σ) in enumerate(levels)
    lines!(ax, h, siegert.(h, σ); color = colors[i], linewidth = 1.5, label = "σ = $σ")
    scatter!(ax, inputs, rates[i]; color = colors[i], markersize = 8)
end
axislegend(ax; position = :lt)
fig
```

Without noise, the neuron is silent for ``R I \leq 1``. With noise the rate starts rising
below threshold, and the onset of firing becomes more gradual as ``\sigma`` increases. The crossings missed within a step also increase
with ``\sigma``, so the points for ``\sigma = 1`` lie slightly below their line.

## Next steps

- [Inputs & stimuli](../guide/inputs.md) describes how Dewdrop combines inputs. Try halving
  the jump size and quadrupling both arrival rates to keep ``\sigma`` fixed.
- [Recording and outputs](../guide/recording.md) shows how to record a subset of neurons.
- [Analysis and observables](../guide/analysis.md) covers spike statistics for a population.
