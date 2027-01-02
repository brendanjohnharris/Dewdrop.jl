```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# The Ising model

We simulate the Ising model on a square lattice of spiking neurons. We compare the
energy per spin with the exact result of
[L. Onsager, Phys. Rev. 65, 117 (1944)](https://doi.org/10.1103/PhysRev.65.117)
and the magnetization with that of
[C. N. Yang, Phys. Rev. 85, 808 (1952)](https://doi.org/10.1103/PhysRev.85.808),
both for an infinite lattice.

```@example ising
using Dewdrop, Statistics, CairoMakie, Fathom
set_theme!(fathom())
nothing # hide
```

## 1. A spin as a neuron

Each neuron represents one spin. A spike means the spin is up (``s = +1``) at that step,
and silence means it is down (``s = -1``). All spins update at once. With coupling ``J = 1``,
the four neighboring spins sum to the field ``h``. At temperature ``T``, with ``k_B = 1`` and
``\beta = 1/T``, the probability that a spin is up at the next step is

```math
P(s = +1 \mid h) = \frac{1}{1 + \exp(-2\beta h)}, \qquad h = \sum_{j=1}^4 s_j.
```

A neuron fires with this probability if we add logistic noise of scale ``1/(2\beta)``
to the field and set the firing threshold to zero.

Define `Spin` as a subtype of [`Dewdrop.AbstractNeuronModel`](@ref). Give the names of
the voltage and refractory timer with [`Dewdrop.statevars`](@ref) and their precision
with [`Dewdrop.float_type`](@ref).

The spin has no memory, so [`Dewdrop.membrane_step`](@ref) sets the voltage to the
input current `itot` alone. [`Dewdrop.threshold`](@ref) tests the noisy field. The
next input overwrites the voltage set by [`Dewdrop.reset_value`](@ref). Setting
[`Dewdrop.refractory`](@ref) to zero lets the neuron fire on consecutive steps.

```@example ising
struct Spin <: Dewdrop.AbstractNeuronModel end
Dewdrop.statevars(::Type{Spin}) = (:V, :refrac)
Dewdrop.float_type(::Spin) = Float32
Dewdrop.membrane_step(::Spin, V, gtot, itot, dt) = itot
Dewdrop.threshold(::Spin, V) = V ≥ 0
Dewdrop.reset_value(::Spin) = 0f0
Dewdrop.refractory(::Spin) = 0f0
nothing # hide
```

## 2. A lattice at one temperature

For a uniform draw ``u``, the noise is ``\log(u/(1-u))/(2\beta)``. In a batch of
runs we give each temperature its own set of spins, called a batch member.
[`Dewdrop.draw_uniform`](@ref) is a pure function of the number type, seed, step, neuron,
and member, so the same arguments reproduce each draw on any device. Adding
`eps(Float32) / 2` to the draw in ``[0,1)`` keeps the logarithm finite.

[`FunctionalCurrent`](@ref) calls `f(i, t, b)` for neuron `i` at time `t` in member `b`
(1 in a single run). Since `dt = 1` and time starts at zero, `unsafe_trunc(Int, t)`
converts the floating-point time to the step number, even in a GPU kernel. Pass the
vector of temperatures `Ts` to `thermal` so its function captures the inverse
temperatures for the GPU.

```@example ising
function noise(β, n, i, b)
    u = Dewdrop.draw_uniform(Float32, 1, n, i, b) + eps(Float32) / 2
    return log(u / (1 - u)) / (2β)
end

function thermal(Ts)
    βs = Float32.(1 ./ Ts)
    FunctionalCurrent() do i, t, b
        noise(βs[b], unsafe_trunc(Int, t), i, b)
    end
end
nothing # hide
```

Give every spin a constant input of ``-4``, as if all neighbors were down. Each spike
adds 2 to each neighbor's input one step later, so ``n_\uparrow`` up neighbors give
``h = 2n_\uparrow - 4``. With `τ = 0.005`, the current of a [`CurrentSynapse`](@ref)
decays by ``\exp(-200)`` per step, zero in `Float32`, so each spike counts only once.

One function builds the network for any rule that connects the spins. Start a [`network`](@ref), add the
``L \times L`` spins with [`population!`](@ref), connect them with [`project!`](@ref), and apply the noise with
[`stimulate!`](@ref). [`build`](@ref) then makes the network that we can run.

```@example ising
function ising(L, Ts, nsteps, rule; arch = CPU(), kw...)
    nb = network(; tspan = (0f0, Float32(nsteps)), arch)
    population!(nb, :spins, Spin(), L^2; positions = grid_positions(L, L), input = -4f0)
    project!(nb, :spins, CurrentSynapse(; τ = 0.005f0), rule; kw...)
    stimulate!(nb, thermal(Ts))
    return build(nb)
end
@assert exp(-1f0 / 0.005f0) == 0 # hide
nothing # hide
```

[`grid_positions`](@ref) places the neurons one unit apart on a square lattice. A [`DistanceKernel`](@ref) with a
[`box_kernel`](@ref) of radius 1 connects each to its four nearest neighbors, and `period` wraps the edges. The delay is
one step, as [`steps`](@ref) says. The side length must be even, so that the colors of a checkerboard match across the edges.

```@example ising
nearest(L) = DistanceKernel(box_kernel(1.0); period = (L, L))
L, nsteps = 32, 5000
net = ising(L, [2.0], nsteps, nearest(L); weight = 2f0, delay = steps(1), seed = 1)
@assert length(only(net.projections).conn.weight) == 4L^2 # hide
nothing # hide
```

Run [`solve`](@ref) at ``T = 2`` with a [`FixedStep`](@ref) of 1. With all spins initially
down, no spikes arrive on the first step. [`Spikes`](@ref) records each spin for a later
comparison. [`Aggregate`](@ref) counts the up spins at each step, giving the magnetization
per spin ``m`` as twice the fraction up minus one.

```@example ising
alg = FixedStep(1f0)
record = (up = Spikes(), total = Aggregate(Spikes(), sum))
sol = solve(net, alg; record)
m = 2.0 .* vec(sol.record.total) ./ L^2 .- 1
nothing # hide
```

Yang's spontaneous magnetization vanishes at the critical temperature
``T_c = 2/\log(1+\sqrt{2}) \approx 2.269``. Since the spins start down, we compare
the magnitude of ``m`` with Yang's result, averaging from step 1,000 onward.

```@example ising
const Tc = 2 / log(1 + sqrt(2))
exact_m(T) = T < Tc ? (1 - sinh(2 / T)^-4)^(1 / 8) : 0.0

measured = mean(abs, m[1000:end])
@assert round(Tc; digits = 3) == 2.269 && exact_m(Tc) == 0 # hide
@assert round(measured; digits = 4) == round(exact_m(2.0); digits = 4) == 0.9113 # hide
round.((measured, exact_m(2.0)); digits = 4)
```

Both give 0.9113. Check the update for every possible number `n` of up neighbors.
Compare the fraction of draws above threshold with the exact probability for
``h = n - (4 - n)``, allowing for sampling error.

```jldoctest
let β = 0.5f0, N = 100_000
    all(0:4) do n
        h = n - (4 - n)
        up = count(1:N) do i
            u = Dewdrop.draw_uniform(Float32, 1, 0, i, 1) + eps(Float32) / 2
            2n - 4 + log(u / (1 - u)) / (2β) ≥ 0
        end
        isapprox(up / N, 1 / (1 + exp(-2β * h)); atol = 0.005)
    end
end

# output
true
```

## 3. The transition

Run all temperatures in one [batch](../guide/batching.md). The members share the
connections, but member `b` uses `βs[b]` in `thermal` and passes `b` to `draw_uniform` for
independent draws. Reshape the spikes from (neuron, member, step) to (``x``, ``y``, member, step).

```@example ising
side = 64
Ts = [1.8, 2.0, 2.1, 2.2, Tc, 2.3, 2.4, 2.5, 2.6, 3.2]
grid = ising(side, Ts, 2000, nearest(side); weight = 2f0, delay = steps(1), seed = 1)
sweep = solve(grid, alg; batch = length(Ts), record = (up = Spikes(),))
up = sweep.record.up.data
s = reshape(ifelse.(up, Int8(1), Int8(-1)), side, side, length(Ts), :)
nothing # hide
```

A single step mixes two independent Ising models. Color the sites by the parity of
``x+y``. Every bond joins an even site to an odd site, including across the boundaries.
Given the even spins, the odd spins are independent. Updating all the odd spins at
once therefore samples their joint conditional distribution. Those odd spins in turn
determine the fields at the even sites.

To see one model, take the even spins at one step and the odd spins at the next.
Exchanging the two steps gives the other model.

At ``T = 2`` we averaged the two halves at the same step. Both stay mostly down well
below ``T_c``. Near the transition the models can favor opposite directions, so we
take the magnitude of the magnetization for each model before averaging.

```@example ising
const even = [iseven(x + y) for x in 1:side, y in 1:side]
snapshot(a, b) = ifelse.(even, a, b)
magnetization(a, b) = (abs(mean(snapshot(a, b))) + abs(mean(snapshot(b, a)))) / 2
nothing # hide
```

Each bond contributes ``-s_i s_j`` to the energy. Compare each spin with its four neighbors
**at the next step**, using `circshift` to wrap the edges. The sum counts each bond once
in each model, so we divide by ``2L^2`` to get the mean energy per spin.

```@example ising
function energy(a, b)
    shifts = ((1, 0), (-1, 0), (0, 1), (0, -1))
    return -sum(sum(a .* circshift(b, d)) for d in shifts) / (2 * length(a))
end

function average(f, s, b)
    times = 500:10:(size(s, 4) - 1)    # leave room for the next step
    return mean(f(s[:, :, b, t], s[:, :, b, t + 1]) for t in times)
end

M = [average(magnetization, s, b) for b in eachindex(Ts)]
E = [average(energy, s, b) for b in eachindex(Ts)]
nothing # hide
```

Onsager's energy contains the complete elliptic integral of the first kind. `ellipk` takes the square of the modulus `k`.

```@example ising
using SpecialFunctions: ellipk

function exact_energy(T)
    β = 1 / T
    k = 2sinh(2β) / cosh(2β)^2
    return -coth(2β) * (1 + (2 / π) * (2tanh(2β)^2 - 1) * ellipk(k^2))
end
@assert round.(E[[2, 9]]; digits = 3) == [-1.744, -1.029] # hide
@assert round.(exact_energy.(Ts[[2, 9]]); digits = 3) == [-1.746, -1.028] # hide
wrong = [average((a, b) -> energy(a, a), s, i) for i in (2, 9)] # hide
@assert round(wrong[1]; digits = 2) == -1.65 && round(wrong[2]; digits = 2) == 0.03 # hide
@assert all(abs(E[i] - exact_energy(Ts[i])) < 0.03 for i in eachindex(Ts) if Ts[i] != Tc) # hide
@assert all(abs(M[i] - exact_m(Ts[i])) < 0.005 for i in (1, 2)) && M[6] > M[10] > 0 # hide
nothing # hide
```

At ``T = 2`` the energy is −1.744 (exact −1.746), and at ``T = 2.6`` it is −1.029 (exact −1.028). Comparing neighbors
within the same step would give −1.65 and +0.03.

Plot the mean absolute magnetization (a) and energy per spin (b) as points over the
exact curves. The energy follows the curve through the transition.

```@example ising
temps = 1.8:0.002:3.2
fig = TwoPanel()
for (i, values, exact, label) in ((1, M, exact_m, "Mean |m|"),
                                  (2, E, exact_energy, "Energy per spin"))
    ax = Axis(fig[1, i]; xlabel = "Temperature", ylabel = label)
    lines!(ax, temps, exact.(temps); color = Cycled(2))
    scatter!(ax, Ts, values)
end
addlabels!(fig)
fig
```

The points in (a) leave the curve near ``T_c``, where the lattice forgets its initial
state slowly. Even above ``T_c``, fluctuations in the number of up spins on a finite
lattice keep the mean of ``|m|`` positive.

A picture of a single step would show a checkerboard wherever the two models disagree.
Plot one model below (a), at (b), and above (c) the critical temperature. Dark squares mark
up spins and light squares mark down spins.

```@example ising
fig = Figure(size = (790, 265))
for (i, b) in enumerate((1, 5, 10))
    title = "T = $(round(Ts[b]; digits = 2))"
    ax = Axis(fig[1, i]; title, aspect = DataAspect())
    spins = snapshot(s[:, :, b, end - 1], s[:, :, b, end])
    heatmap!(ax, spins; colormap = [Fathom.abyad, Fathom.chernoe], rasterize = 10)
    hidedecorations!(ax)
end
addlabels!(fig)
fig
```

Updating all spins at once samples the Ising distribution in each model if the couplings
are symmetric and the network is *bipartite*, with every bond joining opposite halves.
The method fails on a triangular lattice or when every spin couples to every other spin.

## 4. Calculated connections

The distance rule tests about ``10^{12}`` ordered pairs for a million spins, then
stores four connections per spin. Instead, calculate the four targets when a neuron
fires. Since `grid_positions` varies ``x`` fastest, dividing `i - 1` by `L` gives
``y`` as the quotient and ``x`` as the remainder. Both start at zero, so `mod` wraps the edges.

```@example ising
function neighbors(i, L)
    y, x = divrem(i - 1, L)
    site(x, y) = 1 + mod(x, L) + L * mod(y, L)
    return (site(x - 1, y), site(x + 1, y), site(x, y - 1), site(x, y + 1))
end
@assert neighbors(1, L) == (L, 2, 1 + L * (L - 1), 1 + L) # hide
nothing # hide
```

Our subtype of [`Dewdrop.AbstractConnectivity`](@ref) stores only `L`.
[`Dewdrop.npre`](@ref) and [`Dewdrop.npost`](@ref) give the numbers of sources and
targets. For each neighbor of `i`, [`Dewdrop.for_each_post`](@ref) calls `f` with
the neighbor's index, the weight, and the delay in steps.

```@example ising
struct Square <: Dewdrop.AbstractConnectivity
    L::Int
end

Dewdrop.npre(c::Square) = c.L^2
Dewdrop.npost(c::Square) = c.L^2
function Dewdrop.for_each_post(f::F, c::Square, i) where {F}
    for j in neighbors(i, c.L)
        f(j, 2f0, 1)
    end
end
nothing # hide
```

Pass `Square(L)` to `project!` without a weight or delay, since `for_each_post`
supplies both. Check every spike against the run with stored connections.

```@example ising
calc = solve(ising(L, [2.0], nsteps, Square(L)), alg; record)
@assert calc.record.up == sol.record.up # hide
calc.record.up == sol.record.up
```

[`Calculated(rule)`](@ref Calculated) also works for [`FixedProbability`](@ref) and
`DistanceKernel`, though the latter still tests every candidate target (see
[which rules require storage](../guide/connectivity.md#Calculated-connections)).

After loading CUDA, the only change to the network for a [`GPU`](@ref) run is
`arch = GPU()`.

## 5. A kernel for this model

With KernelAbstractions, one thread per spin can read the four neighbors directly
and write one `Bool` to a separate array. Use the same noise as in `thermal`,
including member 1 for a single run.

```@example ising
using KernelAbstractions: @kernel, @index, @Const, get_backend

@kernel function flip!(new, @Const(old), L, β, n)
    i = @index(Global)
    left, right, down, up = neighbors(i, L)
    @inbounds count = old[left] + old[right] + old[down] + old[up]
    @inbounds new[i] = noise(β, n, i, 1) - 4f0 + 2f0 * count ≥ 0
end
nothing # hide
```

`get_backend` picks the device from the array. Swap the two arrays after each step
so the next step reads the spins we just wrote.

```@example ising
function evolve!(old, L, β, nsteps)
    new = similar(old)
    update! = flip!(get_backend(old))
    for n in 0:(nsteps - 1)
        update!(new, old, L, β, n; ndrange = length(old))
        old, new = new, old
    end
    return old
end

final = evolve!(zeros(Bool, L^2), L, 0.5f0, nsteps)
@assert final == sol.record.up[:, end] # hide
final == sol.record.up[:, end]
```

All spins agree after 5,000 steps. Dewdrop keeps a voltage, a refractory timer, a
spike count, and a delay buffer for each neuron. The kernel moves less data per step,
since it keeps only two bytes per spin, one for each array.

To compare the two programs on the GPU, give `evolve!` an array on the device and
omit the recordings in `solve`.

```julia
using CUDA

gpu = ising(L, [2.0], nsteps, Square(L); arch = GPU())
gpu_sol = solve(gpu, alg)

old = CUDA.zeros(Bool, L^2)
gpu_final = evolve!(old, L, 0.5f0, nsteps)
CUDA.synchronize()
```

| Spins | Implementation | Time per step (ms) | Memory (GB) |
|---:|:---|---:|---:|
| 1,048,576 | Stored connections | 0.047 | 0.12 |
| 1,048,576 | Calculated connections | 0.053 | 0.05 |
| 1,048,576 | Kernel | 0.012 | 0.002 |
| 16,777,216 | Stored connections | 2.34 | 1.9 |
| 16,777,216 | Calculated connections | 2.25 | 0.82 |
| 16,777,216 | Kernel | 0.165 | 0.034 |
| 100,000,000 | Stored connections | 13.6 | 11 |
| 100,000,000 | Calculated connections | 13.4 | 4.9 |
| 100,000,000 | Kernel | 1.04 | 0.2 |

We measured step time and memory during the run on an NVIDIA L40S (48 GB) with
`Float32`, ``\beta = 0.5``, and all spins initially down. For the stored connections
we supplied the same lattice as a [`SparseCSR`](@ref) to avoid testing every pair.
The documentation build runs both programs on the CPU and skips the GPU code.

## 6. Choosing an implementation

At this temperature, calculating connections cuts memory from 113 to 49 bytes per spin
with little change in step time. At 100 million spins the kernel is about 13 times as
fast as either Dewdrop run. For a large, regular lattice with one update rule, the
kernel is also the simpler program.

Use Dewdrop when neurons retain state, connections differ, or you need recordings,
batches, or delays. Calculate connections when you can recover the targets, weights,
and delays cheaply from the source index.

For a spin glass on the same square lattice, store a random coupling
``J_{ij} = \pm J`` for each bond. Use the same weight ``2J_{ij}`` in both directions
and set the constant input at each site to ``-\sum_j J_{ij}``.
