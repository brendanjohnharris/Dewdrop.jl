```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# Training a small classifier

How do we train a network whose neurons fire all-or-none spikes? We classify random
spike patterns following Friedemann Zenke's
[first SpyTorch tutorial](https://github.com/fzenke/spytorch/blob/main/notebooks/SpyTorchTutorial1.ipynb).
The tutorial accompanies [Neftci, Mostafa, and Zenke (2019)](https://arxiv.org/abs/1901.09948).

Four hidden neurons send spikes to two output neurons. We first train the output
layer alone, then use a surrogate gradient to train both layers.

```@example classifier
using Dewdrop, Random, Statistics, ForwardDiff
using CairoMakie, Fathom
set_theme!(fathom())
nothing # hide
```

## 1. Random spikes and labels

Each of 100 inputs fires independently at 5 Hz, with probability 0.005 in each 1 ms step.
We use `P = 32` patterns in place of 256 to keep training short. Each pattern occupies
100 consecutive rows of the spike matrix `X`, with one column for each of the 200 steps.

```@example classifier
const P = 32
const nin, nh, no = 100, 4, 2    # inputs, hidden neurons, and outputs
const dt, nt = 1.0, 200          # ms per step and number of steps
const X = rand(Xoshiro(1), nin * P, nt) .< 5 * dt / 1000
nothing # hide
```

Plot the first pattern, numbering the inputs and time steps from zero as in SpyTorch.

```@example classifier
events = findall(X[1:nin, :])
t = [(k[2] - 1) * dt for k in events]
ids = [k[1] - 1 for k in events]

fig = OnePanel()
ax = Axis(fig[1, 1]; xlabel = "Time (ms)", ylabel = "Input neuron", yreversed = true,
          yticks = 0:20:99, limits = (-2, 201, -2, 101))
scatter!(ax, t, ids; markersize = 4)
fig
```

The first pattern contains 114 spikes. We label each pattern 1 or 2 with equal probability,
using Julia's indices. Since the labels are independent of the spikes, the task is to
memorize the training patterns.

```@example classifier
const labels = rand(Xoshiro(8), 1:no, P)
nothing # hide
```

## 2. The hidden layer

The four leaky integrate-and-fire neurons ([`LIF`](@ref)) start at rest (0), fire at a
threshold of 1, and reset to 0. We measure voltage in threshold units and use dimensionless
currents and weights. The membrane time constant `τmem` is 10 ms and the synaptic time
constant `τsyn` is 5 ms.

Without input, a fraction `βm` of the voltage remains after each step. For a neuron with
`n` inputs, we draw the weights from a normal distribution with mean zero and standard
deviation `7 * (1 - βm) / sqrt(n)`. Matrix entry `W1[i, j]` connects input `i` to hidden
neuron `j`, and `W2` connects the hidden neurons to the outputs.

```@example classifier
const τmem, τsyn = 10.0, 5.0
const βm = exp(-dt / τmem)

function weights(n, m, seed)
    σ = 7 * (1 - βm) / sqrt(n)
    return σ .* randn(Xoshiro(seed), n, m)
end

W1 = weights(nin, nh, 57)
W2 = weights(nh, no, 61)
nothing # hide
```

Each spike adds its weight to a current `I` that decays exponentially ([`CurrentSynapse`](@ref)).
Below threshold the membrane voltage `V` changes to `βm * V + (1 - βm) * R * I`.
Setting the resistance `R` to `1 / (1 - βm)` gives SpyTorch's update `βm * V + I`.
A refractory period `tref` of 1 ms holds the voltage at zero for the step after a spike.

```@example classifier
neuron(T, θ) = LIF(; τ = τmem, EL = 0.0, Vθ = T(θ), Vr = 0.0,
                   R = 1 / (1 - βm), tref = dt)
const syn = CurrentSynapse(; τ = τsyn)
const tspan = (0.0, nt * dt)
nothing # hide
```

To simulate all `P` patterns at once, we put `P` copies of each layer side by side in
one network, all with the same weights. [`SparseCSR`](@ref) takes a list of
`(source, target, weight, delay)` tuples on the [`CPU`](@ref), with delays in ms.
[`SpikeSourceArray`](@ref) replays the spikes through these connections.

```@example classifier
function edges(W, delay; offset = 0)
    n, m = size(W)
    return [(p*n + i, offset + p*m + j, W[i, j], delay)
            for p in 0:(P - 1) for i in 1:n for j in 1:m]
end

function replay(X, W, delay, npost)
    conn = SparseCSR(CPU(), edges(W, delay); npre = size(X, 1), npost)
    return SpikeSourceArray(syn, conn, X)
end
nothing # hide
```

Run one layer with threshold `θ` as a [`DewdropNetwork`](@ref). We give `θ` the number
type of the weights so that ForwardDiff can track derivatives during training. We call
[`solve`](@ref) with a [`FixedStep`](@ref) of 1 ms, recording voltage `V` and spikes `S`
at the end of each step with [`Trace`](@ref) and [`Spikes`](@ref).

```@example classifier
function layer(X, W; θ, delay)
    N = P * size(W, 2)
    source = replay(X, W, delay, N)
    net = DewdropNetwork(neuron(eltype(W), θ), N; input = 0.0, tspan, projection = source)
    sol = solve(net, FixedStep(dt); record = (V = Trace(:V), spikes = Spikes()))
    return sol.record.V.data, sol.record.spikes.data
end

V, S = layer(X, W1; θ = 1.0, delay = dt)
nothing # hide
```

A spike in column 1 of `X` (0 ms on the raster) leaves the source at the end of step 1.
With a 1 ms delay it first contributes to the voltage at 2 ms. SpyTorch records the
hidden layer at the start of each step, so column 1 of `S` corresponds to column 2
of the tutorial's spike record.

Check the spikes for four patterns against the tutorial's loop. Each step retains a
fraction `α` of the current and adds the weighted input spikes `drive`. The voltage uses
the previous current, unless a spike resets the voltage to zero. The spike test is
`V > 1` in SpyTorch and `V ≥ 1` in Dewdrop.

```jldoctest
using Random
α, βm = exp(-1/5), exp(-1/10)
x = rand(Xoshiro(1), 400, 200) .< 0.005
w = 7 * (1 - βm) / 10 .* randn(Xoshiro(57), 100, 4)
links = [(100p + i, 4p + j, w[i, j], 1.0) for p in 0:3 for i in 1:100 for j in 1:4]
c = SparseCSR(CPU(), links; npre = 400, npost = 16)
source = SpikeSourceArray(CurrentSynapse(; τ = 5.0), c, x)
m = LIF(; τ = 10.0, EL = 0.0, Vθ = 1.0, Vr = 0.0, R = 1 / (1 - βm), tref = 1.0)
net = DewdropNetwork(m, 16; input = 0.0, tspan = (0.0, 200.0), projection = source)
s = solve(net, FixedStep(1.0); record = (spikes = Spikes(),))

V, I = zeros(16), zeros(16)
fired = falses(16, 201)
drive = reshape(w' * reshape(x, 100, :), 16, 200)
for k in 1:200
    V .= (βm .* V .+ I) .* .!fired[:, k]
    I .= α .* I .+ drive[:, k]
    fired[:, k + 1] .= V .> 1
end
s.record.spikes.data == fired[:, 2:end]

# output
true
```

Plot the first 15 patterns in order, with one trace per neuron. We prepend the resting
voltage and draw each spike at a height of 5 in place of the reset voltage. The hidden
traces span 0–199 ms and the output traces include the last update at 200 ms.

```@example classifier
function traces(V; ylabel)
    fig = Figure(size = (920, 420))
    n = size(V, 1) ÷ P                  # neurons per pattern
    t = (0:size(V, 2)) .* dt
    for p in 1:15
        row, col = fldmod1(p, 5)
        ax = Axis(fig[row, col]; title = "Pattern $p", xlabel = "Time (ms)",
                  ylabel = row == 2 ? ylabel : "")
        foreach(v -> lines!(ax, t, [0; v]), eachrow(V[(p - 1) * n .+ (1:n), :]))
        row < 3 && hidexdecorations!(ax)
        col > 1 && hideydecorations!(ax)
    end
    linkaxes!(contents(fig.layout)...)
    return fig
end

hidden(V, S) = ifelse.(S, 5.0, V)[:, 1:end-1]
traces(hidden(V, S); ylabel = "Hidden voltage (threshold units)")
```

The four neurons fire a total of two spikes for pattern 1 and six for pattern 2.

## 3. The output layer

The two output neurons integrate the hidden spikes without firing. We set their threshold
to infinity. In SpyTorch a hidden spike at time `t` (ms) changes the output current at
`t + 1` and the voltage at `t + 2`. We set the delay to 2 ms since Dewdrop uses the
current in the step of arrival.

```@example classifier
readout(S, W) = first(layer(S, W; θ = Inf, delay = 2dt))
U = readout(S, W2)
traces(U; ylabel = "Output voltage (threshold units)")
```

Each output neuron represents a class (1 in blue, 2 in red). The neuron with the higher
peak voltage predicts the label. Take the maximum over time, then arrange the peaks
in two rows, one per class, with one column per pattern.

```@example classifier
peaks(U) = reshape(maximum(U; dims = 2), no, P)
accuracy(U) = mean(argmax.(eachcol(peaks(U))) .== labels)

round.(peaks(U)[:, 1]; digits = 2), labels[1], accuracy(U)
```

For pattern 1 the second neuron peaks at 1.23 and the first at 0.66, so the network predicts
class 2 for a pattern labeled 1. The network classifies half the patterns correctly.

## 4. Training with the true gradient

A small change in a hidden weight leaves the spikes unchanged unless it moves a voltage
across threshold. The spike is a step function of voltage, with derivative zero away from
threshold and undefined at threshold. The loss therefore has zero gradient with respect
to the hidden weights almost everywhere. We reuse the spikes `S` and train only the
eight output weights.

A softmax of the two peaks gives the class probabilities. We minimize the cross-entropy,
the mean negative log probability of the correct class. For label `y`, let ``a`` be the
peak voltage of neuron `y` and ``b`` the peak of the other neuron, `3 - y`. The loss
on that pattern is ``\log(1 + \exp(b - a))``.

```@example classifier
function crossentropy(U)
    M = peaks(U)
    return mean(log1p(exp(M[3 - y, p] - M[y, p])) for (p, y) in enumerate(labels))
end
nothing # hide
```

Each epoch gives one update using all 32 patterns. Adam keeps moving averages of the
gradient (`m`) and its square (`v`), correcting for their initial values of zero.
For a short run we use 15 epochs and a learning rate `η` of 0.01 in place of 1,000 epochs
at 0.002.

```@example classifier
function adam(loss, initial; epochs = 15, η = 0.01)
    w = copy(initial)
    m, v = zero(w), zero(w)
    history = [loss(w)]
    for k in 1:epochs
        g = ForwardDiff.gradient(loss, w)
        @. m = 0.9m + 0.1g
        @. v = 0.999v + 0.001g^2
        @. w -= η * (m / (1 - 0.9^k)) / (sqrt(v / (1 - 0.999^k)) + 1e-8)
        push!(history, loss(w))
    end
    return w, history
end

readout_loss(W) = crossentropy(readout(S, W))
Wout, true_loss = adam(readout_loss, W2)
accuracy(readout(S, Wout))
```

The network now classifies 19 of the 32 patterns correctly, with the same hidden spikes.

## 5. Training with a surrogate gradient

To change the hidden weights, we need a derivative that is nonzero near threshold.
[`Differentiable`](@ref) keeps the all-or-none spikes and takes their derivative from
a logistic curve centered at threshold. The keyword `β` sets the steepness of this
curve, here 5 per threshold unit. A neuron just below threshold can then contribute to
the gradient even when it does not fire. SpyTorch takes the derivative from a fast
sigmoid and stops the gradient at the reset, whereas Dewdrop differentiates through
the reset.

We connect the two layers in one network so that the gradient reaches the hidden
weights through the spikes. [`Heterogeneous`](@ref) sets the threshold to 1 for the
first `H` neurons and to infinity for the outputs. A [`Projection`](@ref) carries
the hidden spikes to the output neurons, whose indices start at `H + 1`. We collect
the two weight matrices in one vector `w` for ForwardDiff.

```@example classifier
function unpack(w)
    A = reshape(w[1:nin*nh], nin, nh)
    B = reshape(w[nin*nh+1:end], nh, no)
    return A, B
end

function loss(w)
    A, B = unpack(w)
    H, N = nh * P, (nh + no) * P
    thresholds = [ones(H); fill(Inf, no * P)]
    cells = Heterogeneous(neuron(eltype(w), 1.0); Vθ = thresholds)
    source = replay(X, A, dt, N)
    conn = SparseCSR(CPU(), edges(B, 2dt; offset = H); npre = N, npost = N)
    net = DewdropNetwork(cells, N; input = 0.0, tspan,
                         projections = (source, Projection(syn, conn)))
    sol = solve(net, FixedStep(dt); backend = Differentiable(; β = 5.0),
                record = (V = Trace(:V; of = H+1:N),))
    return crossentropy(sol.record.V.data)
end
nothing # hide
```

Start from the same random weights and train all 408 together. Plot the loss before
training (epoch 0) and after each update.

```@example classifier
w, surrogate_loss = adam(loss, [vec(W1); vec(W2)])

fig = Figure(size = (510, 300))
ax = Axis(fig[1, 1]; xlabel = "Epoch", ylabel = "Cross-entropy loss")
epochs = 0:(length(true_loss) - 1)
lines!(ax, epochs, true_loss; label = "True gradient")
lines!(ax, epochs, surrogate_loss; label = "Surrogate gradient")
Legend(fig[0, 1], ax; orientation = :horizontal)
fig
```

The loss falls from 0.73 to 0.66 with the true gradient and to 0.16 with the
surrogate gradient.

## 6. The trained network

Run the two layers in turn with the trained weights, as in steps 2 and 3, and plot the
hidden voltages.

```@example classifier
A, B = unpack(w)
Vtrained, Strained = layer(X, A; θ = 1.0, delay = dt)
traces(hidden(Vtrained, Strained); ylabel = "Hidden voltage (threshold units)")
```

Pattern 1 now elicits 17 hidden spikes. The output neuron for class 1 reaches the higher
peak, so the network predicts the correct label.

```@example classifier
Utrained = readout(Strained, B)
traces(Utrained; ylabel = "Output voltage (threshold units)")
```

```@example classifier
round.(peaks(Utrained)[:, 1]; digits = 2), accuracy(Utrained)
```

The network has memorized all 32 labels. The result depends on the random labels and
starting weights: with eight other seeds, the same 15 epochs gave accuracies from 66% to
100%, with a mean of 88%.

## Next steps

- Change `β` in `Differentiable` and repeat step 5. How does the loss curve change?
- See [Training a connected network](@ref "4. Training a connected network") for a loss
  based on spike counts.
- Use [spike replay](../guide/inputs.md#Spike-replay) to test the trained network
  after deleting spikes from the input patterns.
