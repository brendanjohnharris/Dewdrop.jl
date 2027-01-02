```@meta
CurrentModule = Dewdrop
```

# Custom models with @neuron

Use [`@neuron`](@ref) for a linear membrane. It defines a parameter struct, a keyword
constructor and the methods that advance one neuron. The other variables can have
nonlinear dynamics. For a nonlinear membrane or a different order of updates,
[write the methods yourself](#The-hand-written-path).

## The linear membrane

Dewdrop takes the exact exponential step in `V` at constant input. Give the steady
voltage at total current `I` and the slope with respect to `I`. The slope lets
Dewdrop include a synaptic conductance in the leak.

| Line | Meaning |
|---|---|
| `@parameters` | Parameter names, with `name = value` for a default |
| `@state` | `V`, the refractory timer `refrac` and any other variables |
| `@step` | One assignment per additional variable, before the voltage step |
| `@asymptote` | Steady voltage, linear in `I`, using the updated variables |
| `@resistance` | Slope of the steady voltage with respect to `I`, such as `1 / g` |
| `@timeconstant` | Membrane time constant, such as `C / g` |
| `@threshold` | Spike condition on `V`, such as `V ≥ Vθ` |
| `@jump` | Optional assignment to an additional variable at a spike, before reset |
| `@reset` | Voltage after a spike |
| `@refractory` | Absolute refractory duration, rounded up to whole steps |

Give all six membrane expressions. The resistance and time constant may depend only on
parameters. The current `I` is in pA, `gtot` in nS, `V` in mV and `dt` in ms.

## A worked example

A constant bias current shifts the steady voltage. The slope stays `R`.

```@example custom
using Dewdrop

@neuron BiasLIF begin
    @parameters  τ=20.0 EL=-60.0 Vθ=-50.0 Vr=-60.0 R=1.0 tref=5.0 Ibias=0.0
    @state       V refrac
    @asymptote   EL + R * (I + Ibias)     # linear in I; Ibias is a constant offset
    @resistance  R                        # dV∞/dI, independent of Ibias
    @timeconstant τ
    @threshold   V ≥ Vθ
    @reset       Vr
    @refractory  tref
end
nothing # hide
```

Construct the model with keywords. Dewdrop promotes the parameters to a common float type.

```julia
model = BiasLIF(; τ = 15.0, Ibias = 0.2)     # other parameters take their declared defaults
```

Pass the model to [`DewdropNetwork`](@ref) or the [builder](networks.md).

```julia
net = DewdropNetwork(model, 64; input = 15.0, tspan = (0.0, 500.0))   # V∞ = -44.8, above Vθ
sol = solve(net, FixedStep(0.1))
firing_rate(sol)                                                     # about 0.05 spikes per ms in each neuron
```

## Additional variables

Here the adaptation current `u` decays between spikes. At a spike it increases by `b`.

```@example custom
@neuron AdaptingCell begin
    @parameters τ = 20.0 R = 1.0 τu = 100.0 b = 2.0
    @state V refrac u
    @step u = u * exp(-dt / τu)
    @asymptote -65 + R * (I - u)
    @resistance R
    @timeconstant τ
    @threshold V ≥ -50
    @jump u = u + b
    @reset -65
    @refractory 2
end

net = DewdropNetwork(AdaptingCell(), 1; input = 24, tspan = (0, 100))
sol = solve(net, FixedStep(0.1); record = (; u = Trace(:u)))
last(sol.record.u.data)
```

Write each `@step` as a Julia assignment. The steps run in the order written, so the
next assignment can read the new value. Each can use the parameters, the other variables,
`V`, `I`, `gtot` and `dt`. The exponential above gives the exact step for linear decay.
For a nonlinear equation, supply the update you want, for example
`@step u = u + dt * (V - u^3)` for an Euler step. Dewdrop uses the expression as written.

The `@jump` assignments also run in order. They can read the parameters, the other variables
and the voltage just before reset. Omit `@jump` for a variable that stays constant at a spike.
During the refractory period the steps continue while Dewdrop holds the voltage at reset.

Additional variables start at zero. To set an initial value, use [`init`](@ref) as in the
example below. For [`with_units`](@ref), give the unit of each column. A variable with
unit `nothing` keeps its plain numbers.

```@example custom
using Unitful
Dewdrop.state_unit(::Type{<:AdaptingCell}, k) = get((; V = :mV, refrac = :ms, u = :pA), k, nothing)
physical = with_units(solve(net, FixedStep(0.1); record = (; u = Trace(:u))))
last(physical.record.u.data)
```

## Training a custom model

[`@neuron`](@ref) defines [`threshold_voltage`](@ref), the center of the logistic derivative, for a threshold that
compares `V` with an expression `x` without `V`: `V ≥ x`, `V > x`, `x ≤ V`, or `x < V`.

Here one gradient step adjusts the bias to give four spikes in 100 ms. Build the model
inside the loss so its parameters carry the derivative. Check the result with [`Serial`](@ref).

```@example custom
using ForwardDiff

function spikes(bias, backend = Differentiable(; β = 0.3))
    m = BiasLIF(; Ibias = bias)
    net = DewdropNetwork(m, 1; input = 15.0, tspan = (0, 100))
    return only(solve(net, FixedStep(0.1); backend).spike_count)
end

loss(bias) = (spikes(bias) - 4)^2
bias = 0.0
bias -= 0.25 * ForwardDiff.derivative(loss, bias)
@assert spikes(0.0, Serial()) == 3 && spikes(bias, Serial()) == 4 # hide
spikes(bias, Serial())
```

For another threshold, define the method yourself. For example, if `ShiftedLIF` fires when
`V + offset ≥ Vθ`, use `Dewdrop.threshold_voltage(m::ShiftedLIF) = m.Vθ - m.offset`.

Each jump contributes to the gradient. For spike value `s` and values `x` before the
spike and `y` after it, Dewdrop differentiates `x + s * (y - x)`. With hard spikes the
forward step still uses the exact value of `x` or `y`.

## The hand-written path

For a voltage alone, define [`membrane_step`](@ref) and the methods below.
This model takes an Euler step for a quadratic membrane with a current input.

```julia
import Dewdrop: AbstractNeuronModel, statevars, float_type, membrane_step,
                threshold, reset_value, refractory

struct QuadIF{T} <: AbstractNeuronModel    # quadratic IF: nonlinear, not @neuron-expressible
    τ::T; Vc::T; Vθ::T; Vr::T; R::T; tref::T
end

statevars(::Type{<:QuadIF}) = (:V, :refrac)
float_type(::QuadIF{T}) where {T} = T

# explicit Euler on τ dV/dt = (V - Vc)^2 + R·I  (your own integrator; nonlinear in V)
@inline membrane_step(m::QuadIF, V, gtot, itot, dt) =
    V + dt * ((V - m.Vc)^2 + m.R * itot) / m.τ

@inline threshold(m::QuadIF, V)  = V ≥ m.Vθ
Dewdrop.threshold_voltage(m::QuadIF) = m.Vθ   # for training
@inline reset_value(m::QuadIF)   = m.Vr
@inline refractory(m::QuadIF)    = m.tref

quad = QuadIF(10.0, 0.0, 5.0, -1.0, 1.0, 1.0)      # τ, Vc, Vθ, Vr, R, tref
sol = solve(DewdropNetwork(quad, 64; input = 1.0, tspan = (0.0, 500.0)), FixedStep(0.1))
firing_rate(sol)                                   # about 0.04 spikes per ms in each neuron
```

The step must be pure and allocation-free; it runs per neuron on CPU and per thread on GPU
unchanged. `gtot` is the summed synaptic conductance (use it if you support COBA input; ignore it
for a pure current-based model).

Two further methods are optional. `Dewdrop._resting(m)` returns the voltage at which a run starts: by default
the field `EL`, or `reset_value(m)` for a model without one, such as `QuadIF` (`v0 = …` in [`solve`](@ref)
overrides both). `Dewdrop._tau(m)` returns the membrane time constant, which [`WhiteNoise`](@ref) requires.

If the constructor derives a field or rescales an argument, define [`Dewdrop.rebuild`](@ref)
to support per-neuron values and parameter sweeps. See [changing fields of a custom model](models.md#Changing-fields-of-a-custom-model).

## Choosing the order of updates

With more variables, define [`step_state`](@ref). Its argument `s` is a named tuple of the
variables in [`statevars`](@ref) order, excluding `:refrac`. Return the same names in the
same order; other names stop the run with an error. Dewdrop handles the timer. Define [`spike_state`](@ref) to change any variable
at a spike. By default Dewdrop resets only `V`.

[Izhikevich's 2003 simulation](https://www.izhikevich.org/publications/net.m) tests the
threshold and resets first. It then advances voltage twice by half a step and updates
the recovery variable `u` from the new voltage. Use a [`Schedule`](@ref) for the order
of phases and ordinary Julia for the order within the step.

```@example custom
struct Izh{T} <: Dewdrop.AbstractNeuronModel
    a::T
    b::T
    c::T
    d::T
end

Dewdrop.statevars(::Type{<:Izh}) = (:V, :refrac, :u)
Dewdrop.float_type(::Izh{T}) where {T} = T
Dewdrop.threshold(::Izh, V) = V ≥ 30
Dewdrop.reset_value(m::Izh) = m.c
Dewdrop.refractory(m::Izh) = zero(m.c)
Dewdrop.spike_state(m::Izh, s) = (; V = m.c, u = s.u + m.d)

function Dewdrop.step_state(m::Izh, s, g, i, dt)
    V = s.V
    for _ in 1:2
        V += dt / 2 * (0.04 * V^2 + 5V + 140 - s.u + i - g * V)
    end
    return (; V, u = s.u + dt * m.a * (m.b * V - s.u))
end

m = Izh(0.02, 0.2, -65.0, 8.0)
schedule = Schedule(:deliver, :threshold, :reset, :integrate, :propagate, :record)
net = DewdropNetwork(m, 1; schedule, input = 10, tspan = (0, 1000))
integ = init(net, FixedStep(1); v0 = -65, record = (; V = Trace(:V), u = Trace(:u)))
integ.state.state.u .= m.b .* integ.state.state.V
solve!(integ).spike_count
```

With the default schedule the step comes first, followed by the threshold test and reset.
Use the default schedule for training, batches and [`MultiModel`](@ref) groups.

## Turbo for a custom model

A custom model runs on [`Serial`](@ref), [`Fused`](@ref) and [`Auto`](@ref) with no extra work. To get
the vectorized [`Turbo`](@ref) path you register one method, [`turbo_kernel`](@ref), replicating your
scalar math branch-free. See [Turbo & model specialization](turbo.md) for the kernel idiom and the
constraints (canonical schedule, no [`WhiteNoise`](@ref), CPU only).
