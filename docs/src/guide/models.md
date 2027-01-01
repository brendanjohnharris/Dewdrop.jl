```@meta
CurrentModule = Dewdrop
DocTestSetup = quote
    using Dewdrop
end
```

# Neuron and synapse models

A neuron model is a struct of parameters with pure, scalar functions for its dynamics, threshold and
reset. It can hold arrays. On a GPU the model passed to the kernel must be an `isbits` value after
its arrays have become device views. The same equations run on the CPU and GPU.

Each model declares its per-unit state variables (the struct-of-arrays column names). Subthreshold
dynamics use the **exact linear propagator** (Rotter-Diesmann) for the linear part, kept distinct
from the discontinuous spike reset; nonlinear or adaptation terms are layered on as a forcing current
or an extra conductance over that propagator.

## Neuron models

| model | extra state | nonlinearity | adaptation | typical use |
|---|---|---|---|---|
| [`LIF`](@ref) | none | none (exact) | none | the default integrate-and-fire unit |
| [`AdaptLIF`](@ref) | `w` | none (linear) | current `w` | spike-frequency adaptation, linear |
| [`AdEx`](@ref) | `w` | exponential spike | current `w` | bursting / sharp spike initiation |
| [`FNSNeuron`](@ref) | `w` (holds `gK`) | none (exact COBA) | conductance `gK` | conductance-adaptation LIF (WRCircuit) |

All carry `V` and `refrac` (the refractory countdown); the adaptation models add one auxiliary column.
[`statevars`](@ref) reports a model's per-unit state columns:

```jldoctest
julia> Dewdrop.statevars(LIF)
(:V, :refrac)

julia> Dewdrop.statevars(AdEx)
(:V, :refrac, :w)
```

The three models with `w` define [`step_state`](@ref) and [`spike_state`](@ref).
The step advances `w` from the old voltage, then advances `V` with the new `w`.
At a spike the model resets `V` and increments `w`. A [custom model](neuron-macro.md)
can use any number of variables and choose the order of updates.

For [training](@ref "4. Training a connected network"), [`Differentiable`](@ref) supports all four models
and [custom models](neuron-macro.md) with a [`threshold_voltage`](@ref) method. The logistic derivative is
centered at each neuron's `Vθ` for `LIF`, `AdaptLIF` and `FNSNeuron`, and at `Vpeak` for `AdEx`. The numerical
cutoff in `AdEx` caps the voltage but passes through its derivative. The adaptation jump (`b` for a current,
`ΔgK` for a conductance) carries the spike derivative. The refractory timer counts whole steps and carries no derivative.

### LIF

[`LIF`](@ref) is the leaky integrate-and-fire unit, integrated by its exact propagator over the step.

```math
\tau \frac{dV}{dt} = -(V - E_L) + R\,I,\qquad V \ge V_\theta \Rightarrow V \leftarrow V_r
```

```julia
LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0)
```

Spike when `V ≥ Vθ`, reset to `Vr`, then hold for the absolute refractory period `tref`, rounded up to whole
steps. State: `V`, `refrac`.

### AdaptLIF

[`AdaptLIF`](@ref) adds a linear spike-triggered adaptation **current** `w`: an outward current that
relaxes toward `a·(V - EL)` and jumps by `b` on each spike.

```math
\tau \frac{dV}{dt} = -(V - E_L) + R\,(I - w),\qquad
\tau_w \frac{dw}{dt} = a\,(V - E_L) - w
```

```julia
AdaptLIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0,
         a = 0.0, b = 0.06, τw = 100.0)
```

`a` is the subthreshold adaptation conductance, `b` the per-spike current increment, `τw` the
adaptation time constant. State: `V`, `refrac`, `w`.

### AdEx

[`AdEx`](@ref) (Brette-Gerstner) adds an exponential spike-initiation term, so `V` diverges past a
numerical cutoff `Vpeak` rather than crossing a hard threshold at `VT`.

```math
C \frac{dV}{dt} = -g_L(V - E_L) + g_L \Delta_T \exp\!\left(\frac{V - V_T}{\Delta_T}\right) + I - w,
\qquad \tau_w \frac{dw}{dt} = a\,(V - E_L) - w
```

```julia
AdEx(; C = 281.0, gL = 30.0, EL = -70.6, VT = -50.4, ΔT = 2.0, Vr = -70.6,
     Vpeak = -40.0, a = 4.0, b = 0.0805, τw = 144.0, tref = 0.0)
```

The exponential term is treated as a forcing current at the pre-step `V` (exponential-Euler), the
linear part uses the exact propagator (`R = 1/gL`, `τ = C/gL`). The unit fires at the cutoff `Vpeak`
(where the exp has diverged), not at `VT`; on a spike, `V ← Vr` and `w ← w + b`. State: `V`, `refrac`,
`w`.

### FNSNeuron

[`FNSNeuron`](@ref) is a conductance-adaptation LIF: the adaptation here is a **conductance** `gK`
with reversal `VK` (not a current), folded into the exact COBA propagator as an extra leak plus
reversal drive. This is the unit used in the WRCircuit model.

```math
C \frac{dV}{dt} = -g_L(V - V_L) - g_K(V - V_K) + I,\qquad
\tau_K \frac{dg_K}{dt} = -g_K
```

```julia
FNSNeuron(; C = 0.25, gL = 0.0167, VL = -70.0, VK = -85.0, Vθ = -50.0, Vr = -60.0,
          tref = 4.0, τK = 80.0, ΔgK = 0.01)
```

Spike when `V ≥ Vθ`, reset to `Vr`, then `gK ← gK + ΔgK`. Setting `ΔgK = 0` gives a plain
conductance-LIF (used for the inhibitory population). The membrane rests at the leak reversal `VL`.
State: `V`, `refrac`, `w` (the generic auxiliary column holds `gK`).

## Heterogeneity

Both forms below can be combined. Use the canonical schedule with [`Fused`](@ref) (the default) or
[`Differentiable`](@ref) for training on the CPU.

### Per-neuron parameters

[`Heterogeneous`](@ref) wraps one scalar model and overrides chosen parameter fields with per-neuron
arrays (each of length `N`). The cell step reads the parameters for that neuron and takes
the other fields from the base model.

```julia
N = 1000
base = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0)
het  = Heterogeneous(base; Vθ = per_neuron(i -> -50.0 + 2.0 * sin(i), N))
```

[`per_neuron`](@ref) materialises the array `[f(i) for i in 1:N]`; for a block E/I split use
`vcat(fill(xE, NE), fill(xI, NI))`, or draw from the counter RNG for a reproducible distribution.
With ForwardDiff, build the base model at the element type of the array being differentiated.

### Changing fields of a custom model

A field override is a value in the units **stored in the field**. If the constructor takes a
percentage and stores a fraction, set `gain = 0.8` for 80%. To apply overrides to such a model,
define [`Dewdrop.rebuild`](@ref). This method also serves parameter sweeps and `model_overrides`.

```julia
struct Scaled{T} <: Dewdrop.AbstractNeuronModel
    τ::T
    gain::T
    Scaled(τ::T, percent) where {T} = new{T}(τ, percent / 100)
end

Dewdrop.float_type(::Scaled{T}) where {T} = T
Dewdrop.rebuild(m::Scaled, fields) = Dewdrop.rebuild(typeof(m), fields)

m = Scaled(10.0, 80)
h = Heterogeneous(m; τ = [5.0, 10.0])      # both neurons keep gain = 0.8
```

`fields` is a named tuple of **all** fields in declaration order. Dewdrop has replaced the
requested values and converted them to their field types. Return the same model type. The
type form, `Dewdrop.rebuild(typeof(m), fields)`, stores the fields directly. For a field that
depends on another, calculate it again. For example, a model with a cached decay for a step
of 0.1 ms can use its own constructor.

```julia
struct Cached{T} <: Dewdrop.AbstractNeuronModel
    τ::T
    decay::T
    Cached(τ::T) where {T} = new{T}(τ, exp(-T(0.1) / τ))
end

Dewdrop.rebuild(::Cached, fields) = Cached(fields.τ)
```

The examples show the parameter methods. Add the [neuron methods](neuron-macro.md) to run
the models. The update method runs for each neuron, including on a GPU. Keep it pure,
allocation-free, and valid for every array and number type the model uses.

Without an update method, Dewdrop checks that the concrete type's positional constructor
returns the same model from its own fields. It checks proposed values too, before the run.
A constructor that changes a field or takes different arguments needs a method. The same
rule applies to physical parameters in `syn_overrides` and to a learning rule when the
delay ring requires narrower weight bounds.

### Mixed model types

[`MultiModel`](@ref) holds an ordered set of `(model, size)` groups over one flat concatenated SoA, so
a network can mix neuron model **types** (e.g. AdEx excitatory and LIF inhibitory) in a single engine.
Groups partition `1:N` contiguously in declaration order and must share one float type.

```julia
exc = AdEx(; C = 281.0, gL = 30.0, EL = -70.6, VT = -50.4, ΔT = 2.0, Vr = -70.6,
           Vpeak = -40.0, a = 4.0, b = 0.0805, τw = 144.0)
inh = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0)
mm  = MultiModel((exc, inh), (800, 200))
```

The state holds the union of the groups' columns. Each group runs in one CPU loop or GPU launch
and reads only the columns its own model declares. The [`network`](networks.md)
builder constructs a `MultiModel` automatically when populations of distinct model types are added.
A `Heterogeneous` group in a `MultiModel` reads its arrays at the global neuron index, so each array
has length `N`. With [`population!`](@ref), the arrays can have the size of that population alone.

To define a model type beyond the zoo, see [`@neuron`](@ref).

## Synapse models

A synapse model defines how a delivered presynaptic spike enters the postsynaptic state and how that
state decays between spikes (an exact exponential propagator, distinct from the spike-triggered jump).
The central distinction is **how the spike couples to the membrane**:

- **CUBA** (current-based): the spike adds to a synaptic *current* that feeds `V` directly, independent
  of `V`. Simple and linear; a strong synapse keeps driving regardless of the membrane potential.
- **COBA** (conductance-based): the spike adds to a *conductance* whose current is `g·(Erev - V)`, so
  the drive shunts as `V` approaches the reversal `Erev`. More biophysical; excitation and inhibition
  are set by `Erev` (e.g. 0 mV excitatory, -80 mV inhibitory) rather than by the sign of the weight.
- **delta**: the spike jumps `V` instantaneously by the weight, with no synaptic time constant.

| synapse | kind | kinetics | current | constructor |
|---|---|---|---|---|
| [`CurrentSynapse`](@ref) | CUBA | single-exp | `I` (direct) | `(; τ)` |
| [`DeltaSynapse`](@ref) | delta | none | instantaneous `V` jump | `()` |
| [`ConductanceSynapse`](@ref) | COBA | single-exp | `g·(Erev - V)` | `(; τ, Erev)` |
| [`DualExpSynapse`](@ref) | COBA | dual-exp | `g·(Erev - V)` | `(; τr, τd, Erev)` |
| [`FrozenDualExpSynapse`](@ref) | COBA | dual-exp | `g·(Erev - V)`, `V` frozen | `(; τr, τd, Erev)` |

```julia
CurrentSynapse(; τ = 5.0)                          # CUBA, decays with τ
DeltaSynapse()                                     # weight IS the PSP amplitude (Brunel 2000)
ConductanceSynapse(; τ = 5.0, Erev = 0.0)          # COBA single-exp, excitatory
DualExpSynapse(; τr = 1.0, τd = 5.0, Erev = 0.0)   # COBA, peak-normalised to the weight
```

[`DualExpSynapse`](@ref) kicks two accumulators (rise `τr`, decay `τd`); the conductance is their
peak-normalised difference, so the delivered weight equals the peak conductance. It requires
`τr ≠ τd`.

[`FrozenDualExpSynapse`](@ref) is a drop-in variant with identical conductance kinetics, but the
current is evaluated with `V` frozen at its pre-update value and injected as an ordinary current; it
does NOT enter the effective leak, so it does not shunt the membrane time constant. It exists to
reproduce the BrainPy/Brian frozen-current integration; prefer the exact [`DualExpSynapse`](@ref)
(the conductance shunts) unless you are matching those simulators.

Choose CUBA for the simplest linear coupling, COBA when the reversal-dependent shunt matters (the
usual choice for biophysical E/I networks), and delta for analytically tractable Brunel-style nets
where the weight is the PSP amplitude directly.

### Accuracy of the time step

Every synaptic variable is held during a step at its value after delivery, and decays at the end of the step.
With a single exponential, the response to a spike therefore begins one step earlier than in Brian2; a delay
that is one step longer restores the onset. The synaptic current (or conductance), summed over time, is larger
than in the exact solution by the factor `(dt/τ) / (1 - exp(-dt/τ))`, and the peak of the response to a weak input
by nearly the same factor: 1.01 for `dt = 0.1` ms and `τ = 5` ms, and 1.10 for `dt = 1` ms.

With two exponentials a spike adds no conductance in the step of its delivery, so the response does not begin
early, and the errors of rise and decay largely cancel. For `τr = 1` ms, `τd = 5` ms, and a membrane time constant
of 20 ms, the peak response to a weak input is 0.02% too small with `dt = 0.1` ms and 1.5% with `dt = 1` ms.

## Switching to single precision

[`convertfloat`](@ref) rebuilds any model, builder, or whole network with every floating-point leaf
converted to a target float type, recursing through structs, tuples, named tuples and arrays.
Integers, symbols and functions (distance kernels, weight adjusters) pass through unchanged.
Dewdrop converts each stored value, including a cached decay, without calling the model
constructor or the method for parameter changes. It shares arrays already in the requested
precision. Parameters absent from the converted fields, such as a tag, stay the same.
If a field has a fixed type such as `Float64`, or the converted fields do not determine a
valid type, define `Dewdrop.convertfloat(::Type{T}, m::MyModel) where {T <: AbstractFloat}`.

```julia
net32 = convertfloat(Float32, DewdropNetwork(base, 10; input = 25, tspan = (0, 100)))
```

This lets a model be written in convenient `Float64` literals and converted afterwards (halving the
state, recorded-trace and connectome footprint), rather than wrapping every parameter by hand. It is
the recommended way to move a whole network onto a [`GPU`](@ref), where Float32 is preferred. The
model's float type follows the conversion:

```jldoctest
julia> m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0);

julia> Dewdrop.float_type(m)
Float64

julia> Dewdrop.float_type(convertfloat(Float32, m))
Float32
```
