```@meta
CurrentModule = Dewdrop
```

# Units

Dewdrop's engine runs in a single fixed *coherent* float system. Every quantity in a model is a
plain number understood to already be in these units:

| dimension | canonical unit |
|---|---|
| time | ms |
| voltage | mV |
| conductance | nS |
| current | pA |
| capacitance | pF |
| resistance | GΩ |
| rate | kHz |
| length | any one unit; μm if given with a unit |

The one exception is the rate of a [`PoissonSource`](@ref), and so the keyword `rate` of [`drive!`](@ref), which is in
Hz.

The system is *coherent*: the units combine with no stray numerical factors, so the dynamics
equations are written exactly as the maths. With `R` in GΩ and `I` in pA,

```
R·I = GΩ·pA = mV       R·g = GΩ·nS = 1       R·C = GΩ·pF = ms       rate·dt = kHz·ms = 1
```

Choosing the units this way lets the step loop stay free of conversion constants; an LIF
step is `τ dV/dt = -(V - EL) + R·I` with no `1e-3` or `1e9` anywhere.

## Writing a model in plain floats

The units of the table are the default. Pass numbers and they pass through untouched, except that integer
parameters become floats:

```julia
using Dewdrop

lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)
```

That is `τ = 20 ms`, `EL = -70 mV`, `R = 0.1 GΩ` (= 100 MΩ), `tref = 2 ms`. The same convention
holds everywhere a parameter is accepted: synapse time constants and reversal potentials, drive
rates and weights, the integration step in [`FixedStep`](@ref), and the network's `tspan`.

## Inputs with units

Load [Unitful](https://github.com/JuliaPhysics/Unitful.jl), and every input with a dimension takes physical quantities.
Dewdrop converts them to the units of the table and stores plain numbers, so the run is the same as with plain numbers:

```julia
using Dewdrop
using Unitful

lif = LIF(; τ = 20u"ms", EL = -70u"mV", Vθ = -50u"mV", Vr = -60u"mV",
          R = 100u"MΩ", tref = 2u"ms")

nb = network(; tspan = (0u"s", 1u"s"))
population!(nb, :E, lif, 800; input = 0.15u"nA")
project!(nb, :E => :E, CurrentSynapse(; τ = 5u"ms"); p = 0.1, weight = 20u"pA", delay = 1500u"μs", seed = 1)
drive!(nb, PoissonDrive(; rate = 500u"Hz", weight = 1u"mV"))
sol = solve(build(nb), FixedStep(0.1u"ms"))
```

`100u"MΩ"` becomes `0.1` (GΩ) and `0.15u"nA"` becomes `150.0` (pA). One call can mix plain numbers and quantities: a
plain number is always in the unit of the table.

- **A wrong dimension is an error.** `τ = 20u"mV"` throws a `DimensionError`.
- **Arrays and functions take units too:** parameters, inputs, and starting voltages per neuron, the values of a
  [`batch`](@ref), weights and delays as functions of the source, and tables of inputs.
- **Lengths** become μm: positions, `period`, and the width of a [`gaussian_kernel`](@ref). Plain lengths may be in any
  one unit, since only their ratios matter; do not mix them with lengths that have a unit. A kernel of your own gets
  the distance in μm as a plain number, or with its unit if it types it: `kernel = (d::Unitful.Length) -> …`.
- **White noise** is in mV/√ms: [`WhiteNoise`](@ref)`(2u"mV/ms^(1//2)")`.
- **The steepness** `β` of [`Differentiable`](@ref) is in 1/mV.
- **Counts of steps** have no unit, such as `every`, `bin`, and `transient` of a monitor, or [`steps`](@ref)`(5)`.

### Weights

What a weight means depends on the synapse that takes it: mV for a [`DeltaSynapse`](@ref), pA for a
[`CurrentSynapse`](@ref), and nS for the conductance synapses. A weight of another dimension is refused, also when it
arrives by way of a connectome, a [`PoissonDrive`](@ref) through a synapse, or the amplitudes of [`STDP`](@ref):

```julia
conn = fixed_prob(CPU(), 800, 800, 0.02; weight = 6u"nS", delay = 1.5u"ms", seed = 1)
Projection(ConductanceSynapse(; τ = 5u"ms", Erev = 0u"mV"), conn)      # a conductance, as the synapse needs
Projection(CurrentSynapse(; τ = 5u"ms"), conn)                         # ArgumentError: it takes weights in pA
```

Plain weights are not checked, nor is the unit of the weights for a synapse model of your own.

### Functions of time

The signature of a function says what time it gets. An argument typed as `Unitful.Time` gets a time with a unit, and any
other gets a plain number of ms. The value may have a unit in both cases:

```julia
FunctionalCurrent(t -> t > 50 ? 0.2u"nA" : 0.0u"nA")                     # 50 ms, as a plain number

decay(t::Unitful.Time) = 0.2u"nA" * exp(-t / 1u"s")
FunctionalCurrent(decay)
FunctionalKick((i, t::Unitful.Time) -> t > 50u"ms" ? i * 0.01u"mV" : 0.0u"mV")
```

A function with a method for each, such as `f(t::Real)` and `f(t::Unitful.Time)`, gets the plain number. The step
converts the value, which costs nothing if it is already in the unit of the table.

### `@neuron` models

The defaults of a model from [`@neuron`](@ref) may have units. A default with a unit fixes the dimension of its
parameter, also if it builds on other defaults, like `Vθ` below. Any other parameter takes a quantity of any of
the dimensions in the table. The expressions of the model compute with plain numbers.

```julia
@neuron MyLIF begin
    @parameters   τ=20.0u"ms" EL=-70.0u"mV" Vθ=EL+20.0u"mV" R=100.0u"MΩ" tref=2.0u"ms"
    @state        V refrac
    @asymptote    EL + R * I
    @resistance   R
    @timeconstant τ
    @threshold    V ≥ Vθ
    @reset        EL
    @refractory   tref
end
MyLIF(; R = 0.2u"GΩ")
```

## Results with units

Results are plain numbers in the units of the table. [`with_units`](@ref) attaches them to a solution, and the functions
that read a solution then return quantities:

```julia
sol = with_units(solve(build(nb), FixedStep(0.1u"ms"); record = (V = Trace(:V), spikes = Spikes())))

sol.record.V.data                        # mV
uconvert.(u"Hz", firing_rate(sol, :E))   # from spikes per ms
times, ids = raster(sol)                 # times in ms
mua(sol; bin = 5u"ms")                   # `bin` takes units with or without `with_units`
```

Variables that get a unit are copied. Give the units of additional variables with [`Dewdrop.state_unit`](@ref).
Variables without a unit, positions and [`Probe`](@ref) records keep plain numbers.

The [balanced random network](../examples/brunel.md) is a complete example with units, including its results and figures.

## Switching precision with `convertfloat`

Models are usually written in `Float64` literals for convenience, but the state, connectome, and
trace buffers are often better stored as `Float32` (half the memory, faster on GPU).
[`convertfloat`](@ref) rebuilds a whole object at a new float type without touching the
parameters by hand:

```julia
net32 = convertfloat(Float32, build(...))
```

It recurses through structs, `Tuple`s, `NamedTuple`s, and arrays, converting every
`AbstractFloat` leaf to `T`. Integers, booleans, symbols, strings, ranges, and functions (distance
kernels, weight adjusters) pass through unchanged. So a single call switches a neuron or synapse
model, or a builder from [building networks](networks.md), frozen or not, to `Float32` (of a
[`defer`](@ref)red spec, only the captured arguments):

```julia
lif64 = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)
lif32 = convertfloat(Float32, lif64)   # all parameters now Float32
```

`convertfloat` and the Unitful boundary compose: write the model in `Float64` Unitful quantities
for readability, then drop the whole thing to `Float32` for the run.
