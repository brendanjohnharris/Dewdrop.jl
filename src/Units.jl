# * Unit-boundary seams.
# Dewdrop's engine works in a fixed, *coherent* canonical float system: time in ms, voltage
# in mV, conductance in nS, current in pA, capacitance in pF, resistance in GΩ, rate in kHz,
# chosen so the dynamics equations carry no stray numerical factors (e.g. R·I = GΩ·pA = mV,
# R·g = GΩ·nS = 1, R·C = GΩ·pF = ms). Plain numbers passed to the API are assumed to already be
# in this system and pass through untouched.
#
# These functions are the seams the optional `ext/UnitfulExt.jl` overloads: loading `Unitful`
# activates methods that convert + strip a `Quantity`, or an array of them, to the canonical unit for its
# dimension, so the API accepts physical units (`τ = 20u"ms"`, `g = 6u"nS"`) while the SoA state stays
# plain isbits floats. Units thus live only at the construction boundary. The one exception is the value that
# a function of time returns, which the step converts as it arrives.
for to_unit in (
        :to_time, :to_voltage, :to_current, :to_conductance, :to_resistance, :to_capacitance, :to_rate,
        :to_hertz,          # the `rate` of a `PoissonSource`, the one rate in Hz
        :to_noise,          # mV/√ms
        :to_steepness,      # 1/mV, of a spike that training smooths
        :to_length,         # μm; only ratios of lengths matter, so plain numbers may use any one unit
        :to_number,         # an angle, percentage, or other ratio
        :to_weight,         # voltage, current or conductance, by the dimension of the quantity
        :to_canonical,      # any of the above, by the dimension of the quantity
    )
    @eval begin
        @inline $to_unit(x) = x
        @inline $to_unit(x::Tuple) = map($to_unit, x)       # an interval, or the coordinates of a neuron
    end
end

# The unit of each parameter of a model, as the function that strips it. A keyword constructor, per-neuron values, and
# the values of a sweep all read this one table. A parameter that is not in the table is stripped by its own dimension.
_parameter_units(::Type) = (;)
@inline function _plain(::Type{M}, params::NamedTuple{K}) where {M, K}
    strip = NamedTuple{K}(merge(map(_ -> to_canonical, params), _parameter_units(M)))
    return map((f, x) -> f(x), strip, params)
end
_like(default) = to_canonical                               # for a parameter of `@neuron`; `default()` may have a unit
_unit(::Val) = nothing                                      # `_unit(Val(:ms))` is that unit, once `Unitful` is loaded

# What a weight is depends on the synapse: a voltage jump, a current or a conductance. Weights are stored without their
# unit, so a connectome, drive, table or learning rule also keeps the kind that the unit named.
@enum WeightKind::UInt8 any_weight voltage_weight current_weight conductance_weight      # `any`: plain numbers
_weight_kind(x) = any_weight                                # of a value
_given(x) = any_weight                                      # of what stores the values
_unit_name(k::WeightKind) = ("plain numbers", "mV", "pA", "nS")[Int(k) + 1]
function _join_kinds(a::WeightKind, b::WeightKind)
    (a === b || b === any_weight) && return a
    a === any_weight && return b
    throw(ArgumentError("weights mix $(_unit_name(a)) and $(_unit_name(b))"))
end
_check_kind(given::WeightKind, taken::WeightKind, giver, taker) =
    any_weight in (given, taken) || given === taken ? nothing : _kind_error(given, taken, giver, taker)
@noinline function _kind_error(given, taken, giver, taker)
    name(x) = x isa String ? x : "a $(nameof(typeof(x)))"
    throw(ArgumentError("$(name(taker)) takes weights in $(_unit_name(taken)), but $(name(giver)) gives them in $(_unit_name(given))"))
end
# The weight `x` for a synapse that takes `kind`; constant `kind`s leave one branch.
@inline _to_kind(kind::WeightKind, x) =
    kind === voltage_weight ? to_voltage(x) : kind === current_weight ? to_current(x) :
    kind === conductance_weight ? to_conductance(x) : to_weight(x)

"""
    with_units(sol)

The solution `sol` with a `Unitful` unit on every result: `dt` and `tspan` in ms, and each recorded or final variable
in its unit in Dewdrop (`V` in mV, `itot` in pA, `gtot` in nS, and so on). [`firing_rate`](@ref), [`raster`](@ref), and
the other functions that read a solution then return quantities too:

```julia
using Unitful
sol = with_units(solve(net, FixedStep(0.1u"ms"); record = (V = Trace(:V), spikes = Spikes())))
uconvert.(u"Hz", firing_rate(sol))
times, ids = raster(sol)                # times in ms
sol.record.V.data                       # mV
```

Variables that get a unit are copied. Counts, positions, and variables whose unit Dewdrop does not know, such as those
of a [`Probe`](@ref) or an additional state of your own model, stay plain numbers. Needs `Unitful`.
"""
with_units(sol) = throw(
    ArgumentError(
        "with_units takes the solution of a run, and needs the package Unitful: add `using Unitful` (got $(nameof(typeof(sol))))"
    )
)
export with_units

# The parameters of a constructor as floats of one type. `promote` first: an integer then takes the type of
# the floats beside it, so `Float32` parameters stay `Float32`. Integers alone skip it: `UInt64`, the common type
# of `UInt(200)` and `-70`, holds no -70.
@inline function _promote_float(xs...)
    T = promote_type(map(typeof, xs)...)
    return T <: Union{Integer, Rational} ? map(x -> convert(float(T), x), xs) : map(float, promote(xs...))
end
