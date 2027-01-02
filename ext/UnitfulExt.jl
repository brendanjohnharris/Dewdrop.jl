module UnitfulExt

# Optional Unitful boundary: physical-unit inputs (`τ = 20u"ms"`, `g = 6u"nS"`) are converted
# and stripped to Dewdrop's coherent canonical float system at construction, so the engine state
# stays plain isbits floats (what the GPU path requires). Activated automatically by `using Unitful`.
#
# Canonical system (coherent: the dynamics carry no stray factors):
#   time ms · voltage mV · conductance nS · current pA · capacitance pF · resistance GΩ · rate kHz
#   R·I = GΩ·pA = mV   ·   R·g = GΩ·nS = 1   ·   R·C = GΩ·pF = ms   ·   rate·dt = kHz·ms = 1
#
# `ustrip(unit, x)` converts `x` to `unit` and drops it, throwing a `DimensionError` if `x` has
# the wrong dimension, so a mis-dimensioned input is rejected at the boundary. `float` keeps
# the canonical system in floating point even for integer-valued quantities.

using Dewdrop
using Dewdrop: Record, WeightKind, any_weight, voltage_weight, current_weight, conductance_weight
using StructArrays: StructArray, StructArrays
using Unitful: Unitful, Quantity, NoUnits, DimensionError, Dimensions, ustrip, unit, dimension, @u_str

for (to_unit, u) in (
        :to_time => u"ms", :to_voltage => u"mV", :to_current => u"pA", :to_conductance => u"nS", :to_resistance => u"GΩ",
        :to_capacitance => u"pF", :to_rate => u"kHz", :to_hertz => u"Hz", :to_noise => u"mV/ms^(1//2)", :to_length => u"μm",
        :to_number => NoUnits, :to_steepness => u"mV^-1",
    )
    @eval @inline Dewdrop.$to_unit(x::Quantity) = float(ustrip($u, x))
end
# An array without a quantity is returned as it is. One may also mix quantities and plain numbers.
_has_unit(x) = false
_has_unit(::Quantity) = true
_has_unit(x::Tuple) = any(_has_unit, x)
_has_unit(x::AbstractArray{T}) where {T} = !(T <: Union{Real, Tuple{Vararg{Real}}}) && any(_has_unit, x)
for to_unit in (
        :to_time, :to_voltage, :to_current, :to_conductance, :to_resistance, :to_capacitance, :to_rate, :to_hertz, :to_noise,
        :to_length, :to_number, :to_weight, :to_canonical,
    )
    @eval Dewdrop.$to_unit(x::AbstractArray) = _has_unit(x) ? map(v -> Dewdrop.$to_unit(_bare(v)), x) : x
end
# Beside a quantity in an array literal, Julia turns a plain number into a quantity without a unit.
_bare(x) = x
_bare(x::Quantity{<:Any, <:Any, typeof(NoUnits)}) = ustrip(x)
Dewdrop._unit(::Val{:ms}) = u"ms"
Dewdrop._unit(::Val{:μm}) = u"μm"
@inline Dewdrop._delayval(d::Quantity) = Dewdrop._delayval(Dewdrop.to_time(d))   # a synaptic delay
@inline Dewdrop._edgedelay(d::Quantity) = Dewdrop._edgedelay(Dewdrop.to_time(d))

Dewdrop.convertfloat(::Type{T}, x::Quantity) where {T <: AbstractFloat} = Dewdrop.convertfloat(T, ustrip(x)) * unit(x)

# A synaptic weight's role (voltage jump / current / conductance) is fixed by its own dimension.
function Dewdrop._weight_kind(x::Quantity)
    d = dimension(x)
    d === dimension(u"mV") && return voltage_weight            # delta-synapse voltage jump
    d === dimension(u"pA") && return current_weight            # CUBA current
    d === dimension(u"nS") && return conductance_weight        # COBA conductance
    throw(
        ArgumentError(
            "synaptic weight has dimension $d; expected a voltage (delta), " *
                "current (CUBA), or conductance (COBA)"
        )
    )
end
Dewdrop._weight_kind(x::AbstractArray) =
    _has_unit(x) ? mapreduce(v -> Dewdrop._weight_kind(_bare(v)), Dewdrop._join_kinds, x; init = any_weight) : any_weight
Dewdrop.to_weight(x::Quantity) = Dewdrop._to_kind(Dewdrop._weight_kind(x), x)

# The system is coherent, so mV, ms, pA (and μm for lengths) give the unit of every other dimension.
@generated function _canonical_unit(::Dimensions{D}) where {D}
    power(name) = sum(d.power for d in D if Unitful.name(d) === name; init = 0 // 1)
    L, M, T, I = map(power, (:Length, :Mass, :Time, :Current))
    all(d -> Unitful.name(d) in (:Length, :Mass, :Time, :Current), D) ||
        return :(throw(ArgumentError("Dewdrop has no unit for a quantity of dimension $($(Dimensions{D}()))")))
    return u"mV"^M * u"ms"^(T + 3M) * u"pA"^(I + M) * u"μm"^(L - 2M)       # a volt is kg m² s⁻³ A⁻¹
end
Dewdrop.to_canonical(x::Quantity) = float(ustrip(_canonical_unit(dimension(x)), x))

# A parameter whose default has a unit takes values of that dimension. `default()` is only asked for when a value has a unit.
function Dewdrop._like(default::Function)
    like(x) = x
    function like(x::Quantity)
        d = default()
        d isa Quantity && dimension(x) !== dimension(d) && throw(DimensionError(d, x))
        return Dewdrop.to_canonical(x)
    end
    like(x::AbstractArray) = _has_unit(x) ? map(like, x) : x
    return like
end

# * Results with units
const _UNITS = (; mV = u"mV", ms = u"ms", pA = u"pA", nS = u"nS")
_attach(x, ::Nothing) = x
_attach(x, u::Unitful.Units) = x .* u
_attach(::Nothing, ::Unitful.Units) = nothing
_attach(x::AbstractRange, u::Unitful.Units) = range(first(x) * u; step = step(x) * u, length = length(x))    # the step keeps its bits

_record_unit(r::Record) = r.unit === nothing ? nothing : _UNITS[r.unit]
_record_unit(r::Record{SpikeRate}) = u"ms"^-1
_record_unit(r::Record{Welch}) = r.unit === nothing ? nothing : _UNITS[r.unit]^2 * u"ms"       # power per frequency
_with_units(r::Record) =
    Record(_attach(r.data, _record_unit(r)), r.monitor, r.neurons, _attach(r.times, u"ms"), r.start * u"ms", r.unit)
function _state_with_units(pop::Dewdrop.Population, units)
    cols = StructArrays.components(pop.state)
    attached = map(keys(cols), values(cols)) do name, x
        u = get(units, name, nothing)
        return _attach(x, u === nothing ? u : _UNITS[u])
    end
    return Dewdrop.Population(StructArray(NamedTuple{keys(cols)}(attached)))
end
function Dewdrop.with_units(sol::Union{DewdropSolution, BatchedSolution})
    sol.dt isa Quantity && return sol
    new = (;
        state = _state_with_units(sol.state, sol.units), dt = sol.dt * u"ms", tspan = sol.tspan .* u"ms",
        record = map(_with_units, sol.record),
    )
    return _rebuilt(sol, merge(Dewdrop._fields(sol), new))
end
_rebuilt(::DewdropSolution, fields) = DewdropSolution(fields...)
_rebuilt(::BatchedSolution, fields) = BatchedSolution(fields...)
Dewdrop.with_units(sub::SubSolution) = with_units(sub.parent)[sub.name]
Dewdrop.with_units(sols::AbstractVector) = map(with_units, sols)      # the runs of a batch, one by one
function Dewdrop.with_units(bs::BatchSolution)
    bs.duration isa Quantity && return bs
    return BatchSolution(bs.spike_counts, bs.duration * u"ms", bs.mode, with_units(bs.raw))
end

end # module UnitfulExt
