# * SynapticInput: a stimulus that arrives through a synapse. The other sources (PoissonSource.jl) scatter the spikes
# of virtual neurons through a connectome. Here a `:kick` stimulus gives the weight that reaches each neuron in each
# step. The kernels evaluate it where another synapse reads its delay ring, with the context of the cell's other
# stimuli, so it needs no scatter, launch, or array of events, and draws on the stream of the batch member.

"""
    SynapticInput(synapse, stimulus, targets)

An external input that arrives through a synapse. Each step evaluates `stimulus` once per neuron in `targets`.
The `synapse` turns that weight into a conductance, a current, or a voltage jump, with its own decay and
reversal potential. The `stimulus` is one that would otherwise kick the voltage: a [`PoissonDrive`](@ref), an
[`InhomogeneousPoisson`](@ref), a [`FunctionalKick`](@ref), or a `TimedArray(data; as = :kick)`. Its values are plain
numbers in the unit of the synapse's weights, converted to the float type of the neurons. Give a weight without a unit:
a [`PoissonDrive`](@ref) reads one with a unit as a voltage.

Attach it with [`drive!`](@ref), or give it to a [`DewdropNetwork`](@ref) as a `projection`.

The stimulus gives the values it would give in `stimuli =`. Its arrays and functions are indexed by the neuron in the
whole network, not in `targets`, and its random draws depend on its seed, the step, the neuron, and the member of a
batch. Neurons and members thus receive independent events, while two inputs whose stimuli have the same type and seed
draw from one stream: at equal rates they receive the same events (one release that opens two kinds of receptor), and
at different rates a neuron receives no more events in a step from the slower than from the faster. Give independent
inputs different seeds, as [`drive!`](@ref) does for those left at seed 0. An input shares a stream in the same way
with a [`PoissonDrive`](@ref) of the same seed that is the `drive` of the network.
For sources that each reach several neurons, see [`PoissonSource`](@ref).
"""
struct SynapticInput{S <: AbstractSynapseModel, ST} <: AbstractSynapseModel
    synapse::S
    stimulus::ST
    targets::UnitRange{Int}
    SynapticInput(synapse::AbstractSynapseModel, stimulus, targets::AbstractUnitRange{<:Integer}) =
        new{typeof(synapse), typeof(stimulus)}(synapse, _check_input_stimulus(stimulus), targets)
end
SynapticInput(::AbstractSynapseModel, stimulus, targets) = throw(
    ArgumentError(
        "the targets of a SynapticInput are consecutive neurons, such as 1:N or 5:8, not a $(typeof(targets)); for " *
            "another set, use an input for each run of neurons, or an InhomogeneousPoisson whose rate is zero elsewhere"
    )
)
function _check_input_stimulus(stimulus)
    stim_point(typeof(_check_stimulus(stimulus))) === Val(:kick) || throw(
        ArgumentError(
            "a SynapticInput takes a stimulus that kicks the voltage (a PoissonDrive, InhomogeneousPoisson, " *
                "FunctionalKick, or TimedArray(…; as = :kick)), not a $(nameof(typeof(stimulus)))"
        )
    )
    return stimulus
end
export SynapticInput

is_source_synapse(::SynapticInput) = true
_upload_projection(p::Projection{<:SynapticInput}, arch) =
    Projection(SynapticInput(p.synapse.synapse, stim_upload(p.synapse.stimulus, arch), p.synapse.targets), p.conn, p.plasticity)

function _check_synapse(s::SynapticInput, N, nsteps, dt)
    issubset(s.targets, 1:N) ||
        throw(ArgumentError("a SynapticInput has targets $(s.targets), but the network has neurons 1:$N"))
    return stim_validate(s.stimulus, N, nsteps, dt)
end

# The state of a single or batched run: that of the wrapped synapse, whose delay ring stays empty, and the stimulus.
struct SynapticInputState{IS <: AbstractSynapseState, ST, C, BUF} <: AbstractSynapseState
    inner::IS
    stimulus::ST
    targets::UnitRange{Int}
    conn::C          # empty: the scatter of the network's spikes finds no edges
    buf::BUF         # === inner.buf
end
_input_state(s::SynapticInput, conn, inner) =
    SynapticInputState(inner, s.stimulus, s.targets, conn, inner.buf)
function Adapt.adapt_structure(to, s::SynapticInputState)      # `buf` as in `PoissonSourceState`
    inner = adapt(to, s.inner)
    return SynapticInputState(inner, adapt(to, s.stimulus), s.targets, adapt(to, s.conn), inner.buf)
end
_make_synstate(arch, s::SynapticInput, conn, ::Type{T}, N, dt) where {T} =
    _input_state(s, conn, _make_synstate(arch, s.synapse, conn, T, N, dt))
_make_batched_synstate(arch, s::SynapticInput, conn, ::Type{T}, N, B, dt, over) where {T} =       # the ring is never read
    _input_state(s, conn, _make_batched_synstate(arch, s.synapse, conn, T, N, B, dt, over; ringrows = 0))
_step_limit(s::SynapticInputState, nsteps) = _step_limit(s.stimulus, nsteps)
_check_rates(s::SynapticInputState, columns, dt) = _check_rates(s.stimulus, columns, dt)
@inline _syn_acc(s::SynapticInputState) = _syn_acc(s.inner)

# Only targets take part. Even adding zero to a non-target can change the sign of its voltage or current.
@inline _arriving(stimulus, x) = oftype(x.v, stim_kick(stimulus, x))
@inline function _syn_one(s::SynapticInputState, x, vj, gtot, itot)
    x.i in s.targets || return (vj, gtot, itot)
    return _syn_apply(_syn_couple(typeof(s.inner.model)), s.inner, x.i, _arriving(s.stimulus, x), x.v, vj, gtot, itot)
end
@inline function _bsyn_one(s::SynapticInputState, x, vj, gtot, itot)
    x.i in s.targets || return (vj, gtot, itot)
    return _bsyn_apply(_syn_couple(typeof(s.inner.model)), s.inner, x.i, x.b, _arriving(s.stimulus, x), x.v, vj, gtot, itot)
end

@inline _transmission(s::SynapticInputState) = s.inner
@inline _shared_arrivals(s::SynapticInputState) = length(_syn_acc(s)) > 1
@inline function _arrivals(s, integ)
    step = _StimStep(integ, s.stimulus)
    V = view(integ.state.state.V, s.targets)
    return Base.broadcasted(_stim_at, _arriving, step, V, s.targets)
end
@inline _target_views(acc, r) = map(a -> view(a, r), acc)
@inline function _deliver_to!(s::SynapticInputState, acc, integ)
    due = _arrivals(s, integ)
    if _shared_arrivals(s)
        weights = view(integ.arrivals, s.targets)
        weights .= due
    else
        weights = due
    end
    return _foreach_tuple!(_add_arrivals!, _target_views(acc, s.targets), weights)
end

@inline function _accumulate!(s::SynapticInputState, gtot, itot, V)
    r = s.targets
    acc = _target_views(values(_syn_acc(s)), r)
    return _accumulate!(s.inner, view(gtot, r), view(itot, r), view(V, r), acc)
end
@inline _decay!(s::SynapticInputState) = _decay!(s.inner)
