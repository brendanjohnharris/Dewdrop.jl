# * SynapticInput: a stimulus that arrives through a synapse. The other sources (PoissonSource.jl) scatter the spikes
# of virtual neurons through a connectome. Here a `:kick` stimulus gives the weight that reaches each neuron in each
# step. The kernels evaluate it where another synapse reads its delay ring, with the context of the cell's other
# stimuli, so it needs no scatter, launch, or array of events, and draws on the stream of the batch member.

"""
    SynapticInput(synapse, stimulus, targets)

An external input that arrives through a synapse. In each step, `stimulus` gives the weight delivered to each neuron of
the range `targets`, and `synapse` turns it into a conductance, a current, or a voltage jump, with its own decay and
reversal potential. The `stimulus` is one that would otherwise kick the voltage: a [`PoissonDrive`](@ref), an
[`InhomogeneousPoisson`](@ref), a [`FunctionalKick`](@ref), or a `TimedArray(data; as = :kick)`. Its values are plain
numbers in the unit of the synapse's weights.

Attach it with [`drive!`](@ref), or as `Projection(SynapticInput(…), Dewdrop._empty_csr(arch, N))`.

The stimulus gives the values it would give in `stimuli =`. Its arrays and functions are indexed by the neuron in the
whole network, not in `targets`, and its random draws depend on its seed, the step, the neuron, and the member of a
batch. Neurons and members thus receive independent events, while two inputs whose stimuli have the same type, seed, and
rate receive the same events.
For sources that each reach several neurons, see [`PoissonSource`](@ref).
"""
struct SynapticInput{S <: AbstractSynapseModel, ST} <: AbstractSynapseModel
    synapse::S
    stimulus::ST
    targets::UnitRange{Int}
    function SynapticInput(synapse::AbstractSynapseModel, stimulus, targets::AbstractUnitRange{<:Integer})
        stim_point(typeof(_check_stimulus(stimulus))) === Val(:kick) || throw(
            ArgumentError(
                "a SynapticInput takes a stimulus that kicks the voltage (a PoissonDrive, InhomogeneousPoisson, " *
                    "FunctionalKick, or TimedArray(…; as = :kick)), not a $(nameof(typeof(stimulus)))"
            )
        )
        return new{typeof(synapse), typeof(stimulus)}(synapse, stimulus, targets)
    end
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
_input_state(s::SynapticInput, conn, inner) = SynapticInputState(inner, s.stimulus, s.targets, conn, inner.buf)
function Adapt.adapt_structure(to, s::SynapticInputState)      # `buf` as in `PoissonSourceState`
    inner = adapt(to, s.inner)
    return SynapticInputState(inner, adapt(to, s.stimulus), s.targets, adapt(to, s.conn), inner.buf)
end
_make_synstate(arch, s::SynapticInput, conn, ::Type{T}, N, dt) where {T} =
    _input_state(s, conn, _make_synstate(arch, s.synapse, conn, T, N, dt))
_make_batched_synstate(arch, s::SynapticInput, conn, ::Type{T}, N, B, dt, over) where {T} =
    _input_state(s, conn, _make_batched_synstate(arch, s.synapse, conn, T, N, B, dt, over))
_step_limit(s::SynapticInputState, nsteps) = _step_limit(s.stimulus, nsteps)
@inline _syn_acc(s::SynapticInputState) = _syn_acc(s.inner)

# the weight that arrives in the cell of context `x` (`stim_ctx`)
@inline _arriving(s::SynapticInputState, x) = x.i in s.targets ? oftype(x.v, stim_kick(s.stimulus, x)) : zero(x.v)
@inline _syn_one(s::SynapticInputState, x, vj, gtot, itot) =
    _syn_apply(_syn_couple(typeof(s.inner.model)), s.inner, x.i, _arriving(s, x), x.v, vj, gtot, itot)
@inline _bsyn_one(s::SynapticInputState, x, vj, gtot, itot) =
    _bsyn_apply(_syn_couple(typeof(s.inner.model)), s.inner, x.i, x.b, _arriving(s, x), x.v, vj, gtot, itot)

# Serial and Turbo: broadcast into every accumulator, or into `V` for a voltage-jump synapse
@inline _arriving_bc(s, m, v, i, n, t, dt) = _arriving(s, stim_ctx(m, v, i, 1, n, t, dt, 0))
@inline function _arrive!(a, s, integ)
    V = integ.state.state.V
    a .+= _arriving_bc.(Ref(s), Ref(integ.model), V, eachindex(V), integ.n, _step_time(integ), integ.dt)
    return nothing
end
@inline _deliver!(s::SynapticInputState, integ) = _foreach_tuple!(_arrive!, values(s.inner.acc), s, integ)
@inline _deliver_jump!(s::SynapticInputState, integ) =
    _syn_couple(typeof(s.inner.model)) === Val(:jump) ? _arrive!(integ.state.state.V, s, integ) : nothing
@inline _accumulate!(s::SynapticInputState, gtot, itot, V) = _accumulate!(s.inner, gtot, itot, V)
@inline _decay!(s::SynapticInputState) = _decay!(s.inner)
