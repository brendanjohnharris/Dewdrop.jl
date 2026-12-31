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
struct SynapticInputState{IS <: AbstractSynapseState, ST, C, BUF, J} <: AbstractSynapseState
    inner::IS
    stimulus::ST
    targets::UnitRange{Int}
    conn::C          # empty: the scatter of the network's spikes finds no edges
    buf::BUF         # === inner.buf
    jump::J          # Serial and Turbo: the voltage jumps of the step, for a voltage-jump synapse; else `nothing`
end
_input_state(s::SynapticInput, conn, inner, jump = nothing) =
    SynapticInputState(inner, s.stimulus, s.targets, conn, inner.buf, jump)
function Adapt.adapt_structure(to, s::SynapticInputState)      # `buf` as in `PoissonSourceState`
    inner = adapt(to, s.inner)
    return SynapticInputState(inner, adapt(to, s.stimulus), s.targets, adapt(to, s.conn), inner.buf, adapt(to, s.jump))
end
function _make_synstate(arch, s::SynapticInput, conn, ::Type{T}, N, dt) where {T}
    jump = _syn_couple(typeof(s.synapse)) === Val(:jump) ? fill!(allocate(arch, T, Int(N)), zero(T)) : nothing
    return _input_state(s, conn, _make_synstate(arch, s.synapse, conn, T, N, dt), jump)
end
_make_batched_synstate(arch, s::SynapticInput, conn, ::Type{T}, N, B, dt, over) where {T} =       # the ring is never read
    _input_state(s, conn, _make_batched_synstate(arch, s.synapse, conn, T, N, B, dt, over; ringrows = 0))
_step_limit(s::SynapticInputState, nsteps) = _step_limit(s.stimulus, nsteps)
_check_rates(s::SynapticInputState, columns, dt) = _check_rates(s.stimulus, columns, dt)
@inline _syn_acc(s::SynapticInputState) = _syn_acc(s.inner)

# the weight that arrives in the cell of context `x` (`stim_ctx`)
@inline _arriving(s::SynapticInputState, x) = _arriving(s.stimulus, s.targets, x)
@inline _arriving(stimulus, targets, x) = x.i in targets ? oftype(x.v, stim_kick(stimulus, x)) : zero(x.v)
@inline _syn_one(s::SynapticInputState, x, vj, gtot, itot) =
    _syn_apply(_syn_couple(typeof(s.inner.model)), s.inner, x.i, _arriving(s, x), x.v, vj, gtot, itot)
@inline _bsyn_one(s::SynapticInputState, x, vj, gtot, itot) =
    _bsyn_apply(_syn_couple(typeof(s.inner.model)), s.inner, x.i, x.b, _arriving(s, x), x.v, vj, gtot, itot)

# Serial and Turbo: broadcast into every accumulator. A voltage-jump synapse takes its jumps before any jump of the
# step reaches `V`, as the kernels do, so a stimulus that reads the voltage gets that of the start of the step.
@inline function _arrivals(s, integ)                           # lazy; a closure, since a `Ref(s)` would allocate
    m, n, t, dt, V = integ.model, integ.n, _step_time(integ), integ.dt, integ.state.state.V
    stimulus, targets = s.stimulus, s.targets
    step = _kick_dt(stimulus, dt)
    return Base.broadcasted((v, i) -> _arriving(stimulus, targets, stim_ctx(m, v, i, 1, n, t, step, 0)), V, eachindex(V))
end
@inline _arrive!(a, s, integ) = (a .+= _arrivals(s, integ); nothing)
@inline _deliver!(s::SynapticInputState, integ) = _foreach_tuple!(_arrive!, values(s.inner.acc), s, integ)
@inline _stage_jump!(s::SynapticInputState, integ) = s.jump === nothing ? nothing : (s.jump .= _arrivals(s, integ); nothing)
@inline _deliver_jump!(s::SynapticInputState, integ) = s.jump === nothing ? nothing : (integ.state.state.V .+= s.jump; nothing)
@inline _accumulate!(s::SynapticInputState, gtot, itot, V) = _accumulate!(s.inner, gtot, itot, V)
@inline _decay!(s::SynapticInputState) = _decay!(s.inner)
