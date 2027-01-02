@testsnippet Synapses begin
    struct _CellTimes                                                 # a time constant for each neuron
        values::Vector{Float64}
    end

    Dewdrop.synapse_decay(s::CurrentSynapse{_CellTimes}, dt) = exp.(-dt ./ s.τ.values)
end

# Current-based (CUBA) exponential synapse: a delivered spike of weight `w` adds
# `w` to the postsynaptic synaptic current, which decays with time constant `τ` and feeds
# the neuron's input current directly.
@testitem "current synapse (CUBA): decay + PSC" tags = [:fast] setup = [Synapses] begin
    let
        syn = CurrentSynapse(τ = 5.0)
        dt = 0.1
        decay = Dewdrop.synapse_decay(syn, dt)
        @test decay ≈ exp(-dt / 5.0)

        # single-synapse post-synaptic current (PSC): one presynaptic spike delivers weight w at
        # the delayed step into the synaptic current, which then decays exponentially. Exercises
        # the ring buffer + synapse decay together.
        arch = Dewdrop.CPU()
        buf = Dewdrop.DelayBuffer(arch, Float64, 1, 20)
        Dewdrop.deposit!(buf, 0, 1, 1.0, 10)         # weight 1.0, delay 10 steps
        Isyn = 0.0
        trace = Float64[]
        for t in 0:200
            Isyn *= decay
            Isyn += Dewdrop.collect_due!(buf, t)[1]
            push!(trace, Isyn)
        end
        @test all(iszero, trace[1:10])               # silent before the delayed arrival
        @test trace[11] ≈ 1.0                        # instantaneous jump on arrival (step 10)
        for k in 1:50
            @test trace[11 + k] ≈ exp(-k * dt / 5.0) # exact exponential decay afterwards
        end
    end
end

@testitem "integer parameters of a synapse become floats" tags = [:fast] setup = [Synapses] begin
    @test ConductanceSynapse(; τ = UInt(2), Erev = -1 // 2) === ConductanceSynapse(2.0, -0.5)
    dual = (; τr = 1, τd = 5, Erev = 0)
    synapses = (
        (CurrentSynapse, (; τ = 5)), (ConductanceSynapse, (; τ = 5, Erev = 0)),
        (DualExpSynapse, dual), (FrozenDualExpSynapse, dual),
    )
    @testset "$synapse" for (synapse, p) in synapses
        @test synapse(; p...) === synapse(; map(Float64, p)...)
        @test synapse(; map(Float32, p)...) isa synapse{Float32}
        for name in keys(p)
            @test synapse(; p..., name => Float32(p[name])) === synapse(; map(Float32, p)...)
        end
    end
end

@testitem "the coefficients of a synapse are those of its own `synapse_decay`" tags = [:fast] setup = [Synapses] begin
    lif = LIF(; τ = 1.0, EL = 0.0, Vθ = 10.0, Vr = 0.0, R = 1.0, tref = 0.0)
    projection = Projection(CurrentSynapse(_CellTimes([1.0, 2.0])), Dewdrop._empty_csr(Dewdrop.CPU(), 2))
    integ = init(DewdropNetwork(lif, 2; input = 0.0, tspan = (0.0, 1.0), projection), FixedStep(1.0); backend = Fused())
    integ.syns[1].acc.Isyn .= 1
    step!(integ)
    @test integ.syns[1].acc.Isyn ≈ exp.([-1.0, -0.5])

    decay(synapse, T, dt) = Dewdrop._syn_coeffs(synapse, T(dt), T).decay
    for synapse in (τ -> CurrentSynapse(; τ), τ -> ConductanceSynapse(; τ, Erev = oftype(τ, 0)))
        @test decay(synapse(5.3), Float32, 0.1) === decay(synapse(5.3f0), Float32, 0.1)     # a `Float32` network computes in `Float32`
        @test decay(synapse(70_000.0), Float16, 1000) ≈ exp(-1 / 70) rtol = 1.0e-3             # beyond the range of `Float16`
    end
end

@testitem "a synapse with any number of variables runs on every backend" begin
    import Dewdrop as D
    struct Channels{K} <: D.AbstractSynapseModel end
    D._syn_accumulators(::Type{Channels{K}}) where {K} = ntuple(j -> Symbol(:x, j), K)
    D._syn_couple(::Type{<:Channels}) = Val(:current)
    D._syn_coeffs(::Channels, dt, ::Type{T}) where {T} = (; decay = T(0.9))
    D._syn_membrane(::Channels, acc, c, v) = (false, acc[end])
    D._syn_decay(::Channels{K}, acc, c) where {K} = ntuple(j -> acc[j] * c.decay, Val(K))
    m = LIF(; τ = 10.0, EL = 0.0, Vθ = 15.0, Vr = 0.0, R = 1.0, tref = 2.0)
    wiring = fixed_prob(CPU(), 8, 8, 0.5; weight = 1.0, delay = 1.0, seed = 1)
    function run(K; kw...)
        net = DewdropNetwork(m, 8; input = 20.0, tspan = (0.0, 40.0), projection = Projection(Channels{K}(), wiring))
        return solve(net, FixedStep(0.1); kw...).state.state.V
    end
    expected = run(1)
    for K in (1, 2, 3, 34), kw in ((; backend = Serial()), (; backend = Fused()), (; backend = Differentiable()))
        @test run(K; kw...) == expected
    end
end
