@testsnippet Rebuilding begin
    using Adapt, JLArrays
    import Dewdrop as D

    struct Device <: D.AbstractArchitecture end
    D.array_type(::Device) = JLArray

    abstract type Cell{T} <: D.AbstractNeuronModel end
    D.float_type(::Cell{T}) where {T} = T
    D.statevars(::Type{<:Cell}) = (:V, :refrac)
    D.threshold(::Cell, V) = V ≥ 10
    D.reset_value(m::Cell) = zero(m.τ)
    D.refractory(m::Cell) = zero(m.τ)
    D.membrane_step(m::Cell, V, g, i, dt) = D._coba_step(V, zero(V), gain(m), m.τ, g, i, dt)

    const calls = Ref(0)
    struct Scaled{T} <: Cell{T}
        τ::T
        gain::T
        Scaled{T}(τ, percent) where {T} = (calls[] += 1; new{T}(τ, percent / 100))
    end
    Scaled(τ::T, percent) where {T} = Scaled{T}(τ, percent)
    gain(m::Scaled) = m.gain

    struct Derived{T} <: Cell{T}
        τ::T
        decay::T
        Derived(τ::T) where {T} = new{T}(τ, exp(-T(0.1) / τ))
    end
    D.membrane_step(m::Derived, V, g, i, dt) = i + (V - i) * m.decay

    struct Table{T, A} <: Cell{T}
        τ::T
        levels::A
        Table(τ, levels) = (calls[] += 1; new{typeof(τ), typeof(levels)}(τ, levels ./= 100))
    end
    gain(m::Table) = @inbounds m.levels[1]

    struct Inner{T} <: Cell{T}
        τ::T
        Inner{T}(τ) where {T} = new{T}(τ)
    end
    gain(m::Inner) = one(m.τ)

    scaled(τ) = Scaled(τ, 80)
    table(τ) = Table(τ, [oftype(τ, 80)])
    inner(τ) = Inner{typeof(τ)}(τ)
    net(m, arch = D.CPU(); input = 20) = DewdropNetwork(m, 2; input, tspan = (0, 200), arch)
    alg = FixedStep(0.1)
    run(x; kw...) = solve(x, alg; progress = false, kw...)
    spikes(n) = Array(run(n).spike_count)
    modes = (:auto, :fused, :multirun, :block)
end

@testitem "respec and input sweeps keep the uploaded model even with a user adaptation" tags = [:fast] setup = [Rebuilding] begin
    Adapt.@adapt_structure Table
    m = table(10.0)
    for arch in (D.CPU(), Device())
        n = net(m, arch)
        before = Array(n.model.levels)
        calls[] = 0
        @test D._respec(n; tspan = (0, 2)).model === n.model
        @test all(member -> member.model === n.model, batch(n; input = [1, 2]).members)
        @test calls[] == 0
        @test Array(n.model.levels) == before
    end
end

@testitem "a precision change follows the field declarations and keeps independent parameters" tags = [:fast] begin
    using ForwardDiff, Adapt, JLArrays
    import Dewdrop as D
    struct Tagged{Tag, N, T, U, A <: AbstractVector{T}}
        xs::NTuple{N, U}
        data::A
        weights::AbstractVector{T}
        parameter::Real
    end
    struct Holder{M}
        model::M
        indices::Vector{Int}
    end
    struct Fixed
        x::Float64
    end
    struct Loose{T}
        x::T
        other::T
    end
    struct Readings{T}
        first::Union{Nothing, T}
        all::AbstractArray{T}
    end
    struct FixedArray <: D.AbstractNeuronModel
        x::Vector{Float64}
    end
    struct Labels{T}
        gain::T
        ids::Vector{Real}
    end
    data = [0.8, 0.4]
    tagged = Tagged{:fast, 2, Float64, Float64, typeof(data)}((0.3, 0.7), data, data, 0.2)
    holder = Holder(tagged, [1, 2])
    f = convertfloat(Float32, holder)
    @test f.model isa Tagged{:fast, 2, Float32, Float32, Vector{Float32}}
    @test f.model.xs === (0.3f0, 0.7f0)
    @test f.model.data == f.model.weights == Float32.(data)
    @test f.model.parameter === 0.2f0
    @test f.indices === holder.indices
    @test convertfloat(Float32, f) === f
    @test convertfloat(Float32, Loose{Real}(1.0, 2)) === Loose{Real}(1.0f0, 2)
    @test convertfloat(Float32, Readings(1.0, data)) isa Readings{Float32}
    labels = Labels(1.0, Real[1, 2])
    @test convertfloat(Float32, labels).ids === labels.ids
    table = [(1, 0.1) (2, 0.2)]
    @test convertfloat(Float32, table) isa Matrix{Tuple{Int, Float32}}
    @test convertfloat(Float64, table) === table
    @test Tuple(convertfloat(Float32, Real[1, 2.0, 3.0])) === (1, 2.0f0, 3.0f0)
    @test_throws "Adapt.adapt_structure" adapt(JLArray, FixedArray(data))
    @test_throws ArgumentError convertfloat(Float32, Fixed(0.1))
    @test_throws "Dewdrop.convertfloat" convertfloat(Float32, Fixed(0.1))
    @test_throws ArgumentError D.rebuild(Fixed, (; y = 1.0))
    lif(t) = LIF(t, zero(t), one(t), zero(t), one(t), zero(t))
    for t in (big"10.0", ForwardDiff.Dual(10.0, 1.0), 10.0f0, 10.0)
        h = Heterogeneous(lif(t); τ = [t * 2])
        @test D._resolve(h, 1).τ == 2t
        @test only(batch(lif(t); τ = [t * 2]).members).τ == 2t
    end
    @test ForwardDiff.derivative(t -> D._resolve(Heterogeneous(lif(t); τ = [2t]), 1).τ, 10.0) == 2
end

