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

@testitem "a change of precision or a block keeps stored fields without calling a constructor" setup = [Rebuilding] begin
    for make in (scaled, Derived, table, inner)
        a, b = make(10.0), make(5.0)
        direct = net(make(10.0f0))
        nets = net.([a, b])
        calls[] = 0
        @test D._respec(nets[1]; tspan = (1, 10)).model === a
        @test all(n -> n.model === a, batch(nets[1]; input = [19, 20]).members)
        @test only(batch(nets[1]; τ = [10]).members).model === a
        @test spikes(convertfloat(Float32, nets[1])) == spikes(direct)
        @test run(batch(nets); mode = :block).spike_counts == spikes.(nets)
        for mode in (:shared, modes...)
            @test run(batch([nets[1], nets[1]]); mode).spike_counts == fill(spikes(nets[1]), 2)
        end
        @test calls[] == 0
    end
    m = scaled(10.0)
    @test spikes(net(m)) == spikes(net(convertfloat(Float32, m))) == [20, 20]
    @test convertfloat(Float32, m).gain === 0.8f0
    @test convertfloat(Float32, table(10.0)).levels == [0.8f0]
    cached = Derived(0.003)
    @test convertfloat(Float32, cached).decay === Float32(cached.decay)
    nb = network(; tspan = (0, 200))
    population!(nb, :first, m, 2; input = 20)
    nb32 = convertfloat(Float32, nb)
    population!(nb32, :second, scaled(5.0f0), 1; input = 20)
    @test spikes(build(nb)) == [20, 20]
    @test build(nb32).n == 3
end

@testitem "unsafe field changes are refused before initialization or a step" tags = [:fast] setup = [Rebuilding] begin
    for m in (scaled(10.0), Derived(10.0), table(10.0))
        for attempt in (
                () -> Heterogeneous(m; τ = [5.0, 10.0]),
                () -> Heterogeneous(m, (; τ = [5.0, 10.0])),
                () -> batch(net(m); τ = [5.0, 10.0]),
                () -> init(net(m), alg; batch = 2, model_overrides = (; τ = [5 10; 10 5]), v0 = 0),
                () -> run(batch([net(m), net(m)]); model_overrides = (; τ = [5, 10])),
            )
            @test_throws ArgumentError attempt()
            @test_throws "Dewdrop.rebuild" attempt()
        end
        m isa Table && @test m.levels == [0.8]
    end
    # The base happens to survive its constructor. The second override does not.
    @test_throws ArgumentError Heterogeneous(Scaled(10.0, 0); gain = [0.0, 0.8])
    @test_throws "Dewdrop.rebuild" Heterogeneous(scaled(10.0); τ = fill(10.0, 2))

    # A constructor that objects to one of the values says why.
    struct Positive{T} <: Cell{T}
        τ::T
        Positive{T}(τ) where {T} = τ > 0 ? new{T}(τ) : throw(DomainError(τ, "the time constant must be positive"))
    end
    gain(::Positive) = 1.0
    m = Positive{Float64}(10.0)
    @test Heterogeneous(m; τ = [5.0, 10.0]) isa Heterogeneous
    for attempt in (() -> Heterogeneous(m; τ = [5.0, -1.0]), () -> batch(net(m); τ = [5.0, -1.0]))
        @test_throws "the time constant must be positive" attempt()
    end

    # Both overrides work alone. Together they would leave a stale product.
    struct Coupled <: Cell{Float64}
        τ::Float64
        scale::Float64
        product::Float64
        Coupled(τ, scale, product = 0) = new(τ, scale, τ * scale)
    end
    h = Heterogeneous(Coupled(0, 0); τ = [0, 2])
    @test_throws "Dewdrop.rebuild" init(net(h), alg; batch = 2, model_overrides = (; scale = [0, 1]))
end

@testitem "a rebuild method serves per-neuron and per-member changes in every mode" setup = [Rebuilding] begin
    D.rebuild(m::Scaled, fields) = D.rebuild(typeof(m), fields)
    D.rebuild(m::Table, fields) = D.rebuild(typeof(m), fields)
    D.rebuild(::Derived, fields) = Derived(fields.τ)

    JLArrays.allowscalar(false)
    @testset "$make" for make in (scaled, Derived, table, inner)
        m, other = make(10.0), make(5.0)
        nets = net.([m, other])
        own = spikes.(nets)
        @test own[1] != own[2]
        h = Heterogeneous(m; τ = Float32[10, 5])
        @test spikes(net(h)) == first.(own)
        @test spikes(net(MultiModel([m, other], [1, 1]))) == first.(own)
        nb = network(; tspan = (0, 200))
        population!(nb, :slow, m, 1; input = 20)
        population!(nb, :fast, other, 1; input = 20)
        @test spikes(build(nb)) == first.(own)

        swept = batch(nets[1]; τ = Float32[10, 5])
        for members in (swept, batch(nets)), mode in modes
            @test run(members; mode).spike_counts == own
        end
        @test_throws ArgumentError run(swept; mode = :shared)
        for mode in (:shared, modes...)
            @test run(batch(nets[1]; τ = [5, 5]); mode).spike_counts == fill(own[2], 2)
        end
        for arch in (D.CPU(), Device())
            base = net(m, arch)
            @test D._respec(base).model === base.model
            @test spikes(base) == own[1]
            @test spikes(net(h, arch)) == first.(own)
            @test spikes(net(MultiModel([m, other], [1, 1]), arch)) == first.(own)
            cols = run(base; batch = 2, model_overrides = (; τ = [10, 5]))
            @test Array(cols.spike_count) == hcat(own...)
            cells = run(net(h, arch); batch = 2, model_overrides = (; τ = [5 10; 10 5]))
            @test Array(cells.spike_count) == [reverse(first.(own)) first.(own)]
            @test run(batch(base; τ = [10, 5]); mode = :fused).spike_counts == own
            @test run(batch(base; τ = [10, 5]); mode = :block).spike_counts == own
        end
        m isa Table && @test swept.members[2].model.levels === m.levels
        @test (@inferred D._resolve(h, 2)) isa typeof(m)
        bm = D.BatchedModel(h, (; τ = [5, 10]))
        @test (@inferred D._resolve(bm, 2, 1)) isa typeof(m)
        bytes(f, args...) = @allocated f(args...)
        for args in ((D._resolve, h, 2), (D._resolve, bm, 2, 1))
            bytes(args...)
            @test bytes(args...) == 0
        end
    end
    @test D._resolve(Heterogeneous(scaled(10.0); gain = [0.7]), 1) === Scaled(10.0, 70)
    @test D._resolve(Heterogeneous(Derived(10.0); τ = [5]), 1) === Derived(5.0)
end

@testitem "training a derived field gives the same gradient as the equation of an @neuron model" setup = [Rebuilding, Macro] begin
    using ForwardDiff
    D.rebuild(::Derived, fields) = Derived(fields.τ)
    D.threshold_voltage(::Derived) = 10

    τ = ForwardDiff.Dual(5.0, 1.0)
    nb = network(; tspan = (0, 20))
    population!(nb, :direct, MacroLIF(; τ, Vθ = 10, Vr = 0, tref = 0), 1; input = 20)
    population!(nb, :cached, Heterogeneous(Derived(2τ); τ = [τ]), 1; input = 20)
    record = (; spikes = Aggregate(Spikes(; of = :cached), sum))
    sol = solve(build(nb), alg; backend = Differentiable(; β = 0.3), record)
    count = only(sol[:cached].spike_count)
    @test ForwardDiff.partials(count, 1) != 0
    @test count == only(sol[:direct].spike_count)
    @test sum(sol.record.spikes.data) ≈ count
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
        @test D._block_diagonal([n, n]).model === n.model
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
    struct Mixed{T}
        gain::T
        amplitude::Float64
    end
    struct Optional{T}
        x::Union{Nothing, T}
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
    @test_throws "Dewdrop.convertfloat" convertfloat(Float32, FixedArray(data))
    # a field declared as `Float64` stays one, beside fields that follow the network
    @test convertfloat(Float32, Fixed(0.1)) === Fixed(0.1f0)
    @test convertfloat(Float32, Mixed(0.1, 0.1)) === Mixed(0.1f0, Float64(0.1f0))
    @test convertfloat(Float32, Optional(0.1)) === Optional(0.1f0)
    @test convertfloat(Float32, Optional{Float64}(nothing)) === Optional{Float64}(nothing)
    @test_throws ArgumentError D.rebuild(Fixed, (; y = 1.0))
    lif(t) = LIF(t, zero(t), one(t), zero(t), one(t), zero(t))
    for t in (big"10.0", ForwardDiff.Dual(10.0, 1.0), 10.0f0, 10.0)
        h = Heterogeneous(lif(t); τ = [t * 2])
        @test D._resolve(h, 1).τ == 2t
        @test only(batch(lif(t); τ = [t * 2]).members).τ == 2t
    end
    @test ForwardDiff.derivative(t -> D._resolve(Heterogeneous(lif(t); τ = [2t]), 1).τ, 10.0) == 2
end

@testitem "synapse sweeps and changes to learning bounds keep stored parameters" begin
    import Dewdrop as D
    struct Current{Opt} <: D.AbstractSynapseModel
        τ::Float64
        gain::Float64
        Current{Opt}(τ, percent) where {Opt} = new{Opt}(τ, percent / 100)
    end
    D._syn_accumulators(::Type{<:Current}) = (:Isyn,)
    D._syn_couple(::Type{<:Current}) = Val(:current)
    D._syn_coeffs(s::Current, dt, T) = (; decay = T(exp(-dt / s.τ)), s.gain)
    D._syn_membrane(::Current, acc, c, v) = (false, acc[1] * c.gain)
    D._syn_decay(::Current, acc, c) = (acc[1] * c.decay,)
    D.rebuild(m::Current{true}, fields) = D.rebuild(typeof(m), fields)

    struct Rule{Opt} <: D.AbstractPlasticityRule
        Aplus::Float64
        Aminus::Float64
        wmin::Float64
        wmax::Float64
        Rule{Opt}(percent, a, lo, hi) where {Opt} = new{Opt}(percent / 100, a, lo, hi)
    end
    D.trace_decay_pre(::Rule, dt) = exp(-dt / 20)
    D.trace_decay_post(::Rule, dt) = exp(-dt / 20)
    D.rebuild(m::Rule{true}, fields) = D.rebuild(typeof(m), fields)

    m = LIF(10.0, 0.0, 10.0, 0.0, 1.0, 1.0)
    conn = SparseCSR(D.CPU(), [(1, 2, 10.0, steps(1))]; npre = 2, npost = 2)
    net(s; plasticity = nothing) = DewdropNetwork(
        m, 2; input = [30.0, 15.0], tspan = (0, 50), projection = Projection(s, conn; plasticity)
    )
    alg = FixedStep(0.1)
    values = [2.0, 8.0]
    overrides = (; batch = 2, syn_overrides = ((; τ = values),))
    bad = net(Current{false}(5, 80))
    @test_throws ArgumentError init(bad, alg; overrides...)
    @test_throws "Dewdrop.rebuild" init(bad, alg; overrides...)
    # A coefficient sweep leaves the fields alone.
    @test init(bad, alg; batch = 2, syn_overrides = ((; decay = [0.8, 0.9]),)).n == 0
    volts(s; kw...) = solve(net(s), alg; record = (; v = Trace(:V)), progress = false, kw...).record.v.data
    own = [volts(Current{true}(τ, 80)) for τ in values]
    @test own[1] != own[2]
    @test volts(Current{true}(5, 80); overrides...) == stack(own; dims = 2)
    learn(rule) = init(net(CurrentSynapse(5.0); plasticity = rule), alg; progress = false)
    @test_throws ArgumentError learn(Rule{false}(20, 0.1, 0, Inf))
    @test_throws "Dewdrop.rebuild" learn(Rule{false}(20, 0.1, 0, Inf))
    bounded = Rule{false}(20, 0.1, 0, 12)
    @test only(learn(bounded).syns).rule === bounded
    r = Rule{true}(20, 0.1, 0, Inf)
    fitted = only(learn(r).syns).rule
    @test isfinite(fitted.wmax) && fitted.Aplus === 0.2
    direct = Rule{true}(20, 0.1, 0, fitted.wmax)
    @test fitted === direct
    weights(ig) = (solve!(ig); only(ig.syns).weight)
    @test weights(learn(r)) == weights(learn(direct)) != conn.weight
end

@testitem "checking the values of many neurons copies the arrays of a model once" begin
    import Dewdrop as D
    struct Tabulated{T} <: D.AbstractNeuronModel
        τ::T
        table::Vector{T}
    end
    struct Flipped{T} <: D.AbstractNeuronModel              # its constructor changes the array in place
        τ::T
        table::Vector{T}
        Flipped(τ::T, table) where {T} = (table .*= -1; new{T}(τ, table))
    end
    D.float_type(::Union{Tabulated{T}, Flipped{T}}) where {T} = T
    m, τ = Tabulated(10.0, rand(10_000)), rand(1000)
    Heterogeneous(m; τ)
    @test @allocated(Heterogeneous(m; τ)) < 20 * sizeof(m.table)
    table = [1.0]
    for n in 1:2
        @test_throws "its constructor changes them" Heterogeneous(Flipped(1.0, table); τ = ones(n))
        @test abs(only(table)) == 1
    end
end
