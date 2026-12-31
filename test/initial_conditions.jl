@testsnippet InitialConditions begin
    using Statistics

    # A quadratic integrate-and-fire neuron has no leak reversal, hence no field `EL`.
    struct ResetRestingIF{T} <: Dewdrop.AbstractNeuronModel
        τ::T
        Vθ::T
        Vr::T
    end

    Dewdrop.statevars(::Type{<:ResetRestingIF}) = (:V, :refrac)

    Dewdrop.float_type(::ResetRestingIF{T}) where {T} = T

    Dewdrop.membrane_step(m::ResetRestingIF, V, gtot, itot, dt) = V + dt * (V^2 + itot) / m.τ

    Dewdrop.threshold(m::ResetRestingIF, V) = V ≥ m.Vθ

    Dewdrop.reset_value(m::ResetRestingIF) = m.Vr

    Dewdrop.refractory(::ResetRestingIF{T}) where {T} = zero(T)
end

# Randomized / explicit initial membrane potential (`v0` kwarg to `init`/`solve`).
# `nothing` keeps the synchronous EL default; a `(lo, hi)` tuple draws per-neuron uniform
# initial conditions from the counter-based RNG (deterministic, reproducible) which breaks
# the initial synchrony that otherwise traps strongly-driven balanced networks.
@testitem "randomized initial conditions (v0)" tags = [:fast] setup = [InitialConditions] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    prob = DewdropNetwork(m, 200; input = 0.0, tspan = (0.0, 1.0))

    # default: synchronous EL
    @test all(==(0.0), init(prob, FixedStep(0.1)).state.state.V)

    # scalar clamp
    @test all(==(5.0), init(prob, FixedStep(0.1); v0 = 5.0).state.state.V)

    # uniform-random in [lo, hi): in-range and genuinely spread
    V = init(prob, FixedStep(0.1); v0 = (10.0, 20.0)).state.state.V
    @test all(v -> 10.0 ≤ v < 20.0, V)
    @test std(V) > 1.0

    # reproducible (same seed) and seed-sensitive (different seed)
    @test V == init(prob, FixedStep(0.1); v0 = (10.0, 20.0)).state.state.V
    @test V != init(prob, FixedStep(0.1); v0 = (10.0, 20.0), v0_seed = UInt64(99)).state.state.V

    # explicit vector copied verbatim
    vv = collect(range(0.0, 19.0; length = 200))
    @test init(prob, FixedStep(0.1); v0 = vv).state.state.V == vv
    @test_throws DimensionMismatch init(prob, FixedStep(0.1); v0 = vv[1:3])          # the others would start at 0
    @test_throws DimensionMismatch init(prob, FixedStep(0.1); v0 = [vv; 0.0])

    # forwards through `solve` and the run still completes
    sol = solve(prob, FixedStep(0.1); v0 = (10.0, 20.0))
    @test sol.nsteps == 10
end

@testitem "default V of a model without a field `EL`: its reset voltage" setup = [InitialConditions] begin
    q = ResetRestingIF(10.0, 5.0, -1.0)
    net(model, N = 2; kw...) = DewdropNetwork(model, N; input = 1.0, tspan = (0.0, 50.0), kw...)
    V(args...; kw...) = init(net(args...), FixedStep(0.1); kw...).state.state.V
    @test V(q) == [-1.0, -1.0]
    @test V(q; v0 = 0.5) == [0.5, 0.5]
    @test V(q; batch = 2) == fill(-1.0, 2, 2)
    @test V(q; batch = 2, model_overrides = (; Vr = [-1.0, -2.0])) == [-1.0 -2.0; -1.0 -2.0]
    @test V(Heterogeneous(q; Vr = [-1.0, -2.0])) == [-1.0, -2.0]
    lif = LIF(; τ = 20.0, EL = 3.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0)
    nb = network(; tspan = (0.0, 50.0))
    population!(nb, :Q, q, 2); population!(nb, :L, lif, 2)
    @test init(build(nb), FixedStep(0.1)).state.state.V == [-1.0, -1.0, 3.0, 3.0]

    counts(; kw...) = solve(net(q), FixedStep(0.1); progress = false, kw...).spike_count
    @test counts(; backend = Serial()) == counts(; backend = Fused()) == counts(; batch = 2)[:, 1]
    @test all(>(0), counts())
end
