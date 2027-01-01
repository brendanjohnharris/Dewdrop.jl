@testsnippet Neurons begin
    # a neuron model that offers its leak reversal as a property alone
    struct _Leaky <: Dewdrop.AbstractNeuronModel
        rest::Float64
    end

    Base.getproperty(m::_Leaky, s::Symbol) = s === :EL ? getfield(m, :rest) : getfield(m, s)

    Base.propertynames(::_Leaky) = (:rest, :EL)

    Dewdrop.reset_value(::_Leaky) = -70.0
end

# The LIF neuron model and its exact subthreshold propagator.
# Units (plain floats, consistent): time ms, V mV, R MΩ, I nA (so R·I is mV).
@testitem "LIF model + exact subthreshold propagator" tags = [:fast] setup = [Neurons] begin
    let
        m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)

        @test Dewdrop.statevars(m) == (:V, :refrac)
        @test Dewdrop.float_type(m) === Float64
        @test Dewdrop.threshold(m, -49.0) == true
        @test Dewdrop.threshold(m, -51.0) == false
        @test Dewdrop.reset_value(m) == -60.0
        @test Dewdrop.refractory(m) == 2.0

        # asymptote V∞ = EL + R·I
        @test Dewdrop.asymptote(m, 0.1) ≈ -60.0      # -70 + 100*0.1
        @test Dewdrop.asymptote(m, 0.0) ≈ -70.0

        # THE correctness anchor: iterating the exact linear propagator reproduces the
        # analytic exponential relaxation V(t) = V∞ + (V0 - V∞)·exp(-t/τ) to ~machine
        # precision at every step (constant sub-rheobase input, so no threshold crossing).
        I = 0.1                                       # R·I = 10 < (Vθ-EL) = 20  → sub-rheobase
        V∞ = Dewdrop.asymptote(m, I)
        dt = 0.1
        decay = Dewdrop.propagator_decay(m, dt)
        @test decay ≈ exp(-dt / m.τ)

        V0 = -70.0
        V = V0
        for n in 1:1000
            V = Dewdrop.subthreshold_step(V, V∞, decay)
            analytic = V∞ + (V0 - V∞) * exp(-(n * dt) / m.τ)
            @test V ≈ analytic
        end
        # after 1000 steps = 100 ms = 5τ the residual is (V0-V∞)·e⁻⁵ ≈ 0.067 mV, and V
        # approaches V∞ monotonically from below (V0 < V∞).
        @test V < V∞
        @test V∞ - V ≈ (V∞ - V0) * exp(-(1000 * dt) / m.τ)

        # parametric float type is preserved through the constructor
        m32 = LIF(; τ = 20.0f0, EL = -70.0f0, Vθ = -50.0f0, Vr = -60.0f0, R = 100.0f0, tref = 2.0f0)
        @test Dewdrop.float_type(m32) === Float32
        @test Dewdrop.asymptote(m32, 0.1f0) isa Float32
    end
end

# An integer parameter takes the float type of the parameters beside it, and `Float64` if all are integers.
@testitem "integer parameters of a neuron become floats" tags = [:fast] setup = [Neurons] begin
    lif = (; τ = 20, EL = -70, Vθ = -50, Vr = -60, R = 100, tref = 2)
    models = (
        (LIF, lif), (AdaptLIF, (; lif..., a = 2, b = 60, τw = 120)),
        (AdEx, (; C = 200, gL = 10, EL = -70, VT = -50, ΔT = 2, Vr = -58, Vpeak = 0, a = 2, b = 60, τw = 120)),
        (FNSNeuron, (; C = 1, gL = 1, VL = -70, VK = -85, Vθ = -50, Vr = -60, tref = 4, τK = 80, ΔgK = 1)),
    )
    @testset "$model" for (model, p) in models
        @test model(; p...) === model(; map(Float64, p)...)
        @test model(; map(Float32, p)...) isa model{Float32}
        for name in keys(p)
            @test model(; p..., name => Float32(p[name])) === model(; map(Float32, p)...)
        end
    end
    fired(p; kw...) = solve(DewdropNetwork(LIF(; p...), 4; input = 1, tspan = (0, 100)), FixedStep(0.1); kw...).spike_count
    @test all(>(0), fired(lif))
    @test fired(lif) == fired(map(Float64, lif))
    @test fired(lif; batch = 2) == [fired(lif) fired(lif)]
end

@testitem "unsigned parameters beside negative ones" tags = [:fast] setup = [Neurons] begin
    same(a, b) = typeof(a) == typeof(b) && all(f -> getfield(a, f) === getfield(b, f), fieldnames(typeof(a)))
    lif(T) = LIF(; τ = T(20), EL = -60, Vθ = -50, Vr = -60, R = T(1), tref = T(2))
    @test same(lif(UInt), lif(Float64))
    @test Dewdrop._promote_float(UInt8(200), -70, 0.1f0) === (200.0f0, -70.0f0, 0.1f0)
    @test Dewdrop._promote_float(1 // 5, 2) === (0.2, 2.0)
end

@testitem "a neuron starts at its leak reversal, stored or computed" tags = [:fast] setup = [Neurons] begin
    @test (@inferred Dewdrop._resting(_Leaky(-60.0))) == -60.0
    @test (@inferred Dewdrop._resting(LIF(; τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0))) == -65.0
end

@testsnippet Voltage begin
    function _coba(V, EL, R, τ, gtot, itot, dt)
        denom = 1 + R * gtot
        V∞ = (EL + R * itot) / denom
        return V∞ + (V - V∞) * exp(-dt * denom / τ)
    end
end

@testitem "voltage steps keep the bits of the formula with exp" tags = [:fast] setup = [Voltage] begin
    function check(::Type{T}) where {T}
        p = (; τ = T(4), EL = T(-65), Vθ = T(-50), Vr = T(-61), R = T(0.5), tref = T(1))
        a = (; a = T(0.03), b = T(0.23), τw = T(20))
        lif = LIF(; p...)
        adapt = AdaptLIF(; p..., a...)
        adex = AdEx(; C = T(8), gL = T(2), EL = p.EL, VT = T(-52), ΔT = T(2), Vr = p.Vr, Vpeak = p.Vθ, tref = p.tref, a...)
        fns = FNSNeuron(; C = adex.C, gL = adex.gL, VL = p.EL, VK = T(-80), Vθ = p.Vθ, Vr = p.Vr, tref = p.tref, τK = T(20), ΔgK = T(0.01))
        w = T(0.03)
        function compare(V, g, i, dt)
            plain(g, i) = _coba(V, p.EL, p.R, p.τ, g, i, dt)
            @test Dewdrop.membrane_step(lif, V, g, i, dt) === plain(g, i)
            @test Dewdrop._step_V(adapt, V, w, g, i, dt) === plain(g, i - w)
            @test Dewdrop._step_V(fns, V, w, g, i, dt) === plain(g + w, i + w * fns.VK)
            current = adex.gL * adex.ΔT * exp(min((V - adex.VT) / adex.ΔT, T(50)))
            v = plain(g, i + current - w)
            @test Dewdrop._adex_voltage(adex, V, w, g, i, dt) === v
            @test Dewdrop._step_V(adex, V, w, g, i, dt) === ifelse(v ≥ p.Vθ, p.Vθ, v)
        end
        for k in 0:120
            compare(T(k - 100), T(k / 16), T(3k - 100), T(0.1))
        end
        cap = adex.VT + T(50) * adex.ΔT
        for x in (prevfloat(cap), cap, nextfloat(cap), T(100), -floatmax(T), floatmax(T), T(-Inf), T(Inf), T(NaN))
            compare(x, T(1), T(30), T(0.1))
            compare(p.Vr, x, T(30), T(0.1))
            compare(p.Vr, T(1), x, T(0.1))
        end
        # Set the asymptote to zero so a subnormal decay survives the addition.
        dt = p.τ * (one(T) - log(floatmin(T)))
        @test issubnormal(exp(-dt / p.τ))
        compare(one(T), zero(T), -p.EL / p.R, dt)
    end
    foreach(check, (Float16, Float32, Float64))
end
