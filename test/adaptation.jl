@testsnippet Adaptation begin
    using Adapt

    using JLArrays

    # Adaptation neurons. `AdaptLIF` (linear adaptation current `w`) and `AdEx` (nonlinear
    # exponential spike initiation) both add a `w` state variable advanced WITH `V` (the "w-first"
    # split: w from the old V, then V from the new w) plus a spike-triggered increment `w += b`.

    # AdEx fine-dt reference (forward Euler on the AdEx ODE) for an independent dynamics check
    function adex_reference_spikes(m, I, dt, tend)
        V = m.EL; w = 0.0; refr = 0.0; spikes = Float64[]
        for k in 1:round(Int, tend / dt)
            if refr > 0
                refr -= dt
            else
                V += dt * (-m.gL * (V - m.EL) + m.gL * m.ΔT * exp((V - m.VT) / m.ΔT) + I - w) / m.C
            end
            w += dt * (m.a * (V - m.EL) - w) / m.τw
            if V ≥ m.Vpeak
                push!(spikes, k * dt); V = m.Vr; w += m.b; refr = m.tref
            end
        end
        return spikes
    end
end

@testitem "AdaptLIF: hooks + exact (V,w) recursion (plumbing)" setup = [Adaptation] begin
    let
        m = AdaptLIF(;
            τ = 20.0, EL = -65.0, Vθ = 1.0e6, Vr = -65.0, R = 1.0, tref = 0.0,
            a = 0.05, b = 0.0, τw = 100.0
        )
        @test Dewdrop.statevars(m) == (:V, :refrac, :w)
        @test Dewdrop.float_type(m) == Float64
        @test Dewdrop.reset_value(m) == -65.0
        @test Dewdrop.threshold(m, 0.0) == false   # Vθ huge

        I = 10.0; dt = 0.1; tend = 60.0
        prob = DewdropNetwork(m, 1; input = I, tspan = (0.0, tend))
        sol = solve(prob, FixedStep(dt); record = (V = Trace(:V), w = Trace(:w)))
        # hand-rolled w-first exact-propagator recursion must match the engine to machine precision
        Vr, wr = m.EL, 0.0
        nsteps = size(sol.record.V.data, 2)
        for n in 1:nsteps
            w∞ = m.a * (Vr - m.EL); wr = w∞ + (wr - w∞) * exp(-dt / m.τw)   # w from old V
            V∞ = m.EL + m.R * (I - wr); Vr = V∞ + (Vr - V∞) * exp(-dt / m.τ)  # V from old V, new w
            @test sol.record.V.data[1, n] ≈ Vr
            @test sol.record.w.data[1, n] ≈ wr
        end
    end
end

@testitem "AdaptLIF: subthreshold fixed point (analytic)" tags = [:fast] setup = [Adaptation] begin
    # subthreshold (Vθ → ∞), constant input I: the (V,w) system relaxes to
    #   V* = EL + R·I/(1 + R·a),   w* = a·R·I/(1 + R·a)
    m = AdaptLIF(;
        τ = 20.0, EL = -65.0, Vθ = 1.0e6, Vr = -65.0, R = 1.0, tref = 0.0,
        a = 0.05, b = 0.0, τw = 100.0
    )
    I = 10.0
    sol = solve(DewdropNetwork(m, 1; input = I, tspan = (0.0, 800.0)), FixedStep(0.1))
    Vstar = m.EL + m.R * I / (1 + m.R * m.a)
    wstar = m.a * m.R * I / (1 + m.R * m.a)
    @test only(sol.state.state.V) ≈ Vstar rtol = 1.0e-3
    @test only(sol.state.state.w) ≈ wstar rtol = 1.0e-3
end

@testitem "AdaptLIF: spike-frequency adaptation; b=0,a=0 ≡ LIF" tags = [:fast] setup = [Adaptation] begin
    base = (; τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -65.0, R = 1.0, tref = 2.0)
    dt, tend = 0.1, 1000.0
    I = 20.0   # supra-threshold (V∞ = -45 > Vθ = -50)

    # adapting model: spike-frequency adaptation -> ISIs grow over the train
    madapt = AdaptLIF(; base..., a = 0.0, b = 1.0, τw = 150.0)
    sa = solve(
        DewdropNetwork(madapt, 1; input = I, tspan = (0.0, tend)), FixedStep(dt);
        record = (spk = Spikes(),)
    )
    times, _ = raster(sa; name = :spk)
    @test length(times) ≥ 4
    isis = diff(times)
    @test isis[end] > isis[1]                    # later intervals longer (adaptation)
    h = length(isis) ÷ 2                          # second half slower on average (accumulating w)
    @test sum(@view isis[(h + 1):end]) / (length(isis) - h) > sum(@view isis[1:h]) / h

    # a=0,b=0 -> w stays 0 -> identical to the plain LIF f-I point
    mnoadapt = AdaptLIF(; base..., a = 0.0, b = 0.0, τw = 150.0)
    lif = LIF(; base...)
    rate_adapt = only(firing_rate(solve(DewdropNetwork(mnoadapt, 1; input = I, tspan = (0.0, tend)), FixedStep(dt))))
    rate_lif = only(firing_rate(solve(DewdropNetwork(lif, 1; input = I, tspan = (0.0, tend)), FixedStep(dt))))
    @test rate_adapt ≈ rate_lif
end

@testitem "AdEx: dynamics vs fine-dt reference; no NaN; sub/supra rheobase" tags = [:fast] setup = [Adaptation] begin
    # canonical adapting AdEx (Brette & Gerstner 2005-ish, canonical units)
    m = AdEx(;
        C = 200.0, gL = 10.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -58.0,
        Vpeak = 0.0, a = 2.0, b = 60.0, τw = 120.0, tref = 2.0
    )
    dt = 0.1

    # sub-rheobase: settles, no spikes, finite
    Isub = 100.0
    ssub = solve(DewdropNetwork(m, 1; input = Isub, tspan = (0.0, 400.0)), FixedStep(dt))
    @test only(ssub.spike_count) == 0
    @test isfinite(only(ssub.state.state.V))

    # supra-rheobase: spikes, finite (Vpeak cutoff fires, no NaN), adapts
    Isup = 500.0
    ssup = solve(
        DewdropNetwork(m, 1; input = Isup, tspan = (0.0, 1000.0)), FixedStep(dt);
        record = (spk = Spikes(),)
    )
    @test ssup.spike_count[1] ≥ 4
    @test all(isfinite, ssup.state.state.V)
    t_eng, _ = raster(ssup; name = :spk)
    isis = diff(t_eng)
    @test isis[end] ≥ isis[1]                    # adaptation (b large)

    # first-spike time matches a fine-dt forward-Euler reference within a few percent
    t_ref = adex_reference_spikes(m, Isup, 1.0e-3, 1000.0)
    @test !isempty(t_ref)
    @test isapprox(t_eng[1], t_ref[1]; rtol = 0.05)
end

@testitem "adaptation: CPU broadcast ≡ JLArray fused; batched reference" setup = [Adaptation] begin
    let
        m = AdaptLIF(;
            τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -65.0, R = 1.0, tref = 2.0,
            a = 0.02, b = 0.5, τw = 100.0
        )
        dt = 0.1
        prob = DewdropNetwork(m, 48; input = 22.0, tspan = (0.0, 200.0))
        cpu = init(prob, FixedStep(dt))
        gpu = adapt(JLArray, init(prob, FixedStep(dt)))
        for _ in 1:2000
            step!(cpu); step!(gpu)
        end
        @test Array(gpu.spike_count) == cpu.spike_count
        @test Array(gpu.state.state.V) ≈ cpu.state.state.V
        @test Array(gpu.state.state.w) ≈ cpu.state.state.w
        @test sum(cpu.spike_count) > 0

        # allocation-free hot loop for a multi-state model
        warm = init(prob, FixedStep(dt)); step!(warm)
        @test @allocated(step!(warm)) == 0

        # batched (streams irrelevant: no drive/noise) -> every column equals the scalar solve
        B = 4
        bsol = solve(prob, FixedStep(dt); batch = B)
        ssol = solve(prob, FixedStep(dt))
        for b in 1:B
            @test bsol.spike_count[:, b] == ssol.spike_count
        end
    end
end

@testitem "a model written by hand gives the bits of AdaptLIF" begin
    import Dewdrop as D
    struct Adaptive{T} <: D.AbstractNeuronModel
        leak::LIF{T}
        a::T
        b::T
        τw::T
    end
    D.float_type(::Adaptive{T}) where {T} = T
    D.statevars(::Type{<:Adaptive}) = (:V, :refrac, :w)
    D.threshold(m::Adaptive, V) = V ≥ m.leak.Vθ
    D.reset_value(m::Adaptive) = m.leak.Vr
    D.refractory(m::Adaptive) = m.leak.tref
    function D.step_state(m::Adaptive, s, g, i, dt)
        target = m.a * (s.V - m.leak.EL)
        w = target + (s.w - target) * exp(-dt / m.τw)
        return (; V = D.membrane_step(m.leak, s.V, g, i - w, dt), w)
    end
    D.spike_state(m::Adaptive, s) = (; V = m.leak.Vr, w = s.w + m.b)

    p = (; τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -62.0, R = 1.0, tref = 2.0)
    a = (; a = 0.02, b = 0.5, τw = 100.0)
    function run(m, backend)
        net = DewdropNetwork(m, 3; input = [18, 22, 27], tspan = (0, 500))
        return solve(net, FixedStep(0.1); backend, v0 = p.EL, record = (; spikes = Spikes(), V = Trace(:V), w = Trace(:w)))
    end
    for T in (Float32, Float64)
        ref = run(convertfloat(T, AdaptLIF(; p..., a...)), Serial())
        @test all(>(0), ref.spike_count)
        for backend in (Serial(), Fused())
            sol = run(convertfloat(T, Adaptive(LIF(; p...), a...)), backend)
            @test all(k -> isequal(sol.record[k].data, ref.record[k].data), keys(ref.record))
        end
    end
end

@testitem "Izhikevich (2003), reset before the two voltage half steps" begin
    import Dewdrop as D
    struct Izh{T} <: D.AbstractNeuronModel
        a::T
        b::T
        c::T
        d::T
    end
    D.float_type(::Izh{T}) where {T} = T
    D.statevars(::Type{<:Izh}) = (:V, :refrac, :u)
    D.threshold(::Izh, V) = V ≥ 30
    D.reset_value(m::Izh) = m.c
    D.refractory(m::Izh) = zero(m.c)
    D.spike_state(m::Izh, s) = (; V = m.c, u = s.u + m.d)
    function D.step_state(m::Izh, s, g, i, dt)
        V = s.V
        for _ in 1:2
            V += dt / 2 * (0.04 * V^2 + 5V + 140 - s.u + i - g * V)
        end
        return (; V, u = s.u + dt * m.a * (m.b * V - s.u))
    end

    # https://www.izhikevich.org/publications/net.m with a constant input to a single cell
    m = Izh(0.02, 0.2, -65.0, 8.0)
    schedule = Schedule(:deliver, :threshold, :reset, :integrate, :propagate, :record)
    net = DewdropNetwork(m, 1; input = 10, tspan = (0, 1000), schedule)
    integ = init(net, FixedStep(1); v0 = -65, record = (; V = Trace(:V), u = Trace(:u), spikes = Spikes()))
    integ.state.state.u .= m.b .* integ.state.state.V
    sol = solve!(integ)

    V, u, fired = zeros(1000), zeros(1000), falses(1000)
    let v = -65.0, w = -13.0
        for k in eachindex(V)
            fired[k] = v ≥ 30
            if fired[k]
                v = -65.0
                w += 8
            end
            v += 0.5 * (0.04 * v^2 + 5v + 140 - w + 10)
            v += 0.5 * (0.04 * v^2 + 5v + 140 - w + 10)
            w += 0.02 * (0.2 * v - w)
            V[k], u[k] = v, w
        end
    end
    @test vec(sol.record.spikes.data) == fired
    @test vec(sol.record.V.data) == V
    @test vec(sol.record.u.data) == u
end

@testitem "every backend rounds a step of a custom model to the number type of the network" begin
    import Dewdrop as D
    # literals in Float64, as in the equations of Izhikevich (2003)
    struct Literals{T} <: D.AbstractNeuronModel
        d::T
    end
    D.float_type(::Literals{T}) where {T} = T
    D.statevars(::Type{<:Literals}) = (:V, :refrac, :u)
    D.threshold(::Literals, V) = V ≥ 30
    D.threshold_voltage(::Literals{T}) where {T} = T(30)
    D.reset_value(::Literals) = -65
    D.refractory(::Literals{T}) where {T} = zero(T)
    function D.step_state(m::Literals, s, g, i, dt)
        V = s.V + dt * (0.04 * s.V^2 + 5 * s.V + 140 - s.u + i)
        return (; V, u = s.u + dt * 0.02 * (0.2 * V - s.u))
    end
    D.spike_state(m::Literals{T}, s::NamedTuple{(:V, :u), Tuple{T, T}}) where {T} = (; V = -65, u = s.u + m.d)     # for the stored type alone
    # one with a voltage alone, which comes to rest within rounding of its threshold
    struct Near{T} <: D.AbstractNeuronModel
        τ::T
    end
    D.float_type(::Near{T}) where {T} = T
    D.statevars(::Type{<:Near}) = (:V, :refrac)
    D.threshold(::Near, V) = V ≥ 1
    D.threshold_voltage(::Near{T}) where {T} = one(T)
    D.reset_value(::Near) = 0
    D.refractory(::Near{T}) where {T} = zero(T)
    D.membrane_step(::Near, V, g, i, dt) = 0.99999999
    for T in (Float32, Float64), (m, N) in ((Literals(T(8)), 200), (Near(one(T)), 2))
        net = DewdropNetwork(m, N; input = collect(range(T(4), T(40); length = N)), tspan = (0, 500))
        run(; kw...) = solve(net, FixedStep(0.5); v0 = T(-65), progress = false, kw...)
        own = run(; backend = Serial())
        @test m isa Near ? own.spike_count == fill(T === Float32 ? 1000 : 0, 2) : sum(own.spike_count) > 1000
        for sol in (run(; backend = Fused()), run(; backend = Differentiable()))
            @test sol.spike_count == own.spike_count && sol.state.state.V == own.state.state.V
        end
        both = run(; batch = 2)
        @test both.spike_count == [own.spike_count own.spike_count] && both.state.state.V[:, 2] == own.state.state.V
    end
end

@testitem "the unit of a variable comes from the groups that have it" tags = [:fast] begin
    using Unitful
    import Dewdrop as D
    @neuron Owner begin
        @parameters b = 1.0
        @state V refrac u
        @step u = u + b * dt
        @asymptote I
        @resistance 1
        @timeconstant 1
        @threshold V ≥ 10
        @reset 0
        @refractory 0
    end
    D.state_unit(::Type{<:Owner}, k) = (; V = :mV, refrac = :ms, u = :pA)[k]        # knows its own variables alone
    run(m, N; kw...) = with_units(solve(DewdropNetwork(m, N; input = 0, tspan = (0, 1)), FixedStep(1); kw...))
    fns = FNSNeuron()
    for sizes in ((1, 1), (2, 0))
        sol = run(MultiModel((Owner(), fns), sizes), 2; record = (; u = Trace(:u), w = Trace(:w)))
        @test sol.state.state.u[1] == 1u"pA" && sol.record.u.data[1] == 1u"pA"
        @test unit(eltype(sol.record.w.data)) == (sizes[2] == 0 ? NoUnits : u"nS")
    end
    @test run(Heterogeneous(Owner(); b = [1.0, 2.0]), 2).state.state.u == [1, 2] .* u"pA"
    @test run(Owner(), 2; batch = 2, model_overrides = (; b = [1.0, 2.0])).state.state.u == [1 2; 1 2] .* u"pA"
    D.state_unit(::Type{<:Owner}, k) = k === :u ? :pAs : nothing
    @test_throws r"state_unit.*Owner.*:pAs for u.*Use :mV" DewdropNetwork(Owner(), 1; input = 0, tspan = (0, 1))
end

@testitem "the network refuses state variables without a step in any group" tags = [:fast] begin
    import Dewdrop as D
    struct MissingStep{T} <: D.AbstractNeuronModel
        τ::T
    end
    D.float_type(::MissingStep{T}) where {T} = T
    D.statevars(::Type{<:MissingStep}) = (:V, :refrac, :u)
    D.membrane_step(m::MissingStep, v, g, i, dt) = v
    bad = MissingStep(1.0)
    varied = Heterogeneous(bad; τ = [1, 2])
    for m in (bad, varied, MultiModel((FNSNeuron(), varied), (1, 1)))
        @test_throws ArgumentError DewdropNetwork(m, 2; input = 0, tspan = (0, 1))
        @test_throws r"u.*MissingStep.*step_state" DewdropNetwork(m, 2; input = 0, tspan = (0, 1))
    end
    groups = DewdropNetwork(MultiModel((FNSNeuron(),), (2,)), 2; input = 0, tspan = (0, 1))
    @test_throws r"u.*MissingStep.*step_state" solve(batch(groups; models = [(bad,)]), FixedStep(0.1))
end

@testitem "the state names must match the step, the jump and the recording" tags = [:fast] begin
    import Dewdrop as D
    struct Cell{names} <: D.AbstractNeuronModel end
    D.float_type(::Cell) = Float64
    D.statevars(::Type{Cell{names}}) where {names} = names
    D.step_state(::Cell, s, g, i, dt) = (; V = s.V + i, u = s.u + dt)
    D.spike_state(::Cell, s) = (; V = 0.0)
    net(names) = DewdropNetwork(Cell{names}(), 1; input = 1, tspan = (0, 1))
    @test_throws r"step_state.*V, u, q" net((:V, :refrac, :u, :q))
    @test_throws r"spike_state.*V, u" net((:V, :refrac, :u))
    @test_throws "each variable once" net((:V, :refrac, :u, :u))
    @test_throws "Trace(:gtot)" net((:V, :refrac, :gtot))
    # each branch of a step has to return the names in order
    struct Flip <: D.AbstractNeuronModel end
    D.float_type(::Flip) = Float64
    D.statevars(::Type{Flip}) = (:V, :refrac, :u)
    D.step_state(::Flip, s, g, i, dt) = i > 0 ? (; V = i, u = 3.0) : (; u = 3.0, V = i)
    @test_throws r"step_state.*V, u.* in that order" DewdropNetwork(Flip(), 1; input = 1, tspan = (0, 1))
end
