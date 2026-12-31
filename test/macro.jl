@testsnippet Macro begin
    # The @neuron macro: a declarative model definition lowering to the same parameter
    # struct + hooks the engine consumes. Define a LIF through the macro and check it reproduces
    # the hand-written LIF exactly, and that the generated model integrates (incl. with COBA).
    @neuron MacroLIF begin
        @parameters τ = 20.0 EL = 0.0 Vθ = 20.0 Vr = 10.0 R = 1.0 tref = 2.0
        @state V refrac
        @asymptote EL + R * I
        @resistance R
        @timeconstant τ
        @threshold V ≥ Vθ
        @reset Vr
        @refractory tref
    end

    # A `@neuron` model must not require integer-free defaults, nor a leak reversal literally named `EL`:
    # integer defaults gave a `{Int}` model (integer state columns → InexactError on the first store), and
    # the generic `_resting` read `m.EL`, so any other name failed at init with a raw FieldError.
    @neuron IntDefaultLIF begin
        @parameters τ = 20 VL = 0 Vθ = 20 Vr = 10 R = 1 tref = 2
        @state V refrac
        @asymptote VL + R * I
        @resistance R
        @timeconstant τ
        @threshold V >= Vθ
        @reset Vr
        @refractory tref
    end

    # The macro is imported as often as it is `using`-ed, so the generated code must not assume the name
    # `Dewdrop` is bound in the caller.
    module MacroHygiene
    import Dewdrop: @neuron
    @neuron HygieneLIF begin
        @parameters τ = 20.0 EL = 0.0 Vθ = 20.0 Vr = 10.0 R = 1.0 tref = 2.0
        @state V refrac
        @asymptote EL + R * I
        @resistance R
        @timeconstant τ
        @threshold V ≥ Vθ
        @reset Vr
        @refractory tref
    end
    end

    # `@resistance` and `@timeconstant` take expressions, as the other hooks do. 1 / g and C / g are exactly
    # R = 2 and τ = 20 here, so the model must reproduce `MacroLIF` with these values bit for bit.
    @neuron ConductanceLIF begin
        @parameters C = 10.0 g = 0.5 EL = 0.0 Vθ = 20.0 Vr = 10.0 tref = 2.0
        @state V refrac
        @asymptote EL + I / g
        @resistance 1.0 / g
        @timeconstant C / g
        @threshold V ≥ Vθ
        @reset Vr
        @refractory tref
    end
end

@testitem "@neuron macro" tags = [:fast] setup = [Macro] begin
    m = MacroLIF()                      # all defaults
    @test m isa Dewdrop.AbstractNeuronModel
    @test Dewdrop.statevars(typeof(m)) == (:V, :refrac)
    @test Dewdrop.float_type(m) == Float64
    @test Dewdrop.asymptote(m, 5.0) == 5.0
    @test Dewdrop.threshold(m, 25.0) && !Dewdrop.threshold(m, 15.0)
    @test Dewdrop.reset_value(m) == 10.0 && Dewdrop.refractory(m) == 2.0
    @test MacroLIF(; τ = 10.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0).τ == 10.0

    # the macro model reproduces the hand-written LIF exactly (same dynamics → identical run)
    hand = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    sm = solve(DewdropNetwork(MacroLIF(), 16; input = 1.5, tspan = (0.0, 50.0)), FixedStep(0.1); record = (spikes = Spikes(),))
    sh = solve(DewdropNetwork(hand, 16; input = 1.5, tspan = (0.0, 50.0)), FixedStep(0.1); record = (spikes = Spikes(),))
    @test sm.spike_count == sh.spike_count
    @test sm.state.state.V ≈ sh.state.state.V

    # the generic linear membrane step couples conductance (COBA) synapses for macro models too
    ce = fixed_prob(Dewdrop.CPU(), 16, 16, 0.2; weight = 0.5, delay = steps(2), seed = UInt64(1))
    scoba = solve(
        DewdropNetwork(
            MacroLIF(), 16; input = 1.5, tspan = (0.0, 50.0),
            projection = Projection(ConductanceSynapse(τ = 5.0, Erev = 0.0), ce)
        ), FixedStep(0.1)
    )
    # subthreshold drive (asymptote EL + R·I = 1.5 < Vθ), so no spikes and no synaptic conductance:
    # V must sit on the analytic LIF trajectory, which is what checks the generated model integrates.
    @test sum(scoba.spike_count) == 0
    @test all(v -> isapprox(v, 1.5 * (1 - exp(-50 / 20)); atol = 1.0e-8), scoba.state.state.V)
end

@testitem "@neuron: integer defaults and a non-EL leak reversal" tags = [:fast] setup = [Macro] begin
    m = IntDefaultLIF()
    @test Dewdrop.float_type(m) <: AbstractFloat            # not Int
    @test Dewdrop._resting(m) == 0                          # the asymptote at zero input, i.e. VL
    sol = solve(DewdropNetwork(m, 8; input = 1.5, tspan = (0.0, 50.0)), FixedStep(0.1); progress = false)
    @test eltype(sol.state.state.V) <: AbstractFloat
    @test all(v -> isapprox(v, 1.5 * (1 - exp(-50 / 20)); atol = 1.0e-8), sol.state.state.V)
    @test IntDefaultLIF(; τ = 20.0f0) isa IntDefaultLIF{Float32}      # the integers take the type of the float

    # a non-zero leak reversal is what the default v0 uses, per neuron
    m2 = IntDefaultLIF(; VL = -55)
    @test init(DewdropNetwork(m2, 4; input = 0.0, tspan = (0.0, 1.0)), FixedStep(0.1)).state.state.V ==
        fill(-55.0, 4)
end

@testitem "@neuron expands without `Dewdrop` bound in the caller" tags = [:fast] setup = [Macro] begin
    @test !isdefined(MacroHygiene, :Dewdrop)
    mm = MacroHygiene.HygieneLIF()
    @test Dewdrop.threshold(mm, 25.0) && !Dewdrop.threshold(mm, 15.0)
    sol = solve(DewdropNetwork(mm, 4; input = 30.0, tspan = (0.0, 100.0)), FixedStep(0.1))
    @test sum(sol.spike_count) > 0
end

# `_subparams` rewrites every parameter symbol to a field access, so a parameter named `V` or `I`
# would silently replace the membrane or the input current in the hook expressions.
@testitem "@neuron refuses parameters that shadow the reserved names" tags = [:fast] setup = [Macro] begin
    @test_throws Exception @eval @neuron ShadowsV begin
        @parameters V = 1.0 τ = 20.0
        @state V refrac
        @asymptote V + I
        @resistance τ
        @timeconstant τ
        @threshold V ≥ 0
        @reset 0.0
        @refractory 0.0
    end
end

@testitem "@neuron: expressions in @resistance and @timeconstant" setup = [Macro] begin
    conn = fixed_prob(Dewdrop.CPU(), 16, 16, 0.3; weight = 0.05, delay = steps(2), seed = UInt64(1))
    # a conductance synapse uses the resistance, and the noise uses the time constant
    run(m; input = 9.0, kw...) = solve(
        DewdropNetwork(
            m, 16; input, tspan = (0.0, 100.0), noise = WhiteNoise(0.5; seed = UInt64(3)),
            projection = Projection(ConductanceSynapse(τ = 5.0, Erev = 60.0), conn)
        ), FixedStep(0.1); progress = false, kw...
    )
    same(a, b) = a.spike_count == b.spike_count && a.state.state.V == b.state.state.V
    m, ref = ConductanceLIF(), MacroLIF(; R = 2.0)
    for kw in ((; backend = Serial()), (; backend = Fused()), (; batch = 2))
        @test same(run(m; kw...), run(ref; kw...))
    end
    @test sum(run(m).spike_count) > 0

    # swept over a batch, both expressions follow the parameter
    swept = run(m; batch = 2, model_overrides = (; g = [0.5, 0.25]))
    refs = run(ref; batch = 2, model_overrides = (; R = [2.0, 4.0], τ = [20.0, 40.0]))
    @test same(swept, refs)
    @test swept.spike_count[:, 1] != swept.spike_count[:, 2]

    # a Float64 literal in an expression does not widen a Float32 membrane
    m32 = ConductanceLIF{Float32}(10, 0.5, 0, 20, 10, 2)
    @test Dewdrop._tau(m32) === 20.0f0
    @test Dewdrop.membrane_step(m32, 1.0f0, 0.5f0, 1.0f0, 0.1f0) isa Float32
end

# The propagator holds the slope and the time constant fixed over a step; an expression of `V` or `I` would
# have been evaluated once, at the start of the step, without a warning.
@testitem "@neuron refuses V and I in @resistance and @timeconstant" tags = [:fast] setup = [Macro] begin
    model(R, τ) = quote
        @neuron Refused begin
            @parameters R = 1.0 τ = 20.0
            @state V refrac
            @asymptote R * I
            @resistance $R
            @timeconstant $τ
            @threshold V ≥ 1.0
            @reset 0.0
            @refractory 0.0
        end
    end
    @test_throws "@resistance must be an expression of the parameters" @eval $(model(:(R * V), :τ))
    @test_throws "@timeconstant must be an expression of the parameters" @eval $(model(:R, :(τ / (1 + exp(I)))))
    @test (@eval $(model(:(2R), :(τ / 2)))) isa Type
end
