@testsnippet Multimodel begin
    using Adapt

    using GPUArrays

    using JLArrays

    # Multi-type populations: `MultiModel` holds an ordered tuple of (model, range) groups
    # over one flat concatenated SoA, so a network can mix neuron model TYPES (e.g. AdEx excitatory +
    # LIF inhibitory) in one engine. State is a UNION SoA (columns = union of the groups' statevars; a
    # group ignores columns its model does not declare). A heterogeneous model routes through the fused
    # megakernel, launched once per group over its range with the group's concrete model; each launch
    # is monomorphic, so it specialises exactly like the single-model kernel. One group spanning the
    # whole population reduces to the single-model run.

    # A stand-in for a device: arrays placed on it are `JLArray`s.
    struct MMDevice <: Dewdrop.AbstractArchitecture end

    Dewdrop.array_type(::MMDevice) = JLArray

    mE() = AdEx(;
        C = 200.0, gL = 10.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -58.0, Vpeak = 0.0,
        a = 2.0, b = 60.0, τw = 120.0, tref = 2.0
    )

    mI() = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)

    # AdEx E cells with a threshold of their own each, and LIF I cells that rest at another potential, coupled and noisy
    function _coupled(::Type{T} = Float64; NE = 30, NI = 10, arch = Dewdrop.CPU(), kw...) where {T}
        N = NE + NI
        E = AdEx(;
            C = T(200), gL = T(10), EL = T(-70), VT = T(-50), ΔT = T(2), Vr = T(-58), Vpeak = T(0),
            a = T(2), b = T(60), τw = T(120), tref = T(2)
        )
        I = LIF(; τ = T(20), EL = T(-65), Vθ = T(-50), Vr = T(-60), R = T(0.1), tref = T(2))
        mm = MultiModel([Heterogeneous(E; VT = T[-52 + 4i / N for i in 1:N]), I], [NE, NI])
        conn(w, sources, seed) = fixed_prob(arch, N, N, 0.3; weight = T(w), delay = steps(4), seed, sources)
        return DewdropNetwork(
            mm, N; input = T.(vcat(fill(500, NE), fill(100, NI))), tspan = (T(0), T(60)), arch,
            projections = (
                Projection(ConductanceSynapse(; τ = T(5), Erev = T(0)), conn(1.5, 1:NE, 1)),
                Projection(CurrentSynapse(; τ = T(10)), conn(-20, (NE + 1):N, 2)),
            ),
            drive = PoissonDrive(; rate = T(1), weight = T(1), seed = 3), noise = WhiteNoise(T(4); seed = 4),
            subpops = (E = 1:NE, I = (NE + 1):N), kw...
        )
    end

    _recs() = (; V = Trace(:V), w = Trace(:w), s = Spikes(), i = Trace(:itot; of = :I), g = Trace(:g; projection = 1))
end

@testitem "MultiModel: union SoA + metadata" tags = [:fast] setup = [Multimodel] begin
    mm = Dewdrop.MultiModel([mE(), mI()], [30, 30])
    @test Dewdrop.statevars(typeof(mm)) == (:V, :refrac, :w)   # union: AdEx adds :w, LIF rides along
    @test Dewdrop.float_type(mm) == Float64
    @test Dewdrop._is_hetero(mm)                               # routes through the fused per-group path
    st = Dewdrop.Population(Dewdrop.CPU(), mm, 60).state
    @test :w in propertynames(st)                              # the union allocates the w column
    @test length(st.V) == 60
end

@testitem "MultiModel: distinct types each evolve (AdEx-E + LIF-I)" tags = [:fast] setup = [Multimodel] begin
    mm = Dewdrop.MultiModel([mE(), mI()], [30, 30])
    inp = vcat(fill(700.0, 30), fill(400.0, 30))              # E (AdEx) and I (LIF) both supra-threshold
    sol = solve(DewdropNetwork(mm, 60; input = inp, tspan = (0.0, 500.0)), FixedStep(0.05))
    @test sum(sol.spike_count[1:30]) > 0                       # AdEx group fires
    @test sum(sol.spike_count[31:60]) > 0                      # LIF group fires
    @test all(isfinite, sol.state.state.V)                    # no NaN from the AdEx exp term
end

@testitem "MultiModel: CPU ≡ JLArray fused (bit-identical spikes)" tags = [:fast] setup = [Multimodel] begin
    mm = Dewdrop.MultiModel([mE(), mI()], [30, 30])
    inp = vcat(fill(700.0, 30), fill(400.0, 30))
    prob = DewdropNetwork(mm, 60; input = inp, tspan = (0.0, 200.0))
    cpu = init(prob, FixedStep(0.05))
    gpu = adapt(JLArray, init(prob, FixedStep(0.05)))
    for _ in 1:4000
        step!(cpu); step!(gpu)
    end
    @test sum(cpu.spike_count) > 0
    @test Array(gpu.spike_count) == cpu.spike_count
    @test Array(gpu.state.state.V) ≈ cpu.state.state.V
    @test Array(gpu.state.state.w) ≈ cpu.state.state.w
end

@testitem "MultiModel: one group spanning 1:N ≡ the bare model" tags = [:fast] setup = [Multimodel] begin
    m = mI()
    inp = fill(400.0, 50)
    bare = solve(DewdropNetwork(m, 50; input = inp, tspan = (0.0, 200.0)), FixedStep(0.05))
    mm1 = solve(DewdropNetwork(Dewdrop.MultiModel([m], [50]), 50; input = inp, tspan = (0.0, 200.0)), FixedStep(0.05))
    @test mm1.spike_count == bare.spike_count                 # same dynamics, fused vs broadcast on CPU
    @test mm1.state.state.V ≈ bare.state.state.V
end

@testitem "MultiModel: a Heterogeneous group is resolved at the flat neuron index" tags = [:fast] setup = [Multimodel] begin
    # A group's model is resolved at the GLOBAL neuron index, so its override arrays span the whole
    # population. A group-length array would be read past its end under `@inbounds` (silently wrong),
    # and the per-group `V` init reads a VIEW, so it must be offset to the same global position.
    lif(vθ; EL = -70.0) = LIF(; τ = 20.0, EL = EL, Vθ = vθ, Vr = -60.0, R = 100.0, tref = 2.0)
    run8(m) = solve(DewdropNetwork(m, 8; input = 0.32, tspan = (0.0, 200.0)), FixedStep(0.1); progress = false)
    lo = sum(run8(lif(-50.0)).spike_count) ÷ 8       # per-neuron count at each uniform threshold
    hi = sum(run8(lif(-55.0)).spike_count) ÷ 8
    @test hi > lo > 0

    # full-length override, low threshold on the second group only
    h = Heterogeneous(lif(-50.0); Vθ = vcat(fill(-50.0, 4), fill(-55.0, 4)))
    sc = run8(Dewdrop.MultiModel([lif(-50.0), h], [4, 4])).spike_count
    @test sc[1:4] == fill(lo, 4) && sc[5:8] == fill(hi, 4)

    # a group-length array is refused, not read out of bounds
    @test_throws ArgumentError run8(Dewdrop.MultiModel([lif(-50.0), Heterogeneous(lif(-50.0); Vθ = fill(-55.0, 4))], [4, 4]))

    # the per-group default v0 reads the group's OWN slice of a heterogeneous EL
    hEL = Heterogeneous(lif(-50.0); EL = vcat(fill(-70.0, 4), fill(-61.0, 4)))
    integ = init(DewdropNetwork(Dewdrop.MultiModel([lif(-50.0), hEL], [4, 4]), 8; input = 0.0, tspan = (0.0, 1.0)), FixedStep(0.1))
    @test integ.state.state.V == vcat(fill(-70.0, 4), fill(-61.0, 4))
end

@testitem "MultiModel: a member of a batch equals its own run" setup = [Multimodel] begin
    @testset "MultiModel: a member of a batch equals its own run ($T, $scatter)" for T in (Float64, Float32), scatter in (:edge, :compacted)
        net, alg, B = _coupled(T), FixedStep(T(0.1)), 3
        one = solve(net, alg; record = _recs(), progress = false)
        all_ = solve(net, alg; batch = B, record = _recs(), scatter, progress = false)
        @test all(k -> all_.record[k].data[:, 1, :] == one.record[k].data, keys(one.record))    # member 1 has stream 0
        @test all_.spike_count[:, 1] == one.spike_count
        @test all(>(0), [sum(firing_rate(all_, p)) for p in (:E, :I)])
        each = solve(batch(fill(net, B)), alg; mode = :multirun, record = _recs(), progress = false)
        @test all(b -> all(k -> all_.record[k].data[:, b, :] == each.raw[b].record[k].data, keys(one.record)), 1:B)
        @test allunique(eachcol(all_.spike_count))
    end
end

@testitem "MultiModel: a batch starts every group at its own rest" tags = [:fast] setup = [Multimodel] begin
    lif(EL) = LIF(; τ = 20.0, EL, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
    own = Heterogeneous(lif(-70.0); EL = vcat(fill(-70.0, 4), fill(-61.0, 2), fill(-62.0, 2)))    # indexed by the neuron
    net = DewdropNetwork(MultiModel([lif(-66.0), own], [4, 4]), 8; input = 0.0, tspan = (0.0, 1.0))
    V(; kw...) = init(net, FixedStep(0.1); kw...).state.state.V
    @test V(; batch = 3) == repeat([-66.0, -66.0, -66.0, -66.0, -61.0, -61.0, -62.0, -62.0], 1, 3)
    @test V(; batch = 3)[:, 1] == V()
    @test V(; batch = 3, v0 = (-70.0, -60.0))[:, 1] == V(; v0 = (-70.0, -60.0))                  # over all neurons
end

@testitem "MultiModel: a batch on a device" setup = [Multimodel] begin
    GPUArrays.allowscalar(false)
    alg, B = FixedStep(0.1), 3
    ref = solve(_coupled(), alg; batch = B, progress = false)
    @testset "$scatter" for scatter in (:edge, :compacted)
        ig = init(_coupled(; arch = MMDevice()), alg; batch = B, scatter)                           # set up there
        @test ig.state.state.V isa JLArray
        @test Array(ig.state.state.V) == init(_coupled(), alg; batch = B).state.state.V
        solve!(ig)
        @test Array(ig.spike_count) == ref.spike_count
    end
end

@testitem "MultiModel: parameters per member are refused" tags = [:fast] setup = [Multimodel] begin
    # a field name does not say which group is meant
    @test_throws "model_overrides" init(_coupled(), FixedStep(0.1); batch = 2, model_overrides = (; R = [0.1, 0.2]))
end

@testitem "MultiModel: another schedule is refused, in single runs and in batches" tags = [:fast] setup = [Multimodel] begin
    net = _coupled(; schedule = Schedule(:deliver, :integrate, :threshold, :propagate, :record))
    for kw in ((;), (; batch = 2))
        message = try
            string(init(net, FixedStep(0.1); kw...).n)
        catch e
            sprint(showerror, e)
        end
        @test occursin("canonical schedule", message) && !occursin("multirun", message)            # which refuses it too
    end
end

@testitem "a group is not a MultiModel itself" tags = [:fast] setup = [Multimodel] begin
    lif = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)
    @test_throws "itself" MultiModel([MultiModel([lif, lif], [1, 1]), lif], [2, 1])        # not a `MethodError` at the first step
end
