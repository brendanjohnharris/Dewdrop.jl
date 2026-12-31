@testsnippet Heterogeneous begin
    using Adapt

    using JLArrays

    # A stand-in for a device: arrays placed on it are `JLArray`s.
    struct JLDevice <: Dewdrop.AbstractArchitecture end

    Dewdrop.array_type(::JLDevice) = JLArray
end

# Per-neuron heterogeneous parameters. `Heterogeneous(base; field = array, …)` wraps a
# scalar neuron model and overrides chosen parameters with per-neuron arrays (the storage decision:
# frozen arrays, computed once, read many; fill reproducibly via the counter RNG). The engine
# resolves a per-neuron scalar model in the hot loop, so a homogeneous run is unchanged and a
# heterogeneous one (e.g. E adapts / I doesn't, the E/I pattern) works on every path.

@testitem "no-op heterogeneity ≡ scalar model (bit-identical)" tags = [:fast] setup = [Heterogeneous] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    N = 64
    hm = Heterogeneous(m; Vθ = fill(m.Vθ, N), R = fill(m.R, N))   # overrides equal the scalar values
    @test Dewdrop.statevars(hm) == Dewdrop.statevars(m)
    @test Dewdrop.float_type(hm) == Float64
    prob_s = DewdropNetwork(m, N; input = 30.0, tspan = (0.0, 200.0))
    prob_h = DewdropNetwork(hm, N; input = 30.0, tspan = (0.0, 200.0))
    s = solve(prob_s, FixedStep(0.1))
    h = solve(prob_h, FixedStep(0.1))
    @test sum(s.spike_count) > 0
    @test h.spike_count == s.spike_count                          # identical: overrides match the scalar
    @test h.state.state.V == s.state.state.V
end

@testitem "per-neuron parameter takes effect (heterogeneous threshold)" tags = [:fast] setup = [Heterogeneous] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    N = 100
    Vθ = [i <= N ÷ 2 ? 20.0 : 1.0e6 for i in 1:N]                 # second half: unreachable threshold
    hm = Heterogeneous(m; Vθ = Vθ)
    sol = solve(DewdropNetwork(hm, N; input = 30.0, tspan = (0.0, 300.0)), FixedStep(0.1))
    @test all(>(0), sol.spike_count[1:(N ÷ 2)])                   # low-threshold half fires
    @test all(==(0), sol.spike_count[(N ÷ 2 + 1):end])           # high-threshold half never fires
end

@testitem "block E/I heterogeneity: only E adapts (E/I pattern)" tags = [:fast] setup = [Heterogeneous] begin
    base = AdaptLIF(;
        τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -65.0, R = 1.0, tref = 2.0,
        a = 0.0, b = 0.0, τw = 150.0
    )
    N = 100
    b = [i <= N ÷ 2 ? 1.0 : 0.0 for i in 1:N]                     # E (1:50) adapt, I (51:100) do not
    hm = Heterogeneous(base; b = b)
    sol = solve(DewdropNetwork(hm, N; input = 20.0, tspan = (0.0, 1000.0)), FixedStep(0.1))
    @test sum(sol.spike_count[1:(N ÷ 2)]) > 0
    # spike-frequency adaptation suppresses the adapting half relative to the non-adapting half
    @test sum(sol.spike_count[1:(N ÷ 2)]) < sum(sol.spike_count[(N ÷ 2 + 1):end])
end

@testitem "reproducible per-neuron fill helper" tags = [:fast] setup = [Heterogeneous] begin
    @test Dewdrop.per_neuron(i -> 2.0 * i, 5) == [2.0, 4.0, 6.0, 8.0, 10.0]
    # counter-RNG fill is reproducible (same seed → same draws), the endorsed distribution path
    f = i -> Dewdrop.draw_uniform(Float64, UInt64(7), 0, i)
    @test Dewdrop.per_neuron(f, 50) == Dewdrop.per_neuron(f, 50)
end

@testitem "heterogeneous: CPU broadcast ≡ JLArray fused; allocation-free" tags = [:fast] setup = [Heterogeneous] begin
    let
        m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
        N = 64
        hm = Heterogeneous(m; Vθ = [15.0 + 0.1 * i for i in 1:N], tref = fill(2.0, N))
        prob = DewdropNetwork(hm, N; input = 25.0, tspan = (0.0, 50.0))
        cpu = init(prob, FixedStep(0.1))
        gpu = adapt(JLArray, init(prob, FixedStep(0.1)))
        for _ in 1:500
            step!(cpu); step!(gpu)
        end
        @test sum(cpu.spike_count) > 0
        @test Array(gpu.spike_count) == cpu.spike_count
        @test Array(gpu.state.state.V) ≈ cpu.state.state.V

        # the per-neuron model resolution is allocation-free (the hot-loop concern): the reconstructed
        # isbits model lives on the stack. (The fused step itself allocates a fixed KA launch, by design.)
        Dewdrop._resolve(hm, 1)
        @test @allocated(Dewdrop._resolve(hm, 1)) == 0
        @test Dewdrop._resolve(hm, 3) isa typeof(m)            # resolves to the base (scalar) model type
    end
end

@testitem "the arrays of a model move to the architecture of the network" tags = [:fast] setup = [Heterogeneous] begin
    m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
    hm = Heterogeneous(m; Vθ = [15.0, 20.0, 25.0, 30.0])
    on(arch, model) = DewdropNetwork(model, 4; input = 40.0, tspan = (0.0, 100.0), arch)
    @test on(JLDevice(), hm).model.params.Vθ isa JLArray
    @test on(JLDevice(), MultiModel([m, hm], [2, 2])).model.models[2].params.Vθ isa JLArray
    @test on(JLDevice(), m).model === m
    @test on(Dewdrop.CPU(), hm).model.params.Vθ === hm.params.Vθ       # nothing to move, nothing copied
end
