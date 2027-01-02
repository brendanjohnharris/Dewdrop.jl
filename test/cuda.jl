# The CUDA GPU backend. The architecture seam (`array_type(GPU()) = CuArray`) plus the
# Adapt-movable, KernelAbstractions-kernel engine means a network built with `arch = GPU()` runs
# entirely on the device with no kernel changes. The arch-seam check runs anywhere CUDA loads;
# the device-simulation checks are guarded by `CUDA.functional()` (they need a real GPU).
@testitem "CUDA GPU backend" begin
    using Statistics

    using CUDA

    let
        @testset "architecture seam (no functional GPU required)" begin
            @test Dewdrop.array_type(Dewdrop.GPU()) === CuArray          # type-level; no device needed
        end

        if !CUDA.functional()
            @info "CUDA not functional on this host: skipping GPU device simulations"
        else
            m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)

            @testset "counter-based drive RNG is bit-identical GPU == CPU" begin
                cpu = [Dewdrop.draw_poisson(2.0, UInt64(7), 5, i) for i in 1:256]
                gpu = Array(Dewdrop.draw_poisson.(2.0, UInt64(7), 5, CuArray(1:256)))
                @test gpu == cpu                                         # a pure (seed,step,entity) fn
                @test Dewdrop.architecture(CuArray([1.0, 2.0])) === Dewdrop.GPU()
            end

            # build the SAME network on a given architecture (deterministic connectivity + drive)
            function ei_net(arch; T = 200.0)
                ce = fixed_prob(arch, 200, 200, 0.1; weight = 0.5, delay = steps(15), seed = UInt64(1), sources = 1:160, allow_self = false)
                ci = fixed_prob(arch, 200, 200, 0.1; weight = -1.0, delay = steps(15), seed = UInt64(2), sources = 161:200, allow_self = false)
                return DewdropNetwork(
                    m, 200; input = 0.0, tspan = (0.0, T), arch = arch,
                    projections = (Projection(DeltaSynapse(), ce), Projection(DeltaSynapse(), ci)),
                    drive = PoissonDrive(rate = 20.0, weight = 0.5, seed = UInt64(3))
                )
            end

            @testset "connected + driven net + monitors: GPU runs on-device and matches CPU" begin
                rec = (spikes = Spikes(), V = Trace(:V), rate = Aggregate(Spikes(), sum))
                g = solve(ei_net(Dewdrop.GPU()), FixedStep(0.1); record = rec)
                c = solve(ei_net(Dewdrop.CPU()), FixedStep(0.1); record = rec)
                # state ran on the device; monitor STORES come back host-resident
                @test g.record.V.data isa Matrix{Float64}
                @test g.record.spikes.data isa Matrix{Bool}
                # exact-weight delta synapses → the atomic scatter is order-independent here → bit-equal
                @test sum(g.spike_count) == sum(c.spike_count)
                @test g.record.rate.data == c.record.rate.data
                @test vec(sum(g.record.spikes.data; dims = 1)) == vec(g.record.rate.data)   # raster ⇔ aggregate
                tg, ig = raster(g)
                @test length(tg) == sum(g.spike_count) && all(x -> 1 ≤ x ≤ 200, ig)
            end

            @testset "a recording of some of the neurons comes back with host indices" begin
                for of in (1:50, [150, 3, 77])
                    g, c = map((Dewdrop.GPU(), Dewdrop.CPU())) do arch
                        raster(solve(ei_net(arch), FixedStep(0.1); record = (spikes = Spikes(; of),)))
                    end
                    @test g == c
                    @test !isempty(g[2])
                end
                rec = (s = Spikes(of = 1:50), V = Trace(:V; of = 1:50), r = SpikeRate(of = 1:50))
                b = solve(ei_net(Dewdrop.GPU()), FixedStep(0.1); batch = 2, record = rec)
                @test all(r -> r.neurons isa Vector && r.neurons == 1:50, b.record)
            end

            @testset "COBA conductance synapses + randomized init on GPU" begin
                function coba(arch)
                    mc = LIF(; τ = 20.0, EL = -60.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 5.0)
                    ce = fixed_prob(arch, 500, 500, 0.05; weight = 0.6, delay = steps(1), seed = UInt64(1), sources = 1:400)
                    ci = fixed_prob(arch, 500, 500, 0.05; weight = 6.7, delay = steps(1), seed = UInt64(2), sources = 401:500)
                    return DewdropNetwork(
                        mc, 500; input = 0.0, tspan = (0.0, 200.0), arch = arch,
                        projections = (
                            Projection(ConductanceSynapse(τ = 5.0, Erev = 0.0), ce),
                            Projection(ConductanceSynapse(τ = 10.0, Erev = -80.0), ci),
                        ),
                        drive = PoissonDrive(rate = 6.0, weight = 0.1, seed = UInt64(7))
                    )
                end
                g = solve(coba(Dewdrop.GPU()), FixedStep(0.1); v0 = (-60.0, -50.0), record = (spikes = Spikes(),))
                c = solve(coba(Dewdrop.CPU()), FixedStep(0.1); v0 = (-60.0, -50.0), record = (spikes = Spikes(),))
                @test isapprox(sum(g.spike_count), sum(c.spike_count); rtol = 0.02)   # atomic-scatter tolerance
            end

            @testset "deterministic subthreshold LIF: GPU ≈ CPU exact propagator" begin
                # no scatter, no drive, sub-θ → the only GPU/CPU difference is `exp` ULP (CUDA
                # libdevice vs CPU libm), so the trace matches to floating-point tolerance.
                sg = solve(
                    DewdropNetwork(m, 64; input = 15.0, tspan = (0.0, 100.0), arch = Dewdrop.GPU()),
                    FixedStep(0.1); record = (V = Trace(:V),)
                )
                sc = solve(
                    DewdropNetwork(m, 64; input = 15.0, tspan = (0.0, 100.0), arch = Dewdrop.CPU()),
                    FixedStep(0.1); record = (V = Trace(:V),)
                )
                @test sum(sg.spike_count) == 0 == sum(sc.spike_count)   # sub-θ (V∞ = 15 < Vθ = 20)
                @test sg.record.V.data ≈ sc.record.V.data
            end

            @testset "per-neuron ConstantCurrent in `stimuli =` moves to the device" begin
                I = [1.0, 3.0, -2.0, 5.0]
                net = DewdropNetwork(m, 4; input = 0.5, stimuli = ConstantCurrent(I), tspan = (0.0, 100.0), arch = Dewdrop.GPU())
                exact = [(0.5 + I[i]) * (1 - exp(-0.1k / 20.0)) for i in 1:4, k in 1:1000]   # sub-threshold: V(t) = R·I·(1 - exp(-t/τ))
                rec = (V = Trace(:V),)
                @test maximum(abs, solve(net, FixedStep(0.1); record = rec).record.V.data .- exact) < 1.0e-9
                @test maximum(abs, solve(net, FixedStep(0.1); record = rec, batch = 2).record.V.data[:, 2, :] .- exact) < 1.0e-9
            end

            @testset "a model with per-neuron arrays moves to the device" begin
                hm = Heterogeneous(m; Vθ = collect(range(15.0, 25.0; length = 64)))
                for model in (hm, Dewdrop.MultiModel([m, hm], [32, 32]))
                    net(arch) = DewdropNetwork(model, 64; input = 30.0, tspan = (0.0, 100.0), arch = arch)
                    g = solve(net(Dewdrop.GPU()), FixedStep(0.1))
                    c = solve(net(Dewdrop.CPU()), FixedStep(0.1))
                    @test all(>(0), c.spike_count)
                    @test Array(g.spike_count) == c.spike_count
                end
            end

            @testset "a connectome has to fit the network" begin
                conn(n) = fixed_prob(Dewdrop.GPU(), n, n, 0.2; weight = 1.0, delay = steps(1), seed = UInt64(1))
                start(n; kw...) = init(
                    DewdropNetwork(
                        m, 50; input = 25.0, tspan = (0.0, 5.0), arch = Dewdrop.GPU(),
                        projection = Projection(CurrentSynapse(τ = 5.0), conn(n))
                    ), FixedStep(0.1); kw...
                )
                for kw in ((;), (; batch = 2))
                    @test start(50; kw...).n == 0
                    @test_throws ArgumentError start(40; kw...)
                    @test_throws ArgumentError start(60; kw...)
                end
            end

            @testset "MultiModel (AdEx-E + LIF-I) runs on-device + matches CPU" begin
                # multi-type populations: the fused launch loops the groups, launching the per-neuron
                # kernel once per (model, range). On the GPU each group is its own monomorphic launch over
                # the union SoA; with no synapses the run is deterministic, matching the CPU per-group path.
                mE = AdEx(;
                    C = 200.0, gL = 10.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -58.0, Vpeak = 0.0,
                    a = 2.0, b = 60.0, τw = 120.0, tref = 2.0
                )
                mI = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)
                net(arch) = DewdropNetwork(
                    Dewdrop.MultiModel([mE, mI], [64, 64]), 128;
                    input = vcat(fill(700.0, 64), fill(400.0, 64)), tspan = (0.0, 150.0), arch = arch
                )
                g = solve(net(Dewdrop.GPU()), FixedStep(0.05))
                c = solve(net(Dewdrop.CPU()), FixedStep(0.05))
                @test sum(Array(g.spike_count)[1:64]) > 0                  # AdEx group fired on-device
                @test sum(Array(g.spike_count)[65:128]) > 0               # LIF group fired on-device
                @test Array(g.spike_count) == c.spike_count               # per-group launches ≡ CPU (no scatter)
                @test Array(g.state.state.w) ≈ c.state.state.w            # adaptation column matches (exp ULP)
            end

            @testset "refractory period, Poisson counts, and growing STDP weights in Float32" begin
                lif(tref) = LIF(; τ = 20.0f0, EL = 0.0f0, Vθ = 20.0f0, Vr = 0.0f0, R = 1.0f0, tref)
                for (tref, dt, k) in ((0.5f0, 0.1f0, 5), (2.5f0, 0.1f0, 25), (9.5f0, 0.1f0, 95), (120.0f0, 0.01f0, 12_000))
                    net = DewdropNetwork(lif(tref), 1; input = 1.0f6, tspan = (0.0f0, 2.5f0 * (tref + dt)), arch = Dewdrop.GPU())
                    fired = solve(net, FixedStep(dt); record = (spikes = Spikes(),)).record.spikes.data
                    # fires on its first free step, `k` clamped ones after a spike
                    @test diff(findall(vec(fired))) == [k + 1, k + 1]
                end

                for λ in (2.0f0, 60.0f0, 150.0f0, 500.0f0)
                    cpu = [Dewdrop.draw_poisson(λ, UInt64(7), 5, i) for i in 1:10_000]
                    gpu = Array(Dewdrop.draw_poisson.(λ, UInt64(7), 5, CuArray(1:10_000)))
                    @test maximum(abs, gpu - cpu) ≤ 1                         # the last bit of `exp` may differ
                    @test abs(mean(gpu) - λ) < 5 * sqrt(λ / 10_000)
                end

                function grown(arch)                                          # every weight reaches 5, from 1e-4
                    conn = fixed_prob(arch, 30, 30, 1.0; weight = 1.0f-4, delay = steps(5), seed = UInt64(1), allow_self = false)
                    rule = STDP(; Aplus = 1.0f0, Aminus = 0.0f0, τplus = 20.0f0, τminus = 20.0f0, wmin = 0.0f0, wmax = 5.0f0)
                    projection = Projection(CurrentSynapse(; τ = 5.0f0), conn; plasticity = rule)
                    net = DewdropNetwork(lif(2.0f0), 30; input = 30.0f0, tspan = (0.0f0, 400.0f0), arch, projection)
                    integ = init(net, FixedStep(0.1f0); record = (V = Trace(:V),))
                    return solve!(integ).record.V.data, Array(integ.syns[1].weight)
                end
                (Vg, wg), (Vc, wc) = grown(Dewdrop.GPU()), grown(Dewdrop.CPU())
                @test all(==(5), wg) && all(==(5), wc)
                @test Vg ≈ Vc
            end

            @testset "a Float32 network computes in Float32, whatever the number type of its parameters" begin
                alg, N, gpu = FixedStep(0.1f0), 64, Dewdrop.GPU()
                conn = fixed_prob(gpu, N, N, 0.2; weight = 0.4f0, delay = 1.5f0, seed = 7)
                lif = LIF(; τ = 20.0f0, EL = -60.0f0, Vθ = -50.0f0, Vr = -60.0f0, R = 1.0f0, tref = 2.0f0)
                net(n) = DewdropNetwork(
                    lif, N; input = 11.0f0, tspan = (0.0f0, 50.0f0), arch = gpu,
                    projections = map(s -> Projection(s, conn), (CurrentSynapse(; τ = n(2)), ConductanceSynapse(; τ = n(2), Erev = n(0)))),
                    stimuli = (PoissonDrive(; rate = n(2), weight = n(1), seed = 3), WhiteNoise(n(3); seed = 3), TimedArray(n.(mod.(1:500, 7))))
                )
                V(n; kw...) = solve(net(n), alg; record = (; V = Trace(:V)), progress = false, kw...).record.V.data
                for kw in ((;), (; batch = 2)), number in (Float64, Int)
                    @test V(number; kw...) == V(Float32; kw...)
                end
            end

            @testset "pulses, rate tables, and a member's projection act as on the CPU" begin
                alg = FixedStep(0.1f0)
                lif = LIF(; τ = 20.0f0, EL = 0.0f0, Vθ = 20.0f0, Vr = 0.0f0, R = 1.0f0, tref = 2.0f0)
                table = hcat(fill(3.0f0, 40, 100), fill(NaN32, 40))       # the run does not reach the last column
                driven(arch, rates = table) = DewdropNetwork(
                    lif, 40; input = 0.0f0, tspan = (0.3f0, 10.3f0), arch, stimuli = (
                        pulses(; amplitude = 8.0f0, period = 0.7f0, width = 0.3f0, t0 = 0.6f0),
                        InhomogeneousPoisson(rates; weight = 9.0f0, seed = 3),
                    )
                )
                run(args...) = solve(driven(args...), alg; record = (i = Trace(:itot), s = Spikes()), progress = false).record
                c = run(Dewdrop.CPU())
                for rates in (table, permutedims(table)', PermutedDimsArray(permutedims(table), (2, 1)))
                    g = run(Dewdrop.GPU(), rates)
                    @test g.i.data == c.i.data && sum(g.i.data[1, :] .> 0) == 42
                    @test g.s.data == c.s.data && any(g.s.data)
                    integ = init(driven(Dewdrop.GPU(), rates), alg)
                    solve!(integ)
                    @test_throws ArgumentError step!(integ)
                end

                conn(arch) = fixed_prob(arch, 40, 40, 0.3; weight = 4.0f0, delay = steps(5), seed = 1)
                coupled(arch, τ) = DewdropNetwork(lif, 40; input = 25.0f0, tspan = (0.0f0, 50.0f0), arch, projection = Projection(CurrentSynapse(; τ), conn(arch)))
                Isyn(net; kw...) = solve(net, alg; record = (; i = Trace(:Isyn; projection = 1, kw...)), progress = false)
                nets = [coupled(Dewdrop.GPU(), τ) for τ in (5.0f0, 9.0f0)]
                second = solve(batch(nets), alg; mode = :block, record = (; i = Trace(:Isyn; of = :member2, projection = 1)), progress = false)
                @test second.raw.record.i.data == Isyn(nets[2]).record.i.data != Isyn(nets[1]).record.i.data
            end

            @testset "an aggregate of a block network has one row per member" begin
                function member_rows(arch, sizes)
                    members = map(enumerate(sizes)) do (k, n)
                        wiring = fixed_prob(arch, n, n, 0.3; weight = 4.0f0, delay = steps(5), seed = k)
                        cell = LIF(; τ = 20.0f0, EL = 0.0f0, Vθ = 20.0f0, Vr = 10.0f0, R = 1.0f0, tref = 2.0f0)
                        DewdropNetwork(cell, n; input = 20.0f0 + 5k, tspan = (0.0f0, 50.0f0), arch, projection = Projection(CurrentSynapse(; τ = 5.0f0), wiring))
                    end
                    monitors = (spikes = Aggregate(Spikes(), sum), voltage = Aggregate(Trace(:V), :mean; bin = 4))
                    stack = solve(batch(members), FixedStep(0.1f0); mode = :block, record = monitors, progress = false).raw
                    fired = Array(stack.spike_count)
                    return stack.record.spikes.data, stack.record.voltage.data, [sum(fired[stack.subpops[Symbol(:member, b)]]) for b in eachindex(members)]
                end
                @testset "$sizes" for sizes in ((40, 40, 40), (40, 7, 90))
                    on_gpu, on_cpu = member_rows(Dewdrop.GPU(), sizes), member_rows(Dewdrop.CPU(), sizes)
                    @test size(on_gpu[1]) == size(on_cpu[1]) == (3, 500)
                    @test vec(sum(on_gpu[1]; dims = 2)) == on_gpu[3] && all(>(0), on_gpu[3])
                    @test on_gpu[2][:, 1:25] ≈ on_cpu[2][:, 1:25] rtol = 1.0f-4
                end
            end

            @testset "a network with more parts than Julia's short tuples hold" begin
                cell = LIF(; τ = 10.0f0, EL = 0.0f0, Vθ = 15.0f0, Vr = 0.0f0, R = 1.0f0, tref = 2.0f0)
                function many(arch, alike)
                    wiring(j) = fixed_prob(arch, 200, 200, 0.05; weight = 0.3f0, delay = 1.0f0, seed = j)
                    projections = Tuple(Projection(CurrentSynapse(; τ = alike ? 2.0f0 : 2.0f0 + j / 100.0f0), wiring(j)) for j in 1:40)
                    net = DewdropNetwork(cell, 200; input = collect(Float32, range(14, 20; length = 200)), tspan = (0.0f0, 50.0f0), arch, projections)
                    record = NamedTuple(Symbol(:r, j) => Spikes(; of = j:j) for j in 1:40)
                    return solve(net, FixedStep(0.1f0); record, progress = false)
                end
                for alike in (true, false)                  # as one projection, and each by itself
                    on_gpu, on_cpu = many(Dewdrop.GPU(), alike), many(Dewdrop.CPU(), alike)
                    @test Array(on_gpu.spike_count) == on_cpu.spike_count && sum(on_cpu.spike_count) > 200
                    @test sum(on_gpu.record.r40.data) == on_cpu.spike_count[40]
                end
                vars = [Symbol(:x, j) for j in 1:40]
                @eval @neuron ManyVariables begin
                    @parameters b = 1.0f0
                    @state V refrac $(vars...)
                    $([:(@step $x = $x + b * dt) for x in vars]...)
                    @asymptote I
                    @resistance 1
                    @timeconstant 10
                    @threshold V ≥ 15
                    $([:(@jump $x = $x / 2) for x in vars]...)
                    @reset 0
                    @refractory 2
                end
                wide(arch) = solve(DewdropNetwork(Base.invokelatest(ManyVariables), 50; input = 20.0f0, tspan = (0.0f0, 50.0f0), arch), FixedStep(0.1f0); progress = false)
                g, c = Base.invokelatest(wide, Dewdrop.GPU()), Base.invokelatest(wide, Dewdrop.CPU())
                @test Array(g.spike_count) == c.spike_count && sum(c.spike_count) > 0
                @test Array(g.state.state.x40) ≈ c.state.state.x40
            end

            @testset "Int32 indices + Float32 path on the GPU (scatter perf knobs)" begin
                function ei(::Type{T}, N, IT; Tend = 150.0) where {T}
                    mm = LIF(; τ = T(20), EL = T(0), Vθ = T(20), Vr = T(10), R = T(1), tref = T(2))
                    ce = fixed_prob(Dewdrop.GPU(), N, N, 0.1; weight = T(0.5), delay = steps(15), seed = UInt64(1), sources = 1:(4N ÷ 5), allow_self = false, index_type = IT)
                    ci = fixed_prob(Dewdrop.GPU(), N, N, 0.1; weight = T(-1.0), delay = steps(15), seed = UInt64(2), sources = (4N ÷ 5 + 1):N, allow_self = false, index_type = IT)
                    DewdropNetwork(
                        mm, N; input = T(0), tspan = (T(0), T(Tend)), arch = Dewdrop.GPU(),
                        projections = (Projection(DeltaSynapse(), ce), Projection(DeltaSynapse(), ci)),
                        drive = PoissonDrive(rate = T(20), weight = T(0.5), seed = UInt64(3))
                    )
                end
                # Int32 indices: identical connectome ⇒ bit-identical results (the edge-parallel scatter
                # reads conn.src/post regardless of index width)
                g64 = solve(ei(Float64, 4000, Int), FixedStep(0.1))
                g32idx = solve(ei(Float64, 4000, Int32), FixedStep(0.1))
                @test eltype(ei(Float64, 64, Int32).projections[1].conn.post) == Int32
                @test Array(g64.spike_count) == Array(g32idx.spike_count)
                # Float32 state: same dynamics within floating-point tolerance
                gf32 = solve(ei(Float32, 4000, Int32), FixedStep(0.1f0))
                @test eltype(gf32.state.state.V) == Float32
                @test isapprox(sum(Array(gf32.spike_count)), sum(Array(g64.spike_count)); rtol = 0.05)
            end

            @testset "compacted scatter on the GPU: bit-identical to edge-parallel + faster when sparse" begin
                function ein(N, p; Tend = 100.0, w = 0.01)
                    mm = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
                    ce = fixed_prob(Dewdrop.GPU(), N, N, p; weight = w, delay = steps(15), seed = UInt64(1), sources = 1:(4N ÷ 5), allow_self = false)
                    ci = fixed_prob(Dewdrop.GPU(), N, N, p; weight = -w, delay = steps(15), seed = UInt64(2), sources = (4N ÷ 5 + 1):N, allow_self = false)
                    DewdropNetwork(
                        mm, N; input = 0.0, tspan = (0.0, Tend), arch = Dewdrop.GPU(),
                        projections = (Projection(DeltaSynapse(), ce), Projection(DeltaSynapse(), ci)),
                        drive = PoissonDrive(rate = 2.0, weight = 0.4, seed = UInt64(3))
                    )
                end
                # exact-weight delta → the compacted and edge scatters deposit the same set in any order
                small = ein(2000, 0.1)
                @test Array(solve(small, FixedStep(0.1); scatter = :compacted, advise = false).spike_count) ==
                    Array(solve(small, FixedStep(0.1); scatter = :edge, advise = false).spike_count)

                # large + sparse: compaction should beat edge-parallel
                big = ein(40_000, 0.05)
                solve(big, FixedStep(0.1); scatter = :edge, advise = false)        # warm
                solve(big, FixedStep(0.1); scatter = :compacted, advise = false)
                te = minimum(@elapsed(CUDA.@sync solve(big, FixedStep(0.1); scatter = :edge, advise = false)) for _ in 1:2)
                tc = minimum(@elapsed(CUDA.@sync solve(big, FixedStep(0.1); scatter = :compacted, advise = false)) for _ in 1:2)
                @info "compacted vs edge scatter (large, sparse)" edge_s = te compacted_s = tc speedup = te / tc
                @test tc < te                                                       # compaction wins here
            end

            @testset "fused megakernel makes the GPU faster than the CPU at scale" begin
                # The fused dense step + pipelined (no per-step sync) device stream removes the
                # launch-bound tax: at N = 20k the GPU runs several × the CPU throughput. Assert a
                # conservative ≥ 1.5× (the measured margin is ~5×) so a shared host stays non-flaky.
                N, T = 20_000, 100.0
                netp(arch) = DewdropNetwork(
                    m, N; input = 0.0, tspan = (0.0, T), arch = arch,
                    projections = (
                        Projection(
                            DeltaSynapse(),
                            fixed_prob(arch, N, N, 0.02; weight = 0.5, delay = steps(15), seed = UInt64(1), sources = 1:(4N ÷ 5), allow_self = false)
                        ),
                        Projection(
                            DeltaSynapse(),
                            fixed_prob(arch, N, N, 0.02; weight = -1.0, delay = steps(15), seed = UInt64(2), sources = (4N ÷ 5 + 1):N, allow_self = false)
                        ),
                    ),
                    drive = PoissonDrive(rate = 20.0, weight = 0.5, seed = UInt64(3))
                )
                rec = (spikes = Spikes(),)
                solve(netp(Dewdrop.GPU()), FixedStep(0.1); record = rec)   # warm up (compile)
                solve(netp(Dewdrop.CPU()), FixedStep(0.1); record = rec)
                tg = minimum(@elapsed(CUDA.@sync solve(netp(Dewdrop.GPU()), FixedStep(0.1); record = rec)) for _ in 1:3)
                tc = minimum(@elapsed(solve(netp(Dewdrop.CPU()), FixedStep(0.1); record = rec)) for _ in 1:3)
                @info "fused throughput" N gpu_s = tg cpu_s = tc speedup = tc / tg
                @test tc / tg ≥ 1.5
            end

            @testset "ensemble batching on the GPU: bit-exact reference + speedup vs sequential" begin
                # B independent instances sharing one CSR, varying only per-column input; with the
                # drive stream forced to 0 each column must match a scalar GPU solve bit-for-bit.
                N, B, T = 500, 8, 100.0
                netp(input, arch) = DewdropNetwork(
                    m, N; input = input, tspan = (0.0, T), arch = arch,
                    projections = (
                        Projection(
                            DeltaSynapse(),
                            fixed_prob(arch, N, N, 0.1; weight = 0.5, delay = steps(15), seed = UInt64(1), sources = 1:(4N ÷ 5), allow_self = false)
                        ),
                        Projection(
                            DeltaSynapse(),
                            fixed_prob(arch, N, N, 0.1; weight = -1.0, delay = steps(15), seed = UInt64(2), sources = (4N ÷ 5 + 1):N, allow_self = false)
                        ),
                    ),
                    drive = PoissonDrive(rate = 20.0, weight = 0.5, seed = UInt64(3))
                )
                inputs = [(b - 1) * 0.3 for b in 1:B]
                inMat = Dewdrop.on_architecture(Dewdrop.GPU(), repeat(reshape(inputs, 1, B), N, 1))
                scal = [Array(solve(netp(inputs[b], Dewdrop.GPU()), FixedStep(0.1)).spike_count) for b in 1:B]
                bs = solve(netp(0.0, Dewdrop.GPU()), FixedStep(0.1); batch = B, input = inMat, streams = fill(0, B))
                bc = Array(bs.spike_count)
                @test size(bc) == (N, B)
                @test all(bc[:, b] == scal[b] for b in 1:B)              # every GPU column == its scalar GPU run

                # speedup: one B-batched solve vs B sequential scalar solves (same total work)
                Nb, Bb, Tb = 2000, 24, 150.0
                pin = netp(0.0, Dewdrop.GPU())   # warm compile
                solve(pin, FixedStep(0.1); batch = 4, streams = 0:3)
                big = DewdropNetwork(
                    m, Nb; input = 0.0, tspan = (0.0, Tb), arch = Dewdrop.GPU(),
                    projections = (
                        Projection(
                            DeltaSynapse(),
                            fixed_prob(Dewdrop.GPU(), Nb, Nb, 0.05; weight = 0.5, delay = steps(15), seed = UInt64(1), sources = 1:(4Nb ÷ 5), allow_self = false)
                        ),
                        Projection(
                            DeltaSynapse(),
                            fixed_prob(Dewdrop.GPU(), Nb, Nb, 0.05; weight = -1.0, delay = steps(15), seed = UInt64(2), sources = (4Nb ÷ 5 + 1):Nb, allow_self = false)
                        ),
                    ),
                    drive = PoissonDrive(rate = 20.0, weight = 0.5, seed = UInt64(3))
                )
                solve(big, FixedStep(0.1); batch = Bb, streams = 0:(Bb - 1))     # warm
                for k in 1:Bb
                    solve(big, FixedStep(0.1))
                end                   # warm
                tbatch = minimum(@elapsed(CUDA.@sync solve(big, FixedStep(0.1); batch = Bb, streams = 0:(Bb - 1))) for _ in 1:2)
                tseq = minimum(
                    @elapsed(
                        CUDA.@sync (
                            for k in 1:Bb
                                solve(big, FixedStep(0.1))
                            end
                        )
                    ) for _ in 1:2
                )
                @info "ensemble batching throughput" N = Nb B = Bb batched_s = tbatch sequential_s = tseq speedup = tseq / tbatch
                @test tseq / tbatch ≥ 3.0                                  # measured ~12×; conservative guard
            end

            @testset "batch members on the device equal the CPU's, in every mode" begin
                cpu, gpu, N = Dewdrop.CPU(), Dewdrop.GPU(), 50
                net(arch, model; kw...) = DewdropNetwork(
                    model, N; input = 15.0, tspan = (0.0, 50.0), arch, drive = PoissonDrive(rate = 5.0, weight = 0.5, seed = 3),
                    projection = Projection(
                        DeltaSynapse(),
                        fixed_prob(arch, N, N, 0.2; weight = 0.5, delay = steps(5), seed = UInt64(1), allow_self = false)
                    ), kw...
                )
                counts(nets, mode) = solve(batch(nets), FixedStep(0.1); mode, v0 = (0.0, 20.0), progress = false).spike_counts

                stimuli = (
                    InhomogeneousPoisson([0.1 * i for i in 1:N]; weight = 0.5, seed = 5),
                    FunctionalCurrent((i, t) -> 0.1 * i), TimedArray([0.2 * i for i in 1:N, n in 1:500]),
                )
                same(arch) = fill(net(arch, m; noise = WhiteNoise(10.0; seed = 4), stimuli), 3)
                ref = counts(same(cpu), :shared)
                @test allunique(ref)
                for mode in (:shared, :multirun, :block)
                    @test counts(same(gpu), mode) == ref
                end

                # the device and the host round `lo + (hi - lo) * u` differently, so all modes draw `v0` on the device
                m32 = LIF(; τ = 20.0f0, EL = 0.0f0, Vθ = 20.0f0, Vr = 10.0f0, R = 1.0f0, tref = 2.0f0)
                net32 = DewdropNetwork(m32, 500; input = 15.0f0, tspan = (0.0f0, 5.0f0), arch = gpu)
                volts(x; kw...) = solve(x, FixedStep(0.1f0); v0 = (-7.3f0, 19.1f0), record = (V = Trace(:V),), progress = false, kw...)
                own = volts(net32).record.V.data
                twice(mode) = volts(batch([net32, net32]); mode, streams = [0, 0]).raw
                @test twice(:shared).record.V.data[:, 1, :] == own
                @test twice(:multirun)[1].record.V.data == own
                @test twice(:block).record.V.data[1:500, :] == own

                # per-neuron parameters held on the device, in two float types
                Vθ = collect(range(16.0, 24.0, N))
                faster = LIF(; τ = 10.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
                differ(arch) = [
                    net(arch, Heterogeneous(m; Vθ = Dewdrop.on_architecture(arch, Vθ))),
                    net(arch, Heterogeneous(faster; Vθ = Dewdrop.on_architecture(arch, Float32.(Vθ)))), net(arch, faster),
                ]
                @test counts(differ(gpu), :block) == counts(differ(cpu), :multirun)
            end

            @testset "batched groups, inputs per member, and inputs through a synapse" begin
                alg, N, B = FixedStep(0.1), 40, 3
                gain = [(0.5 + i / N) * (1 + b / 2) for i in 1:N, b in 1:B]       # held by the functions, so it moves with them
                E = AdEx(;
                    C = 200.0, gL = 10.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -58.0, Vpeak = 0.0,
                    a = 2.0, b = 60.0, τw = 120.0, tref = 2.0
                )
                I = LIF(; τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -60.0, R = 0.1, tref = 2.0)
                ampa = ConductanceSynapse(; τ = 5.0, Erev = 0.0)
                conn = fixed_prob(Dewdrop.CPU(), N, N, 0.2; weight = 0.5, delay = steps(5), seed = 1)
                function net(arch)
                    through(stim, targets) = Projection(SynapticInput(ampa, stim, targets), Dewdrop._empty_csr(arch, N))
                    return DewdropNetwork(
                        MultiModel([E, I], [30, 10]), N; input = vcat(fill(300.0, 30), fill(100.0, 10)), tspan = (0.0, 100.0), arch,
                        projections = (
                            Projection(ampa, Dewdrop.on_architecture(arch, conn)),
                            through(InhomogeneousPoisson((i, t, b) -> 0.4 * gain[i, b]; weight = 1.0, seed = 2), 1:30),
                            through(PoissonDrive(; rate = 0.5, weight = 1.0, seed = 3), 31:40),
                        ),
                        stimuli = (FunctionalCurrent((i, t, b) -> 10 * gain[i, b]), FunctionalConductance((i, t, b) -> gain[i, b]; Erev = -80.0))
                    )
                end
                cpu = solve(net(Dewdrop.CPU()), alg; batch = B, progress = false)
                @test allunique(eachcol(cpu.spike_count)) && all(>(0), sum(cpu.spike_count[31:40, :]; dims = 1))
                chosen(members) = init(net(Dewdrop.GPU()), alg; batch = members, progress = false).compaction
                many = 11 * 10^6 ÷ Dewdrop.nedges(conn) + 1
                @test chosen(B) === nothing && chosen(many) !== nothing             # `:auto` counts the members
                for scatter in (:edge, :compacted)
                    gpu = solve(net(Dewdrop.GPU()), alg; batch = B, scatter, progress = false)
                    @test Array(gpu.spike_count) == cpu.spike_count
                    @test Array(gpu.state.state.V) ≈ cpu.state.state.V rtol = 1.0e-8
                end
                for mode in (:shared, :multirun, :block)
                    bs = solve(batch(fill(net(Dewdrop.GPU()), B)), alg; mode, progress = false)
                    @test reduce(hcat, bs.spike_counts) == cpu.spike_count
                end
                @test Array(solve(net(Dewdrop.GPU()), alg; progress = false).spike_count) == cpu.spike_count[:, 1]
            end
            @testset "launches of awkward size" begin
                alg, m = FixedStep(0.1f0), LIF(; τ = 20.0f0, EL = 0.0f0, Vθ = 20.0f0, Vr = 0.0f0, R = 1.0f0, tref = 2.0f0)
                grouped(arch) = DewdropNetwork(MultiModel([m, m, m], [3, 0, 2]), 5; input = 30.0f0, tspan = (0.0f0, 50.0f0), arch)
                for kw in ((;), (; batch = 2))                                          # one group is empty
                    counts(arch) = Array(solve(grouped(arch), alg; progress = false, kw...).spike_count)
                    @test counts(Dewdrop.GPU()) == counts(Dewdrop.CPU()) && all(>(0), counts(Dewdrop.CPU()))
                end
                net = DewdropNetwork(grouped(Dewdrop.GPU()).model, 5; input = 30.0f0, tspan = (0.0f0, 50.0f0), subpops = (; none = 4:3), arch = Dewdrop.GPU())
                of = :none
                @testset "$name of an empty group" for (name, spec) in (
                        "Trace" => Trace(:V; of), "Spikes" => Spikes(; of), "SpikeRate" => SpikeRate(; of),
                        "MADev" => MADev(:V; of, lags = [1]), "Fano" => Fano(; of, taus = [1.0]), "Welch" => Welch(:V; of, f_min = 0.5),
                    )
                    @test isempty(solve(net, alg; batch = 2, record = (; r = spec), progress = false).record.r.data)
                end
                N, B = 2^18, 64                      # all fire at once and one reaches all: N² threads per member if compacted
                star = Dewdrop.SparseCSR(Dewdrop.GPU(), [(1, j, 1.0f0, steps(1)) for j in 1:N]; npre = N, npost = N, index_type = Int32)
                net = DewdropNetwork(m, N; input = 1.0f4, tspan = (0.0f0, 0.5f0), arch = Dewdrop.GPU(), projection = Projection(DeltaSynapse(), star))
                for batch in (nothing, B)
                    V(scatter) = Array(solve(net, alg; batch, scatter, progress = false).state.state.V)
                    @test V(:compacted) == V(:edge)
                end
            end
        end
    end
end

@testitem "CUDA runs custom models rebuilt per neuron and per member" setup = [Rebuilding] begin
    using CUDA

    D.rebuild(m::Union{Scaled, Table}, fields) = D.rebuild(typeof(m), fields)
    D.rebuild(::Derived, fields) = Derived(fields.τ)

    CUDA.functional() && @testset "$make" for make in (scaled, Derived, table, inner)
        m, τ = make(10.0f0), [10.0f0, 5.0f0]
        own = spikes(net(Heterogeneous(m; τ)))
        @test allunique(own)
        @test spikes(net(Heterogeneous(m; τ), D.GPU())) == own
        for mode in modes
            @test first.(run(batch(net(m, D.GPU()); τ); mode).spike_counts) == own
        end
    end
end

# The step strips the value of a function, here inside a kernel.
@testitem "CUDA runs functions of time that return units" begin
    using CUDA, Unitful
    CUDA.functional() && @testset "$T" for T in (Float32, Float64)
        N, alg = 64, FixedStep(0.1)
        at(x, t) = ifelse(t > 20, x, zero(x))
        function net(arch, q)                                # `q(x, u)` is `x`, or `x` with the unit `u`
            pA, mV, nS, kHz = q(T(70), u"pA"), q(T(0.05), u"mV"), q(T(0.5), u"nS"), q(T(1), u"kHz")
            m = LIF(; τ = T(20), EL = T(-70), Vθ = T(-50), Vr = T(-60), R = T(0.1), tref = T(2))
            through = SynapticInput(CurrentSynapse(; τ = T(5)), FunctionalKick((i, t) -> at(pA, t) * i / 1000), 3:40)
            length, late = q(T(1000), u"ms"), q(1, u"ms") isa Quantity ? T(0.02055)u"s" : T(20.55)      # `late` is between two steps
            ramp = length isa Quantity ? FunctionalCurrent((i, t::Unitful.Time) -> ifelse(t > late, pA * (t / length), zero(pA))) :
                FunctionalCurrent((i, t) -> ifelse(t > late, pA * (t / length), zero(pA)))
            return DewdropNetwork(
                m, N; input = T(150), tspan = (T(0), T(60)), arch, projection = through, stimuli = (
                    FunctionalCurrent(t -> at(pA, t)), FunctionalKick((i, t) -> mV * i / 10), FunctionalConductance(t -> at(nS, t); Erev = q(0, u"mV")),
                    InhomogeneousPoisson(t -> at(kHz, t); weight = mV, seed = 5), TimedArray(fill(pA, 600)),
                    ramp,
                )
            )
        end
        plain, units = (x, u) -> x, (x, u) -> x * u
        volts(arch, q; kw...) = Array(solve(net(arch, q), alg; record = (; V = Trace(:V)), progress = false, kw...).record.V.data)
        for kw in ((;), (; batch = 2))
            V = volts(Dewdrop.GPU(), units; kw...)
            @test V == volts(Dewdrop.GPU(), plain; kw...)
            @test V ≈ volts(Dewdrop.CPU(), plain; kw...) rtol = (T === Float32 ? 1.0e-3 : 1.0e-8)
        end
        gpu = solve(net(Dewdrop.GPU(), units), alg; record = (; V = Trace(:V)), progress = false)
        @test unit(eltype(with_units(gpu).record.V.data)) === u"mV" && eltype(Array(with_units(gpu).state.state.V)) <: Quantity{T}
    end
end

@testitem "calculated rows on CUDA reproduce Julia logs, stored counts and spikes" setup = [CalculatedRows] begin
    using CUDA
    using Dewdrop: _KA
    using ._KA: @kernel, @index, get_backend

    @kernel function draw_logs!(out, table, key, offset)
        i = @index(Global)
        u = D.draw_uniform(Float64, key, offset + i, 1)
        @inbounds out[i] = D._draw_log(u, table)
    end
    function check_logs()
        table = D._log_table(GPU())
        key = D.domain_seed(17, D.DOMAIN_FIXEDPROB)
        out = CuArray{Float64}(undef, 1_000_000)
        host = Vector{Float64}(undef, length(out))
        logs! = draw_logs!(get_backend(out))
        for offset in 0:length(out):99_999_999
            logs!(out, table, key, offset; ndrange = length(out))
            copyto!(host, out)
            @test all(i -> host[i] === log(D.draw_uniform(Float64, key, offset + i, 1)), eachindex(host))
        end
    end

    function connected(wrap, T)
        nb = network(; arch = GPU(), tspan = (0, 20))
        population!(nb, :cells, lif(T), 400; positions = line_positions(400))
        for (i, rule) in enumerate((FixedProbability(0.5), FixedProbability(0.4), DistanceKernel(box_kernel(40; p = 0.5))))
            project!(nb, :cells, syn(), wrap(rule); weight = T(1 / 16), delay = steps(3), seed = i)
        end
        project!(nb, :cells, syn(), FixedProbability(0.1); weight = T(-0.25), delay = steps(2), seed = 4)
        square = Square(20)
        if wrap === identity
            edges = Tuple{Int, Int, Float32, D.Steps}[]
            for pre in 1:400
                D.for_each_post(square, pre) do post, w, d
                    push!(edges, (pre, post, w, steps(d)))
                end
            end
            square = SparseCSR(CPU(), edges; npre = 400, npost = 400)
        end
        project!(nb, :cells, syn(), square)
        return build(nb; input = collect(T, range(15, 40; length = 400)))
    end

    if CUDA.functional()
        CUDA.allowscalar(false)
        check_logs()
        for (T, members) in ((Float32, 2), (Float64, nothing))
            a, b = map(w -> start(connected(w, T); batch = members), (identity, Calculated))
            for g in (a, b)
                @test all(s -> s isa D.SharedSyn && s.buf === first(g.syns).buf, g.syns)
            end
            for _ in 1:140
                step!(a)
                step!(b)
                @test Array(a.spiked) == Array(b.spiked)
                @test Array(first(a.syns).buf.slots) == Array(first(b.syns).buf.slots)
            end
            @test !allequal(Array(b.spike_count))
        end
    end
end
