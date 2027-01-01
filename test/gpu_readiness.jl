# The GPU-readiness suite turns "GPU-aware architecture" into enforced requirements,
# checkable on CPU with NO GPU present via JLArrays + allowscalar(false). This is the
# guard against the CPU-convenience "bolt-on" trap: it fails CI the moment the core
# acquires host-side scalar indexing, non-isbits state, non-movable structures, or
# order-dependent RNG.
@testitem "GPU-readiness requirements" begin
    using Adapt

    using StructArrays

    using JLArrays

    using GPUArrays

    let
        arch = Dewdrop.CPU()

        @testset "isbits SoA + adapt-movability" begin
            pop = Dewdrop.Population(arch, Float32, (:V, :ge, :gi), 16)
            @test isbitstype(eltype(pop.state))
            gpop = adapt(JLArray, pop)
            @test gpop.state.V isa JLArray{Float32}
            @test isbitstype(eltype(gpop.state))

            edges = [(i, mod1(i + 1, 8), 1.0f0, steps(1)) for i in 1:8]
            conn = Dewdrop.SparseCSR(arch, edges; npre = 8, npost = 8)
            gconn = adapt(JLArray, conn)
            @test gconn.post isa JLArray
            @test isbitstype(eltype(gconn.weight))
            @test isbitstype(eltype(gconn.delay))
        end

        @testset "no host scalar indexing on the broadcast path" begin
            pop = Dewdrop.Population(arch, Float32, (:V, :ge), 32)
            gpop = adapt(JLArray, pop)
            GPUArrays.allowscalar(false)
            # a fused, exponential-Euler-shaped state update must run with scalar
            # indexing disallowed (fused dynamics path).
            gpop.state.ge .= 1.0f0
            @. gpop.state.V = gpop.state.V - 0.1f0 * gpop.state.V + gpop.state.ge
            @test all(==(1.0f0), Array(gpop.state.V))
        end

        @testset "RNG determinism across thread count" begin
            seed = UInt64(0x1234)
            N = 2048
            seq = [Dewdrop.draw_uniform(Float32, seed, 3, i) for i in 1:N]
            par = Vector{Float32}(undef, N)
            Threads.@threads for i in 1:N
                par[i] = Dewdrop.draw_uniform(Float32, seed, 3, i)
            end
            @test par == seq
        end

        @testset "per-step type stability + allocation (RNG)" begin
            @test (@inferred Dewdrop.draw_uniform(Float64, UInt64(1), 1, 1)) isa Float64
            Dewdrop.draw_uniform(Float64, UInt64(1), 1, 1)  # warm
            @test @allocated(Dewdrop.draw_uniform(Float64, UInt64(1), 1, 1)) == 0
        end

        @testset "engine step! is GPU-ready" begin
            m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)
            prob = DewdropNetwork(m, 64; input = 0.5, tspan = (0.0, 5.0))
            cpu = init(prob, FixedStep(0.1))
            gpu = adapt(JLArray, cpu)
            @test gpu.state.state.V isa JLArray
            @test gpu.spiked isa JLArray
            @test gpu.spike_count isa JLArray

            # the ENTIRE step (all dense phases) must run with scalar indexing disallowed,
            # and must agree step-for-step with the CPU run (deterministic, no atomics yet).
            GPUArrays.allowscalar(false)
            for _ in 1:50
                step!(gpu)
            end
            for _ in 1:50
                step!(cpu)
            end
            @test gpu.n == cpu.n
            @test Array(gpu.state.state.V) ≈ cpu.state.state.V
            @test Array(gpu.spike_count) == cpu.spike_count
        end

        @testset "a connectome is checked without scalar indexing" begin
            GPUArrays.allowscalar(false)
            check(n) = Dewdrop._check_projection(
                Projection(
                    CurrentSynapse(τ = 5.0),
                    adapt(JLArray, fixed_prob(arch, n, n, 0.5; weight = 1.0, delay = steps(1), seed = UInt64(1)))
                ), 20
            )
            @test check(20) === nothing
            @test_throws ArgumentError check(10)
            @test_throws ArgumentError check(30)
        end

        # The drive fills the delay ring that its synapse delivers from. Two copies of the ring would leave the
        # network without its input, and without an error.
        @testset "a drive and its synapse share one delay ring" begin
            GPUArrays.allowscalar(false)
            m = LIF(; τ = 20.0, EL = 0.0, Vθ = 20.0, Vr = 10.0, R = 1.0, tref = 2.0)
            N, nsteps = 8, 200
            ext = fixed_prob(arch, 4, N, 1.0; weight = 4.0, delay = steps(2), seed = UInt64(1))
            drives = (
                PoissonSource(CurrentSynapse(τ = 5.0), ext; rate = 1000.0, seed = UInt64(1)),
                SpikeSourceArray(CurrentSynapse(τ = 5.0), ext, [isodd(i + n) for i in 1:4, n in 1:nsteps]),
            )
            for drive in drives, kw in ((;), (; batch = 2))
                prob = DewdropNetwork(
                    m, N; input = 0.0, tspan = (0.0, 20.0), projection = Projection(drive, Dewdrop._empty_csr(arch, N))
                )
                cpu = init(prob, FixedStep(0.1); kw...)
                gpu = adapt(JLArray, init(prob, FixedStep(0.1); kw...))
                @test gpu.syns[1].buf === gpu.syns[1].inner.buf
                for _ in 1:nsteps
                    step!(cpu)
                    step!(gpu)
                end
                @test all(>(0), cpu.spike_count)
                @test Array(gpu.spike_count) == cpu.spike_count
            end
        end
    end
end
