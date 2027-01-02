@testsnippet Blockbatch begin
    using Adapt, GPUArrays, JLArrays

    using InteractiveUtils: subtypes

    # Batching (src/BlockBatch.jl): run B network members together via `batch(...)` → `solve` → `BatchSolution`.
    # Three execution modes, auto-routed by what varies (and forceable via `mode=`):
    #   :shared:   fused shared-CSR ensemble (one connectome, B (N,B) columns; vary input/v0/seed).
    #   :multirun: B separate scalar solves SHARING the connectome array (vary the model; Mode-A memory, no kernel).
    #   :block:    block-diagonal stack into one network (distinct topology).
    # With NO drive the members are deterministic, so every mode must give the SAME per-member result.

    _lif() = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0)

    _mk(I; seed = 1) = (
        nb = network(; tspan = (0.0, 50.0));
        population!(nb, :E, _lif(), 6; input = I);
        project!(nb, :E => :E, DeltaSynapse(); p = 0.5, weight = 0.3, delay = steps(2), seed = UInt64(seed), allow_self = true);
        build(nb)
    )

    _solve(net) = solve(net, FixedStep(0.1); progress = false)

    # The result of a member must not depend on the mode. The tensor batch defines it: neuron `i` of member `b`
    # sees every stimulus at its own index `i`, and draws from the random stream `streams[b]`.
    const _MODES = (:shared, :fused, :multirun, :block)

    # the recording `key` of member `b`, wherever the mode keeps it
    function _member(bs, b, key = :s)
        bs.mode === :multirun && return bs.raw[b].record[key].data
        bs.mode === :block && return bs.raw.record[key].data[bs.raw.subpops[Symbol(:member, b)], :]
        return bs.raw.record[key].data[:, b, :]
    end

    const UPLOADS = Ref(0)

    struct Counted <: Dewdrop.AbstractStimulus end

    Dewdrop.stim_point(::Type{Counted}) = Val(:kick)

    Dewdrop.stim_kick(::Counted, x) = 0.1 * x.b

    Dewdrop.stim_upload(s::Counted, arch) = (UPLOADS[] += 1; s)

    struct Doubled <: Dewdrop.AbstractStimulus                                  # by every upload
        kick::Float64
    end

    Dewdrop.stim_point(::Type{Doubled}) = Val(:kick)

    Dewdrop.stim_kick(s::Doubled, x) = s.kick

    Dewdrop.stim_upload(s::Doubled, arch) = Doubled(2 * s.kick)

    struct _Doubled <: AbstractStimulus     # its upload changes it, which shows a second one
        amplitude::Float64
    end

    Dewdrop.stim_point(::Type{_Doubled}) = Val(:current)

    Dewdrop.stim_current(s::_Doubled, x) = s.amplitude

    Dewdrop.stim_upload(s::_Doubled, arch) = _Doubled(2 * s.amplitude)

    @neuron _Signed begin
        @parameters τ = 1.0 R = 1.0 side = 0.0
        @state V refrac
        @asymptote R * I
        @resistance R
        @timeconstant τ
        @threshold V ≥ 2 + copysign(1.0, side)
        @reset 0.0
        @refractory 0.0
    end

    # Neurons that jump to `target` in every step and fire from `_level` on.
    abstract type _Jumper <: Dewdrop.AbstractNeuronModel end

    Dewdrop.statevars(::Type{<:_Jumper}) = (:V, :refrac)

    Dewdrop.float_type(::_Jumper) = Float64

    Dewdrop.membrane_step(m::_Jumper, V, gtot, itot, dt) = m.target + itot

    Dewdrop.threshold(m::_Jumper, V) = V ≥ _level(m)

    Dewdrop.reset_value(::_Jumper) = 0.0

    Dewdrop.refractory(::_Jumper) = 0.0

    Dewdrop._resting(::_Jumper) = 0.0

    # One stores a percentage as a fraction, the other derives a field: neither constructor gives a model back from its fields.
    struct _Percent <: _Jumper
        target::Float64
        fraction::Float64
        _Percent(target, percent) = new(target, percent / 100)
    end

    struct _Derived <: _Jumper
        target::Float64
        percent::Float64
        fraction::Float64
        _Derived(target, percent) = new(target, percent, percent / 100)
    end

    _level(m::Union{_Percent, _Derived}) = m.fraction

    struct _InPlace <: _Jumper
        target::Float64
        levels::Vector{Float64}
        _InPlace(target, percents) = new(target, percents ./= 100)
    end

    struct _InPlaceAdapted{A} <: _Jumper                          # `Adapt` calls the constructor that changes the array
        target::Float64
        levels::A
        _InPlaceAdapted{A}(target, levels) where {A} = new{A}(target, levels)
        _InPlaceAdapted(target, percents) = new{typeof(percents)}(target, percents ./= 100)
    end

    Adapt.@adapt_structure _InPlaceAdapted

    _level(m::Union{_InPlace, _InPlaceAdapted}) = only(m.levels)

    struct BatchDevice <: Dewdrop.AbstractArchitecture end

    Dewdrop.array_type(::BatchDevice) = JLArray

    struct _Checked{A} <: _Jumper                                 # reads its array, which a device forbids
        target::Float64
        levels::A
        function _Checked{A}(target, levels) where {A}
            levels[1] > 0 || throw(ArgumentError("a level must be positive"))
            return new{A}(target, levels)
        end
        _Checked(target, levels) = new{typeof(levels)}(target, levels)
    end

    Adapt.@adapt_structure _Checked

    _level(m::_Checked) = @inbounds m.levels[1]

    struct _Ranged <: _Jumper                                     # takes other arguments than its fields
        target::Float64
        levels::StepRange{Int, Int}
        _Ranged(levels) = new(0.0, levels)
    end

    _level(m::_Ranged) = first(m.levels)

    struct _Either <: _Jumper                                     # a field of two number types
        target::Float64
        cut::Union{Float32, Float64}
        fraction::Float64
        _Either(target, cut, percent) = new(target, cut, percent / 100)
    end

    _level(m::_Either) = m.cut + m.fraction

    struct _Scaled <: _Jumper
        target::Float64
        gain::Real
        label::AbstractString
    end

    _level(m::_Scaled) = inv(m.gain)

    struct _Kinetics
        τ::Union{Float32, Float64, Vector{Float32}, Vector{Float64}}
    end

    struct _Decaying <: _Jumper
        target::Float64
        kinetics::_Kinetics
    end

    _level(m::_Decaying) = inv(only(m.kinetics.τ))                # 0.33333334 for 3.0f0, and 0.33333333 for 3.0

    struct _Loose <: _Jumper                                      # a field of two number types, which no device array can hold
        target::Float64
        cut::Union{Float32, Float64}
    end

    _level(m::_Loose) = m.cut
end

@testitem "batching" setup = [Blockbatch] begin
    @testset "block-diagonal engine: each block ≡ that member standalone (deterministic)" begin
        n1, n2 = _mk(0.3), _mk(0.5)
        bd = Dewdrop._block_diagonal([n1, n2])
        @test bd.n == 12
        sol = _solve(bd)
        @test sol.spike_count[1:6] == _solve(n1).spike_count
        @test sol.spike_count[7:12] == _solve(n2).spike_count
        @test sum(_solve(n1).spike_count) != sum(_solve(n2).spike_count)   # the members really differ
    end

    @testset "block-diagonal carries EACH member's streaming drive (not just member 1's)" begin
        # Distinct-topology members that DEPEND on an external Poisson drive (input = 0): block-stacking must
        # offset every member's `PoissonSource` into its own block. Reusing member 1's drive (the bug) leaves
        # members 2..B undriven → silent. Each member's batched result must equal its standalone, bit-for-bit.
        mkd(; cseed, dseed) = (
            nb = network(; tspan = (0.0, 50.0));
            population!(nb, :E, _lif(), 8; input = 0.0);
            project!(
                nb, :E => :E, DeltaSynapse(); p = 0.3, weight = 0.5, delay = steps(2),
                seed = UInt64(cseed), allow_self = false
            );
            drive!(
                nb, :E, DeltaSynapse(); rate = 150.0, n_ext = 10, p = 0.5, weight = 1.2,
                delay = steps(1), seed = UInt64(dseed)
            );
            build(nb)
        )
        n1, n2 = mkd(cseed = 1, dseed = 101), mkd(cseed = 2, dseed = 202)
        s1, s2 = _solve(n1).spike_count, _solve(n2).spike_count
        @test sum(s2) > 0                       # member 2 is active standalone (its drive sustains it)
        @test s1 != s2                          # the members really differ
        bs = solve(batch([n1, n2]), FixedStep(0.1); progress = false)
        @test bs.mode == :block
        @test bs[1] == s1                       # member 1 was already correct
        @test bs[2] == s2                       # the fix: member 2 driven by ITS OWN source, not member 1's
    end

    @testset "batch input forms + per-member addressing (sol[b])" begin
        bs = solve(batch([_mk(0.3), _mk(0.5)]), FixedStep(0.1); progress = false)
        @test nmembers(bs) == 2
        @test bs[1] == _solve(_mk(0.3)).spike_count
        @test bs[2] == _solve(_mk(0.5)).spike_count
        @test firing_rate(bs, 1) == _solve(_mk(0.3)).spike_count ./ 50.0
        # generator
        @test nmembers(solve(batch((b, i) -> _mk(0.2 + 0.1 * i), nothing; n = 3), FixedStep(0.1); progress = false)) == 3
        # model-parameter sweep (zipped + cartesian)
        bsw = solve(batch(_mk(0.3); τ = [10.0, 20.0, 40.0]), FixedStep(0.1); progress = false)
        @test nmembers(bsw) == 3 && bsw[1] != bsw[3]
        @test nmembers(batch(_lif(); τ = [10.0, 20.0], Vθ = [-50.0, -45.0], cartesian = true)) == 4
    end

    @testset "auto mode routing by what varies" begin
        base = _mk(0.3)
        @test solve(batch(base; τ = [10.0, 20.0]), FixedStep(0.1); progress = false).mode == :fused          # shared conn, vary model (uniform type)
        @test solve(batch(base; input = [0.25, 0.35]), FixedStep(0.1); progress = false).mode == :shared      # shared model+conn, vary input
        @test solve(batch([_mk(0.3; seed = 1), _mk(0.3; seed = 2)]), FixedStep(0.1); progress = false).mode == :block  # distinct topology
    end

    @testset "all modes agree on per-member results (no drive → deterministic)" begin
        base = _mk(0.3)
        # shared connectome, different models → :multirun, :fused, :block must all match per member
        bf = batch([base, Dewdrop._apply_sweep(base, (; τ = 40.0))])
        sm = solve(bf, FixedStep(0.1); mode = :multirun, progress = false)
        sf = solve(bf, FixedStep(0.1); mode = :fused, progress = false)
        sblk = solve(bf, FixedStep(0.1); mode = :block, progress = false)
        @test sm[1] == sblk[1] && sm[2] == sblk[2]
        @test sf[1] == sblk[1] && sf[2] == sblk[2]               # fused Mode A agrees too
        # shared model+connectome, different input → :shared (Mode 0) vs :block must match per member
        bi = batch(base; input = [0.3, 0.5])
        ss, sblk2 = solve(bi, FixedStep(0.1); mode = :shared, progress = false),
            solve(bi, FixedStep(0.1); mode = :block, progress = false)
        @test ss[1] == sblk2[1] && ss[2] == sblk2[2]
        # an N × 1 input is a vector
        column = Dewdrop._respec(base; input = fill(0.5, base.n, 1))
        for mode in (:shared, :fused, :multirun, :block)
            @test solve(batch([base, column]), FixedStep(0.1); mode, progress = false).spike_counts == [sblk2[1], sblk2[2]]
        end
    end

    @testset "threaded multi-run ≡ sequential; mixed model types → :multirun" begin
        base = _mk(0.3)
        bf = batch([base, Dewdrop._apply_sweep(base, (; τ = 40.0))])
        seq = solve(bf, FixedStep(0.1); mode = :multirun, threads = false, progress = false)
        par = solve(bf, FixedStep(0.1); mode = :multirun, threads = true, progress = false)
        @test seq[1] == par[1] && seq[2] == par[2]      # threaded == sequential

        # different model TYPES sharing the connectome → auto :multirun (fused needs a uniform type)
        adex = AdEx(;
            C = 281.0, gL = 30.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -60.0, Vpeak = -40.0,
            a = 4.0, b = 80.0, τw = 144.0, tref = 2.0
        )
        adexnet = DewdropNetwork(
            adex, base.n; input = base.input, tspan = base.tspan, arch = base.arch,
            schedule = base.schedule, projections = base.projections, drive = base.drive, noise = base.noise,
            subpops = base.subpops, positions = base.positions, projlabels = base.projlabels
        )
        mixed = solve(batch([base, adexnet]), FixedStep(0.1); progress = false)
        @test mixed.mode == :multirun && nmembers(mixed) == 2
    end

    if Threads.nthreads() > 1
        @testset "a member can use spare threads and keeps that choice when adapted" begin
            nt = Threads.nthreads()
            net = DewdropNetwork(_lif(), 1; input = 0.0, tspan = (0.0, 1.0))
            alg = FixedStep(1.0)
            record = (p = Probe(g -> [g.threaded, adapt(Array, g).threaded]; n = 2),)
            flags(sol) = vec(sol.record.p.data)
            @test flags(solve(net, alg; record)) == [1, 1]
            for (threads, expected) in (
                    (false, trues(2)),
                    (true, trues(nt - 1)),
                    (:auto, [falses(2 * nt); true]),    # two full groups and one member left over
                )
                members = batch(fill(net, length(expected)))
                bs = solve(members, alg; mode = :multirun, threads, record, progress = false)
                @test first.(flags.(bs.raw)) == expected
                @test last.(flags.(bs.raw)) == expected
            end
        end
    end

    @testset "large multirun members keep the order of voltage jumps" begin
        N = 1000 * (10 + Threads.nthreads())                     # enough for threads of its own
        p = Projection(DeltaSynapse(), SparseCSR(Dewdrop.CPU(), [(1, 2, 0.1, steps(1))]; npre = N, npost = N))
        # Neuron 1 fires at once. Adding 0.1 twice to -70 rounds differently from adding 0.2.
        net = DewdropNetwork(_lif(), N; input = [100.0; zeros(N - 1)], tspan = (0.0, 0.2), projections = (p, p))
        own = _solve(net)
        members = batch(fill(net, Threads.nthreads() + 1))       # one more than fits: it runs with threads of its own
        for threads in (false, true, :auto)
            bs = solve(members, FixedStep(0.1); mode = :multirun, threads, progress = false)
            @test all(s -> isequal(s.state.state.V, own.state.state.V) && s.spike_count == own.spike_count, bs.raw)
        end
    end

    @testset "mismatched projection structure errors clearly" begin
        a = network(; tspan = (0.0, 20.0)); population!(a, :E, _lif(), 4; input = 0.3)
        @test_throws ArgumentError Dewdrop._block_diagonal([_mk(0.3), build(a)])
    end

    @testset "a member's connectome has to fit the member" begin
        # neurons 5 and 6 of a member of 4 neurons would be neurons 1 and 2 of the next member
        member(n) = DewdropNetwork(
            _lif(), 4; input = 0.5, tspan = (0.0, 20.0), projection = Projection(
                DeltaSynapse(), fixed_prob(Dewdrop.CPU(), n, n, 1.0; weight = 1.0, delay = steps(1), seed = UInt64(1))
            )
        )
        @test_throws ArgumentError solve(batch([member(6), member(4)]), FixedStep(0.1); mode = :block, progress = false)
        @test nmembers(solve(batch([member(4), member(4)]), FixedStep(0.1); mode = :block, progress = false)) == 2
    end

    @testset "block-diagonal keeps each member's synapse and learning rule" begin
        # The merged projection carries ONE synapse object, so members differing in a synaptic constant
        # would all run member 1's kinetics; and `plasticity` was dropped from the rebuilt Projection
        # entirely, silently turning a plastic member static.
        mkτ(τ; rule = nothing) = (
            nb = network(; tspan = (0.0, 200.0));
            population!(nb, :E, _lif(), 8; input = 0.45);
            project!(
                nb, :E => :E, CurrentSynapse(; τ = τ); p = 0.5, weight = 4.0, delay = steps(2),
                seed = UInt64(11), allow_self = true, plasticity = rule
            );
            build(nb)
        )
        solo = [sum(_solve(mkτ(1.0)).spike_count), sum(_solve(mkτ(40.0)).spike_count)]
        @test solo[1] != solo[2]                        # the synaptic constant really matters here
        bs = solve(batch([mkτ(1.0), mkτ(40.0)]), FixedStep(0.1); mode = :block, progress = false)
        @test [sum(bs[1]), sum(bs[2])] == solo

        # a plastic projection survives the stack: `Projection(syn, conn)` dropped the rule outright,
        # silently turning a plastic member static
        stdp = STDP(; Aplus = 0.02, Aminus = 0.005, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 8.0)
        bd = Dewdrop._block_diagonal([mkτ(5.0; rule = stdp), mkτ(5.0; rule = stdp)])
        @test all(p -> p.plasticity == stdp, bd.projections)
        psolo = sum(_solve(mkτ(5.0; rule = stdp)).spike_count)
        pb = solve(batch([mkτ(5.0; rule = stdp), mkτ(5.0; rule = stdp)]), FixedStep(0.1); mode = :block, progress = false)
        @test sum(pb[1]) == psolo && sum(pb[2]) == psolo
    end

    @testset "a wrapped (Heterogeneous) model routes away from :fused" begin
        # `:fused` diffs `fieldnames(typeof(model))`, but `_resolve` matches those keys against the
        # LEAF model's fields: for a wrapper they match nothing, so every member would silently run
        # member 1's parameters. Such a sweep must route to :multirun and stay correct there.
        h(vθ) = Heterogeneous(_lif(); Vθ = fill(vθ, 6))
        nh(vθ) = DewdropNetwork(h(vθ), 6; input = 0.35, tspan = (0.0, 50.0))
        solo = [sum(_solve(nh(-50.0)).spike_count), sum(_solve(nh(-58.0)).spike_count)]
        @test solo[1] != solo[2]                        # the members really differ
        bs = solve(batch([nh(-50.0), nh(-58.0)]), FixedStep(0.1); progress = false)
        @test bs.mode == :multirun
        @test [sum(bs[1]), sum(bs[2])] == solo
        @test [sum(bs[1]), sum(bs[2])] ==
            [sum(x) for x in solve(batch([nh(-50.0), nh(-58.0)]), FixedStep(0.1); mode = :multirun, threads = true, progress = false).spike_counts]
        # forcing it is refused rather than quietly wrong
        @test_throws ArgumentError solve(batch([nh(-50.0), nh(-58.0)]), FixedStep(0.1); mode = :fused, progress = false)

        # a plain scalar model still takes :fused, and is still correct there
        ns(vθ) = DewdropNetwork(
            LIF(; τ = 20.0, EL = -70.0, Vθ = vθ, Vr = -60.0, R = 100.0, tref = 2.0),
            6; input = 0.35, tspan = (0.0, 50.0)
        )
        solos = [sum(_solve(ns(-50.0)).spike_count), sum(_solve(ns(-58.0)).spike_count)]
        bf = solve(batch([ns(-50.0), ns(-58.0)]), FixedStep(0.1); progress = false)
        @test bf.mode == :fused && [sum(bf[1]), sum(bf[2])] == solos
    end

    @testset "every mode carries the members' `stimuli`" begin
        # `stimulate!`-attached stimuli live in their own field, separate from `input`/`drive`/`noise`;
        # a rebuild that forgets it runs the member with no stimulus at all, silently and without error.
        ta = TimedArray(fill(0.3, 501); as = :current)
        mkst(I) = DewdropNetwork(_lif(), 6; input = I, tspan = (0.0, 50.0), stimuli = (ta,))
        solo = [sum(_solve(mkst(0.0)).spike_count), sum(_solve(mkst(0.05)).spike_count)]
        @test solo[1] > 0 && solo[2] > solo[1]          # the stimulus really drives the members
        for mode in (:shared, :multirun, :block)
            bs = solve(batch([mkst(0.0), mkst(0.05)]), FixedStep(0.1); mode = mode, progress = false)
            @test [sum(bs[1]), sum(bs[2])] == solo
        end
        bi = solve(batch(mkst(0.0); input = [0.0, 0.05]), FixedStep(0.1); progress = false)
        @test [sum(bi[1]), sum(bi[2])] == solo          # the input-sweep rebuild carries it too
    end

    @testset "a Float32 model solves in every mode" begin
        # `duration` is `nsteps * dt`, so it takes the MEMBER float type; a `Float64`-typed field would
        # reject every Float32 model after the whole simulation had already run.
        m32 = LIF(; τ = 20.0f0, EL = -70.0f0, Vθ = -50.0f0, Vr = -60.0f0, R = 100.0f0, tref = 2.0f0)
        n32(I) = DewdropNetwork(m32, 6; input = Float32(I), tspan = (0.0f0, 50.0f0))
        for mode in (:shared, :multirun, :block)
            bs = solve(batch([n32(0.3), n32(0.5)]), FixedStep(0.1f0); mode = mode, progress = false)
            @test nmembers(bs) == 2
            @test bs.duration isa Float32
            @test eltype(firing_rate(bs, 1)) === Float32
        end
    end

    @testset "spike counts come back host-resident in every mode" begin
        # `:shared`/`:fused` collect; `:block`/`:multirun` must too, or a device run returns device
        # vectors (and does not even construct, since the field is a `Vector{Vector{T}}`).
        for mode in (:shared, :multirun, :block)
            bs = solve(batch([_mk(0.3), _mk(0.3)]), FixedStep(0.1); mode = mode, progress = false)
            @test bs.spike_counts isa Vector{Vector{Int}}
        end
    end
end

# A drive carrying its own member-local wiring cannot be shared across the block: reusing member 1\'s
# `extconn` would leave members 2..B undriven, silently and with no error.
@testitem "a replayed spike source is offset per member, not shared" tags = [:fast] setup = [Blockbatch] begin
    arch = Dewdrop.CPU()
    ec = fixed_prob(arch, 3, 6, 1.0; weight = 1.0, delay = steps(1), seed = UInt64(1))
    ssa = SpikeSourceArray(DeltaSynapse(), ec, trues(3, 20))
    @test !Dewdrop._block_mergeable(ssa)                  # matches its PoissonSource sibling
    @test !Dewdrop._block_mergeable(PoissonSource(DeltaSynapse(), ec; rate = 50.0, seed = UInt64(1)))
    off = Dewdrop._offset_synapse(ssa, 6, 12, arch)
    @test off !== ssa                                     # wiring shifted into the member\'s block
    @test off.spikes === ssa.spikes                       # replay pattern shared verbatim
    @test Dewdrop.npost(off.extconn) == 12
    @test Array(off.extconn.post) == Array(ec.post) .+ 6
end

@testitem "every member of a block batch keeps its own replayed drive" setup = [Blockbatch] begin
    arch = Dewdrop.CPU()
    N, n_ext, dt, tspan = 4, 2, 0.1, (0.0, 40.0)
    nsteps = round(Int, (tspan[2] - tspan[1]) / dt)
    pat = trues(n_ext, nsteps)                            # both virtual sources fire every step
    function mk()
        ec = fixed_prob(arch, n_ext, N, 1.0; weight = 40.0, delay = steps(1), seed = UInt64(3))
        return DewdropNetwork(
            LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0), N;
            input = 0.0, tspan = tspan,
            projections = (Projection(SpikeSourceArray(DeltaSynapse(), ec, pat), Dewdrop._empty_csr(arch, N)),)
        )
    end
    bs = solve(batch([mk(), mk()]), FixedStep(dt); mode = :block, progress = false)
    @test nmembers(bs) == 2
    @test all(b -> sum(bs[b]) > 0, 1:2)                   # member 2 must not be silently undriven
    @test sum(bs[1]) == sum(bs[2])                        # identical members, identical drive
end

# A source synapse carries its own member-local wiring, so plasticity must refuse to wrap it and
# block-stacking must refuse to share it. Both follow from `is_source_synapse`; the wiring offset
# cannot be derived and needs a method per type. This fails if a new model misses either.
@testitem "every synapse model is classified, and every source model can be offset" tags = [:fast] setup = [Blockbatch] begin
    arch = Dewdrop.CPU()
    ec = fixed_prob(arch, 3, 6, 1.0; weight = 1.0, delay = steps(1), seed = UInt64(1))
    sources = (
        PoissonSource(DeltaSynapse(), ec; rate = 10.0, seed = UInt64(1)),
        SpikeSourceArray(DeltaSynapse(), ec, trues(3, 8)),
        SynapticInput(DeltaSynapse(), PoissonDrive(; rate = 0.1, weight = 1.0), 1:6),
    )
    ordinary = (
        CurrentSynapse(τ = 5.0), DeltaSynapse(), ConductanceSynapse(τ = 5.0, Erev = 0.0),
        DualExpSynapse(τr = 1.0, τd = 5.0, Erev = 0.0),
        FrozenDualExpSynapse(τr = 1.0, τd = 5.0, Erev = 0.0),
    )
    for s in sources
        @test Dewdrop.is_source_synapse(s)
        @test !Dewdrop._plastic_wrappable(s)                  # derived
        @test !Dewdrop._block_mergeable(s)                    # derived
        @test Dewdrop._offset_synapse(s, 6, 12, arch) !== s   # defined per type, so check it exists
    end
    for s in ordinary
        @test !Dewdrop.is_source_synapse(s)
        @test Dewdrop._plastic_wrappable(s) && Dewdrop._block_mergeable(s)
        @test Dewdrop._offset_synapse(s, 6, 12, arch) === s   # nothing internal to shift
    end
    # a newly added synapse model has to be classified above, or this fails
    covered = union(Set(nameof(typeof(s)) for s in sources), Set(nameof(typeof(s)) for s in ordinary))
    places = Set((:_Merged, :_Observed))                      # of projections that run as part of another, see merge.jl
    @test Set(nameof.(subtypes(Dewdrop.AbstractSynapseModel))) == union(covered, places)
end

@testitem "a member is the same in every mode, whatever drives it" setup = [Blockbatch] begin
    let
        N, B, alg = 6, 3, FixedStep(0.1)
        conn = fixed_prob(Dewdrop.CPU(), N, N, 0.5; weight = 0.4, delay = 0.5, seed = UInt64(7))
        mk(more...; model = _lif(), input = 0.15, kw...) = DewdropNetwork(
            model, N; input, tspan = (0.0, 100.0), projections = (Projection(DeltaSynapse(), conn), more...), kw...
        )
        through(stimulus) = Projection(
            SynapticInput(ConductanceSynapse(; τ = 5.0, Erev = 0.0), stimulus, 1:N), Dewdrop._empty_csr(Dewdrop.CPU(), N)
        )
        raster(x; kw...) = solve(x, alg; record = (s = Spikes(),), progress = false, kw...)

        random = (
            "PoissonDrive" => mk(; drive = PoissonDrive(; rate = 0.5, weight = 2.0, seed = 3)),
            "WhiteNoise" => mk(; noise = WhiteNoise(8.0; seed = 4)),
            "InhomogeneousPoisson, a rate per neuron" =>
                mk(; stimuli = InhomogeneousPoisson([0.1 * i for i in 1:N]; weight = 3.0, seed = 5)),
            "InhomogeneousPoisson, rate(i, t)" =>
                mk(; stimuli = InhomogeneousPoisson((i, t) -> 0.1 * i; weight = 3.0, seed = 5)),
            "PoissonDrive through a synapse" => mk(through(PoissonDrive(; rate = 0.5, weight = 0.003, seed = 3))),
            "a MultiModel" => mk(;
                model = MultiModel([_lif(), AdaptLIF(; τ = 15.0, EL = -68.0, Vθ = -50.0, Vr = -60.0, R = 100.0, tref = 2.0, a = 0.0, b = 0.01, τw = 50.0)], [4, 2]),
                drive = PoissonDrive(; rate = 0.5, weight = 2.0, seed = 3)
            ),
        )
        @testset "$name" for (name, net) in random
            ref = raster(net; batch = B).record.s.data
            @test ref[:, 1, :] == raster(net).record.s.data          # member 1 is the network solved by itself
            @test any(ref) && ref[:, 1, :] != ref[:, 2, :]
            for mode in _MODES
                bs = raster(batch(fill(net, B)); mode)
                @test bs.mode === mode && all(b -> _member(bs, b) == ref[:, b, :], 1:B)
                same = raster(batch(fill(net, B)); mode, streams = zeros(Int, B))
                @test all(b -> _member(same, b) == ref[:, 1, :], 1:B)
            end
        end

        fixed = (
            "a function of the neuron index" => mk(; stimuli = FunctionalCurrent((i, t) -> 0.05 * i)),
            "rate(i, t, b) through a synapse" =>
                mk(through(InhomogeneousPoisson((i, t, b) -> 0.1 * i + 0.05 * b; weight = 0.003, seed = 5))),
            "a function of the neuron and the member" => mk(; stimuli = FunctionalCurrent((i, t, b) -> 0.03 * (i + b))),
            "a TimedArray per neuron" => mk(; stimuli = TimedArray([0.05 * i * (n > 200) for i in 1:N, n in 1:1000])),
            "a current per neuron and member" => mk(; stimuli = ConstantCurrent([0.03 * (i + b) for i in 1:N, b in 1:B])),
        )
        @testset "$name" for (name, net) in fixed
            ref = raster(net; batch = B).record.s.data
            @test any(ref) && ref[1, 1, :] != ref[N, 1, :]
            for mode in _MODES
                bs = raster(batch(fill(net, B)); mode)
                @test all(b -> _member(bs, b) == ref[:, b, :], 1:B)
            end
        end

        @testset "several jumps on one neuron add up in the same order" begin
            two = DewdropNetwork(
                _lif(), N; input = 0.19, tspan = (0.0, 100.0), drive = PoissonDrive(; rate = 0.5, weight = 0.7, seed = 3), projections = map(
                    (0.37, -0.23, 0.11), UInt64.((11, 12, 13))
                ) do weight, seed
                    Projection(DeltaSynapse(), fixed_prob(Dewdrop.CPU(), N, N, 0.5; weight, delay = 0.5, seed))
                end
            )
            volts(x; kw...) = solve(x, alg; record = (s = Trace(:V),), progress = false, kw...)
            ref = volts(two; batch = B).record.s.data
            @test isequal(ref[:, 1, :], volts(two; backend = Serial()).record.s.data)
            @test isequal(ref[:, 1, :], volts(two; backend = Fused()).record.s.data)
            for mode in _MODES, threads in (false, true)
                bs = volts(batch(fill(two, B)); mode, threads)
                @test all(b -> _member(bs, b) == ref[:, b, :], 1:B)
            end
        end

        @testset "drive! source: its seed sets the spikes, for all members" begin
            nb = network(; tspan = (0.0, 100.0))
            population!(nb, :E, _lif(), N; input = 0.0)
            drive!(nb, :E, DeltaSynapse(); rate = 200.0, n_ext = 12, p = 0.5, weight = 2.0, delay = steps(1), seed = UInt64(7))
            net = build(nb)
            own = raster(net).record.s.data
            @test any(own)
            for mode in _MODES
                bs = raster(batch(fill(net, B)); mode)
                @test all(b -> _member(bs, b) == own, 1:B)
            end
        end

        @testset "v0" begin
            net = mk(; input = 0.3)
            own = [-70.0 + 3.0 * i for i in 1:N]
            all_members = [-70.0 + i for i in 1:(N * B)]             # the members' neurons in a row
            columns = reshape(all_members, N, B)
            for (v0, ref0) in (-55.0 => -55.0, (-70.0, -50.0) => (-70.0, -50.0), own => own, columns => columns, all_members => columns)
                ref = raster(net; batch = B, v0 = ref0).record.s.data
                for mode in _MODES
                    bs = raster(batch(fill(net, B)); mode, v0)
                    @test all(b -> _member(bs, b) == ref[:, b, :], 1:B)
                end
            end
            ref = raster(net; v0 = (-70.0, -50.0), v0_seed = UInt64(9)).record.s.data
            for mode in _MODES                                       # an interval is drawn on the member's stream
                bs = raster(batch(fill(net, B)); mode, v0 = (-70.0, -50.0), v0_seed = UInt64(9), streams = [0, 1, 0])
                @test _member(bs, 1) == _member(bs, 3) == ref != _member(bs, 2)
            end
        end

        @testset "the step of a block network" begin
            for (_, net) in (random..., fixed[1:2]...)
                integ = init(Dewdrop._block_diagonal(fill(net, B)), alg; v0 = -60.0)
                step!(integ)
                @test @allocated(step!(integ)) == 0
            end

            # the member of each neuron is an array too, so it must follow the state to a device
            net = mk(;
                drive = PoissonDrive(; rate = 0.5, weight = 2.0, seed = 3), noise = WhiteNoise(5.0; seed = 4), stimuli = (
                    InhomogeneousPoisson([0.1 * i for i in 1:N]; weight = 1.0, seed = 5), FunctionalCurrent((i, t) -> 0.01 * i),
                    TimedArray([0.01 * i for i in 1:N, n in 1:1000]),
                )
            )
            block() = init(Dewdrop._block_diagonal(fill(net, B)), alg; v0 = -60.0)
            GPUArrays.allowscalar(false)
            device = solve!(adapt(JLArray, block()))
            @test Array(device.spike_count) == solve!(block()).spike_count == vec(raster(net; batch = B, v0 = -60.0).spike_count)
        end

        @testset "sizes are checked in every mode" begin
            bt = batch(fill(mk(), B))
            for mode in (:auto, _MODES...)
                @test_throws ArgumentError raster(bt; mode, streams = 0:(B - 2))
                @test_throws DimensionMismatch raster(bt; mode, v0 = zeros(N + 1))
                @test_throws DimensionMismatch raster(bt; mode, v0 = zeros(N, B + 1))
            end
        end
    end
end

@testitem "members with their own connectome equal their own solves" setup = [Blockbatch] begin
    let
        # Weights that need another scale of the delay ring, and delays in ms or in steps: to stay exact, a member
        # keeps what `init` derives from its own connectome.
        alg = FixedStep(0.1)
        mk(n, seed, weight, delay) = DewdropNetwork(
            _lif(), n; input = 0.18, tspan = (0.0, 100.0), noise = WhiteNoise(5.0; seed = 4),
            projection = Projection(
                CurrentSynapse(τ = 5.0),
                fixed_prob(Dewdrop.CPU(), n, n, 0.5; weight, delay, seed = UInt64(seed), allow_self = true)
            )
        )
        run(x; kw...) = solve(x, alg; record = (v = Trace(:V),), v0 = (-70.0, -50.0), progress = false, kw...)
        own(net, b) = run(net; batch = 1, streams = [b - 1]).record.v.data[:, 1, :]
        nets = [mk(6, 1, 0.037, 1.0), mk(6, 2, 37.1, steps(3)), mk(6, 3, 0.0123, 0.55)]
        @test own(nets[1], 1) == run(nets[1]).record.v.data
        for mode in (:auto, :multirun, :block)
            bs = run(batch(nets); mode)
            @test all(b -> _member(bs, b, :v) == own(nets[b], b), 1:3)
        end
        sizes = [nets[1], mk(8, 4, 0.5, 0.3)]
        bs = run(batch(sizes))
        @test bs.mode === :block && all(b -> _member(bs, b, :v) == own(sizes[b], b), 1:2)

        # one projection serves them all if the coarsest scale holds their weights exactly
        single = [mk(6, 1, 0.037f0, 1.0), mk(6, 2, 37.1f0, steps(3)), mk(6, 3, 0.0123f0, 0.55)]
        nstacked(nets) = length(Dewdrop._block_diagonal(Dewdrop._resolve_members(nets, alg)).projections)
        @test nstacked(nets) == 3 && nstacked(single) == 1
        bs = run(batch(single); mode = :block)
        @test all(b -> _member(bs, b, :v) == own(single[b], b), 1:3)

        # the edge 1 → 6 of the first member would end at neuron 2 of the second
        small(target, n) = DewdropNetwork(
            _lif(), 4; input = 0.3, tspan = (0.0, 20.0),
            projection = Projection(DeltaSynapse(), SparseCSR(Dewdrop.CPU(), [(1, target, 100.0, steps(1))]; npre = n, npost = n))
        )
        @test_throws ArgumentError solve(batch([small(6, 8), small(2, 4)]), alg; mode = :block, progress = false)
    end
end

@testitem "STDP members keep the delay ring of their own solves" setup = [Blockbatch] begin
    alg = FixedStep(0.1)
    run(x; kw...) = solve(x, alg; record = (v = Trace(:V),), progress = false, kw...)
    rule(A; kw...) = STDP(; Aplus = A, Aminus = A / 2, τplus = 20.0, τminus = 20.0, wmin = 0.0, kw...)
    mk(n, edges, plasticity) = DewdropNetwork(
        _lif(), n; input = collect(range(0.22, 0.4, n)), tspan = (0.0, 200.0), projection = Projection(
            CurrentSynapse(τ = 5.0), SparseCSR(Dewdrop.CPU(), edges; npre = n, npost = n); plasticity
        )
    )
    onto1(weights) = [(i + 1, 1, w, steps(5)) for (i, w) in pairs(weights)]
    onto1(k, w) = onto1(fill(w, k))
    # the starting weights sum to the same value, but 3 and 5 synapses may grow to 8
    bounded = [mk(6, onto1(3, 4.1), rule(0.02; wmax = 8.0)), mk(6, onto1(5, 2.46), rule(0.02; wmax = 8.0))]
    # many weak synapses count by the largest weight of the projection, which is another one in the stack
    unbounded = [mk(1501, [onto1(1500, 1.0e-6); (1, 2, 1.0, steps(5))], rule(2.0e-4)), mk(6, onto1(1, 1.9), rule(2.0e-4))]
    # rings of one scale, whose limits are 2^20 for 2 synapses and 2^10 for 2048 weak ones
    limited = [mk(3, onto1(2, 1.0), rule(2.0^-10)), mk(2049, onto1(2048, 2.0^-10), rule(2.0^-10))]
    alike = [mk(6, onto1(3, w), rule(0.02; wmax = 8.0)) for w in (4.1, 2.3)]
    sparse = [mk(8, onto1(k, 1.0), rule(0.02)) for k in (5, 7)]
    ring(syn) = (syn.base.buf.scale, syn.rule.wmin, syn.rule.wmax)
    for (nets, nproj) in (bounded => 2, unbounded => 2, limited => 2, alike => 1, sparse => 1)
        stack, place = Dewdrop._stack_members(nets)
        @test length(stack.projections) == nproj
        rings = map(ring, init(stack, alg).syns)
        @test all(b -> rings[place[b]] == ring(only(init(nets[b], alg).syns)), eachindex(nets))
        bs = run(batch(nets))
        @test bs.mode === :block
        @test all(b -> _member(bs, b, :v) == run(nets[b]).record.v.data, eachindex(nets))
    end

    @testset "members share a current trace only when their STDP scales and limits agree" begin
        n = 6
        function current(weights, plasticity, of)
            nets = [mk(n, onto1(ws), plasticity) for ws in weights]
            record = (i = Trace(:Isyn; of, projection = 1),)
            bs = solve(batch(nets), alg; mode = :block, record, v0 = -45.0, tspan = (0.0, 0.6), progress = false)
            return bs.raw.record.i.data[:, end]
        end
        targets = [1, n + 1]                                   # neuron 1 of the first two members
        decay = exp(-0.1 / 5.0)                                # all fire once, the current arrives on step 6
        @test current((ones(3), ones(4)), rule(0.02), targets) ≈ [3, 4] .* decay

        x = 4093 / 4096
        split = ([x, x, 0.0], [1.75, 0.0, 0.0])              # equal scales alone, a coarser one together
        for (weights, plasticity) in (
                (([-1.0], [-0.5, -0.5]), rule(0.01; wmin = -Inf, wmax = 0.0)),
                (([0.5, 0.5], [1.0]), rule(0.01)),
                (([0.5, 0.5], [1.0], [2.0]), rule(0.01)),
                ((ones(3), ones(1), ones(5)), rule(0.01; wmax = 8.0)),
                (split, rule(1.0e-4)),
            )
            @test_throws "do not share" current(weights, plasticity, targets)
        end
        @test only(current(split, rule(1.0e-4), [1])) ≈ 2 * x * decay
    end
end

@testitem "a stacked network knows the length of its members' input tables" tags = [:fast] setup = [Blockbatch] begin
    net = DewdropNetwork(_lif(), 4; input = 0.3, tspan = (0.0, 1.0), stimuli = (TimedArray(fill(0.1, 10)),))
    integ = init(Dewdrop._block_diagonal([net, net]), FixedStep(0.1); progress = false)
    solve!(integ)
    @test_throws ArgumentError step!(integ)
end

@testitem "a block batch checks the rates of every planned step before stacking" tags = [:fast] setup = [Blockbatch] begin
    rates = InhomogeneousPoisson([0.0 700.0]; weight = 1.0)
    for input in ((; stimuli = rates), (; projection = SynapticInput(DeltaSynapse(), rates, 1:1)))
        net = DewdropNetwork(_lif(), 1; input = 0.0, tspan = (0.0, 2.0), input...)
        @test_throws ArgumentError solve(batch([net, net]), FixedStep(1.0); mode = :block, progress = false)
    end
end

@testitem "a mode refuses members it cannot tell apart" setup = [Blockbatch] begin
    let
        alg = FixedStep(0.1)
        run(x; kw...) = solve(x, alg; progress = false, kw...)
        net(; tspan = (0.0, 40.0), kw...) = DewdropNetwork(_lif(), 4; input = 0.3, tspan, kw...)

        # one time window, which `tspan` sets for built networks too
        windows = batch([net(), net(; tspan = (0.0, 80.0))])
        own = run(net(; tspan = (0.0, 60.0)))
        for mode in (:auto, _MODES...)
            @test_throws ArgumentError run(windows; mode)
            bs = run(windows; mode, tspan = (0.0, 60.0))
            @test bs.duration ≈ 60.0 && bs[1] == bs[2] == own.spike_count
        end
        lif32 = LIF(; τ = 20.0f0, EL = -70.0f0, Vθ = -50.0f0, Vr = -60.0f0, R = 100.0f0, tref = 2.0f0)
        mixed = run(batch([DewdropNetwork(lif32, 4; input = 0.3, tspan = (0.0, 40.1)), net(; tspan = (0.0, 40.1))]))
        @test mixed.mode === :multirun                               # the same window in two float types

        # subpopulations and connectomes, which the tensor modes take from member 1
        pops = [net(; subpops = (E = 1:1,)), net(; subpops = (E = 2:4,))]
        bs = run(batch(pops); record = (s = Spikes(of = :E),))
        @test bs.mode === :multirun
        @test [size(_member(bs, b), 1) for b in 1:2] == [1, 3]
        wired = [_mk(0.5; seed = 1), _mk(0.5; seed = 2)]
        for mode in (:shared, :fused), nets in (pops, wired)
            @test_throws ArgumentError run(batch(nets); mode)
        end
        @test_throws ArgumentError run(batch([net(), DewdropNetwork(_lif(), 5; input = 0.3, tspan = (0.0, 40.0))]); mode = :shared)
        @test_throws ArgumentError run(batch(net(); τ = [20.0, 10.0]); mode = :shared)

        # values that the members already carry, and a batch of none
        alike, τ, I = batch([net(), net()]), [20.0, 10.0], [0.3, 0.5]
        @test_throws ArgumentError run(alike; batch = 2)
        @test_throws ArgumentError run(batch(net(); input = I); input = 0.5)
        @test run(alike; model_overrides = (; τ)).spike_counts == run(batch(net(); τ)).spike_counts
        @test run(alike; input = repeat(I', 4)).spike_counts == run(batch(net(); input = I)).spike_counts
        @test run(alike; mode = :fused, input = repeat(I', 4)).spike_counts == run(batch(net(); input = I)).spike_counts
        @test_throws ArgumentError run(batch(net(); input = I, τ); mode = :fused, input = 0.5)      # the members' inputs differ
        for (mode, kw) in ((:multirun, (; input = 0.5)), (:block, (; input = 0.5)), ((m, (; model_overrides = (; τ))) for m in (:fused, :multirun, :block))...)
            @test_throws ArgumentError run(alike; mode, kw...)
        end
        @test_throws ArgumentError run(batch(DewdropNetwork[]))
    end
end

@testitem "members' neuron models merge into as few groups as possible" setup = [Blockbatch] begin
    alg = FixedStep(0.1)
    lif(; τ = 20.0, Vθ = -50.0) = LIF(; τ, EL = -70.0, Vθ, Vr = -60.0, R = 100.0, tref = 2.0)
    adex = AdEx(; C = 281.0, gL = 30.0, EL = -70.0, VT = -50.0, ΔT = 2.0, Vr = -60.0, Vpeak = -40.0, a = 4.0, b = 80.0, τw = 144.0, tref = 2.0)
    net(model; input = 0.3) = DewdropNetwork(model, 4; input, tspan = (0.0, 200.0))
    merged(models...) = Dewdrop._block_diagonal(map(net, collect(models))).model

    @test merged(lif(), lif(), lif()) === lif()
    h = merged(lif(), lif(; τ = 10.0))
    @test h isa Heterogeneous && keys(h.params) == (:τ,)

    per_neuron = [
        Heterogeneous(lif(); Vθ = [-50.0, -52.0, -54.0, -56.0]),
        Heterogeneous(lif(); Vθ = Float32[-51, -53, -55, -57]),
        lif(; τ = 10.0),
    ]
    h = merged(per_neuron...)
    @test h isa Heterogeneous{LIF{Float64}} && keys(h.params) == (:τ, :Vθ) && h.params.Vθ isa Vector{Float64}
    @test h.params.Vθ == [-50.0, -52.0, -54.0, -56.0, -51.0, -53.0, -55.0, -57.0, -50.0, -50.0, -50.0, -50.0]
    @test_throws ArgumentError merged(lif(), Heterogeneous(lif(); Vθ = [-50.0, -52.0]))

    grouped = [
        Dewdrop.MultiModel([lif(), adex], [2, 2]),
        Dewdrop.MultiModel([Heterogeneous(lif(); Vθ = [-50.0, -52.0, -54.0, -56.0]), adex], [2, 2]),
    ]
    mm = merged(grouped...)
    @test mm isa MultiModel && mm.ranges == (1:2, 3:4, 5:6, 7:8)

    for nets in (map(net, per_neuron), [net(m; input = [0.3, 0.3, 800.0, 900.0]) for m in grouped])
        own = [_solve(n).spike_count for n in nets]
        @test allunique(own)
        for mode in (:auto, :multirun, :block), threads in (false, true)
            @test solve(batch(nets), alg; mode, threads, progress = false).spike_counts == own
        end
    end
end

@testitem "parameter sweeps over each kind of base" setup = [Blockbatch] begin
    alg = FixedStep(0.1)
    lif(τ, Vθ = -50.0) = LIF(; τ, EL = -70.0, Vθ, Vr = -60.0, R = 100.0, tref = 2.0)
    net(model, input = 0.3) = DewdropNetwork(model, 4; input, tspan = (0.0, 100.0))
    check(bt, own) = @test solve(bt, alg; tspan = (0.0, 100.0), progress = false).spike_counts == [_solve(n).spike_count for n in own]

    check(batch(net(lif(20.0)); input = [0.3, 0.5], τ = [20.0, 10.0]), [net(lif(20.0), 0.3), net(lif(10.0), 0.5)])

    # over a per-neuron model a value applies to every neuron, and the other parameters keep their arrays
    Vθ = [-50.0, -52.0, -54.0, -56.0]
    h = Heterogeneous(lif(20.0); Vθ)
    check(batch(net(h); τ = [20.0, 10.0]), [net(h), net(Heterogeneous(lif(10.0); Vθ))])
    check(batch(net(h); Vθ = [-51.0, -55.0]), [net(lif(20.0, -51.0)), net(lif(20.0, -55.0))])
    mm = Dewdrop.MultiModel([lif(20.0), h], [2, 2])
    check(batch(net(mm); τ = [10.0]), [net(Dewdrop.MultiModel([lif(10.0), Heterogeneous(lif(10.0); Vθ)], [2, 2]))])

    # the arrays of a per-neuron model, and the groups of a `MultiModel`
    other = Heterogeneous(lif(20.0); Vθ = reverse(Vθ))
    check(batch(net(h); params = [h.params, other.params]), [net(h), net(other)])
    check(batch(net(h); params = [other.params], τ = [10.0]), [net(Heterogeneous(lif(10.0); other.params...))])
    check(batch(net(mm); models = [(lif(10.0), other)]), [net(Dewdrop.MultiModel([lif(10.0), other], [2, 2]))])

    # the constructor of a deferred spec takes the values
    make(; n, I, tspan, dt) = DewdropNetwork(_lif(), n; input = I, tspan)
    spec = defer(make; n = 4, I = 0.0)
    check(batch(spec; I = [0.3, 0.5]), [net(_lif(), 0.3), net(_lif(), 0.5)])
    @test_throws ArgumentError batch(spec; tspan = [(0.0, 50.0), (0.0, 100.0)])

    nb = network(; tspan = (0.0, 50.0))
    population!(nb, :E, _lif(), 4; input = 0.3)
    @test_throws ArgumentError batch(nb; τ = [10.0, 20.0])
    @test_throws ArgumentError batch(freeze(nb); τ = [10.0, 20.0])
    @test_throws ArgumentError batch(net(_lif()); Vth = [-50.0, -45.0])
    @test_throws ArgumentError solve(batch(_lif(); τ = [10.0, 20.0]), alg; tspan = (0.0, 50.0))
end

@testitem "auto mode: STDP, schedules and model groups" setup = [Blockbatch] begin
    alg = FixedStep(0.1)
    run(x; kw...) = solve(x, alg; progress = false, kw...)
    mk(input; model = _lif(), plasticity = nothing, kw...) = DewdropNetwork(
        model, 6; input, tspan = (0.0, 200.0), projection = Projection(
            CurrentSynapse(τ = 5.0),
            fixed_prob(Dewdrop.CPU(), 6, 6, 0.5; weight = 4.0, delay = steps(2), seed = UInt64(1), allow_self = true); plasticity
        ), kw...
    )
    stdp = STDP(; Aplus = 0.02, Aminus = 0.005, τplus = 20.0, τminus = 20.0, wmin = 0.0, wmax = 8.0)
    std = STD(; U = 0.5, τD = 100.0)
    no_reset = Schedule(:deliver, :integrate, :threshold, :propagate, :record)
    mm = Dewdrop.MultiModel([_lif(), Dewdrop._setparams(_lif(), (; τ = 10.0))], [3, 3])
    for (base, mode) in (
            mk(0.3; plasticity = stdp) => :block, mk(0.3; plasticity = std) => :shared,
            mk(0.3; schedule = no_reset) => :multirun, mk(0.3; model = mm) => :multirun,
        )
        bs = run(batch(base; input = [0.3, 0.45]))
        @test bs.mode === mode
        @test bs.spike_counts == [run(Dewdrop._respec(base; input)).spike_count for input in (0.3, 0.45)]
    end
    @test_throws ArgumentError run(batch(mk(0.3; schedule = no_reset); input = [0.3, 0.45]); mode = :shared)
end

@testitem "a block network records a projection only if all members share it" setup = [Blockbatch] begin
    mk(τ) = DewdropNetwork(
        _lif(), 4; input = 0.3, tspan = (0.0, 50.0), projection = Projection(
            CurrentSynapse(; τ),
            fixed_prob(Dewdrop.CPU(), 4, 4, 0.8; weight = 4.0, delay = steps(2), seed = UInt64(1), allow_self = true)
        )
    )
    run(x; kw...) = solve(x, FixedStep(0.1); record = (s = Trace(:Isyn; projection = 1),), progress = false, kw...)
    own = [run(mk(τ)).record.s.data for τ in (5.0, 9.0)]
    same = run(batch([mk(5.0), mk(5.0)]); mode = :block)
    @test _member(same, 1) == _member(same, 2) == own[1]
    differ = batch([mk(5.0), mk(9.0)])
    @test_throws ArgumentError run(differ; mode = :block)        # two projections: `1` is member 1's
    bs = run(differ; mode = :multirun)
    @test [_member(bs, 1), _member(bs, 2)] == own
end

@testitem "a block network records a projection of one member under the member's own number" setup = [Blockbatch] begin
    conn(seed) = fixed_prob(Dewdrop.CPU(), 4, 4, 0.8; weight = 4.0, delay = steps(2), seed = UInt64(seed), allow_self = true)
    mk(τ; seed = 2) = DewdropNetwork(                            # the members share projection 1, and 2 only at equal τ
        _lif(), 4; input = 0.3, tspan = (0.0, 50.0),
        projections = (Projection(CurrentSynapse(; τ = 5.0), conn(1)), Projection(CurrentSynapse(; τ), conn(seed)))
    )
    trace(of, projection) = Trace(:Isyn; of, projection)
    run(x, spec; kw...) = solve(x, FixedStep(0.1); record = (x = spec,), progress = false, kw...)
    nets = [mk(5.0), mk(9.0), mk(5.0; seed = 3)]
    own = [run(net, trace(:all, j)).record.x.data for net in nets, j in 1:2]
    @test allunique(own[:, 2])
    block(spec) = run(batch(nets), spec; mode = :block).raw.record.x.data
    for (b, of) in ((1, 1:4), (2, 5:8), (3, 9:12)), j in 1:2
        @test block(trace(Symbol(:member, b), j)) == block(trace(of, j)) == own[b, j]
        @test block(trace([last(of)], j)) == own[b, j][[4], :]
        @test vec(block(Aggregate(trace(Symbol(:member, b), j), sum))) ≈ vec(sum(own[b, j]; dims = 1))
    end
    @test block(trace(:all, 1)) == block(trace(Colon(), 1)) == reduce(vcat, own[:, 1])              # one projection for all
    @test block(trace([1:4; 9:12], 2)) == [own[1, 2]; own[3, 2]]                                    # members 1 and 3 share it
    for of in (:all, Colon(), 1:12, 4:5, [1, 5])                                                    # in two projections
        @test_throws "mode = :multirun" block(trace(of, 2))
        @test_throws "mode = :multirun" block(Aggregate(trace(of, 2), sum))
    end
    for j in (0, 3)                                              # 3 is a projection of the stacked network alone
        @test_throws "projection $j" block(trace(:member1, j))
    end

    # a member without neurons has projections of its own too
    function unconnected(n, synapse)
        projection = Projection(synapse, Dewdrop._empty_csr(Dewdrop.CPU(), n))
        return DewdropNetwork(_lif(), n; input = 0.3, tspan = (0.0, 50.0), projections = (projection, projection))
    end
    nets = [unconnected(1, ConductanceSynapse(; τ = 5.0, Erev = 0.0)), unconnected(0, CurrentSynapse(; τ = 5.0))]
    @test size(block(trace(:member2, 2))) == (0, 500)
    @test_throws "has no `g`" block(Trace(:g; of = :member2, projection = 2))
    spec = Trace(:g; of = Int[], projection = 2)
    @test size(run(batch(nets), spec; mode = :block, tspan = (0.0, 0.1)).raw.record.x.data) == (0, 1)
end

@testitem "an input through a synapse is uploaded with its network alone" setup = [Blockbatch] begin
    net(τ) = DewdropNetwork(
        LIF(; τ, EL = 0.0, Vθ = 20.0, Vr = 0.0, R = 1.0, tref = 2.0), 4; input = 0.0, tspan = (0.0, 200.0),
        projection = Projection(SynapticInput(DeltaSynapse(), Doubled(0.1), 1:4), Dewdrop._empty_csr(Dewdrop.CPU(), 4))
    )
    alg = FixedStep(0.1)
    for (mode, τs) in (:shared => (20.0, 20.0), :fused => (20.0, 30.0), :multirun => (20.0, 30.0), :block => (20.0, 20.0))
        alone = [solve(net(τ), alg; progress = false).spike_count for τ in τs]
        for kw in ((;), (; tspan = (0.0, 200.0)))
            @test solve(batch([net(τ) for τ in τs]), alg; mode, progress = false, kw...).spike_counts == alone
        end
    end
end

@testitem "a batch uploads a stimulus of its members once at most" setup = [Blockbatch] begin
    arch = Dewdrop.CPU()
    net() = DewdropNetwork(
        _lif(), 4; input = 0.3, tspan = (0.0, 5.0), stimuli = Counted(),
        projection = Projection(SynapticInput(DeltaSynapse(), Counted(), 1:2), Dewdrop._empty_csr(arch, 4))
    )
    nets = [net(), net()]
    @test UPLOADS[] == 4
    for mode in (:shared, :multirun, :block)
        UPLOADS[] = 0
        @test solve(batch(nets), FixedStep(0.1); mode, progress = false).mode === mode
        @test UPLOADS[] ≤ (mode === :shared ? 0 : length(nets))             # `stimuli`, wrapped for its member; an input through a synapse never
    end
    UPLOADS[] = 0
    batch(nets[1]; τ = [20.0, 30.0]), Dewdrop._respec(nets[1]; tspan = (0.0, 1.0))
    @test UPLOADS[] == 0
end

@testitem "synapse parameters per member need members with one connectome" setup = [Blockbatch] begin
    net = DewdropNetwork(
        _lif(), 4; input = 0.3, tspan = (0.0, 50.0), projection = Projection(
            CurrentSynapse(; τ = 5.0), fixed_prob(Dewdrop.CPU(), 4, 4, 0.8; weight = 4.0, delay = steps(2), seed = UInt64(1))
        )
    )
    run(mode; kw...) = solve(batch(fill(net, 2)), FixedStep(0.1); mode, progress = false, kw...)
    swept = (; syn_overrides = Dict(1 => (; τ = [5.0, 9.0])))
    for mode in (:multirun, :block)
        @test_throws "mode = :shared or :fused" run(mode; swept...)
        @test run(mode; syn_overrides = nothing).mode === mode
    end
    @test run(:shared; swept...).spike_counts == run(:fused; swept...).spike_counts
end

@testitem "members that differ in the sign of a zero differ" tags = [:fast] setup = [Blockbatch] begin
    net(a) = DewdropNetwork(
        _lif(), 2; input = 0.3, tspan = (0.0, 5.0),
        projection = Projection(SynapticInput(DeltaSynapse(), FunctionalKick((i, t) -> copysign(0.1, a[i])), 1:2), Dewdrop._empty_csr(Dewdrop.CPU(), 2))
    )
    nets = [net([0.0, 0.0]), net([-0.0, -0.0])]
    for mode in (:shared, :fused)                             # either would give both members the input of the first
        @test_throws ArgumentError solve(batch(nets), FixedStep(0.1); mode, progress = false)
    end
    @test Dewdrop._same(NaN, NaN) && Dewdrop._same([NaN], [NaN]) && !Dewdrop._same(0.0, -0.0)
end

@testitem "a single column of `ConstantCurrent` serves every member" setup = [Blockbatch] begin
    current = collect(range(0.3, 0.6; length = 6))
    net(c) = DewdropNetwork(_lif(), 6; input = 0.0, tspan = (0.0, 50.0), stimuli = ConstantCurrent(c))
    alone = _solve(net(current)).spike_count
    @test !allequal(alone)
    for mode in (:shared, :multirun, :block)
        @test solve(batch(fill(net(reshape(current, 6, 1)), 2)), FixedStep(0.1); mode, progress = false).spike_counts == [alone, alone]
    end
end

@testitem "`input` replaces the shared one of members with parameters of their own" tags = [:fast] setup = [Blockbatch] begin
    base = _mk(0.3)
    input = [0.3; 0.4; 0.5; 0.6; 0.7; 0.8;; 0.8; 0.7; 0.6; 0.5; 0.4; 0.3]
    own = [_solve(Dewdrop._respec(base; model = Dewdrop._setparams(base.model, (; τ)), input = input[:, b])).spike_count for (b, τ) in enumerate((20.0, 30.0))]
    @test own[1] != own[2]
    @test solve(batch(base; τ = [20.0, 30.0]), FixedStep(0.1); mode = :fused, input, progress = false).spike_counts == own
end

@testitem "a keyword that is `nothing` is absent" tags = [:fast] setup = [Blockbatch] begin
    @testset "a keyword that is `nothing` is absent ($mode)" for mode in (:shared, :multirun, :fused, :block)
        b = batch([_mk(0.3)])
        result(; kw...) = solve(b, FixedStep(0.1); mode, progress = false, kw...).spike_counts
        @test result(; input = nothing, model_overrides = nothing, syn_overrides = nothing) == result()
    end
end

@testitem "a rebuilt network keeps its uploaded stimuli" tags = [:fast] setup = [Blockbatch] begin
    net = DewdropNetwork(_lif(), 2; input = 0.0, tspan = (0.0, 50.0), stimuli = _Doubled(0.15))
    @test only(Dewdrop._respec(net; tspan = (0.0, 20.0)).stimuli) == only(net.stimuli) == _Doubled(0.3)
    @test all(n -> only(n.stimuli) == _Doubled(0.3), batch(net; τ = [20.0, 30.0]).members)
    replaced = Dewdrop._respec(net; tspan = (0.0, 0.1), stimuli = (_Doubled(0.125),))
    sol = solve(replaced, FixedStep(0.1); record = (i = Trace(:itot),), progress = false)
    @test sol.record.i.data == fill(0.25, 2, 1)
end

@testitem "a batch keeps the sign of a zero parameter" setup = [Blockbatch] begin
    nets = [DewdropNetwork(_Signed(; side), 1; input = 2.0, tspan = (0.0, 5.0)) for side in (0.0, -0.0)]
    own = [solve(net, FixedStep(1.0)).spike_count for net in nets]
    @test own[1] != own[2]
    for mode in (:auto, :fused, :multirun, :block)
        @test solve(batch(nets), FixedStep(1.0); mode, progress = false).spike_counts == own
    end
end

@testitem "a builder keeps the sign of a zero parameter" setup = [Blockbatch] begin
    nb = network(; tspan = (0.0, 1.0))
    population!(nb, :positive, _Signed(; side = 0.0), 1; input = 2.0)
    population!(nb, :negative, _Signed(; side = -0.0), 1; input = 2.0)
    @test solve(build(nb), FixedStep(1.0); progress = false).spike_count == [0, 1]
end

@testitem "members keep their models, although the constructor changes its arguments" setup = [Blockbatch] begin
    @testset "members keep their models, although the constructor changes its arguments" for (M, low) in ((_Percent, 50), (_Percent, 0), (_Derived, 50))
        alg = FixedStep(1.0)
        net(percent) = DewdropNetwork(M(0.6, percent), 1; input = 0.0, tspan = (0.0, 1.0))
        nets = [net(low), net(80)]                                 # only zero survives a second division by 100
        own = [solve(n, alg; progress = false).spike_count for n in nets]
        @test own == [[1], [0]]
        for mode in (:auto, :multirun, :fused, :block)
            bs = solve(batch(nets), alg; mode, progress = false)
            @test bs.spike_counts == own
            mode === :auto && @test bs.mode === :fused          # stores the fields that the members have
        end
        nb = network(; tspan = (0.0, 1.0))
        foreach(percent -> population!(nb, Symbol(:p, percent), M(0.6, percent), 1), (low, 80))
        @test solve(build(nb), alg; progress = false).spike_count == [1, 0]

        alike = [net(low), net(low)]                              # nothing to rebuild: one plain model serves them all
        @test Dewdrop._block_diagonal(alike).model === M(0.6, low)
        for mode in (:auto, _MODES...)
            @test solve(batch(alike), alg; mode, progress = false).spike_counts == [[1], [1]]
        end
    end
end

@testitem "a batch leaves alone an array that the constructor of a model changes" setup = [Blockbatch] begin
    alg = FixedStep(1.0)
    net(model) = DewdropNetwork(model, 1; input = 0.0, tspan = (0.0, 1.0))
    table(target) = net(_InPlace(target, [80.0]))
    alone(net) = solve(net, alg; progress = false).spike_count
    for (nets, modes) in (
                [table(0.6), table(0.6)] => (:auto, _MODES...), [table(0.6), table(0.9)] => (:auto, :multirun, :fused, :block),
                [table(0.6), net(_Percent(0.6, 80))] => (:auto, :multirun, :block),
            ), mode in modes
        own = alone.(nets)
        @test solve(batch(nets), alg; mode, progress = false).spike_counts == own == alone.(nets)
        @test nets[1].model.levels == [0.8]
    end
    for mode in (:auto, _MODES...), targets in ((0.6, 0.6), (0.6, 0.9))
        mode === :shared && !allequal(targets) && continue
        models = [_InPlaceAdapted(target, [80.0]) for target in targets]
        nets = net.(models)
        @test solve(batch(nets), alg; mode, progress = false).spike_counts == [[Int(target > 0.8)] for target in targets] == alone.(nets)
        @test all(n.model === m && m.levels == [0.8] for (n, m) in zip(nets, models))
    end
    nb = network(; tspan = (0.0, 1.0))
    population!(nb, :low, _InPlaceAdapted(0.6, [80.0]), 1)
    @test alone(build(nb)) == [0]
    population!(nb, :high, _InPlaceAdapted(0.9, [80.0]), 1)
    population!(nb, :other, _Percent(0.9, 80), 1)
    @test solve(build(nb), alg; progress = false).spike_count == [0, 1, 1]
end

@testitem "a sweep refuses a constructor that changes its arguments" setup = [Blockbatch] begin
    alg = FixedStep(1.0)
    net(model) = DewdropNetwork(model, 1; input = 0.0, tspan = (0.0, 1.0))
    advice = "its constructor changes them"
    @test_throws advice batch(net(_Percent(0.6, 80)); target = [0.6, 0.9])
    @test_throws advice batch(net(_Percent(0.6, 0)); fraction = [0.0, 0.8])          # only zero survives the constructor
    levels = [80.0]
    held = _InPlace(0.6, levels)
    @test_throws advice batch(net(held); target = [0.6, 0.9])
    @test levels == [0.8]                                      # the refused sweep left the array alone
    sweep(model; kw...) = solve(net(model), alg; batch = 2, model_overrides = (; kw...), progress = false)
    @test_throws advice sweep(_Percent(0.6, 80); target = [0.6, 0.9])
    for fraction in ([0.0, 0.8], [0.0 0.8])
        @test_throws advice sweep(_Percent(0.6, 0); fraction)
    end
    own = [solve(net(_Percent(target, 80)), alg; progress = false).spike_count for target in (0.6, 0.9)]
    @test own == [[0], [1]]
    made = batch((base, i) -> net(_Percent((0.6, 0.9)[i], 80)), nothing; n = 2)      # as the message advises
    @test solve(made, alg; progress = false).spike_counts == own
end

@testitem "a builder merges tables only when it can rebuild and store both models" setup = [Blockbatch] begin
    for (arch, level, expected) in (
            (Dewdrop.CPU(), 0.4, Heterogeneous),
            (Dewdrop.CPU(), 0.0, MultiModel),
            (BatchDevice(), 0.4, MultiModel),
        )
        nb = network(; tspan = (0.0, 1.0), arch)
        population!(nb, :first, _Checked(0.6, [0.8]), 1)
        @test build(nb).model.levels isa Dewdrop.array_type(arch)
        population!(nb, :second, _Checked(0.9, [level]), 1)
        @test build(nb).model isa expected
    end
end

@testitem "`:fused` takes a model that reads its array when it is made" setup = [Blockbatch] begin
    @testset "`:fused` takes a model that reads its array when it is made ($(nameof(typeof(arch))))" for arch in (Dewdrop.CPU(), BatchDevice())
        levels = Dewdrop.on_architecture(arch, [0.8])
        nets = [DewdropNetwork(_Checked(target, levels), 1; input = 0.0, tspan = (0.0, 1.0), arch) for target in (0.6, 0.9)]
        for mode in (:auto, :fused)
            bs = solve(batch(nets), FixedStep(1.0); mode, progress = false)
            @test bs.mode === :fused && Array.(bs.spike_counts) == [[0], [1]]
        end
        tables = [DewdropNetwork(_Checked(0.6, Dewdrop.on_architecture(arch, [level])), n; input = 0.0, tspan = (0.0, 1.0), arch) for (level, n) in ((0.8, 1), (0.4, 2))]
        for mode in (:auto, :block, :multirun)                    # each member with a table of its own
            @test Array.(solve(batch(tables), FixedStep(1.0); mode, progress = false).spike_counts) == [[0], [1, 1]]
        end
    end
end

@testitem "`:fused` needs no constructor for models of equal content" setup = [Blockbatch] begin
    conn = SparseCSR(Dewdrop.CPU(), [(1, 1, 2.0, steps(1))]; npre = 1, npost = 1)
    net(levels, τ) = DewdropNetwork(_Ranged(levels), 1; input = 2.0, tspan = (0.0, 3.0), projection = Projection(CurrentSynapse(; τ), conn))
    record = (i = Trace(:Isyn; projection = 1),)
    run(x; kw...) = solve(x, FixedStep(1.0); record, progress = false, kw...)
    τ, ranges = [1.0, 2.0], (1:1:1, 1:2:1)                    # equal, but not identical
    bs = run(batch([net(levels, 1.0) for levels in ranges]); syn_overrides = Dict(1 => (; τ)))
    @test bs.mode === :fused
    @test [_member(bs, b, :i) for b in 1:2] == [run(net(ranges[b], τ[b])).record.i.data for b in 1:2]
end

@testitem "a group keeps the number type of its per-neuron values" setup = [Blockbatch] begin
    alg = FixedStep(1.0)
    Dewdrop.rebuild(m::_Either, fields) = Dewdrop.rebuild(typeof(m), fields)
    fine = Heterogeneous(_Either(1.5, 1.0f0, 50.0); cut = [1.00000001], fraction = [0.5])     # just above `target`
    plain = _Either(1.5, 1.0f0, 0.0)
    nets = [DewdropNetwork(model, 1; input = 0.0, tspan = (0.0, 1.0)) for model in (fine, plain)]
    own = [solve(net, alg; progress = false).spike_count for net in nets]
    @test own == [[0], [1]]
    for mode in (:auto, :block, :multirun)
        @test solve(batch(nets), alg; mode, progress = false).spike_counts == own
    end
    nb = network(; tspan = (0.0, 1.0))
    population!(nb, :fine, fine, 1)
    population!(nb, :plain, plain, 1)
    net = build(nb)
    @test eltype(first(net.model.models).params.cut) === Float64
    @test solve(net, alg; progress = false).spike_count == [0, 1]
end

@testitem "a batch accepts equal labels and keeps the precision of each gain" setup = [Blockbatch] begin
    net(gain, label = "a") = DewdropNetwork(_Scaled(1 / 3, gain, label), 1; input = 0.0, tspan = (0.0, 1.0))
    counts(mode, a, b) = solve(batch([a, b]), FixedStep(1.0); mode, progress = false).spike_counts
    @test counts(:shared, net(4.0), net(4.0, SubString("ab", 1, 1))) == [[1], [1]]
    for (T, value, spikes) in ((BigInt, "4", 1), (BigFloat, "1.25", 0))
        @test counts(:shared, net(parse(T, value)), net(parse(T, value))) == [[spikes], [spikes]]
    end
    @test counts(:fused, net(3.0f0), net(3.0)) == [[0], [1]]   # the Float32 reciprocal rounds up
end

@testitem "equal numbers of two types are two values" setup = [Blockbatch] begin
    let
        alg = FixedStep(1.0)
        for τs in ((3.0f0, 3.0), ([3.0f0], [3.0]))
            nets = [DewdropNetwork(_Decaying(0.333333335, _Kinetics(τ)), 1; input = 0.0, tspan = (0.0, 1.0)) for τ in τs]
            for mode in (:auto, :fused, :multirun, :block)
                @test solve(batch(nets), alg; mode, progress = false).spike_counts == [[0], [1]]
            end
            @test_throws "same `model`" solve(batch(nets), alg; mode = :shared, progress = false)
        end

        lif(τ) = LIF(; map(BigFloat, (; τ, EL = 0, Vθ = 1, Vr = 0, R = 1, tref = 0))...)
        nets = [DewdropNetwork(lif(τ), 1; input = big(2.0), tspan = (0, 3)) for τ in (1, 5)]
        for mode in (:auto, :fused)
            bs = solve(batch(nets), FixedStep(big(1.0)); mode, progress = false)
            @test bs.mode === :fused && bs.spike_counts == [[3], [0]]
        end
    end
end

@testitem "the arrays of a model move to the network" setup = [Blockbatch] begin
    @testset "the arrays of a model move to the network ($(nameof(typeof(arch))))" for arch in (Dewdrop.CPU(), BatchDevice())
        lif = LIF(; τ = 20.0, EL = 0.0, Vθ = 10.0, Vr = 0.0, R = 1.0, tref = 0.0)
        for home in (Dewdrop.CPU(), BatchDevice())
            h = Heterogeneous(lif; Vθ = Dewdrop.on_architecture(home, [10.0, 50.0]))
            nb = network(; tspan = (0.0, 100.0), arch)
            population!(nb, :E, h, 2; input = 20.0)
            for net in (DewdropNetwork(h, 2; input = 20.0, tspan = (0.0, 100.0), arch), build(nb))
                @test net.model.params.Vθ isa Dewdrop.array_type(arch)
                @test Array(solve(net, FixedStep(0.1); progress = false).spike_count .> 0) == [true, false]
            end
            mixed = DewdropNetwork(MultiModel([h, LIF(20.0, 0.0, 10.0, 0.0, 1.0, 0.0)], [2, 0]), 2; input = 20.0, tspan = (0.0, 100.0), arch)
            @test mixed.model.models[1].params.Vθ isa Dewdrop.array_type(arch)
            @test Array(solve(mixed, FixedStep(0.1); progress = false).spike_count .> 0) == [true, false]
        end
    end
end

@testitem "a group keeps an array of one number type" setup = [Blockbatch] begin
    @testset "a group keeps an array of one number type ($(nameof(typeof(arch))))" for arch in (Dewdrop.CPU(), BatchDevice())
        alg = FixedStep(1.0)
        cuts(T, x) = Dewdrop.on_architecture(arch, T[x])
        models = (Heterogeneous(_Loose(1.0, 1.0f0); cut = cuts(Float32, 0.5)), Heterogeneous(_Loose(1.0, 1.0f0); cut = cuts(Float64, 1.00000001)), _Percent(0.6, 50))
        nets = [DewdropNetwork(model, 1; input = 0.0, tspan = (0.0, 1.0), arch) for model in models]
        for mode in (:auto, :block, :multirun)
            @test Array.(solve(batch(nets), alg; mode, progress = false).spike_counts) == [[1], [0], [1]]
        end
        nb = network(; tspan = (0.0, 1.0), arch)
        foreach((name, model) -> population!(nb, name, model, 1), (:single, :double, :other), models)
        @test Array(solve(build(nb), alg; progress = false).spike_count) == [1, 0, 1]
    end
end

@testitem "the number types of the others' inputs do not change the current of a member" setup = [Blockbatch] begin
    lif = LIF(; map(Float32, (; τ = 0.01, EL = 0, Vθ = 0.01, Vr = 0, R = 1, tref = 0))...)
    net(input) = DewdropNetwork(lif, 1; input, tspan = (0, 1), stimuli = ConstantCurrent(-99 // 100))
    record = (i = Trace(:itot),)
    run(x; kw...) = solve(x, FixedStep(1.0f0); record, progress = false, kw...)
    nets = collect(net.((1, 0.0, 3 // 2)))
    own = [run(n).record.i.data for n in nets]
    for mode in (:auto, _MODES...)
        bs = run(batch(nets); mode)
        @test [_member(bs, b, :i) for b in 1:3] == own
    end
    @test run(nets[1]; batch = 3, input = [1 0.0 1.5]).record.i.data == stack(own; dims = 2)
end

@testitem "joining member inputs preserves each step's rounding" setup = [Blockbatch] begin
    GPUArrays.allowscalar(false)
    alg = FixedStep(1.0)
    record = (; i = Trace(:itot), v = Trace(:V))
    for (T, inputs, extra) in (
            (Float64, (0.0f0, 2^24 + 1), -2.0^24),
            (Float32, (2^53 + 2^29 + 1, 0.0), 0.0),     # rounding through Float64 loses the last bit
        )
        lif = LIF(T(1), T(0), T(0.5), T(0), T(1), T(0))
        net(input, arch) = DewdropNetwork(lif, 2; input, arch, tspan = (0, 2), stimuli = ConstantCurrent(extra))
        own = [solve(net(x, Dewdrop.CPU()), alg; record) for x in inputs]
        for arch in (Dewdrop.CPU(), BatchDevice()), form in (identity, x -> fill(x, 2))
            nets = [net(form(x), arch) for x in inputs]
            for mode in (:auto, _MODES...)
                bs = solve(batch(nets), alg; mode, record, streams = [0, 0])
                @test bs.spike_counts == [s.spike_count for s in own]
                for b in 1:2, key in (:i, :v)
                    @test isequal(_member(bs, b, key), own[b].record[key].data)
                end
            end
        end
    end
end

@testitem "input columns round once with or without a solve override" setup = [Blockbatch] begin
    alg = FixedStep(0.1)
    record = (; i = Trace(:itot))
    for (T, x) in ((Float64, 2^24 + 1), (Float32, 2^53 + 2^29 + 1))
        lif = LIF(T(1), T(0), T(1), T(0), T(1), T(0))
        net(input) = DewdropNetwork(lif, 2; input, tspan = (0, 1))
        inputs = ([x, 0], (T === Float64 ? Float32 : Float64)[0, 1], [-x, x])
        nets = [net(input) for input in inputs]
        own = [solve(n, alg; record).record.i.data for n in nets]
        for mode in (:auto, _MODES...)
            bs = solve(batch(nets), alg; mode, record)
            @test [_member(bs, b, :i) for b in 1:3] == own
        end
        for mode in (:shared, :fused)
            bs = solve(batch(fill(net(0), 2)), alg; mode, record, input = [x -x; 0 x])
            @test [_member(bs, b, :i) for b in 1:2] == own[[1, 3]]
        end
    end
end

@testitem "joining member inputs keeps a dual current and its derivative" setup = [Blockbatch] begin
    using ForwardDiff
    x = ForwardDiff.Dual(0.25f0, 1.0f0)
    T = typeof(ForwardDiff.Dual(0.0, 0.0))
    lif = LIF(T(1), T(0), T(1.0e8), T(0), T(1), T(0))
    nets = [DewdropNetwork(lif, 1; input, tspan = (0, 1)) for input in (x, 2^24 + 1)]
    alg = FixedStep(1.0)
    record = (; v = Trace(:V))
    own = [solve(n, alg; record).record.v.data for n in nets]
    @test only(ForwardDiff.partials(only(own[1]))) > 0
    for mode in (:auto, _MODES...)
        bs = solve(batch(nets), alg; mode, record)
        for b in 1:2
            v, ref = only(_member(bs, b, :v)), only(own[b])
            @test ForwardDiff.value(v) === ForwardDiff.value(ref)
            @test ForwardDiff.partials(v) === ForwardDiff.partials(ref)
        end
    end
end

@testitem "an aggregate has one row per member in every mode" setup = [Blockbatch] begin
    record = (;
        I = Aggregate(Trace(:itot), sum), V = Aggregate(Trace(:V), :mean), n = Aggregate(Spikes(), sum; bin = 5),
        f = Aggregate(Spikes(; of = Colon()), :mean), s = Aggregate(Trace(:Isyn; projection = 1), sum; every = 7),
    )
    function net(n, input)
        conn = fixed_prob(Dewdrop.CPU(), n, n, 0.5; weight = 4.0, delay = steps(2), seed = 1, allow_self = true)
        return DewdropNetwork(_lif(), n; input, tspan = (0.0, 50.0), projection = Projection(CurrentSynapse(; τ = 5.0), conn))
    end
    run(x; kw...) = solve(x, FixedStep(0.1); record, progress = false, kw...)
    rows(bs, key) = bs.mode === :multirun ? reduce(vcat, [sol.record[key].data for sol in bs.raw]) : bs.raw.record[key].data
    a = net(40, 0.3)
    b = Dewdrop._respec(a; input = 0.45)
    for (nets, modes) in ([a, b] => (:auto, _MODES...), [a, net(7, 0.45), net(40, 0.35)] => (:auto, :block, :multirun))
        own = run.(nets)
        for mode in modes, key in keys(record)
            @test rows(run(batch(nets); mode), key) == reduce(vcat, [sol.record[key].data for sol in own])
        end
    end
    # one row for what a monitor selects by name or by the indices of the whole stack
    spikes(of) = solve(batch([a, b]), FixedStep(0.1); mode = :block, progress = false, record = (n = Aggregate(Spikes(; of), sum),)).raw.record.n.data
    each = spikes(:all)
    @test size(each, 1) == 2 && spikes(:member2) == each[2:2, :] && spikes(1:80) == sum(each; dims = 1)
    # the unit of a voltage is that of every model in the stack
    adapting = DewdropNetwork(AdaptLIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0, a = 0.0, b = 1.0, τw = 100.0), 3; input = 0.3, tspan = (0.0, 50.0))
    mixed = run(batch([Dewdrop._respec(adapting; model = _lif()), adapting]); mode = :block, record = (V = Aggregate(Trace(:V), :mean),)).raw.record.V
    @test size(mixed.data, 1) == 2 && mixed.unit === :mV
end

@testitem "members with the same input run together, however it was given" setup = [Blockbatch] begin
    net(; kw...) = DewdropNetwork(_lif(), 4; input = 0.3, tspan = (0.0, 5.0), kw...)
    counts(nets, mode) = solve(batch(nets), FixedStep(0.1); mode, streams = [0, 0], progress = false).spike_counts
    for make in ((; kw...) -> PoissonDrive(; rate = 1.0, weight = 5.0, kw...), (; kw...) -> InhomogeneousPoisson(1.0; weight = 5.0, kw...))
        for mode in _MODES
            a, b = counts([net(stimuli = make()), net(stimuli = make(; seed = 0))], mode)
            @test a == b && sum(a) > 0
        end
        @test_throws "differ in `stimuli`" counts([net(stimuli = make()), net(stimuli = make(; seed = 1))], :auto)
    end
    @test allequal(counts([net(drive = PoissonDrive(; rate = 1.0, weight = 5.0)), net(drive = PoissonDrive(; rate = 1.0, weight = 5.0, seed = 0))], :auto))
end

@testitem "a temporal statistic has the same values in every mode" setup = [Blockbatch] begin
    record = (r = SpikeRate(), f = Fano(; taus = [5.0]), m = MADev(:V; lags = [1, 3]))
    base = _mk(0.3)
    nets = [base, Dewdrop._respec(base; input = 0.45)]
    run(x; kw...) = solve(x, FixedStep(0.1); record, progress = false, kw...)
    own = run.(nets)
    for mode in _MODES, key in keys(record), b in 1:2
        raw = run(batch(nets); mode).raw
        data = raw isa Vector ? raw[b].record[key].data : raw.record[key].data
        mine = raw isa Vector ? data : mode === :block ? data[raw.subpops[Symbol(:member, b)], axes(data)[2:end]...] : selectdim(data, 2, b:b)
        @test isapprox(mine, own[b].record[key].data; rtol = 1.0e-6, nans = true)
    end
end
