# The within-step phase order is an explicit, inspectable,
# pinned object, not implicit control flow. For coupled conductance/adaptation models
# the order changes spike timing, so the default order is regression-pinned here and
# its *semantics* are validated against analytic results elsewhere.
@testitem "within-step schedule" tags = [:fast] begin
    s = Dewdrop.default_schedule()

    # canonical within-step order is explicit and pinned (regression guard)
    @test Dewdrop.phases(s) == (:deliver, :integrate, :threshold, :reset, :propagate, :record)
    @test length(s) == 6

    # schedules are explicit and inspectable, constructible in any order
    s2 = Dewdrop.Schedule(:integrate, :threshold)
    @test Dewdrop.phases(s2) == (:integrate, :threshold)
    @test s2 != s

    # ordering is meaningful: reordering yields a distinct schedule
    @test Dewdrop.Schedule(:a, :b) != Dewdrop.Schedule(:b, :a)
    @test Dewdrop.Schedule(:a, :b) == Dewdrop.Schedule(:a, :b)
end

@testitem "a network refuses a schedule that records nothing" tags = [:fast] begin
    lif = LIF(; τ = 20.0, EL = -65.0, Vθ = -50.0, Vr = -65.0, R = 1.0, tref = 2.0)
    net(phases...) = DewdropNetwork(lif, 1; input = 20.0, tspan = (0.0, 100.0), schedule = Schedule(phases...))
    count(net) = only(solve(net, FixedStep(0.1); progress = false).spike_count)
    default = Dewdrop.phases(Dewdrop.default_schedule())
    @test count(net(default...)) > 0
    @test count(net(:integrate, :threshold, :reset, :record)) == count(net(default...))    # nothing to deliver
    @test_throws "`:record`" net(:deliver, :integrate, :threshold, :reset, :propagate)
end
