# Compiles the usual calls with the package, which shortens the first run of a session.
using PrecompileTools: @compile_workload

@compile_workload begin
    m = LIF(; τ = 20.0, EL = -70.0, Vθ = -50.0, Vr = -60.0, R = 1.0, tref = 2.0)
    solve(DewdropNetwork(m, 4; input = 30.0, tspan = (0.0, 5.0)), FixedStep(0.1); progress = false)
    nb = network(m, 8, 2; tspan = (0.0, 5.0))
    project!(nb, :E => :I, ConductanceSynapse(; τ = 5.0, Erev = 0.0); p = 0.5, weight = 0.1, delay = 1.5, seed = 1)
    project!(nb, :I => :E, ConductanceSynapse(; τ = 10.0, Erev = -80.0); p = 0.5, weight = 0.4, delay = 1.5, seed = 2)
    project!(nb, :E => :E, ConductanceSynapse(; τ = 5.0, Erev = 0.0); p = 0.5, weight = 0.1, delay = 1.5, seed = 3)
    sol = solve(build(nb), FixedStep(0.1); record = (V = Trace(:V), spikes = Spikes()), progress = false)
    raster(sol)
end
