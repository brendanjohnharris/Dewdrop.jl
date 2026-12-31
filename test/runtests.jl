using Dewdrop

Dewdrop.set_advice!(false)   # the default, restated: test/advisor.jl enables it and restores this

include("run.jl")
runtests(ARGS...; verbose = true)      # `Pkg.test("Dewdrop"; test_args = ["fast"])` runs the fast items alone
