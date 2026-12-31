using TestItemRunner
import Dewdrop

"""
    runtests(which...; verbose = false, failfast = false)

Run the test items of the package. `"fast"` keeps the items with the tag `:fast`, and any other word names a file:

    runtests()                      # everything
    runtests("fast")                # the fast items
    runtests("stats", "batch")      # test/stats.jl and test/batch.jl
    runtests("fast", "batch")       # the fast items of test/batch.jl

`Pkg.test("Dewdrop"; test_args = ["fast"])` does the same in a new process. In a session, load this file once.
"""
function runtests(which::AbstractString...; kw...)
    fast, files = "fast" in which, filter(!=("fast"), which)
    found = first.(splitext.(readdir(@__DIR__)))
    all(in(found), files) || throw(ArgumentError("no test file is named $(join(setdiff(files, found), ", "))"))
    chosen(item) = (!fast || :fast in item.tags) && (isempty(files) || first(splitext(basename(item.filename))) in files)
    return TestItemRunner.run_tests(pkgdir(Dewdrop); filter = chosen, kw...)
end
