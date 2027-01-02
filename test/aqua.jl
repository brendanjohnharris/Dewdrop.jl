# Package-quality checks (Aqua), in their OWN file with a clean `using`, not nested
# in the GPU-readiness testset (which loads JLArrays/GPUArrays and toggles allowscalar,
# needlessly widening the method tables the ambiguity subprocess sees).
@testitem "Aqua quality" begin
    using Aqua

    Aqua.test_all(
        Dewdrop;
        # persistent_tasks precompiles a wrapper package in a subprocess; the 5 s default
        # is the most common spurious failure on loaded/shared CI, so give it headroom.
        persistent_tasks = (tmax = 20,),
        undocumented_names = true,                         # off by default
        # All other checks with defaults (ambiguities, unbound_args, undefined_exports,
        # project_extras, stale_deps, deps_compat with check_weakdeps, piracies).
        #
        # FUTURE NOTE: when ext/ weakdeps are added (CUDA, KernelAbstractions, DimensionalData,
        # Makie, ...), deps_compat(check_weakdeps=true) REQUIRES a [compat] entry for each:
        # add the bound in the same commit as the weakdep or this check fails.
    )
end

@testitem "documentation reaches its names" tags = [:fast] begin
    # A comment between a docstring and its function leaves the text as a string that Julia drops.
    dropped(ex) = ex isa String || ex isa Expr && ex.head in (:toplevel, :module, :block) && any(dropped, ex.args)
    sources(dir) = filter(endswith(".jl"), readdir(joinpath(pkgdir(Dewdrop), dir); join = true))
    @test dropped(Meta.parseall("\"text\"\n# comment\nf() = 1")) && !dropped(Meta.parseall("\"text\"\nf() = 1"))
    @test filter(file -> dropped(Meta.parseall(read(file, String))), [sources("src"); sources("ext")]) == []

    # The guides send users to names of Dewdrop, which are then public.
    guides = joinpath(pkgdir(Dewdrop), "docs", "src", "guide")
    text = join(read.(readdir(guides; join = true), String))
    linked = [Symbol(m[1]) for m in eachmatch(r"\[`([A-Za-z]\w*!?)`\]\(@ref\)", text)]
    written = [Symbol(m[1]) for m in eachmatch(r"\bDewdrop\.([A-Za-z]\w*!?)", text)]
    names = filter(n -> isdefined(Dewdrop, n), unique([linked; written]))
    @test length(names) > 50
    @test filter(n -> !Base.ispublic(Dewdrop, n), names) == []

    # Each public name is on a page. The docs build only warns about one that is not.
    pages = [joinpath(dir, f) for (dir, _, files) in walkdir(dirname(guides)) for f in files if endswith(f, ".md")]
    blocks = [m[1] for page in pages for m in eachmatch(r"```@docs[^\n]*\n(.*?)```"s, read(page, String))]
    shown = [Symbol(replace(first(split(line, '(')), "Dewdrop." => "")) for block in blocks for line in split(block, r"\r?\n")]    # Windows ends a line with \r\n
    @test setdiff(Base.names(Dewdrop), shown) == []
end
