# * Beautiful, hierarchical REPL rendering. Every Dewdrop object renders to reflect the structure it
# actually has: a leaf model (neuron / synapse) as a flat aligned parameter sheet; a composite model
# (MultiModel / Heterogeneous), a network, a builder, or a solution as an indented tree whose nodes
# are the real structural units. Purely host-side presentation: never in a kernel, never in the
# inner loop. Dispatch specificity does the routing: a composite's own `show` is more specific than the
# generic leaf method, so the tree intercepts automatically.
#
# Two forms per type: the rich `show(io, ::MIME"text/plain", x)` (the REPL result) and the compact
# `show(io, x)` (one line: inline, array elements, and how a parent renders a child).

# styling: subtle colour, always gated on `get(io, :color, false)` (plain when piped/logged)
@inline _color(io::IO) = get(io, :color, false)::Bool
function _styled(io::IO, s, kind::Symbol)
    if _color(io)
        kind === :type ? printstyled(io, s; color = :light_black) :
            kind === :field ? printstyled(io, s; color = :cyan) :
            kind === :unit ? printstyled(io, s; color = :light_black) :
            kind === :tree ? printstyled(io, s; color = :light_black) :
            kind === :section ? printstyled(io, s; bold = true) :
            kind === :dim ? printstyled(io, s; color = :light_black) :
            print(io, s)
    else
        print(io, s)
    end
    return nothing
end

# the type head: base name in default weight, the `{T}` parameter suffix dimmed (so `LIF{Float64}`
# reads as `LIF` with a faint type tag). Used for the leaf models + synapses (one float param).
function _typehead(io::IO, x)
    T = typeof(x)
    print(io, nameof(T))
    ps = T.parameters
    isempty(ps) || _styled(io, "{" * join(ps, ", ") * "}", :type)
    return nothing
end

# clean float/number formatting (shortest round-trip; ASCII minus → copy-pasteable).
# a stimulus may hold a whole table, so it shows its name, unless it holds numbers alone
_fmt(x) = applicable(stim_point, typeof(x)) && !(x isa Union{PoissonDrive, WhiteNoise{<:Number}}) ? _stim_label(x) : string(x)

# thousands separators for edge counts etc.
function _commas(n::Integer)
    s = string(abs(n))
    parts = String[]
    while length(s) > 3
        pushfirst!(parts, s[(end - 2):end]); s = s[1:(end - 3)]
    end
    pushfirst!(parts, s)
    return (n < 0 ? "-" : "") * join(parts, ",")
end

# host-resident? (avoid triggering a device reduction at show-time for extrema summaries)
_onhost(::Array) = true
_onhost(::AbstractRange) = true
_onhost(x::SubArray) = _onhost(parent(x))          # a view is host-resident iff its storage is
_onhost(x::Base.ReshapedArray) = _onhost(parent(x))
_onhost(::AbstractArray) = false

# units: the display unit of a field, from the table that the constructor of its model reads (src/Units.jl). A field
# that is not in the table (of an `@neuron` model, for instance) shows a bare number, no invented unit.
_unit_for(units::NamedTuple, f::Symbol) = haskey(units, f) ? _unit_of(units[f]) : nothing
_unit_of(strip) = nothing
for (strip, unit) in (
        to_time => "ms", to_voltage => "mV", to_conductance => "nS", to_current => "pA", to_capacitance => "pF",
        to_resistance => "GΩ", to_rate => "kHz",
    )
    @eval _unit_of(::$(typeof(strip))) = $unit
end

# the aligned `name = value unit` parameter block (shared by neuron + synapse leaves). Each line is
# newline-prefixed so the block appends after a header with no trailing newline.
function _show_params(io::IO, m)
    fns = fieldnames(typeof(m))
    isempty(fns) && return nothing
    dims = _parameter_units(typeof(m))
    namew = maximum(f -> length(string(f)), fns)
    vals = String[_fmt(getfield(m, f)) for f in fns]
    valw = maximum(length, vals)
    for (f, v) in zip(fns, vals)
        print(io, "\n  ")
        _styled(io, rpad(string(f), namew), :field)
        print(io, " = ", lpad(v, valw))
        u = _unit_for(dims, f)
        u === nothing || (print(io, " "); _styled(io, u, :unit))
    end
    return nothing
end

# the compact `Name{T}(f1=v1, f2=v2, …)` parameter list (≤4 fields shown).
function _compact_params(io::IO, m)
    fns = fieldnames(typeof(m))
    print(io, "(")
    k = min(length(fns), 4)
    for i in 1:k
        i > 1 && print(io, ", ")
        print(io, fns[i], "=", _fmt(getfield(m, fns[i])))
    end
    length(fns) > k && print(io, ", …")
    print(io, ")")
    return nothing
end

_oneline(x) = sprint(show, x)     # a child's compact render, colour-free, for embedding in a tree head

# Extra-stimulus rows (from `stimuli =` / `stimulate!`): a `stimuli (k)` parent with one terse child per
# stimulus (its type name, not a full struct dump; a TimedArray/rate matrix would flood the tree). No row
# when the tuple is empty. Shared by the network and builder/spec renderers.
_stim_label(s) = string(nameof(typeof(s)))
function _push_stimuli!(children, stimuli)
    isempty(stimuli) && return children
    push!(children, ("stimuli ($(length(stimuli)))", Any[(_stim_label(s), Any[]) for s in stimuli]))
    return children
end

# render a node's children as a tree. Each child is `(head::String, subchildren::Vector)`; leaves have
# an empty subchildren vector. Newline-prefixed (no trailing newline), nesting via `│ `/`  ` continuation.
function _print_tree(io::IO, children::AbstractVector; prefix::String = "")
    n = length(children)
    for (i, child) in enumerate(children)
        head, subs = child
        last = i == n
        print(io, "\n")
        _styled(io, prefix * (last ? "└─ " : "├─ "), :tree)
        print(io, head)
        isempty(subs) || _print_tree(io, subs; prefix = prefix * (last ? "   " : "│  "))
    end
    return nothing
end

# leaf-parameter expansion for the network / builder / spec tree
# The tree expands each leaf's parameters by default (`:detail => :full`); `IOContext(io, :detail => :compact)`
# gives the one-line-per-node type-level summary. (`:compact` (the Julia inline hint) still yields the
# bare one-liner via the 2-arg `show`.)
@inline _expand(io::IO) = get(io, :detail, :full) !== :compact

# a leaf model's parameters as aligned `name = value unit` tree child rows: shared by population neuron
# models and projection synapses (with their units, `_unit_for`).
function _param_children(m, fns = fieldnames(typeof(m)))
    isempty(fns) && return Any[]
    dims = _parameter_units(typeof(m))
    namew = maximum(f -> length(string(f)), fns)
    return Any[
        let u = _unit_for(dims, f)
            (string(rpad(string(f), namew), " = ", _fmt(getfield(m, f)), u === nothing ? "" : " " * u), Any[])
        end for f in fns
    ]
end

# population sub-tree: a simple neuron model expands to its parameters; a merged model (Heterogeneous /
# multi-type) stays type-level; its parameters are per-neuron, so there is no single sheet to show.
function _pop_param_children(model, r)
    m = _pop_model(model, r)
    return m isa Union{MultiModel, Heterogeneous} ? Any[] : _param_children(m)
end

# === neuron model leaves (LIF / AdaptLIF / AdEx / FNSNeuron / @neuron) ===
function Base.show(io::IO, ::MIME"text/plain", m::AbstractNeuronModel)
    get(io, :compact, false) && return show(io, m)
    _typehead(io, m)
    _show_params(io, m)
    print(io, "\n  ")
    _styled(io, "state: ", :section)
    print(io, join(statevars(typeof(m)), ", "))
    return nothing
end
function Base.show(io::IO, m::AbstractNeuronModel)
    _typehead(io, m)
    _compact_params(io, m)
    return nothing
end

# === synapse model leaves ===
_synkind(::CurrentSynapse) = "CUBA"
_synkind(::ConductanceSynapse) = "COBA"
_synkind(::DualExpSynapse) = "COBA"
_synkind(::FrozenDualExpSynapse) = "COBA (frozen)"
_synkind(::DeltaSynapse) = "delta"
function Base.show(io::IO, ::MIME"text/plain", s::AbstractSynapseModel)
    get(io, :compact, false) && return show(io, s)
    _typehead(io, s)
    print(io, " ")
    _styled(io, "· " * _synkind(s), :dim)
    _show_params(io, s)
    return nothing
end
function Base.show(io::IO, s::AbstractSynapseModel)
    _typehead(io, s)
    isempty(fieldnames(typeof(s))) || _compact_params(io, s)
    return nothing
end

# A PoissonSource (streaming Poisson drive) renders as its driving statistics (rate + #sources over the
# wrapped synapse), not a field dump of the inner synapse + extconn CSR. It inherits the inner synapse's
# kind tag (COBA / CUBA / delta / …).
_synkind(s::PoissonSource) = _synkind(s.synapse)
function Base.show(io::IO, ::MIME"text/plain", s::PoissonSource)
    get(io, :compact, false) && return show(io, s)
    kind = _synkind(s)
    print(io, "PoissonSource ")
    _styled(io, "→ " * string(nameof(typeof(s.synapse))) * (isempty(kind) ? "" : " · " * kind), :dim)
    print(io, "\n  ")
    _styled(io, rpad("rate", 5), :field)
    print(io, " = ", _fmt(s.rate), " ")
    _styled(io, "Hz", :unit)
    print(io, "\n  ")
    _styled(io, rpad("n_ext", 5), :field)
    print(io, " = ", _fmt(npre(s.extconn)))
    return nothing
end
Base.show(io::IO, s::PoissonSource) =
    print(io, "PoissonSource(", _fmt(s.rate), " Hz → ", nameof(typeof(s.synapse)), ")")

_synkind(s::SynapticInput) = _synkind(s.synapse)
function Base.show(io::IO, ::MIME"text/plain", s::SynapticInput)
    get(io, :compact, false) && return show(io, s)
    print(io, "SynapticInput ")
    _styled(io, "→ " * string(nameof(typeof(s.synapse))) * " · " * _synkind(s), :dim)
    for (name, value) in (("stimulus", _fmt(s.stimulus)), ("targets", string(s.targets)))
        print(io, "\n  ")
        _styled(io, rpad(name, 8), :field)
        print(io, " = ", value)
    end
    return nothing
end
Base.show(io::IO, s::SynapticInput) =
    print(io, "SynapticInput(", _fmt(s.stimulus), " → ", nameof(typeof(s.synapse)), ", ", s.targets, ")")

# === MultiModel: one tree row per group (range + group model) ===
_total_N(mm::MultiModel) = isempty(mm.ranges) ? 0 : last(last(mm.ranges))
function Base.show(io::IO, ::MIME"text/plain", mm::MultiModel)
    get(io, :compact, false) && return show(io, mm)
    print(io, "MultiModel")
    _styled(io, "{$(float_type(mm))}", :type)
    print(io, " · ", length(mm.models), " groups · N=", _total_N(mm))
    rngs = String["[$(first(r)):$(last(r))]" for r in mm.ranges]
    rw = maximum(length, rngs; init = 0)
    children = Any[(string(rpad(rngs[g], rw), "  ", typeof(mm.models[g])), Any[]) for g in eachindex(mm.models)]
    _print_tree(io, children)
    return nothing
end
Base.show(io::IO, mm::MultiModel) = print(io, "MultiModel(", length(mm.models), " groups, N=", _total_N(mm), ")")

# === Heterogeneous: base model + per-neuron override summaries (never dumps the arrays) ===
function _override_summary(kstr::AbstractString, v::AbstractVector)
    head = string(kstr, "  ", length(v), "-element Vector{", eltype(v), "}")
    if _onhost(v) && !isempty(v)
        lo, hi = extrema(v)
        head *= " ⟨$(_fmt(lo)) … $(_fmt(hi))⟩"
    end
    return head
end
function Base.show(io::IO, ::MIME"text/plain", h::Heterogeneous)
    get(io, :compact, false) && return show(io, h)
    print(io, "Heterogeneous")
    _styled(io, "{$(typeof(h.base))}", :type)
    print(io, " · ")
    _styled(io, "per-neuron", :dim)
    kw = maximum(k -> length(string(k)), keys(h.params); init = 0)
    overrides = Any[(_override_summary(rpad(string(k), kw), v), Any[]) for (k, v) in pairs(h.params)]
    children = Any[("base  " * _oneline(h.base), Any[]), ("overrides", overrides)]
    _print_tree(io, children)
    return nothing
end
Base.show(io::IO, h::Heterogeneous) =
    print(io, "Heterogeneous(", nameof(typeof(h.base)), ", ", length(h.params), " per-neuron)")

# === connectivity ===
function _conn_summary(io::IO, c::SparseCSR)
    print(io, "SparseCSR · ", npre(c), "→", npost(c), " · ", _commas(nedges(c)), " edges")
    if _onhost(c.weight) && _onhost(c.delay) && nedges(c) > 0
        w = extrema(c.weight)
        d = extrema(c.delay)
        unit = eltype(c.delay) <: Integer ? " steps" : " ms"   # resolved (steps) vs unresolved (ms)
        print(io, " · w∈[", _fmt(w[1]), ",", _fmt(w[2]), "] · delay∈[", _fmt(d[1]), ",", _fmt(d[2]), "]", unit)
    end
    return nothing
end
Base.show(io::IO, ::MIME"text/plain", c::SparseCSR) = _conn_summary(io, c)
Base.show(io::IO, c::SparseCSR) = print(io, "SparseCSR(", npre(c), "→", npost(c), ", ", _commas(nedges(c)), " edges)")

# === projection (bare: endpoints unknown → synapse + conn only; the network supplies labels) ===
function Base.show(io::IO, ::MIME"text/plain", p::Projection)
    get(io, :compact, false) && return show(io, p)
    print(io, "Projection")
    children = Any[("synapse  " * _oneline(p.synapse), Any[]), ("conn     " * _oneline(p.conn), Any[])]
    p.plasticity === nothing || push!(children, ("plasticity  " * string(nameof(typeof(p.plasticity))), Any[]))
    _print_tree(io, children)
    return nothing
end
_edge_label(c::SparseCSR) = string(_commas(nedges(c)), " edges")
_edge_label(::AbstractConnectivity) = "calculated"
Base.show(io::IO, c::_Drawn) = print(io, "Calculated(", npre(c), "→", npost(c), ")")
Base.show(io::IO, p::Projection) = print(io, "Projection(", nameof(typeof(p.synapse)), ", ", _edge_label(_wiring(p)), ")")

_synkind(::AbstractSynapseModel) = ""    # fallback for custom synapses (no COBA/CUBA/delta tag)

# === PoissonDrive (a leaf node of the network tree) ===
Base.show(io::IO, d::PoissonDrive) = print(io, "PoissonDrive(rate=", _fmt(d.rate), ", weight=", _fmt(d.weight), ")")

# === DewdropNetwork: the full problem tree (populations + projections + drive + noise) ===
# the per-population model: a bare model is shared by every population; a MultiModel resolves the
# group whose range covers `r`; a Heterogeneous shows its base model.
_pop_model(model, r) = model
function _pop_model(model::MultiModel, r)
    k = findfirst(==(r), model.ranges)              # an empty range also lies within its neighbor
    k === nothing && (k = findfirst(rg -> first(rg) ≤ first(r) && last(r) ≤ last(rg), model.ranges))
    return k === nothing ? model : model.models[k]
end
_pop_model_str(model, r) = string(typeof(_pop_model(model, r)))
_pop_model_str(model::Heterogeneous, r) = string(typeof(model.base))

# a projection's `src → dst` label: exact from the builder's `projlabels`, else recovered by matching
# the connectivity's source/target index ranges back to the subpop registry.
function _recover_name(subpops, idxarr)
    (_onhost(idxarr) && !isempty(idxarr)) || return "?"
    lo, hi = extrema(idxarr)
    for (name, r) in pairs(subpops)
        name === :all && continue
        (first(r) ≤ lo && hi ≤ last(r)) && return string(name)
    end
    return "[$lo:$hi]"
end
_endpoints(c::SparseCSR) = (c.src, c.post)
_endpoints(c::_Drawn) = (c.sources, c.draw.targets)
_endpoints(c::_BoundedRows) = (c.sources, c.targets)
_endpoints(c::AbstractConnectivity) = (1:npre(c), 1:npost(c))
function _proj_label(net::DewdropNetwork, i::Int)
    if net.projlabels !== nothing
        pr = net.projlabels[i]
        return string(pr.first, " → ", pr.second)
    end
    src, dst = _endpoints(net.projections[i].conn)
    return string(_recover_name(net.subpops, src), " → ", _recover_name(net.subpops, dst))
end
function _proj_head(net::DewdropNetwork, i::Int)
    p = net.projections[i]
    kind = _synkind(p.synapse)
    tag = isempty(kind) ? "" : " · " * kind
    return string(_proj_label(net, i), "  ", nameof(typeof(p.synapse)), tag, "  ", _edge_label(_wiring(p)))
end
# The projection holds the rule, also for a source that was made with one.
function _proj_children(p)
    rows = _param_children(p.synapse, filter(!=(:plasticity), fieldnames(typeof(p.synapse))))
    return p.plasticity === nothing ? rows : push!(rows, ("plasticity  " * string(nameof(typeof(p.plasticity))), Any[]))
end
_npops(subpops) = count(!=(:all), keys(subpops))

# Population rows shared by the network/solution show methods: the (name, range) pairs (excluding the
# implicit :all), the name-column width, the formatted range strings, and the range-column width.
function _pop_rows(subpops)
    pops = [(string(name), r) for (name, r) in pairs(subpops) if name !== :all]
    nw = maximum(p -> length(p[1]), pops; init = 0)
    rngs = String["[$(first(r)):$(last(r))]" for (_, r) in pops]
    rw = maximum(length, rngs; init = 0)
    return pops, nw, rngs, rw
end

function Base.show(io::IO, ::MIME"text/plain", net::DewdropNetwork)
    get(io, :compact, false) && return show(io, net)
    print(
        io, "DewdropNetwork · N=", net.n, " · t∈[", _fmt(net.tspan[1]), ",", _fmt(net.tspan[2]), "] ms · ",
        nameof(typeof(net.arch))
    )
    children = Any[]
    pops, nw, rngs, rw = _pop_rows(net.subpops)
    full = _expand(io)
    popkids = Any[
        (
            string(rpad(pops[i][1], nw), "  ", rpad(rngs[i], rw), "  ", _pop_model_str(net.model, pops[i][2])),
            full ? _pop_param_children(net.model, pops[i][2]) : Any[],
        ) for i in eachindex(pops)
    ]
    isempty(popkids) || push!(children, ("populations ($(length(popkids)))", popkids))
    if !isempty(net.projections)
        projkids = Any[
            (_proj_head(net, i), full ? _proj_children(net.projections[i]) : Any[])
                for i in eachindex(net.projections)
        ]
        push!(children, ("projections ($(length(projkids)))", projkids))
    end
    net.drive === nothing || push!(children, ("drive  " * _oneline(net.drive), Any[]))
    net.noise === nothing || push!(children, ("noise  " * _fmt(net.noise), Any[]))
    _push_stimuli!(children, net.stimuli)
    _print_tree(io, children)
    return nothing
end
Base.show(io::IO, net::DewdropNetwork) =
    print(io, "DewdropNetwork(N=", net.n, ", ", _npops(net.subpops), " pops, ", length(net.projections), " projs)")

# === NetworkBuilder: the exact, unbuilt named hierarchy ===
# Show the edge count with the synapse parameters, without printing the kernel.
function _proj_param_children(s::_ProjSpec)
    rows = _param_children(s.synapse)
    s isa _ConnSpec && s.rule isa DistanceFixedCount && push!(rows, (string("count = ", _fmt(s.rule.count)), Any[]))
    return rows
end
_rule_label(r::FixedProbability) = "p=$(_fmt(r.p))"
_rule_label(r::Calculated) = "calculated $(_rule_label(r.rule))"
_rule_label(r::FixedIndegree) = "indegree=$(_fmt(r.k))"
_rule_label(r) = string(nameof(typeof(r)))
function _builder_proj_head(s::_ProjSpec)
    head = string(_source_name(s), " → ", s.dst, "  ", nameof(typeof(s.synapse)))
    s isa _InputSpec && return head
    kw = s.kw
    parts = [_rule_label(s.rule)]
    (haskey(kw, :weight) && kw.weight isa Number) && push!(parts, "w=$(_fmt(kw.weight))")
    (haskey(kw, :delay) && kw.delay isa Number) && push!(parts, "delay=$(_fmt(kw.delay))")
    return head * "  " * join(parts, " ")
end
# shared builder/spec tree render (NetworkBuilder + the structured FrozenBuilder spec carry the same fields).
function _show_builder(io::IO, arch, tspan, names, models, sizes, projspecs, drive; head::String, tag::String, stimuli = ())
    print(io, head, " · ", nameof(typeof(arch)), " · t∈[", _fmt(tspan[1]), ",", _fmt(tspan[2]), "] ms · ")
    _styled(io, tag, :dim)
    full = _expand(io)
    children = Any[]
    popkids = Any[
        (
            string(names[i], "  ", sizes[i], "  ", full ? nameof(typeof(models[i])) : typeof(models[i])),
            full ? _param_children(models[i]) : Any[],
        ) for i in eachindex(names)
    ]
    isempty(popkids) || push!(children, ("populations ($(length(popkids)))", popkids))
    projkids = Any[(_builder_proj_head(s), full ? _proj_param_children(s) : Any[]) for s in projspecs]
    isempty(projkids) || push!(children, ("projections ($(length(projkids)))", projkids))
    drive === nothing || push!(children, ("drive  " * _oneline(drive), Any[]))
    _push_stimuli!(children, stimuli)
    _print_tree(io, children)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", nb::NetworkBuilder)
    get(io, :compact, false) && return show(io, nb)
    _show_builder(
        io, nb.arch, nb.tspan, nb.names, nb.models, nb.sizes, nb.projspecs, nb.drive;
        head = "NetworkBuilder", tag = "(unbuilt)", stimuli = nb.stimuli
    )
    return nothing
end
Base.show(io::IO, nb::NetworkBuilder) =
    print(io, "NetworkBuilder(", length(nb.names), " pops, ", length(nb.projspecs), " projs, unbuilt)")

# === deferred network specs (NetworkSpec.jl) ===
# structured (frozen builder): the same populations/projection-recipe tree, marked unmaterialised.
function Base.show(io::IO, ::MIME"text/plain", spec::FrozenBuilder)
    get(io, :compact, false) && return show(io, spec)
    _show_builder(
        io, spec.arch, spec.tspan, spec.names, spec.models, spec.sizes, spec.projspecs, spec.drive;
        head = "NetworkSpec", tag = "(spec, unmaterialised)", stimuli = spec.stimuli
    )
    return nothing
end
Base.show(io::IO, spec::FrozenBuilder) =
    print(io, "NetworkSpec(", length(spec.names), " pops, ", length(spec.projspecs), " projs, unmaterialised)")

# thunk (deferred constructor): the constructor label + captured params (compact, like a leaf).
function Base.show(io::IO, ::MIME"text/plain", spec::DeferredNetwork)
    get(io, :compact, false) && return show(io, spec)
    print(io, "NetworkSpec")
    _styled(io, "(:$(spec.label))", :type)
    print(io, " · ")
    _styled(io, "deferred", :dim)
    fns = keys(spec.kw)
    isempty(fns) && return nothing
    namew = maximum(f -> length(string(f)), fns)
    for f in fns
        print(io, "\n  ")
        _styled(io, rpad(string(f), namew), :field)
        print(io, " = ", _fmt(getfield(spec.kw, f)))
    end
    return nothing
end
function Base.show(io::IO, spec::DeferredNetwork)
    print(io, "NetworkSpec(:", spec.label)
    isempty(spec.kw) || print(io, ", ", length(spec.kw), " params")
    print(io, ", deferred)")
    return nothing
end

# === solutions ===
# mean firing rate (Hz) over a set of per-unit spike counts and a duration in ms (canonical time).
# An empty selection has no rate: report 0 rather than letting 0/0 print `NaN Hz` in the banner.
_rate_hz(counts, n, dur) = n == 0 ? 0.0 : (sum(counts) / n) / to_time(dur) * 1000

# Host-only, like the connectome and index summaries above: device-resident counts would make `show`
# launch a reduction per subpopulation and block the REPL on a run that is otherwise pipelined.
function _sol_rate_line(sol::DewdropSolution, dur)
    _onhost(sol.spike_count) || return "? (device-resident; `collect` the solution to summarise)"
    parts = String[]
    for (name, r) in pairs(sol.subpops)
        name === :all && continue
        push!(parts, string(name, " ", round(_rate_hz(@view(sol.spike_count[r]), length(r), dur); digits = 1), " Hz"))
    end
    overall = round(_rate_hz(sol.spike_count, length(sol.spike_count), dur); digits = 1)
    return isempty(parts) ? string("mean ", overall, " Hz") : string(join(parts, " · "), "  (mean ", overall, " Hz)")
end
_monitor_name(r::Record) = nameof(typeof(r.monitor))
_record_list(record) = join([string(k, " (", lowercase(string(_monitor_name(r))), ")") for (k, r) in pairs(record)], ", ")
function Base.summary(io::IO, r::Record)
    print(io, Base.dims2string(size(r)), " Record{", _monitor_name(r), "} of ", eltype(r))
    return r.times === nothing || print(io, ", at ", r.times, r.times isa AbstractRange{<:Real} ? " ms" : "")
end
function Base.show(io::IO, ::MIME"text/plain", sol::DewdropSolution)
    get(io, :compact, false) && return show(io, sol)
    dur = sol.nsteps * sol.dt
    print(
        io, "DewdropSolution · N=", length(sol.spike_count), " · ", sol.nsteps, " steps × dt=", _fmt(to_time(sol.dt)),
        " ms = ", _fmt(to_time(dur)), " ms"
    )
    children = Any[]
    pops, nw, rngs, rw = _pop_rows(sol.subpops)
    popkids = Any[(string(rpad(pops[i][1], nw), "  ", rpad(rngs[i], rw)), Any[]) for i in eachindex(pops)]
    isempty(popkids) || push!(children, ("populations ($(length(popkids)))", popkids))
    isempty(sol.record) ||
        push!(children, ("recorded  " * _record_list(sol.record), Any[]))
    push!(children, ("firing rate  " * _sol_rate_line(sol, dur), Any[]))
    _print_tree(io, children)
    return nothing
end
Base.show(io::IO, sol::DewdropSolution) =
    print(io, "DewdropSolution(N=", length(sol.spike_count), ", ", _fmt(to_time(duration(sol))), " ms)")

function Base.show(io::IO, ::MIME"text/plain", ss::SubSolution)
    get(io, :compact, false) && return show(io, ss)
    print(io, "SubSolution · ", ss.name, " [", first(ss.range), ":", last(ss.range), "] · ", length(ss.range), " neurons")
    print(io, "\n  ")
    _styled(io, "firing rate: ", :section)
    # host-only, as in `_sol_rate_line`: a device-resident count would launch a reduction here
    print(
        io, if _onhost(ss.spike_count)
            string(round(_rate_hz(ss.spike_count, length(ss.range), duration(ss.parent)); digits = 1), " Hz")
        else
            "? (device-resident; `collect` the solution to summarise)"
        end
    )
    isempty(ss.record) || (print(io, "\n  "); _styled(io, "recorded: ", :section); print(io, _record_list(ss.record)))
    return nothing
end
Base.show(io::IO, ss::SubSolution) = print(io, "SubSolution(", ss.name, ", ", length(ss.range), " neurons)")

function Base.show(io::IO, ::MIME"text/plain", bsol::BatchedSolution)
    get(io, :compact, false) && return show(io, bsol)
    N = size(bsol.spike_count, 1)
    dur = bsol.nsteps * bsol.dt
    print(io, "BatchedSolution · N=", N, " × B=", bsol.batch, " · ", bsol.nsteps, " steps × dt=", _fmt(to_time(bsol.dt)), " ms")
    print(io, "\n  ")
    _styled(io, "firing rate: ", :section)
    print(
        io, if _onhost(bsol.spike_count)
            string(
                round(_rate_hz(bsol.spike_count, length(bsol.spike_count), dur); digits = 1),
                " Hz  (mean over ", bsol.batch, " instances)"
            )
        else
            "? (device-resident; `collect` the solution to summarise)"
        end
    )
    isempty(bsol.record) || (
        print(io, "\n  "); _styled(io, "recorded: ", :section);
        print(io, _record_list(bsol.record))
    )
    return nothing
end
Base.show(io::IO, bsol::BatchedSolution) = print(io, "BatchedSolution(N=", size(bsol.spike_count, 1), ", B=", bsol.batch, ")")

# === delay wrapper (so `steps(5)` round-trips rather than printing `Dewdrop.Steps(5)`) ===
Base.show(io::IO, s::Steps) = print(io, "steps(", s.n, ")")

# === BatchedModel (per-member params; Heterogeneous on the batch axis) ===
_batched_B(bm::BatchedModel) = isempty(bm.params) ? 0 : length(first(bm.params))
function Base.show(io::IO, ::MIME"text/plain", bm::BatchedModel)
    get(io, :compact, false) && return show(io, bm)
    print(io, "BatchedModel")
    _styled(io, "{$(typeof(bm.base))}", :type)
    print(io, " · ")
    _styled(io, "per-member (B=$(_batched_B(bm)))", :dim)
    kw = maximum(k -> length(string(k)), keys(bm.params); init = 0)
    overrides = Any[(_override_summary(rpad(string(k), kw), v), Any[]) for (k, v) in pairs(bm.params)]
    children = Any[("base  " * _oneline(bm.base), Any[]), ("per-member", overrides)]
    _print_tree(io, children)
    return nothing
end
Base.show(io::IO, bm::BatchedModel) =
    print(io, "BatchedModel(", nameof(typeof(bm.base)), ", ", length(bm.params), " params ×", _batched_B(bm), ")")

# === NetworkBatch ===
function Base.show(io::IO, ::MIME"text/plain", b::NetworkBatch)
    get(io, :compact, false) && return show(io, b)
    B = length(b.members)
    print(io, "NetworkBatch · ", B, " member", B == 1 ? "" : "s")
    isempty(b.members) && return nothing
    print(io, "\n  ")
    _styled(io, "first: ", :section)
    show(IOContext(io, :compact => true), first(b.members))
    return nothing
end
Base.show(io::IO, b::NetworkBatch) = print(io, "NetworkBatch(", length(b.members), " members)")

# === BatchSolution ===
_member_rate(bs::BatchSolution, b::Integer) =
    (sc = bs.spike_counts[b]; isempty(sc) ? 0.0 : sum(sc) / length(sc) / to_time(bs.duration) * 1000)   # mean Hz
function Base.show(io::IO, ::MIME"text/plain", bs::BatchSolution)
    get(io, :compact, false) && return show(io, bs)
    B = length(bs.spike_counts)
    print(io, "BatchSolution · ", B, " member", B == 1 ? "" : "s", " · mode ")
    _styled(io, ":$(bs.mode)", :type)
    print(io, " · ", _fmt(to_time(bs.duration)), " ms")
    print(io, "\n  ")
    _styled(io, "firing rate: ", :section)
    if B > 0 && !_onhost(bs.spike_counts[1])
        print(io, "? (device-resident; `collect` the solution to summarise)")   # else: one reduction per member
        return nothing
    end
    k = min(B, 6)
    print(io, join([string("m", b, " ", round(_member_rate(bs, b); digits = 1), " Hz") for b in 1:k], " · "))
    B > k && print(io, " · … (", B, " total)")
    return nothing
end
Base.show(io::IO, bs::BatchSolution) = print(io, "BatchSolution(", length(bs.spike_counts), " members, :", bs.mode, ")")
