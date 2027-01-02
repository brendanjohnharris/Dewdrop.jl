# Changelog

All notable changes to Dewdrop.jl are documented here.

## [Unreleased]

### Added

- `Calculated(FixedProbability(p))` and `Calculated(DistanceKernel(f))` draw the targets of a neuron again each time it
  spikes, on the CPU or a GPU, and store no connections. The spikes are the same. On an L40S, one million neurons with a
  billion connections take 0.2 GB instead of 16.2 GB, and a step 98 µs instead of 66 µs. Ten billion connections take
  0.2 GB and 390 µs (#52).
- `project!` takes a connectivity of your own: a subtype of `Dewdrop.AbstractConnectivity` with methods of `npre`, `npost`,
  and `for_each_post` (#52).
- A record, such as `sol.record.V`, is an array that knows its `times` and `neurons`, so `mean(sol.record.V; dims = 2)`
  works. `.data` is still the plain array. The analysis functions, the plots, `Timeseries`, and `spiketrain` take a
  record, and `efficiency` takes the time step from it (#80).
- `sol[:E]` holds the records of its neurons, and those functions take it, so `mua(sol[:E])` is `mua(sol; of = :E)`. If
  a monitor recorded some of the neurons, both use those of them that are in `:E`; most functions refused `of` there (#80).
- `step!(integ, duration)` advances an integrator by a duration in ms, or by `steps(n)`, and `for _ in integ` takes the
  steps that remain in the run.
- The first run of a session compiles less: a network with a projection and two monitors takes 0.7 s instead of 4.8 s.
- Documented names that the guides use without an export are `public`, such as `Dewdrop.duration` and the methods of a
  neuron model. `membrane_step` has a docstring.
- Every input with a dimension takes `Unitful` quantities. New are parameters per neuron (`Heterogeneous`) and per member
  of a batch, models from `@neuron` and their defaults, starting voltages (`v0`), the edges of a `SparseCSR`, the
  amplitudes and limits of `STDP`, `WhiteNoise`, all time-varying stimuli and the values of their functions, the `rate`
  of a `PoissonSource`, positions, kernels, `correlate_weights`, and the arguments of the analysis functions (#67).
- A function of time that types its argument, as in `f(t::Unitful.Time)` or `f(i, t::Unitful.Time)`, gets a time with a
  unit, and a kernel `f(d::Unitful.Length)` gets a distance with a unit (#67).
- `with_units(sol)` attaches `Unitful` units to the results of a run. `firing_rate`, `raster`, and the other functions
  that read a solution then return quantities (#67).
- `fixed_indegree` gives every target exactly `k` inputs, as does `project!(…; indegree = k)` in place of `p`. Each
  source connects to a target at most once, unless `replace = true` (#65).
- `weight` and `delay` take functions of both neurons, `f(pre, post)`, or of their distance, `by_distance(f)`.
  Each connection gets one call, including repeats. Callable objects work in both forms and in `f(pre)` (#30).
  The virtual sources of `drive!` have no positions, so `by_distance` is refused there.
- `project!` takes a fourth argument, either a prebuilt connectome or a connection rule (`FixedProbability`,
  `FixedIndegree`, `DistanceKernel`, or `DistanceFixedCount`). The keywords remain as short forms. `drive!` takes
  rules that need no positions, so each target can receive a fixed number of external inputs. Define
  `Dewdrop.connectome` for a new rule (#70).
- `PoissonSource`, `SpikeSourceArray`, and `drive!` accept `plasticity = STDP(…)` or `plasticity = STD(…)`
  on the connections from virtual sources. To replay spikes with `drive!`, pass a Boolean matrix
  `spikes` with one row per source and one column per step in place of `rate` and `n_ext` (#59).
- `Differentiable()` trains networks with a `Heterogeneous` or `MultiModel` model, and `FNSNeuron`: each neuron or
  group can have its own trained parameters (#24).
- `MultiModel((exc, inh), (800, 200))` takes tuples as well as vectors, so that Julia can infer its type.
- Custom neurons can advance any number of state variables in `Dewdrop.step_state` and change them at a spike
  in `Dewdrop.spike_state`. The corresponding lines in `@neuron` are `@step` and `@jump`. Define
  `Dewdrop.state_unit` for the type of the model to give the variables units in `with_units` (#28).
- `Dewdrop.rebuild(model, fields)` lets a model with a derived or rescaled field accept per-neuron
  and per-member parameters. The same method serves synapse parameters and learning rules.
- `solve(net; batch = B)` runs a network with a `MultiModel`, launching each group once for all members, and
  `mode = :shared` of a `batch(…)` takes members with equal ones. Both were refused.
- `FunctionalCurrent`, `FunctionalKick`, `FunctionalConductance`, and the rate of an `InhomogeneousPoisson` also take
  a function `f(i, t, b)` of the member `b` of a batch (1 in a single run).
- `WhiteNoise(σ)` takes a vector of strengths or a function `σ(t)`, `σ(i, t)`, or `σ(i, t, b)`.
  `drive!` and `stimulate!` can target a population with `WhiteNoise` or `PoissonDrive`, as in
  `drive!(nb, :E, WhiteNoise(0.67))`. Strengths count from 1 in the population (#58).
- `SynapticInput(synapse, stimulus, targets)` delivers `PoissonDrive`, `InhomogeneousPoisson`, or any other voltage
  kick through a synapse model, drawn anew for every neuron and every member of a batch. In a builder:
  `drive!(nb, target, synapse, stimulus)`, where a Poisson stimulus without a `seed` gets a seed of its own, so that
  inputs are independent unless they are given the same seed.
- A `SynapticInput`, `PoissonSource`, or `SpikeSourceArray` is a `projection` of a `DewdropNetwork` by itself, without
  an empty connectome around it.
- The function of a stimulus may capture arrays on the GPU; they are copied to the device.
- `scatter = :auto` counts the members of a batch, so that a GPU batch takes the compacted scatter once that is
  faster: with 2e6 edges and 16 members on an L40S, a step takes 28 µs instead of 106 µs. The results are the same.
- `solve` of a `batch(…)` takes `streams` in every mode; `streams = zeros(Int, B)` gives all members the same
  draws.
- Any integer is accepted as a seed in `project!`, the connectome builders, `random_positions`,
  `correlate_weights`, and `v0_seed`, which took unsigned integers only. Unsigned seeds give the same streams as
  before.
- Synaptic delays may be `Unitful` times in `project!`, `drive!`, and the connectome builders.
- `stimuli =` takes a lone `WhiteNoise` or `PoissonDrive`, without a tuple around it, and `init` accepts
  `advise`, which has no effect there.
- The guide states how synaptic variables are held during a step, and how the response differs from Brian2 and
  from the exact solution. It describes `bin`, defines the windows of `Fano`, and says when `Serial` and `Fused`
  agree to the last bit.
- Docstrings for `traceplot!`, `phaseplane!` and `positionplot!`, and guide sections on `STD`,
  `ConstantCurrent` and `FunctionalConductance`.
- An example page on the Ising model, from a neuron model of your own to calculated connections and a GPU kernel of its
  own, checked against the exact solution (#106).
- `Dewdrop.draw_uniform` and `Dewdrop.draw_normal` are public, for random values in a function of `FunctionalCurrent` and
  its like. The same seed, step, and neuron always give the same draw.
- Docstrings for `AbstractStimulus`, `stim_point`, and `connectivity!`, and a guide section on networks that do not fit in
  the memory of a GPU.
- The Zenodo DOI in the README.

### Fixed

- A network with more than 32 projections, stimuli, or monitors, or a model with 30 or more further variables, or 32 or
  more parameters that vary between neurons or members, no longer allocates in each step. With 40 projections a step took hundreds of times longer than with 32, and on a GPU it stopped
  with an error (#103).
- A neuron model whose `Dewdrop.step_state` returns other variables than its own is refused, with the names it should
  return.
- `DewdropNetwork` refuses a model with additional state variables and no step for them. These variables
  could stay at their initial values throughout the run. List `V` and `refrac` once each, use distinct names
  and leave `itot` and `gtot` for the total inputs recorded by `Trace`. `@neuron` checks at expansion (#28).
  A model that copied the internal `_step_w`, `_step_V` and `spike_increment` of a built-in one needs
  `Dewdrop.step_state` and `Dewdrop.spike_state` instead.
- The voltage of a custom model is rounded to the number type of the network before the threshold is tested, on every
  backend. With a literal such as `0.04` in a `Float32` model, `Fused` and `Serial` could give different spikes (#28).
- `@neuron` refuses a line that it does not know, such as `@rest`. It left the line out without an error (#28).
- The connection builders reject a nonnumeric constant `weight`. A vector was stored whole on each connection.
  Use `weight = i -> weights[i]` for one weight per source (#30).
- An `Aggregate` over a batch gives one row per member in the `:block` mode too. It added up all members (#74).
- `TimedArray` of a time series is refused if its times are irregular, if its sampling period is not the `dt` of the run,
  or if it starts at another time. It played one sample per step, whatever its times, as a plain array still does.
  `InhomogeneousPoisson` and `SpikeSourceArray` refuse a time series, since they do not read its times (#75).
- `Dewdrop.coarsegrain` widens small integers as `sum` does. Sums of binned spike counts overflowed (#76).
- `backend` beside the deprecated `step` is refused. `step` won, and the options of `backend` were dropped. `step` alone
  gives a deprecation warning, and is removed in 0.2 (#77).
- `drive!` keeps a `seed` of 0 that was given to a `PoissonDrive` or an `InhomogeneousPoisson`, and gives a seed of its
  own only to an input without one. Such a network draws other events than before. The default is now
  `seed = nothing`, with the same draws (#78).
- `radial_autocorrelation(sol)` takes the positions of the recorded neurons, in their order. With `Spikes(of = [3, 1, 2])`
  it paired the spikes with the positions of other neurons, or refused (#80).
- `efficiency` refuses indices outside of the raster, which it read without a check (#80).
- A stimulus whose `stim_point` is not one of the four points is refused. A misspelled one, such as `Val(:curent)`, left
  the stimulus out of the run without an error.
- `?build` and `?Dewdrop.draw_uniform` show the docstrings of their main forms, which Julia dropped.
- A weight with a unit is checked against the synapse, also through a `PoissonDrive`, a table, or `STDP`. A
  `CurrentSynapse` took `1u"nS"` as 1 pA without an error (#67).
- `Differentiable(; β)` refuses a steepness that is not positive and finite, which gave useless gradients without an error.
- If the constructor of a model rejects a value of a sweep or a `Heterogeneous` parameter, its own error is shown, not
  the advice to define `Dewdrop.rebuild`.
- `Serial`, `Turbo`, and training add several jumps, kicks, conductances, or noises of one step in the same order as
  `Fused`, so `Serial` and `Fused` give the same bits there too. The last digits of such runs change, and over a long
  run some spikes. Every kick reads the voltage at the start of the step (#41).
- Repeated calls to `drive!` for the whole network add their inputs. Only the last drive used to run. In a
  builder, a `WhiteNoise`, `PoissonDrive`, or `InhomogeneousPoisson` without a `seed` draws independently of the
  others of its kind. Several used to draw alike. The first keeps its draws, unless another was given `seed = 0`.
  `drive!(nb, nothing)` after an input is refused, since it can no longer replace the input (#58).
- A `SynapticInput` evaluates its stimulus once per neuron and step, and no longer twice for a dual-exponential
  synapse on `Serial` and `Turbo` (#22).
- `@neuron` defines `Dewdrop.threshold_voltage` for a threshold such as `V ≥ Vθ`, so these models train without a
  method written by hand; remove yours if it says the same. A model without the method is refused before the run,
  with a message that says what to define (#27).
- `FunctionalConductance` no longer allocates a vector of pairs at every step on `Serial` and `Turbo` (#19).
- `FunctionalCurrent`, `FunctionalKick`, `FunctionalConductance`, and the rate of `InhomogeneousPoisson` recognize
  functions of time alone that accept only `Float32` or another specific real type (#13). All four check the form of a
  function again when a move to a device or another number type changes its type.
- `convertfloat` and the default device upload preserve stored model fields. Applying the constructor
  twice could divide a gain by 100 again and silence a neuron. A parameter change that would leave
  inconsistent fields now raises an `ArgumentError` before the run (#38).
- Rebuilding a network for a batch keeps the model on its device. An input sweep could upload it
  again and change an array of the original network (#12).
- `batch(…)` fuses members that differ in the parameters of a model whose constructor changes its arguments.
- Members of a batch with inputs of different number types keep their values. Beside a `Float32`, an integer above
  2^24 was rounded, also in a `Float64` network (#15).

- `init` has one return type for `Differentiable`, so Enzyme no longer needs `strictAliasing!(false)` or runtime
  activity (#20). `Differentiable` refuses `scatter = :compacted`, which it ignored.
- The logistic derivative stays finite at voltages far from threshold in `Float32` (#18).
- Gradients pass through delayed connections in Enzyme reverse mode, including from silent neurons.
- `Float16` networks take `WhiteNoise` and random initial voltages.
- With ForwardDiff, training accepts `WhiteNoise`, random initial voltages and spike rasters.
- `scatter = :compacted` serves networks with hubs: a step in which its launch, the largest out-degree times the
  number of spikes, would exceed the number of edges scatters by edge. Such a launch could exceed the limit of the GPU.
- A `MultiModel` with an empty group runs on the GPU.
- A `batch(…)` takes members that differ in the sign of a zero for different: where a mode takes a stimulus, a
  projection, or a model from the first member, it refuses them. Such members ran with those of the first.
- A `Trace` of a projection that lacks the variable (`Trace(:g; projection = 1)` of a `DeltaSynapse`) and a `MultiModel`
  with a `MultiModel` as a group are refused with a message, at `init` and when the model is made. Both failed at the
  first step.
- A batch without members (`batch = 0`) steps with `scatter = :compacted`.
- The function of a stimulus may be a composition of a function of the time, such as `FunctionalCurrent(abs ∘ sin)`.
- The advisor suggests `scatter = :compacted` only to a run that forced `:edge` where `:auto` would not. It did so
  for every sparsely firing GPU network with more than 1e6 edges, although the compacted scatter was 2.7 times
  slower at 2e6 edges (L40S).
- The refractory period after a spike is `tref`, rounded up to whole steps (up to 1e6 steps in `Float32`, and 500 in
  `Float16`). Rounding in the countdown added a step for many `tref` that are a multiple of `dt` (for more than half
  of those up to 10 ms with `dt = 0.1`), so affected networks now fire slightly faster. With a `dt` of 0.125, 0.25, or
  0.5 no step was added.
- Poisson counts in `Float32` follow the distribution for means of 90 to 700 events per step as well. They were
  biased, and from a mean of about 100 many or all draws returned the cap of 1000 events. In both float types, a
  uniform draw next to 1 could return the cap at any mean.
- The windows of `Fano` hold the steps that start in `[jτ, (j+1)τ)`, laid out from `taus` and `dt` as given, and
  the variance is normalized by the number of windows that closed. Rounding moved or skipped window edges in both
  float types: over 1000 steps of 0.1, a neuron that spikes on every step had a Fano factor of 0.026 (`Float64`)
  or -0.046 (`Float32`) in windows of 0.2 instead of 0, and a `τ` written as `333 * 0.1` could give a value 33
  times too large. A window that ends with the run counts; it was left out. A `τ` shorter than `dt` is refused.
- `SpikeRate` and `Fano` refuse `every > 1`, as `Spikes` does. A stride drops spikes: `every = 5` returned about a
  fifth of the firing rate.
- `raster` and the spike statistics refuse a `name` that belongs to a record without spikes; `mua(sol; name = :V)`
  returned a sum of voltages. `mua` and `susceptibility` still take a `Probe`, `mua` an `Aggregate(Spikes(), sum)`
  but no mean and no sum of another signal (#14), and `power_spectrum` any signal.
- `MADev` returns its values in the order in which `lags` were given. It sorted the lags, so the values for
  unsorted `lags` were in the wrong place.
- The delay ring of a projection with `STDP` holds the largest weights that the rule allows. Weights that grew
  far above their starting values gave currents of the wrong size and sign, or an `InexactError`.
- `init` refuses a connectome that does not fit the network: a projection needs `N × N`, the `extconn` of a
  `PoissonSource` or `SpikeSourceArray` needs `N` targets, and every index must lie inside these sizes. The
  scatter read and wrote out of bounds, which crashed Julia or gave a wrong result.
- `init` refuses a `PoissonSource` or `SpikeSourceArray` in a projection whose connectome has edges, and one that
  wraps another source. The spikes of the network also went through that connectome, with wrong delays, and the
  inner source did not run.
- `project!` with a prebuilt `connectivity` is refused at `build` unless every edge runs from the source to the
  target population, and likewise for a connectome that an `adjust` hook rewired. Wiring for other populations
  ran without an error.
- `project!` refuses keywords it ignored. With a prebuilt `connectivity`, omit `weight`, `delay`, `seed`,
  `index_type`, `allow_self`, `p`, `kernel`, `count`, and `period`. The keywords `p` and `kernel` exclude each
  other. Both `count` and `period` require `kernel`, and `replace` requires `indegree` even when false.
  A keyword set to `nothing` counts as omitted (#70).
- `adjust` in `project!` works on a copy of a prebuilt `connectivity`. It changed the connectome passed in, so a
  hook that rescales weights did so again each time a frozen spec was solved or a network was built.
- A connectome whose delays mix milliseconds and `steps(n)` is refused; the unit of the first edge was applied
  to all.
- A run starts exactly at `tspan[1]`, and step `n` at `t0 + n·dt`. The start was recomputed from the end, so a
  `step_input` from `t = 0` could miss its first step, and a window that is not a whole number of steps was
  shifted. The `tspan` of a solution is the window that its steps cover.
- `step_input`, `pulses`, and a `ramp` of zero width switch in the step that starts at the given time. The time of a
  step is rounded, which could delay a switch by a step: 118 of 420 pulse trains differed from exact arithmetic.
- `step!` past the end of a run throws when a `TimedArray`, a rate matrix, a `SpikeSourceArray`, or a monitor
  does not cover the step. It read out of bounds or dropped the sample.
- A monitor refuses `of` indices outside `1:N`, and a Boolean mask, whose entries it read as the indices 0 and 1.
- A `v0` vector of the wrong length is refused; a short one left the other neurons at 0.
- A single run refuses an `N × B` input matrix, of which it used the first column, and a batched run checks the
  size of a stimulus given as `noise`, as it does for `stimuli`.
- A `SpikeSourceArray` needs one row per source; a single row drove every source.
- A custom stimulus sees the model of its own neuron as `x.m` in a `Heterogeneous` network and in a batch with a
  parameter sweep, where it saw the wrapper.
- `Timeseries(sol, name)` takes a `Probe` record, as its docstring says.
- In a block batch, a function stimulus sees the neuron index within the member, and a per-neuron `TimedArray`
  and a `v0` vector of member length apply to every member. Members may mix delays in ms and in `steps`. These
  gave wrong spikes or an error.
- `tspan` applies to batch members that are built networks; it was ignored. Members with different time windows
  are refused.
- A forced batch mode refuses members that it cannot hold. `:shared` and `:fused` used the subpopulations and
  projections of member 1 for all members, and `:multirun` its projections; `:multirun` now runs each member
  with its own.
- `solve` of a `batch(…)` refuses an `input` or `model_overrides` keyword that would replace the values of its
  members; the sweep was lost without a message.
- `model_overrides` and `syn_overrides` with an unknown name, a missing projection, or arrays of the wrong size
  are refused, as are `Heterogeneous` arrays of the wrong length in a batched run. An unknown model field or a
  missing projection was ignored, and a short array of a model field was read past its end.
- A sweep in which the rise and decay times of a dual-exponential synapse become equal is refused, naming the
  member; it gave `NaN`.
- A run with `batch = B` refuses a schedule other than the default, which it ignored; `mode = :multirun` of a
  `batch(…)` runs one.
- `mode = :auto` runs members with `STDP` as a block batch; it chose a mode that refuses them.
- A threaded `:multirun` runs each member on its default backend, as the member's own solve does, so plain and
  `Heterogeneous` members can be mixed. Member 1 chose the backend of all: `Serial` if its model was plain, which
  used to add several delta projections in another order, so the spikes of a long run could depend on `threads`.
  Members start threads of their own only where the batch leaves some idle.
- A neuron model keeps its values where its constructor changes the arguments, such as a percentage that is stored as a
  fraction. Populations of a builder and members of a `batch(…)` (modes `:auto` and `:fused`) that differ in such a
  model were made anew from their stored fields, which changed them again. `:fused` now refuses such members.
- `Spikes(; bin)` counts in `UInt32` from `bin = 65536`. A neuron that fired on all 65536 steps was recorded with 0
  spikes.
- A builder accepts several populations with `Heterogeneous` models, and a block batch accepts `Heterogeneous`
  and `MultiModel` members.
- `batch(net; param = values)` sweeps `input` together with model parameters, and networks with a
  `Heterogeneous` or `MultiModel` model; `batch(spec; key = values)` sweeps the keywords of a deferred spec. For
  a frozen builder the error names the generator form, `batch(f, base; n)`.
- `Trace(:Isyn; projection = i)`, and likewise `:g`, `:g_rise`, and `:g_decay`, reads the synapse of a projection
  added by `drive!`, in a scalar run and with `batch = B`. It threw a `FieldError`.
- `raster` works on the GPU for a recording of some of the neurons; `sol.record.<name>.neurons` is a host vector.
- `Adapt.adapt` of an integrator with a `PoissonSource` or `SpikeSourceArray` keeps the drive connected to its
  synapse.
- `convertfloat` keeps the application point of a `TimedArray` (a `:kick` became a `:current`). It converts a
  `NetworkBuilder`, and `Unitful` quantities in a builder or spec; both threw a `MethodError`.
- Integer parameters of neurons, synapses, plasticity rules, and stimuli become floats; `LIF(; τ = 20, …)` with
  integers failed at `init` with an `InexactError`.
- The arrays of a `Heterogeneous` or `MultiModel` given to `DewdropNetwork` move to `arch`; on a GPU the kernel
  failed to compile.
- `@resistance` and `@timeconstant` in `@neuron` take any expression of the parameters, such as `1 / g`; one that
  uses `V` or `I` is refused when the macro expands. Only a parameter name worked before.
- A model without a field `EL` runs. It starts at its reset voltage unless `v0` or a method of
  `Dewdrop._resting` says otherwise.
- The worked example in the neuron macro guide spikes, and its `QuadIF` model is simulated.
- A current vector or matrix that does not match the network is refused at `init`, whether it comes from
  `input =` or from a `ConstantCurrent` in `stimuli =`. A scalar run read past the end of a short vector under
  `@inbounds` and ignored the tail of a long one; a batched run did the same with a `ConstantCurrent`. A matrix with
  a single row or column of `N` values counts as a vector.
- A vector `ConstantCurrent` in `stimuli =` moves to the device with `arch = GPU()`. It stayed on the host, so
  the kernel failed to compile.
- A `ConstantCurrent` in `stimuli =` takes `Unitful` currents, as `input =` does.
- The version in `Project.toml` follows the tag `v0.1.0`; it still read `0.0.1-DEV`.
- The first examples in the documentation and the connected network in the README spike: their input settled
  below threshold.
- The examples in the inputs guide run: they called `LIF()`, which has no default parameters.
- The documentation builds from any clone; its environment pointed at a local folder.
- The benchmark figure shows in the README, whose link to it was misspelled.
- In the simulator comparison, each neuron draws its sources independently. In earlier published times, neighbors shared
  99 of 100 sources. The docs have new times, with one line per simulator, and a figure of the backends (#16).

### Changed

- The connection builders store indices and delays in steps as `Int32`, and as `Int64` only for more than about 2.1 billion
  neurons or connections. A `Float32` connection takes 16 bytes instead of 28. In networks of 20,000 and 100,000 neurons on
  an L40S, a step takes 1.2 to 3.6 times less time, with the same spikes. `index_type = Int64` restores the old type. A batch
  in the `:block` mode chooses again for the stacked network (#107).
- **Breaking:** projections with the same synapse share one synaptic current and delay ring. A step of a network with 56
  projections through one synapse takes 0.36 ms on a CPU, and took 4.5 ms. The last digits of networks with such projections
  change, and with them some spikes. `integ.syns[i].acc` of a projection that shares its synapse is refused, with advice:
  record it with a `Trace`. A parameter in `syn_overrides` gives its projection a current of its own.
- **Breaking:** a delay in steps of less than 1 is refused, such as one that `adjust` sets to 0. Its input could arrive in a
  later step, which depended on the longest delay of the projection.
- **Breaking:** `RecordResult` is now `Record`. Its `idx` is `neurons`, which holds numbers in place of a `Colon`, and its
  `monitor`, such as `Trace(:V)`, replaces `kind`, `every`, `bin`, `var`, and `spike_reducer` (#80).
- `raster(sol; of = :E)` reads the first `Spikes()` that recorded a neuron of `:E`, and throws an error if there is none.
  It read the first of all, and returned no spikes if that one held other neurons (#80).
- `mua` and `power_spectrum` refuse an `Aggregate` with a row for each member of a batch, whose members they added up or
  averaged. Give them one row, as in `mua(sol.record.n.data[1:1, :])` (#80).
- **Breaking:** with TimeseriesBase, `Dewdrop.Neuron` and `Dewdrop.Synapse` are gone. Select these dimensions by name, as
  in `dims(V, :Neuron)` or `V[Neuron = At(3)]`.
- About 50 checks of arguments throw an `ArgumentError`, as the others do, instead of an `ErrorException`.
- `raster`, `power_spectrum`, `grand_distribution`, and `radial_autocorrelation` return named tuples, which still unpack
  as in `times, ids = raster(sol)`.
- `PoissonDrive` and `WhiteNoise` are `AbstractStimulus` types.
- **Breaking:** a whole number is a delay in milliseconds in the edges of a `SparseCSR` too, as in every other
  function; it was a number of steps there, so `2` was 0.2 ms at `dt = 0.1`. A list whose delays are all whole
  numbers runs without an error, but with other delays: write `steps(2)` for 2 steps. One that mixes them with
  `steps(n)` is refused (#64).
- A negative, infinite, or `NaN` delay in ms is refused. A negative one counted as one step.
- On the CPU, an `Aggregate` of a batch member has the same bits as that of its own run, and the order of its sum no
  longer depends on the processor. This changes the last digits of floating-point sums and means. A single run takes
  `MADev`, `Welch`, `SpikeRate`, and `Fano` too, and gives the result of a batch of one (#45).
- `AdaptLIF`, `AdEx`, and `FNSNeuron` are faster on `Fused`, with the same bits: a step of `AdEx` takes 2.6 instead of
  13.7 ns per neuron on one thread in `Float32`. In `Float64`, all models with a conductance synapse are 2 to 3 times as
  fast. For these models, threads no longer start before they pay (#42).
- A batch on the CPU (`batch = B`) is faster, and its members share the threads: a step of 8 `LIF` networks takes
  1.5 instead of 12.0 ns per neuron on one thread. An `@neuron` model with a current synapse takes 1.4 instead of
  7.8 ns on `Fused` (#43).
- `Differentiable()` now fires, resets, adapts and counts refractory steps as `Serial()` does. The logistic
  curve supplies the spike derivative alone. A refractory period no longer nearly silences the network.
  Use `smooth = true` for the previous fractional spikes and finite difference checks (#47, #17).
- `Differentiable()` records `:itot` and `:gtot`, also with `smooth = true`, which refuses `Spikes()` with a message. Its
  spikes are fractions, so the raster failed at the first step.
- Training passes the time to an input function as a plain number, so `f(t::Float64)` serves there too.
- Each `drive!` without a `seed` that follows another gets its own wiring and spikes, from its position among the
  drives. They all shared one default seed, so drives with the same parameters had the same wiring and fired on
  the same steps. The first drive, and drives with a given `seed`, are unchanged.
- The result of a member of a `batch(…)` no longer depends on the mode. With a `PoissonDrive`, `WhiteNoise`,
  `InhomogeneousPoisson`, or a `(lo, hi)` `v0`, member `b` draws from the random stream `b - 1`, as with
  `batch = B`, so member 1 equals its own solve. Members 2 and later get other draws than before in `:multirun`,
  which gave all members the same ones, and in `:block`.
- Members with one neuron-model type share one kernel launch in a block batch; 64 members run in 0.9 s instead of
  9.7 s on an RTX 3070.
- A step of a `Float32` network computes in `Float32`, whatever the number type of the parameters of its synapses and
  stimuli. `Float64` parameters turned a part of the step into `Float64`, which the backends rounded at different
  points. In such a network the last digits of `V` change, and about one Poisson count in 1e7.
- In a block batch, the `projection` of a monitor counts the projections of the member that `of` selects, as in the
  other modes. It counted those of the stacked network, whose number depends on what the members share. One monitor of
  several members needs members that share the projection.
- `Fused` starts threads for `LIF` neurons without random input only if the network is large enough to gain from them: a
  step of 1024 neurons without synapses takes 0.5 µs instead of 8 µs on 4 threads.
- `init` refuses a `PoissonDrive` in `stimuli =`, or an `InhomogeneousPoisson` with a scalar, vector, or matrix
  rate, whose mean reaches 700 events per step within the run, as it does for `drive =`.
- `init` narrows infinite or extremely wide `wmin` and `wmax` of `STDP` to the largest weights that the delay ring
  can hold: at least `2^19` times the larger of `Aplus` and `Aminus`, and `2^9` times the largest weight at the start.
- `Float32` parameters of `AdEx`, `STD`, `STDP`, and the input shapes stay `Float32` beside integers and defaults,
  and those of `@neuron` models beside integers; they became `Float64`.
- A custom `turbo_kernel`, and any other code that repeats the refractory countdown (such as a replay of single
  neurons), should set and count down the timer as the updated template in the guide does; a copy of the old
  countdown can still add a step, and no longer matches the engine.
- Dependabot also proposes updates to the `[compat]` entries.

## [0.1.0] - 2026-09-23

### Added

- Short-term synaptic depression (`STD`, Tsodyks-Markram): a presynaptic spike transmits `w·x` and then
  depletes the resource `x ← (1-U)·x`, which recovers towards 1 with `τD`. Weights are never mutated, so
  unlike `STDP` the rule is also supported on the ensemble-batched path (which keeps one shared
  connectome and so cannot carry per-column weights).
- Time-axis reduction on every monitor spec: `bin = k` reduces each window of `k` steps (spikes summed
  into `UInt16` counts, signals averaged) as the alternative to the `every = k` stride. The two are
  mutually exclusive, and `every > 1` over a spike record is refused outright, since striding an event
  record discards spikes rather than coarse-graining them. `raster` and the statistics built on it
  require an unbinned recording.
- Per-postsynaptic-neuron synapse coefficients: a coefficient may be a length-`N` vector, resolved per
  cell inside the fused kernel. It composes with the ensemble axis, so a batched sweep can vary a
  coefficient per member and per neuron at once.
- Block-diagonal batching of members whose connectome already lives on a device: the edge arrays are
  pulled to the host in one bulk copy instead of being read a scalar at a time.
- Batch members are checked for the fields no execution mode can express per member (`drive`, `noise`,
  `stimuli`, `schedule`); a member that differs is refused instead of being silently replaced by
  member 1's.
- `PoissonSource` refuses a rate whose per-step spike probability would exceed 1 (every source would
  fire every step, with no Poisson statistics left).
- The performance advisor emits each suggestion once per session and is safe to call from several
  threads at once.
- Initial spiking neural network engine.
  - **Neurons & synapses:** LIF neurons with the exact subthreshold (linear-propagator)
    integrator; current-based (CUBA) and instantaneous (delta) synapses.
  - **Connectivity & delays:** CSR connectivity with per-synapse heterogeneous conduction
    delays (NEST-style ring buffer); fixed-probability random connectivity with signed
    excitatory/inhibitory weights.
  - **Propagation:** event-driven sparse scatter written once as a `KernelAbstractions`
    kernel (CPU and device), with `Atomix` atomic accumulation.
  - **Stochasticity:** counter-based (Philox) RNG, Poisson sampling, and external Poisson
    drive, all reproducible and identical across threads and devices.
  - **Interface:** the `CommonSolve` verbs (`init`/`step!`/`solve!`/`solve`) over the
    engine's own struct-of-arrays state; a compile-time, `Val`-dispatched within-step
    schedule; opt-in spike-raster and voltage-trace recording.
- CPU-first with GPU-readiness enforced in CI (`JLArrays` + `allowscalar(false)`); the test
  suite is Aqua- and JET-clean.
- Validated against the analytic LIF f-I curve and the Brunel (2000) asynchronous-irregular
  regime (reproducing its classical raster / population-rate figure).

### Fixed

Almost all of these were silent: the run completed and returned a number computed without the feature
that had been configured. Each now has a regression test.

- The guard that refuses to record `:gtot`/`:itot` on a backend that never materialises them matched a
  bare `Trace` only, so `Aggregate(Trace(:itot), :sum)` slipped past it and returned a column of zeros
  with no warning. It now looks through an `Aggregate` to its inner spec. A `Probe` still cannot be
  checked (its `f` is opaque, and refusing every probe would reject the many that read neither).
- `solve(::NetworkBatch, …)` threw a `MethodError` for every `Float32` model, and for any GPU run, after
  the whole simulation had already finished: `BatchSolution` declared `duration::Float64` and
  `spike_counts::Vector{Vector{T}}`, which no member float type other than `Float64` (and no device
  array) could satisfy. Every mode now collects its counts to the host, and `duration` keeps the
  member's precision.
- `stimulate!`-attached `stimuli` were dropped by the `:shared` and `:multirun` batch modes, and by the
  `input`-sweep constructor, so those members ran with no stimulus at all. The three rebuild sites that
  each carried their own copy of the field list are now one helper.
- The `:fused` batch mode built its per-member overrides from the model's own fields but matched them
  against the underlying scalar model's, so a sweep over `Heterogeneous` members silently ran member 1's
  parameters for every member. Such a sweep now routes to `:multirun`; forcing `:fused` errors.
- `backend = Differentiable()` omitted the once-per-step hook that generates a streaming drive's events,
  so a network driven by `PoissonSource` or `SpikeSourceArray` trained against no input at all.
- A `Heterogeneous` group inside a `MultiModel` was resolved at the flat neuron index by the step kernel
  but at the group-local index when initialising `V`. Override arrays are now documented and validated
  as spanning the whole population; a group-length array had been read past its end under `@inbounds`.
- `StreamingWelch` accumulated its moments in the state float type. For a membrane trace (a mean that
  dwarfs its fluctuation) the `Float32` variance came out negative and the analytically removed mean
  reappeared as a DC peak larger than the signal. The accumulators are now `Float64`; the segment
  buffer, much the largest array, still follows the state type.
- Batched runs lost the named-subpopulation registry: `Trace(:V; of = :E)` worked on the scalar path and
  failed with "unknown selector" under `batch = B`, and the solution carried no registry. The registry
  now reaches the batched monitors, and `firing_rate(sol, :E)` works on a `BatchedSolution`.
- Block-diagonal stacking applied member 1's synapse to every member's edges, and dropped `plasticity`
  from the stacked projection entirely. Members are merged only when they genuinely share both.
- `WhiteNoise` and `PoissonDrive` could not be passed through `stimuli =` or `stimulate!` at all
  (a `MethodError` at construction), although both are documented as ordinary stimuli. Membership in the
  seam is now the `stim_point` trait rather than the `AbstractStimulus` subtype.
- `backend = Turbo()` tested the `noise` field rather than the `:noise` application point, so a noise
  stimulus arriving through `stimuli =` ran silently noise-free.
- `TimedArray(data; as = …)` accepted any symbol; a misspelling became a type parameter matching no
  application point, making the stimulus a silent no-op.
- `correlate_weights!` indexed its in-degree array from edge data under `@inbounds`, so a `targets`
  narrower than the connectome's post set wrote out of bounds and returned without error.
- `SparseCSR` validated nothing: an out-of-range `post` became an out-of-bounds write into the delay
  ring, and a 0-step delay deposited into the slot the deliver phase had just cleared, arriving a whole
  ring length later (silently the longest delay rather than the shortest).
- `temporal_average(sol, var)` returned the first recorded trace regardless of `var`. `RecordResult` now
  carries the variable it recorded.
- `@neuron` with all-integer parameter defaults produced an integer model, hence integer state columns
  and an `InexactError` on the first membrane store; and every generated model required a field named
  literally `EL`, since that is what the default initial `V` read. The macro now floats its parameters
  and derives the resting potential from `@asymptote` at zero input.
- `Aggregate` accepted any reducer symbol: the CPU path raised a `MethodError` mid-solve while the GPU
  kernel silently computed a sum. Validated where it is written.
- The Welch reducer admitted `nfft = 2` (at `f_min = fs/2`), where the symmetric Hann window is exactly
  zero and every normalisation divides by it, returning `NaN`.
- The serial `:current` broadcast passed the current accumulator where the fused kernel passes the
  frozen start-of-step `V`, so a voltage-dependent `:current` stimulus would have diverged between them.
- A batched run with a swept `EL` started every column at the unswept base model's resting potential.
- `STDP` and `STD` checked `npre == npost` but index their traces by the flat neuron index, so a
  projection narrower than the population read past the end of them.
- `distance` computed the periodic minimum image as `min(δ, period - δ)`, which is negative (and squares
  into a spurious distance) for a separation wider than the box.
- `connectivity(network)` silently plotted only the first projection when the projections binned to
  different shapes.
- `show` treated a host-resident view or range as device-resident and skipped its extrema summary.
- A `SpikeSourceArray` drive is now offset per member in a block-diagonal batch. It carries its own
  member-local `extconn`, like `PoissonSource`, but was treated as shareable, so members 2..B replayed
  onto member 1's neurons and were themselves left undriven, with no error.
- The connectivity builders and the per-step stimuli no longer share one counter-RNG key space.
  `random_positions`, `distance_prob`, `distance_fixed_count`, `fixed_prob`, `correlate_weights`,
  `PoissonSource` firing, the random initial voltage, `WhiteNoise`, `PoissonDrive` and
  `InhomogeneousPoisson` each mix a distinct tag into the seed. Reusing one seed across the builders
  gave a neuron's coordinate along dimension `d` the same draw as its connection probe against target
  `d`, correlating geometry with connectivity. The stimuli collided harder still: `WhiteNoise` and
  `PoissonDrive` both key on `(step, neuron)` and both default to `seed = 0`, and `draw_normal` builds
  its Box-Muller radius from the very word `draw_uniform` returns, so at the defaults the noise
  magnitude was a deterministic decreasing function of the drive's draw (correlation -0.67) rather than
  an independent process, and two `InhomogeneousPoisson` stimuli at equal rates emitted identical
  trains. Networks and noise realisations from a given seed differ from before; reproducibility from a
  seed is unchanged.
- `distance_fixed_count` throws when the kernel and the source/target sets admit fewer than `count`
  pairs, instead of returning a quietly smaller connectome, which contradicted its exact-count promise.
  Read as a per-target in-degree, `count = K * length(targets)` needs `K ≤ length(sources)`; a request
  beyond that was silently delivering a fully connected projection. The reference model this mirrors
  (WRCircuit's `Spatial.py`) already validated the same condition.
- The batched random initial voltage is drawn on the column's own `streams` entry rather than its raw
  column index, so an all-zero `streams` reproduces the scalar reference exactly, as documented, and the
  default `streams = 0:(B-1)` still gives each column an independent initial condition.
- `StreamingWelch` returns a zero spectrum for a channel with no variance rather than propagating a
  `NaN` out of the `0/0` variance-matching factor.
- `Welch`, `MADev`, `SpikeRate` and `Fano` report that they need a batched run when passed to a scalar
  `solve`, instead of surfacing a `MethodError` on an internal function.
- `@neuron` no longer requires the name `Dewdrop` to be bound in the calling module, so
  `import Dewdrop: @neuron` works; and a parameter named `V` or `I` is refused rather than silently
  shadowing the membrane or the input current in the hook expressions.
- `show` on a solution reports 0 Hz for an empty named subpopulation instead of `NaN Hz`, and skips the
  rate summary for a device-resident solution rather than launching a reduction per subpopulation. The
  residency check covers all four renderings: the solution, a `SubSolution` (`sol[:E]`), a
  `BatchedSolution`, and a `BatchSolution`, the last of which reduced once per member.
- The connectivity builders accept an empty `sources`/`targets`. Each probes `first(sources)` to type
  its weight and delay arguments, so an empty set (a subpopulation a sweep has driven to zero) escaped
  as a `BoundsError` from inside the builder rather than the empty connectome it describes. `fixed_prob`,
  `distance_prob` and `distance_fixed_count` now return that connectome without invoking a `weight`/`delay`
  callback, which has no valid index to take; `correlate_weights!` still reports any edge outside an empty
  `targets` through its existing range check.
- `Aggregate` refuses an inner spec that is not a `Trace` or `Spikes`. It reduces over the units of a
  per-unit source, but validated only that the inner `every`/`bin` were unset, and `Probe` carries those
  fields too: `Aggregate(Probe(f; n), :mean)` constructed and then died mid-solve on `inner.of`, a field
  `Probe` does not have. This is the condition `_check_accum_record` already documents itself as relying on.
- `power_spectrum` of a solution, and the `bin` of `mua` and `susceptibility`, use the sampling interval of the
  record. With `every = 10`, a rhythm of 10 Hz appeared at 100 Hz, and bins of 10 ms held 100 ms. A `bin` shorter than
  the interval is refused.
- A parameter sweep, with `batch(net; …)` or `model_overrides`, refuses a model whose constructor changes its arguments
  (a percentage stored as a fraction, for example). Each sweep applied the constructor again, so members ran with other
  parameters than their own.
- `freeze` copies the arrays given to the builder. A change to an input array after `freeze` changed the frozen network.
- A network refuses a `Schedule` without the phase `:record`. The run left every spike count at zero and the monitors
  empty.

### Changed

- Keywords are now refused on the path that does not read them, rather than accepted and ignored:
  `input` / `streams` / `syn_overrides` / `model_overrides` are per-member data and need `batch = B`,
  while `backend` / `step` choose a dense-step implementation and do not apply to a batched solve.
- `project!` rejects unknown keywords instead of dropping them, so a misspelling no longer silently
  leaves that setting at its default.
- `fixed_prob` validates `0 ≤ p ≤ 1` rather than failing inside the gap sampler. Note that its
  `allow_self` still defaults to `true`, where `distance_prob` and `distance_fixed_count` default to
  `false`; `project!` passes `false` to all three.
- `InhomogeneousPoisson`'s documented rate unit was Hz while the code used the canonical per-`dt` unit,
  a silent factor of 1000. The docstring is corrected; `PoissonSource`, which genuinely does take Hz, now
  documents that as the deliberate exception it is.
- `SpikeSourceArray` checks its replay pattern against the run length at `init`, as `TimedArray` already
  did, instead of failing with a `BoundsError` part-way through the loop.
- `Auto` and `coarsegrain` are no longer exported; both are unchanged and reachable as `Dewdrop.Auto`
  and `Dewdrop.coarsegrain`. Each collided with a package the documentation tells you to load alongside
  Dewdrop, and a name exported by two loaded modules resolves to neither: `Auto` with Makie's layout
  type (so `using Dewdrop, CairoMakie` broke `Auto()`), `coarsegrain` with TimeseriesBase's, which is a
  different operation (take every second element and stack them into a new dimension) rather than this
  one (sum into bins of a given width). They were the only two collisions against Statistics, Random,
  Unitful, TimeseriesBase, Makie, StructArrays, Adapt, CUDA and ForwardDiff.
- The performance advisor is off by default. Enable it with `Dewdrop.set_advice!(true)`; a single call
  is still suppressed with `solve(...; advise = false)`. It printed unsolicited `@info` hints on every
  run before, to the point that five documentation guides opened by silencing it.
- What makes a synapse a source model is declared once, as `is_source_synapse`; `_plastic_wrappable`
  and `_block_mergeable` derive from it rather than each restating it per type in a different file.
  That duplication is what let `SpikeSourceArray` be declared on one path and missed on the other.
- `STDP` documents where its pairing interval is measured. It is timed at the two somata, with the
  transmission delay playing no part, which is the midpoint of the two conventions in wide use: NEST
  assigns the whole delay to the dendrite, Brian2 and BrainPy assign it all to the axon, and those two
  differ from each other by twice the delay. NEST GPU uses the same convention as this.
- `Differentiable` documents that the surrogate is substituted in the forward pass as well as the
  backward one, so it simulates a smoothed, rate-like network rather than the spiking one the other
  backends run.

### Removed

- `src/FFT.jl`, the hand-written radix-2 / Bluestein transform behind `power_spectrum` and
  `radial_autocorrelation`. Both now use FFTW, which the package already depended on and already used
  for the streaming Welch spectrum. The two agree to a few ulp at every length tested (worst case
  1.5e-15 relative, over lengths 2 to 4096, powers of two, primes and awkward composites), the
  observables agree to under 1e-15, and FFTW is about 20× faster. The frequency-axis helper `_fftfreq`
  stays: `AbstractFFTs.fftfreq` takes a sampling rate where this takes a sample spacing.
- Thirteen hand-written copies of the same tuple recursion (`_deliver_all!`, `_accum_all!`,
  `_bpropagate_all!`, `_rec_tuple!` and the rest), replaced by one `_foreach_tuple!`. The per-step phase
  walks still unroll to straight-line code and the step stays allocation-free.

### Performance

- `cv_isi(sol)` grouped spikes with a full rescan of the raster per neuron (O(neurons × spikes)); it now
  makes one grouping pass, over the same visiting order, so the result is unchanged.
- `coarsegrain` traverses its column-major input neuron-innermost. Each output cell still sums its bin's
  steps in ascending order, so results are unchanged.
- A monitor's windowed device-to-host flush reuses one host landing buffer instead of allocating a
  window-sized array on every flush.
- The batched Poisson drive draws once per source rather than once per (source, member); the draw is
  keyed on the source alone, so the repeated work was identical.
- The CPU scatter threads only once a step deposits enough edges to pay for it. Threading costs a fixed
  `@threads` dispatch (~13 µs on 16 threads) however little work follows, and the scatter skips every
  non-spiking row, so at low firing each thread got almost nothing while every step paid the full
  dispatch; it was unconditional whenever more than one thread was available. Whole-solve on 16 threads:
  5.6× faster at N=400, 2.7× at N=1000, 1.35× at N=4000, unchanged at N=16000 where threading already
  paid. The step is allocation-free again below the threshold (it was allocating 6848 bytes per step).
  The same gate covers the two batched scatters, which thread over the member axis. Both branches leave
  identical ring contents (fixed-point counts, so integer addition is associative), so results are
  bit-identical either side of it.
- The device `Aggregate` monitor uses a parallel reduction instead of a single-threaded in-kernel loop:
  23× faster at 50k units and 98× at 200k on an L40S, and now independent of population size. Float
  `:mean` aggregates may differ in the last ulp, since the summation order changed; integer `:sum`
  aggregates are unchanged.
- The batched `Aggregate` monitor gets that same parallel reduction; it had kept the in-kernel walk,
  one thread per batch member. On an L40S at `batch = 32` its whole-run cost falls from 1.5 s to
  0.11 s at 10k units, making the solve itself 1.95× faster, and from 7.9 s to 0.10 s at 50k. The CPU
  backend gains 5-16×, a plain reduction being cheaper than a launch. The same last-ulp caveat applies
  to float `:mean` aggregates.
- The fused step materialises `itot`/`gtot` only when a monitor records them, keeping them in registers
  otherwise. That removes two per-neuron global stores per step, measured at 24% of a 10⁶-neuron GPU
  step. `Serial` and `Turbo` read the arrays and are unaffected.
- `StreamingWelch` transforms each completed segment in place. It allocated a windowed segment and its
  transform every segment, on the device as well as the host; both are preallocated scratch now, which
  adds `LinearAlgebra` (a standard library) as a dependency for `mul!`.
