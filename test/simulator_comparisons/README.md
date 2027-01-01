# Simulator comparisons

Each simulator runs the recurrent E/I AdEx network in `spec.toml`. The size sweep measures
simulation time and memory. A separate run checks wiring, firing rate and interspike intervals.

## Layout

```
simulator_comparisons/
  spec.toml                 # network, sizes, draw algorithm and reference checksum
  connectome.jl / .py       # one generator and signed edge checksum per language
  comparison.jl / .py       # shared measurements, subprocesses and CSV output
  test_connectome.py        # NumPy against the scalar algorithm
  run_all.sh                # run each simulator in turn, then compare
  compare_simulators.jl     # discover results, check correctness and plot
  dewdrop/  run.jl          # Dewdrop  (Julia):  Serial / Fused / Turbo × cpu/gpu
  brian/    run.py          # Brian2   (Python): cpp_standalone + cuda_standalone
  brainpy/  run.py          # BrainPy  (Python): jax cpu/gpu
  nest/     run.py          # NEST     (Python): aeif_psc_exp, native multithreading (CPU)
  genn/     run.py          # GeNN     (Python): GPU code-gen, custom AdEx (CUDA)
  nestgpu/  run.py          # NEST GPU (Python): NEST's CUDA engine → plotted as nest(gpu)
  snn/      run.jl          # SpikingNeuralNetworks.jl (Julia): AdEx + CurrentSynapse, CPU-only
  stats_validation/         # (separate) Dewdrop Stats.jl vs BrainPy stats.py cross-validation
```

Each simulator keeps its own environment and network construction in its directory.
The runners share the generator and measurement code for their language.

## Wiring

Each target draws 100 distinct sources other than itself. Its initial state is the **output**
of splitmix64 applied to the seed plus the zero-based target index. Advancing the state by
one generator step per target would make adjacent targets reuse nearly all the same draws.
See `spec.toml` for the algorithm, including the sign of each weight and the checksum.

At 512,000 neurons, model the starts as distinct uniform positions on the cycle of length
`2^64`. Two 100-draw streams intersect if the starts are within 99 steps in either direction.
Across all pairs the estimated probability of any overlap is about
`binomial(512000, 2) * 198 / (2^64 - 1) = 1.4e-6`. Rejections add a few draws. For seed 1234
the closest starts are 166,731,636 steps apart and the longest stream takes 102 draws.

## Data format

Each runner writes two files in `<sim>/out/`.

- **`values.csv`** (`N,rate_hz,cv_isi,nedges,checksum`) has one row at `N_correctness`.
  The rate includes silent neurons. CV-ISI averages the coefficient of variation of the
  intervals of neurons with at least three spikes. Julia uses sample standard deviation
  and Python uses population standard deviation, as in the published measurements.
- **`performance.csv`** (`simulator,backend,device,N,wall_s,mem_mb`) has one row per
  configuration and size. Simulation time excludes network construction and compilation.
  Each configuration runs in a fresh process. CPU memory is peak RSS above the baseline
  after imports, with the exception of JuliaSNN below. GPU memory is device memory.

`compare_simulators.jl` checks each correctness run against the signed graph generated from
the spec in Julia. The count and sum of 64-bit hashes cover source, target and weight sign,
including multiplicity. Reordering whole edges leaves the checksum unchanged. Changing
the pairing of sources and targets, dropping edges or changing signs should be detected.
A checksum can collide. It does not check weight magnitudes, delays or the timed networks.

Dewdrop and BrainPy read the built sparse arrays, JuliaSNN reads the synapse indices and
weights, Brian2 reads its standalone synapses, and NEST and NEST GPU query their connections.
GeNN reads the host indices of its sparse populations and uses the constant weight supplied
for each. This does not check the copy to the device. The correctness run uses the CPU
where available and the GPU for GeNN and NEST GPU.

The comparison stops on a mismatch, a rate spread of 10% or more of the largest rate, or
a CV-ISI spread of 0.10 or more. Regenerate old CSVs that lack a checksum.

## Running

Run all simulators or name a subset. Both commands finish with the same checks and plots.

```bash
./run_all.sh                                       # all simulators → compare_simulators.jl
./run_all.sh dewdrop brian                         # only the named ones, then compare
```

`run_all.sh` continues past failed configurations. Check the log for missing sizes. The
plotter skips empty sweeps, and includes earlier outputs of simulators that were not named. Each simulator
runs in its own environment:

```bash
bash dewdrop/run.jl                                # → dewdrop/out/{values,performance}.csv
brian/.venv/bin/python   brian/run.py              # → brian/out/...   (needs brian2 + brian2cuda)
brainpy/.venv/bin/python brainpy/run.py            # → brainpy/out/... (needs brainpy + jax[cuda12])
nest/.venv/bin/python    nest/run.py               # → nest/out/...    (needs nest-simulator)
genn/.venv/bin/python    genn/run.py               # → genn/out/...    (needs pygenn + CUDA)
nestgpu/.venv/bin/python nestgpu/run.py            # → nestgpu/out/... (writes simulator=nest, device=gpu)
bash snn/run.jl                                    # → snn/out/...     (needs its own instantiated project)
bash compare_simulators.jl                         # verify + plot → out/{comparison,backends}.pdf
```

GPU runs of the Python simulators need a CUDA toolkit. Set `CUDA_PATH` and add its `bin`
directory to `PATH`. For BrainPy, set `BRAINEVENT_NVCC_PATH` to the path of `nvcc`.
Brian2CUDA uses an explicit device index and compute capability for the L40S. Adjust
these settings in `brian/run.py` for another GPU.

**NEST** maps the spec to `aeif_psc_exp` with `gsl_error_tol=1e-3`, which gives the same rate and
CV-ISI as the default of 1e-6 in less time. Its threads synchronize
every minimum delay (0.2 ms). A descheduled thread stalls the others. Run NEST without
other load. The runner tries half and three quarters of the available cores and reports
the faster result per size. Set `NEST_THREADS=N` for a fixed count. Set up its environment with
`uv venv nest/.venv --python 3.11 && uv pip install --python nest/.venv/bin/python nest-simulator numpy`.

**GeNN** generates and compiles CUDA for the network. The runner defines a forward Euler
AdEx model with `ExpCurr` synapses and supplies the excitatory and inhibitory connections
through `set_sparse_connections`. As with Brian2, the timings exclude compilation.
Build from source into its environment with
`uv venv genn/.venv --python 3.11 && uv pip install --python genn/.venv/bin/python numpy`, then
`CUDA_PATH=/usr/local/cuda-12.9 uv pip install --python genn/.venv/bin/python git+https://github.com/genn-team/genn`.

**NEST GPU** uses the same `aeif_psc_exp` mapping. Its rows use `simulator=nest, device=gpu`.
The source version used here needs an `#ifdef HAVE_MPI` guard around `getMPIComm()` in
`src/connect.h` for a build without MPI.

```bash
git clone --depth 1 https://github.com/nest/nest-gpu.git && cd nest-gpu
# guard the unguarded getMPIComm() (wrap it in #ifdef HAVE_MPI ... #endif), then:
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=<repo>/nestgpu/install \
      -Dwith-gpu-arch=89 -Dwith-mpi=OFF -Dwith-python=ON   # 89 = L40S/Ada; set your GPU's arch
cmake --build build -j && cmake --install build
```

The runner sets `NESTGPU_LIB` and the module and library paths. Its environment needs NumPy.
NEST GPU initializes the voltage from a normal distribution with mean -60 mV and standard
deviation 5 mV because it lacks a uniform initializer.

**SpikingNeuralNetworks.jl** (JuliaSNN) uses `AdExParameter`, `CurrentSynapse` and a
`SpikingSynapse` with a fixed delay. All signed weights feed the same `:glu` channel.
The constant drive is the population's `I` field. `PostSpike(At=0)` keeps the threshold
constant. JuliaSNN fires at a fixed cutoff of 0 mV (the spec uses -40 mV).
The single-threaded CPU sweep stops at 128,000 neurons because of the cost of its event
lists. Loading the package can dominate peak RSS, so the memory measurement is the
change in resident memory across the build and warmup. Prepare its separate project with
`julia +1.12 --project=snn -e 'import Pkg; Pkg.instantiate()'`.

## Adding a simulator

1. Create `mysim/run.py` or `mysim/run.jl` with its own environment. Use the shared
   `connectome` and `comparison` files for the language. See `nest/run.py` for a single
   signed edge list or `brainpy/run.py` for separate excitatory and inhibitory projections.
2. Build the network from the spec. For the correctness run, pass the recorded spike trains
   and the built edges to `report_values`. If the simulator cannot expose the edges, use
   the actual connection arguments and document that limit.
3. In another language implement the algorithm in `spec.toml` and check the reference case.
   Write both CSVs in the format above. To run another language from `run_all.sh`, add
   its launch command and discovery rule there. The plotter discovers any directory with
   `out/performance.csv`. Give the simulator a name and a color in `SIMS` of `compare_simulators.jl`.
4. Run `./run_all.sh mysim dewdrop` to compare. Use `python test_connectome.py` with
   NumPy to check the Python generator and the package test `simulator_comparison` for Julia.

Generated data, environments and build directories are ignored by git.
