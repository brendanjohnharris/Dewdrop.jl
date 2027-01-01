"""
NEST aeif_psc_exp with exponential currents on the CPU.

NEST synchronizes every two steps. Leave cores free for the spin barriers and
report the faster of half and three quarters of the cores, or set NEST_THREADS.

    python run.py                  # sweep and statistics
    python run.py cpu <N>
    python run.py correctness
"""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison import AEIF_PSC_EXP, DT, P, peak_mb, report_values, rss_mb, run_benchmark, spike_trains
from connectome import NW, SY, signed_edges

CORES = len(os.sched_getaffinity(0))


def _thread_candidates():
    if "NEST_THREADS" in os.environ:
        return [int(os.environ["NEST_THREADS"])]
    return sorted({max(1, CORES // 2), max(1, (3 * CORES) // 4)})


def _arrays(N):
    """Thread-independent inputs (connectome + per-edge weight/delay + V0), built ONCE per N."""
    pre, post, w = signed_edges(N)
    d = np.full(pre.size, SY["delay_steps"] * DT, dtype=np.float64)
    V0 = np.random.default_rng(NW["seed"]).uniform(-70.0, -50.0, N)  # match the other sims' v0
    return pre, post, w, d, V0


def _build(nest, N, threads, arrays):
    """Construct the AdEx E/I network in a fresh NEST kernel at the given thread count; return neurons."""
    pre, post, w, d, V0 = arrays
    nest.verbosity = nest.VerbosityLevel.ERROR
    nest.ResetKernel()
    nest.SetKernelStatus({"resolution": DT, "local_num_threads": threads, "rng_seed": NW["seed"]})
    neurons = nest.Create("aeif_psc_exp", N, params=dict(AEIF_PSC_EXP, gsl_error_tol=1e-3))
    neurons.V_m = V0
    off = neurons[0].global_id
    # NEST array-connect: numpy node-ID arrays + explicit one_to_one; weight/delay must be numpy arrays.
    # Signed weight routes by sign onto tau_syn_ex/in (both = tau), so no separate E/I populations needed.
    nest.Connect((pre + off).astype(np.uint64), (post + off).astype(np.uint64),
                 conn_spec="one_to_one", syn_spec={"weight": w, "delay": d})
    return neurons


def _timed_run(nest):
    t0 = time.perf_counter()
    nest.Run(P["T"])                                         # pure simulation loop (no Prepare/Cleanup)
    return time.perf_counter() - t0


def run_single(device, N):
    import nest
    base = rss_mb()
    arrays = _arrays(N)                                      # connectome built once; reused per thread count
    best_wall, best_nt = float("inf"), None
    for nt in _thread_candidates():
        _build(nest, N, nt, arrays)
        nest.Prepare()
        nest.Run(P["T"])                                    # warmup (one-time buffer/setup costs)
        wall = min(_timed_run(nest), _timed_run(nest))      # min-of-reps: pure simulation loop only
        nest.Cleanup()
        if wall < best_wall:
            best_wall, best_nt = wall, nt
    print(f"RESULT nest nest {device} {N} {best_wall} {peak_mb(base)}")
    print(f"  nest N={N}: {best_nt} threads (of {CORES} cores) → {best_wall:.3f}s", file=sys.stderr)


def run_correctness(N):
    import nest
    neurons = _build(nest, N, 1, _arrays(N))
    recorder = nest.Create("spike_recorder")
    nest.Connect(neurons, recorder)
    nest.Simulate(P["T_correctness"])
    events = recorder.get("events")
    trains = spike_trains(np.asarray(events["senders"]), np.asarray(events["times"]))
    edges = nest.GetConnections(source=neurons, target=neurons)
    offset = neurons[0].global_id
    report_values(trains, (np.asarray(edges.source) - offset, np.asarray(edges.target) - offset, edges.weight))


if __name__ == "__main__":
    run_benchmark(("cpu",), run_single, run_correctness)
