"""
GeNN CUDA with a custom AdEx neuron and two constant-weight ExpCurr projections.

    python run.py                  # sweep and statistics
    python run.py gpu <N>
    python run.py correctness
"""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison import DT, NN, P, gpu_proc_mem_mb, report_values, run_benchmark, spike_trains
from connectome import NW, SY, projections

os.environ.setdefault("CUDA_PATH", "/usr/local/cuda-12.9")


# the AdEx neuron as a GeNN custom model (forward-Euler; Iexp capped to stay finite pre-cutoff)
def _adex_model():
    import pygenn
    return pygenn.create_neuron_model(
        "AdEx",
        params=["C", "gL", "EL", "VT", "dT", "Vr", "Vpeak", "a", "b", "tauw", "Iext"],
        vars=[("V", "scalar"), ("w", "scalar")],
        sim_code="""
        const scalar Iexp = gL * dT * exp(fmin((V - VT) / dT, (scalar)30.0));
        V += dt * (-gL * (V - EL) + Iexp - w + Isyn + Iext) / C;   // V: old w, synaptic + constant drive
        w += dt * (a * (V - EL) - w) / tauw;                       // w: new V (symplectic order)
        """,
        threshold_condition_code="V >= Vpeak",
        reset_code="V = Vr; w += b;",
    )


def build_model(N, record):
    import pygenn
    model = pygenn.GeNNModel("float", f"adex_{N}_{'rec' if record else 'perf'}", backend="cuda")
    model.dt = DT
    params = {"C": NN["C"], "gL": NN["gL"], "EL": NN["EL"], "VT": NN["VT"], "dT": NN["dT"],
              "Vr": NN["Vr"], "Vpeak": NN["Vpeak"], "a": NN["a"], "b": NN["b"], "tauw": NN["tauw"],
              "Iext": SY["I_ext"]}
    V0 = np.random.default_rng(NW["seed"]).uniform(-70.0, -50.0, N).astype(np.float32)
    pop = model.add_neuron_population("pop", N, _adex_model(), params, {"V": 0.0, "w": 0.0})
    pop.spike_recording_enabled = record
    groups = []
    for name, (pre, post, g) in zip(("E", "I"), projections(N)):
        sp = model.add_synapse_population(
            name, "SPARSE", pop, pop,
            pygenn.init_weight_update("StaticPulseConstantWeight", {"g": float(g)}),
            pygenn.init_postsynaptic("ExpCurr", {"tau": SY["tau"]}))
        sp.set_sparse_connections(pre.astype(np.uint32), post.astype(np.uint32))
        sp.axonal_delay_steps = int(SY["delay_steps"])
        groups.append((sp, g))
    return model, pop, groups, V0


def _set_v0(pop, V0):
    pop.vars["V"].view[:] = V0                                    # match the other sims' uniform v0
    pop.vars["V"].push_to_device()


def run_single(device, N):
    nsteps = round(P["T"] / DT)
    model, pop, _, V0 = build_model(N, record=False)
    model.build()
    model.load()
    _set_v0(pop, V0)
    for _ in range(nsteps):                                       # warmup (first-touch / page-in)
        model.step_time()
    best = float("inf")
    for _ in range(2):                                            # min-of-reps: pure step loop
        t0 = time.perf_counter()
        for _ in range(nsteps):
            model.step_time()
        best = min(best, time.perf_counter() - t0)
    mem = gpu_proc_mem_mb()                                      # GPU device memory (network resident)
    print(f"RESULT genn cuda {device} {N} {best} {mem}")


def run_correctness(N):
    nsteps = round(P["T_correctness"] / DT)
    model, pop, groups, V0 = build_model(N, record=True)
    model.build()
    model.load(num_recording_timesteps=nsteps)
    _set_v0(pop, V0)
    for _ in range(nsteps):
        model.step_time()
    model.pull_recording_buffers_from_device()
    times, ids = pop.spike_recording_data[0]
    times, ids = np.asarray(times), np.asarray(ids)
    edges = [(sp.get_sparse_pre_inds(), sp.get_sparse_post_inds(), g) for sp, g in groups]
    report_values(spike_trains(ids, times), *edges)


if __name__ == "__main__":
    run_benchmark(("gpu",), run_single, run_correctness)
