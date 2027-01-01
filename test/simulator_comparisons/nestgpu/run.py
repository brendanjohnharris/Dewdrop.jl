"""
NEST GPU aeif_psc_exp, reported as the GPU variant of NEST.
The local installation under install/ provides the Python module and library.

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
from comparison import AEIF_PSC_EXP, DT, P, gpu_proc_mem_mb, report_values, run_benchmark
from connectome import NW, SY, projections

# self-contained env: locate the source-built NEST GPU + put CUDA on the loader path (re-exec once)
_INSTALL = Path(__file__).resolve().parent / "install"
os.environ.setdefault("NESTGPU_LIB", os.path.join(_INSTALL, "lib64", "nestgpu", "libnestgpukernel.so"))
sys.path.insert(0, os.path.join(_INSTALL, "lib64", "python3.11", "site-packages"))
_CUDA = os.environ.get("CUDA_PATH", "/usr/local/cuda-12.9") + "/lib64"
if _CUDA not in os.environ.get("LD_LIBRARY_PATH", "") and not os.environ.get("_NESTGPU_REEXEC"):
    os.environ["LD_LIBRARY_PATH"] = _CUDA + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["_NESTGPU_REEXEC"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)             # loader reads LD_LIBRARY_PATH at start


def make_net(N):
    groups = tuple(projections(N))
    import nestgpu as ngpu
    ngpu.SetKernelStatus({"time_resolution": DT, "rnd_seed": int(NW["seed"])})
    neurons = ngpu.Create("aeif_psc_exp", N)
    ngpu.SetStatus(neurons, AEIF_PSC_EXP)
    # NEST GPU has a normal initializer, but no uniform initializer.
    ngpu.SetStatus(neurons, {"V_m": {"distribution": "normal", "mu": -60.0, "sigma": 5.0}})
    i0 = neurons.i0
    delay = SY["delay_steps"] * DT
    # signed weight routes by sign onto tau_syn_ex/in (both = tau); split E/I → constant weight per Connect
    for pre, post, g in groups:
        src = (pre + i0).tolist()
        tgt = (post + i0).tolist()
        ngpu.Connect(src, tgt, {"rule": "one_to_one"}, {"weight": float(g), "delay": float(delay)})
    return neurons


def run_single(device, N):
    make_net(N)
    import nestgpu as ngpu
    ngpu.Simulate(P["T"])                                          # warmup (one-time GPU build/calibrate)
    best = float("inf")
    for _ in range(2):                                            # min-of-reps: pure simulation
        t0 = time.perf_counter()
        ngpu.Simulate(P["T"])
        best = min(best, time.perf_counter() - t0)
    mem = gpu_proc_mem_mb()                                       # GPU device memory (network resident)
    print(f"RESULT nest nest {device} {N} {best} {mem}")


def run_correctness(N):
    neurons = make_net(N)
    import nestgpu as ngpu
    ngpu.ActivateRecSpikeTimes(neurons, 2000)
    ngpu.Simulate(P["T_correctness"])
    spikes = ngpu.GetRecSpikeTimes(neurons)
    edges = ngpu.GetConnectionStatus(ngpu.GetConnections(neurons, neurons))
    pre = [e["source"] - neurons.i0 for e in edges]
    post = [e["target"] - neurons.i0 for e in edges]
    report_values(spikes, (pre, post, [e["weight"] for e in edges]))


if __name__ == "__main__":
    run_benchmark(("gpu",), run_single, run_correctness)
