"""
Brian2 standalone C++ and CUDA for the shared AdEx network.

    python run.py                  # sweep and statistics
    python run.py <cpu|gpu> <N>
    python run.py correctness
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import brian2 as b2
from brian2 import ms, mV, pF, nS, pA
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison import DT, NN, P, peak_mb, report_values, rss_mb, run_benchmark
from connectome import SY, signed_edges

OUT = Path(__file__).with_name("out")


def setup_device(device, tag):
    directory = os.path.join(OUT, f"build_{tag}")
    shutil.rmtree(directory, ignore_errors=True)
    b2.prefs.devices.cpp_standalone.openmp_threads = 0
    if device == "gpu":
        cb = "devices.cuda_standalone.cuda_backend."
        import brian2cuda  # noqa: F401
        b2.prefs[cb + "detect_gpus"] = False                # this node sets CUDA_VISIBLE_DEVICES to a UUID
        b2.prefs[cb + "gpu_id"] = 0
        b2.prefs[cb + "compute_capability"] = 8.9            # L40S (Ada); override for another GPU
        b2.prefs[cb + "detect_cuda"] = False
        b2.prefs[cb + "cuda_path"] = os.environ.get("CUDA_PATH", "/usr/local/cuda-12.9")
        b2.set_device("cuda_standalone", directory=directory, build_on_run=False)
    else:
        b2.prefs.codegen.cpp.extra_compile_args_gcc = ["-O3", "-march=native", "-ffast-math"]
        b2.set_device("cpp_standalone", directory=directory, build_on_run=False)
    b2.defaultclock.dt = DT * ms
    return directory


def build_standalone(directory):
    b2.device.build(directory=directory, compile=True, run=True, debug=False, clean=True)


def build_net(N):
    pre, post, weight = signed_edges(N)
    eqs = """
    dv/dt = (gL*(EL - v) + gL*dT*exp((v - VT)/dT) + Iext + ge - w) / C : volt
    dge/dt = -ge / tau_syn : amp
    dw/dt = (a*(v - EL) - w) / tauw : amp
    """
    ns = dict(gL=NN["gL"]*nS, EL=NN["EL"]*mV, dT=NN["dT"]*mV, VT=NN["VT"]*mV, C=NN["C"]*pF,
              Iext=SY["I_ext"]*pA, tau_syn=SY["tau"]*ms, a=NN["a"]*nS, tauw=NN["tauw"]*ms)
    G = b2.NeuronGroup(N, eqs, threshold=f"v > {NN['Vpeak']}*mV",
                       reset=f"v = {NN['Vr']}*mV; w += {NN['b']}*pA", method="euler", namespace=ns)
    G.v = "(-70.0 + 20.0*rand()) * mV"
    S = b2.Synapses(G, G, model="w_syn : amp", on_pre="ge_post += w_syn", delay=SY["delay_steps"]*DT*ms)
    S.connect(i=pre, j=post)
    S.w_syn = weight * pA
    return G, S


def _gpu_total_used_mb():  # total GPU 0 device memory in use (MB)
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        return float(out.strip().split("\n")[0])
    except Exception:
        return float("nan")


def run_single(device, N):
    b2.prefs.core.default_float_dtype = np.float32
    base = rss_mb()
    directory = setup_device(device, f"{device}_N{N}")
    G, S = build_net(N)
    b2.run(P["T"] * ms)
    if device == "gpu":
        # the cuda_standalone binary is a SEPARATE process, so host RSS / per-pid don't see its GPU use.
        # Poll total device memory during the build+run and report the peak above the pre-run baseline.
        gpu_base = _gpu_total_used_mb(); peak = [gpu_base]; stop = threading.Event()
        def _poll():
            while not stop.is_set():
                peak[0] = max(peak[0], _gpu_total_used_mb()); time.sleep(0.02)
        th = threading.Thread(target=_poll, daemon=True); th.start()
        build_standalone(directory)
        stop.set(); th.join(timeout=2)
        mem = max(peak[0] - gpu_base, 0.0)
    else:
        build_standalone(directory)
        mem = peak_mb(base)
    wall = float(b2.device._last_run_time)                   # pure simulation time (excludes compile)
    backend = "cpp_standalone" if device == "cpu" else "cuda_standalone"
    print(f"RESULT brian {backend} {device} {N} {wall} {mem}")


def run_correctness(N):
    directory = setup_device("cpu", "corr")
    G, S = build_net(N)
    mon = b2.SpikeMonitor(G)
    b2.run(P["T_correctness"] * ms)
    build_standalone(directory)
    trains = (np.asarray(t / ms) for t in mon.spike_trains().values())
    report_values(trains, (S.i[:], S.j[:], S.w_syn[:] / pA))


if __name__ == "__main__":
    run_benchmark(("cpu", "gpu"), run_single, run_correctness)
