"""Shared measurements and fresh-process size sweep for the Python simulators."""
import csv
import os
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np

from connectome import SPEC, SY, edge_checksum

P, NN = SPEC["problem"], SPEC["neuron"]
DT = P["dt"]

# Both NEST engines take the same AdEx parameters.
AEIF_PSC_EXP = dict(
    C_m=NN["C"], g_L=NN["gL"], E_L=NN["EL"], V_th=NN["VT"], Delta_T=NN["dT"],
    V_reset=NN["Vr"], V_peak=NN["Vpeak"], a=NN["a"], b=NN["b"], tau_w=NN["tauw"],
    t_ref=NN["tref"], I_e=SY["I_ext"], tau_syn_ex=SY["tau"], tau_syn_in=SY["tau"],
)


def rss_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6


def peak_mb(base):
    return max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - base, 0.0)


def gpu_proc_mem_mb():
    """Device memory for this process, or NaN if it is not known. Disable preallocation in JAX."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=15)
        for line in out.splitlines():
            pid, memory = line.split(",")
            if pid.strip() == str(os.getpid()):
                return float(memory)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return float("nan")


def spike_trains(senders, times):
    order = np.argsort(senders, kind="stable")
    boundaries = np.flatnonzero(np.diff(senders[order])) + 1
    return np.split(times[order], boundaries)


def report_values(trains, *groups):
    """Mean rate over all neurons and mean CV over neurons with at least three spikes."""
    N = P["N_correctness"]
    total, cvs = 0, []
    for times in trains:
        total += len(times)
        if len(times) >= 3:
            isi = np.diff(np.sort(times))
            cvs.append(isi.std() / isi.mean())
    rate = total / (N * P["T_correctness"] / 1000.0)
    cv = float(np.mean(cvs)) if cvs else 0.0
    nedges = sum(len(pre) for pre, post, weight in groups)
    print(f"CORR {N} {rate} {cv} {nedges} {edge_checksum(*groups)}")


def _run(script, tag, *args):
    child = subprocess.run([sys.executable, script, *args], cwd=script.parent,
                           stdout=subprocess.PIPE, text=True, check=True)
    for line in child.stdout.splitlines():
        if line.startswith(tag + " "):
            print(f"  [{script.parent.name}] {line}")
            return line.split()[1:]
    raise RuntimeError(f"{script} {args} did not report {tag}")


def run_benchmark(devices, run_single, run_correctness):
    if len(sys.argv) > 1:
        if sys.argv[1] == "correctness":
            return run_correctness(P["N_correctness"])
        return run_single(sys.argv[1], int(sys.argv[2]))

    script = Path(sys.argv[0]).resolve()
    out = script.parent / "out"
    out.mkdir(exist_ok=True)
    with (out / "performance.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["simulator", "backend", "device", "N", "wall_s", "mem_mb"])
        for device in devices:
            for N in P["Ns"]:
                try:
                    writer.writerow(_run(script, "RESULT", device, str(N)))
                except subprocess.CalledProcessError as error:
                    print(error, file=sys.stderr)
    with (out / "values.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "rate_hz", "cv_isi", "nedges", "checksum"])
        writer.writerow(_run(script, "CORR", "correctness"))
