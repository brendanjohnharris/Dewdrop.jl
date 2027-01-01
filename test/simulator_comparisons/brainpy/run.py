"""
BrainPy AdEx on JAX. GPU runs need BRAINEVENT_NVCC_PATH.

    python run.py                  # sweep and statistics
    python run.py <cpu|gpu> <N>
    python run.py correctness
"""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison import DT, NN, P, gpu_proc_mem_mb, peak_mb, report_values, rss_mb, run_benchmark
from connectome import SY, projections


def make_net(N):
    import brainpy as bp
    # AdEx (BrainPy AdExIF): R = 1/gL, tau = C/gL
    adex = dict(V_rest=NN["EL"], V_reset=NN["Vr"], V_th=NN["Vpeak"], V_T=NN["VT"], delta_T=NN["dT"],
                a=NN["a"], b=NN["b"], tau=NN["C"] / NN["gL"], tau_w=NN["tauw"], R=1.0 / NN["gL"])

    class EINet(bp.DynSysGroup):
        def __init__(self):
            super().__init__()
            self.neu = bp.neurons.AdExIF(N, V_initializer=bp.init.Uniform(-70.0, -50.0), **adex)
            self.synE, self.synI = (
                bp.synapses.Exponential(self.neu, self.neu, bp.conn.IJConn(i=pre, j=post),
                                        output=bp.synouts.CUBA(), g_max=weight, tau=SY["tau"],
                                        delay_step=SY["delay_steps"])
                for pre, post, weight in projections(N)
            )

        def update(self):
            self.synE(); self.synI()
            self.neu.input += SY["I_ext"]
            self.neu()
            return self.neu.spike.value

    return EINet()


def run_single(device, N):
    import brainpy as bp
    import brainpy.math as bm
    bm.set_dt(DT)
    base = rss_mb()
    net = make_net(N)
    runner = bp.DSRunner(net, monitors=[], dt=DT, progress_bar=False)
    runner.run(P["T"])                                       # warmup (JIT this scan length)
    _ = np.asarray(net.neu.V.value)
    t0 = time.perf_counter()
    runner.run(P["T"])
    _ = np.asarray(net.neu.V.value)
    wall = time.perf_counter() - t0
    mem = gpu_proc_mem_mb() if device == "gpu" else peak_mb(base)
    print(f"RESULT brainpy jax {device} {N} {wall} {mem}")


def edges(synapse):
    csr = synapse.comm
    counts = np.diff(np.asarray(csr.indptr))
    return np.repeat(np.arange(len(counts)), counts), np.asarray(csr.indices), np.asarray(csr.weight)


def run_correctness(N):
    import brainpy as bp
    import brainpy.math as bm
    bm.set_dt(DT)
    net = make_net(N)
    runner = bp.DSRunner(net, monitors={"spike": net.neu.spike}, dt=DT, progress_bar=False)
    runner.run(P["T_correctness"])
    spikes = np.asarray(runner.mon["spike"])
    trains = (np.flatnonzero(row) * DT for row in spikes.T)
    report_values(trains, edges(net.synE), edges(net.synI))


if __name__ == "__main__":
    # Select the device before the child imports JAX. Measure only the GPU memory in use.
    os.environ["JAX_PLATFORMS"] = "cuda" if sys.argv[1:2] == ["gpu"] else "cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    run_benchmark(("cpu", "gpu"), run_single, run_correctness)
