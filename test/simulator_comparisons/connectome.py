"""Zero-based, fixed in-degree wiring and signed edge checksum from spec.toml."""
from pathlib import Path

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

with Path(__file__).with_name("spec.toml").open("rb") as f:
    SPEC = tomllib.load(f)
NW, SY = SPEC["network"], SPEC["synapse"]

STEP = 0x9E3779B97F4A7C15


def _splitmix64(state):
    z = state + STEP
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def connectome(N, K=NW["K"], seed=NW["seed"]):
    """Draw K distinct sources per target in stream order, excluding the target."""
    if not 0 <= K < N:
        raise ValueError("fixed in-degree requires 0 <= K < N")
    pre = np.empty((N, K), dtype=np.int64)
    targets = np.arange(N, dtype=np.uint64)
    starts = _splitmix64(targets + seed)
    offsets = np.arange(K, dtype=np.uint64) * STEP
    # Bound temporary storage at the largest sizes. Sort a copy to find repeats.
    block = 8192
    for first in range(0, N, block):
        batch = slice(first, first + block)
        rows = pre[batch]
        states = starts[batch, None] + offsets
        rows[:] = _splitmix64(states) % N
        ordered = np.sort(rows)
        repeats = np.any(ordered[:, 1:] == ordered[:, :-1], axis=1)
        self_edges = np.any(rows == targets[batch, None], axis=1)
        for i in np.flatnonzero(repeats | self_edges):
            # Reserve the first key for self. Dictionaries keep first occurrences in draw order.
            chosen = dict.fromkeys([first + i, *rows[i].tolist()])
            while len(chosen) <= K:
                states[i] = states[i, -1] + offsets + STEP
                chosen.update(dict.fromkeys((_splitmix64(states[i]) % N).tolist()))
            rows[i] = list(chosen)[1:K + 1]
    return pre.ravel(), np.repeat(np.arange(N, dtype=np.int64), K)


def _sources(N):
    pre, post = connectome(N)
    return pre, post, pre < int(NW["ne_frac"] * N)


def signed_edges(N):
    pre, post, excitatory = _sources(N)
    return pre, post, np.where(excitatory, SY["GE"], -SY["GI"])


def projections(N):
    """Separate projections for simulators with a single weight per population."""
    pre, post, excitatory = _sources(N)
    for mask, weight in ((excitatory, SY["GE"]), (~excitatory, -SY["GI"])):
        yield pre[mask], post[mask], weight


def edge_checksum(*groups):
    """Sum hashes of (source, target, sign) over one or more signed projections."""
    total = 0
    for pre, post, weight in groups:
        key = (np.asarray(pre, dtype=np.uint64) << 32) | (np.asarray(post, dtype=np.uint64) << 1)
        key |= np.asarray(weight) < 0
        total += int(_splitmix64(key).sum())
    return f"{total % (1 << 64):016x}"
