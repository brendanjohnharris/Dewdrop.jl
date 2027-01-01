"""Check the vectorized draws against the scalar algorithm in spec.toml."""
import unittest

import numpy as np

from connectome import SPEC, connectome, edge_checksum, projections, signed_edges


def reference(N, K, seed):
    mask = (1 << 64) - 1

    def splitmix64(state):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31), state

    for j in range(N):
        state, _ = splitmix64(seed + j)
        chosen = set()
        while len(chosen) < K:
            z, state = splitmix64(state)
            i = z % N
            if i != j and i not in chosen:
                chosen.add(i)
                yield i, j


class ConnectomeTest(unittest.TestCase):
    def test_draw_order(self):
        for N, K in [(101, 100), (128, 100), (1000, 100), (8193, 7)]:
            with self.subTest(N=N, K=K):
                pre, post = connectome(N, K, 1234)
                expected = np.array(list(reference(N, K, 1234)))
                np.testing.assert_array_equal(pre, expected[:, 0])
                np.testing.assert_array_equal(post, expected[:, 1])

    def test_impossible_degree(self):
        with self.assertRaises(ValueError):
            connectome(100, 100, 1234)

    def test_signed_edges(self):
        ref = SPEC["connectome"]
        N = ref["reference_N"]
        self.assertEqual(edge_checksum(signed_edges(N)), ref["reference_checksum"])
        self.assertEqual(edge_checksum(*projections(N)), ref["reference_checksum"])


if __name__ == "__main__":
    unittest.main()
