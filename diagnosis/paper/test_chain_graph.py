"""Checks for pairwise diagnostics, split-chain drift and graph interpretation."""
import os
import unittest

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from core import pairwise_pointwise_rhat, pointwise_rhat
from section4_chain_graph import graph_stats


class ChainGraphTests(unittest.TestCase):
    def test_two_well_separated_groups(self):
        rng = np.random.default_rng(193)
        draws = rng.normal(size=(4, 1800, 2))
        draws[2:] += 6
        pairs, values = pairwise_pointwise_rhat(draws)
        self.assertEqual(values.shape, (6, 2))
        np.testing.assert_allclose(values[0], pointwise_rhat(draws[[0, 1]]))
        stats = graph_stats(4, pairs, (values < 1.01).all(axis=1))
        self.assertEqual(stats["components"], "1,2|3,4")
        self.assertEqual(stats["n_groups"], 2)
        self.assertEqual(stats["n_isolated"], 0)
        self.assertEqual(stats["n_nonclique_components"], 0)

    def test_common_drift_is_not_agreement(self):
        rng = np.random.default_rng(12)
        draws = rng.normal(scale=.1, size=(2, 1800, 1))
        draws += np.linspace(-4, 4, 1800)[None, :, None]
        _, values = pairwise_pointwise_rhat(draws)
        self.assertGreater(values[0, 0], 1.1)

    def test_connected_does_not_mean_all_pairs_agree(self):
        pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        stats = graph_stats(4, pairs, np.array([1, 0, 0, 1, 0, 0], dtype=bool))
        self.assertEqual(stats["component_sizes"], "3+1")
        self.assertEqual(stats["n_nonclique_components"], 1)
        self.assertFalse(stats["is_complete"])
        isolated = graph_stats(4, pairs, np.zeros(6, dtype=bool))
        self.assertEqual(isolated["n_components"], 4)
        self.assertEqual(isolated["n_groups"], 0)
        self.assertEqual(isolated["n_isolated"], 4)

    def test_bad_draws_are_rejected(self):
        with self.assertRaises(ValueError):
            pairwise_pointwise_rhat(np.zeros((1, 20, 3)))
        with self.assertRaises(ValueError):
            pairwise_pointwise_rhat(np.full((2, 20, 3), np.nan))


if __name__ == "__main__":
    unittest.main()
