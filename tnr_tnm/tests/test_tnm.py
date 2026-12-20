import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tnm import TNMNetwork, tnm_forgetting_task, tnm_prediction_task


class TNMNetworkTests(unittest.TestCase):
    def test_observe_and_predict_cycle(self):
        network = TNMNetwork(4)
        for _ in range(2):
            network.observe([0, 1, 2, 3, 0])
        self.assertEqual(network.predict(0), 1)
        self.assertEqual(network.predict(1), 2)
        self.assertEqual(network.predict(2), 3)
        self.assertEqual(network.predict(3), 0)
        self.assertEqual(network.entries(), 4)
        self.assertLess(network.density(), 1.0)

    def test_unknown_source_returns_none(self):
        network = TNMNetwork(4)
        self.assertIsNone(network.predict(2))
        network.observe([2, 3])
        self.assertEqual(network.predict(2), 3)
        self.assertIsNone(network.predict(1))

    def test_tie_break_is_lower_token_id(self):
        network = TNMNetwork(4)
        network.observe([0, 3])
        network.observe([0, 2])
        self.assertEqual(network.predict(0), 2)

    def test_decay_prunes_and_keeps_prediction_until_pruned(self):
        network = TNMNetwork(4, decay=0.5, prune=0.2)
        network.observe([0, 1])
        self.assertEqual(network.predict(0), 1)
        self.assertEqual(network.entries(), 1)
        network.decay_step(0.5)  # weight 1.0 -> 0.5 (kept)
        self.assertEqual(network.entries(), 1)
        self.assertEqual(network.predict(0), 1)
        network.decay_step(0.5)  # 0.5 -> 0.25 (kept)
        self.assertEqual(network.entries(), 1)
        network.decay_step(0.5)  # 0.25 -> 0.125 (< prune 0.2) -> pruned
        self.assertEqual(network.entries(), 0)
        self.assertIsNone(network.predict(0))

    def test_decay_inside_observe_reduces_old_weights(self):
        network = TNMNetwork(3, decay=0.5, prune=0.0)
        network.observe([0, 1])
        network.observe([0, 2])
        # first weight 1.0 decayed to 0.5, second added 1.0
        self.assertEqual(network.predict(0), 2)
        self.assertAlmostEqual(network.weights[0][1], 0.5, places=6)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            TNMNetwork(0)
        with self.assertRaises(ValueError):
            TNMNetwork(4, decay=0.0)
        with self.assertRaises(ValueError):
            TNMNetwork(4, prune=-1.0)
        network = TNMNetwork(4)
        with self.assertRaises(ValueError):
            network.observe([0, 4])
        with self.assertRaises(ValueError):
            network.predict(-1)
        with self.assertRaises(ValueError):
            network.decay_step(1.5)

    def test_logical_and_dense_footprints(self):
        network = TNMNetwork(24)
        network.observe(list(range(24)) + [0])
        self.assertEqual(network.entries(), 24)
        self.assertEqual(network.logical_bytes(), 24 * 8)
        self.assertEqual(network.dense_bytes(), 24 * 24 * 4)
        self.assertLess(network.logical_bytes(), network.dense_bytes())

    def test_prediction_task_beats_baseline_and_is_sparse(self):
        for seed in range(3):
            result = tnm_prediction_task(seed)
            self.assertGreaterEqual(result["accuracy"], 0.9)
            self.assertGreater(result["accuracy"], result["uniform_baseline"] * 5)
            self.assertLess(result["density"], 0.25)
            self.assertLess(result["logical_bytes"], result["dense_bytes"])

    def test_forgetting_task_decay_reduces_mass_and_strong_decay_prunes(self):
        result = tnm_forgetting_task(0)
        self.assertEqual(result["initial_accuracy"], 1.0)
        rows = result["rows"]
        strong = [row for row in rows if row["decay"] == 0.75]
        mild = [row for row in rows if row["decay"] == 0.95]
        self.assertGreater(strong[1]["retained_mass"], 0.0)
        self.assertLess(strong[-1]["retained_mass"], strong[0]["retained_mass"])
        # Strong decay loses all entries by step 30; mild decay keeps them.
        self.assertEqual(strong[-1]["entries"], 0.0)
        self.assertEqual(strong[-1]["accuracy"], 0.0)
        self.assertGreater(mild[-1]["entries"], 0.0)
        self.assertEqual(mild[-1]["accuracy"], 1.0)
        masses = [row["retained_mass"] for row in mild]
        self.assertEqual(masses, sorted(masses, reverse=True))

    def test_same_seed_is_deterministic(self):
        self.assertEqual(tnm_prediction_task(2), tnm_prediction_task(2))
        self.assertEqual(tnm_forgetting_task(2), tnm_forgetting_task(2))


if __name__ == "__main__":
    unittest.main()
