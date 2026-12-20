import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from tnr import TNRMemory, random_patterns, tnr_capacity_task, tnr_gating_task


class TNRMemoryTests(unittest.TestCase):
    def test_write_and_read_exact_pattern(self):
        memory = TNRMemory(slots=4, dim=8)
        patterns = random_patterns(4, 8, seed=7)
        for index, pattern in enumerate(patterns):
            self.assertEqual(memory.write(pattern, slot=index), index)
        self.assertGreater(memory.gates.sum(), 0.0)
        for index, pattern in enumerate(patterns):
            recall = memory.read(pattern, min_similarity=0.99)
            self.assertIsNotNone(recall)
            self.assertEqual(recall.slot, index)
            self.assertAlmostEqual(recall.similarity, 1.0, places=5)

    def test_gate_protects_against_distractor(self):
        memory = TNRMemory(slots=2, dim=8)
        target = random_patterns(1, 8, seed=1)[0]
        distractor = random_patterns(1, 8, seed=2)[0]
        memory.write(target, slot=0, gate=1.0)
        memory.write(distractor, slot=0, gate=0.1)
        recall = memory.read(target)
        self.assertEqual(recall.slot, 0)
        self.assertGreater(recall.similarity, 0.95)

    def test_ungated_overwrite_replaces_pattern(self):
        memory = TNRMemory(slots=1, dim=8)
        first = np.eye(8, dtype=np.float32)[0]
        second = np.eye(8, dtype=np.float32)[1]
        memory.write(first, slot=0, gate=1.0)
        memory.write(second, slot=0, gate=1.0)
        recall = memory.read(second)
        self.assertEqual(recall.slot, 0)
        self.assertGreater(recall.similarity, 0.99)
        old = memory.read(first)
        self.assertLess(old.similarity, 0.5)

    def test_zero_gate_write_leaves_old_pattern_intact(self):
        memory = TNRMemory(slots=1, dim=8)
        first = np.eye(8, dtype=np.float32)[0]
        second = np.eye(8, dtype=np.float32)[1]
        memory.write(first, slot=0, gate=1.0)
        memory.write(second, slot=0, gate=0.0)
        recall = memory.read(first)
        self.assertIsNotNone(recall)
        self.assertEqual(recall.slot, 0)
        self.assertAlmostEqual(recall.similarity, 1.0, places=5)

    def test_decay_reduces_gates_and_eventually_erases(self):
        memory = TNRMemory(slots=1, dim=4)
        memory.write(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), slot=0, gate=1.0)
        memory.decay(0.5)
        self.assertAlmostEqual(float(memory.gates[0]), 0.5, places=6)
        memory.decay(0.0)
        self.assertEqual(float(memory.gates[0]), 0.0)
        self.assertIsNone(memory.read(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)))

    def test_invalid_shapes_and_configs_are_rejected(self):
        with self.assertRaises(ValueError):
            TNRMemory(0, 4)
        with self.assertRaises(ValueError):
            TNRMemory(2, 4).write(np.zeros(3, dtype=np.float32))
        memory = TNRMemory(2, 4)
        with self.assertRaises(ValueError):
            memory.write(np.zeros(4, dtype=np.float32), slot=2)
        with self.assertRaises(ValueError):
            memory.read(np.zeros(5, dtype=np.float32))

    def test_capacity_task_full_slots_recall_and_overload_drops(self):
        result = tnr_capacity_task(seed=0, slot_counts=(4,))
        row = result["rows"][0]
        self.assertEqual(row["capacity_accuracy"], 1.0)
        self.assertEqual(row["overload_accuracy"], 0.5)
        self.assertGreater(row["footprint_bytes"], 0)

    def test_gating_task_protected_beats_ungated(self):
        result = tnr_gating_task(seed=0)
        self.assertEqual(result["protected_accuracy"], 1.0)
        self.assertEqual(result["ungated_accuracy"], 0.0)

    def test_same_seed_is_deterministic(self):
        self.assertEqual(tnr_capacity_task(3), tnr_capacity_task(3))
        self.assertEqual(tnr_gating_task(3), tnr_gating_task(3))


if __name__ == "__main__":
    unittest.main()
