"""TNR: gated working-memory slot matrix (small reference model).

Model
-----
A fixed ``slots x dim`` float32 matrix ``M`` plus one gate per slot (0..1).
Writing a pattern into a slot blends it with the old content using the gate:
``M[s] = gate * pattern + (1 - gate) * M[s]``. A gate of 1 overwrites; a gate
near 0 leaves the old pattern almost intact. Reading returns the slot whose
stored vector has the highest cosine similarity with the cue.

This is a hand-sized reference model for Phase 2B experiments, not a trained
neural network. All randomness comes from ``numpy.random.default_rng(seed)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector.astype(np.float32, copy=True)
    return (vector / norm).astype(np.float32)


@dataclass(frozen=True)
class Recall:
    slot: int
    similarity: float
    pattern: np.ndarray


class TNRMemory:
    """Gated slot matrix working memory."""

    def __init__(self, slots: int, dim: int) -> None:
        if slots <= 0 or dim <= 0:
            raise ValueError("slots and dim must be positive")
        self.slots = slots
        self.dim = dim
        self.matrix = np.zeros((slots, dim), dtype=np.float32)
        self.gates = np.zeros(slots, dtype=np.float32)
        self.occupied = np.zeros(slots, dtype=bool)
        self._next_slot = 0

    def footprint_bytes(self) -> int:
        """Logical array bytes held by the model (no interpreter overhead)."""
        return int(self.matrix.nbytes + self.gates.nbytes + self.occupied.nbytes)

    def write(
        self,
        pattern: np.ndarray,
        *,
        slot: int | None = None,
        gate: float = 1.0,
    ) -> int:
        """Write ``pattern`` into ``slot`` (or the next free/ring slot)."""
        pattern = np.asarray(pattern, dtype=np.float32)
        if pattern.shape != (self.dim,):
            raise ValueError(f"pattern shape {pattern.shape} != ({self.dim},)")
        gate = float(np.clip(gate, 0.0, 1.0))
        if slot is None:
            free = np.flatnonzero(~self.occupied)
            if free.size:
                slot = int(free[0])
            else:
                slot = self._next_slot
                self._next_slot = (self._next_slot + 1) % self.slots
        if not 0 <= slot < self.slots:
            raise ValueError(f"slot {slot} out of range 0..{self.slots - 1}")
        blended = gate * pattern + (1.0 - gate) * self.matrix[slot]
        self.matrix[slot] = _normalize(blended)
        self.gates[slot] = gate
        self.occupied[slot] = bool(np.linalg.norm(self.matrix[slot]) > 0.0)
        return slot

    def decay(self, factor: float) -> None:
        """Scale all stored vectors and gates by ``factor`` (0..1)."""
        factor = float(np.clip(factor, 0.0, 1.0))
        self.matrix *= factor
        self.gates *= factor
        self.occupied &= np.linalg.norm(self.matrix, axis=1) > 0.0

    def read(self, cue: np.ndarray, *, min_similarity: float = -1.0) -> Recall | None:
        """Return the best matching stored slot for ``cue``."""
        cue = _normalize(np.asarray(cue, dtype=np.float32))
        if cue.shape != (self.dim,):
            raise ValueError(f"cue shape {cue.shape} != ({self.dim},)")
        best_slot = -1
        best_similarity = -2.0
        for slot in range(self.slots):
            if not self.occupied[slot]:
                continue
            row = self.matrix[slot]
            norm = float(np.linalg.norm(row))
            similarity = 0.0 if norm == 0.0 else float(np.dot(row, cue) / norm)
            if similarity > best_similarity:
                best_similarity = similarity
                best_slot = slot
        if best_slot < 0 or best_similarity < min_similarity:
            return None
        return Recall(best_slot, best_similarity, self.matrix[best_slot].copy())


def random_patterns(count: int, dim: int, seed: int) -> np.ndarray:
    """Deterministic unit-norm float32 patterns."""
    rng = np.random.default_rng(seed)
    patterns = rng.standard_normal((count, dim), dtype=np.float32)
    norms = np.linalg.norm(patterns, axis=1, keepdims=True)
    return (patterns / np.maximum(norms, 1e-12)).astype(np.float32)


def tnr_capacity_task(
    seed: int,
    *,
    dim: int = 32,
    slot_counts: tuple[int, ...] = (2, 4, 8, 16),
) -> dict:
    """Task 1: delayed recall of exactly ``slots`` patterns vs overload (2x slots)."""
    results = []
    for slots in slot_counts:
        capacity_patterns = random_patterns(slots, dim, seed * 1000 + slots)
        memory = TNRMemory(slots, dim)
        for index, pattern in enumerate(capacity_patterns):
            assert memory.write(pattern, slot=index) == index
        # A no-op delay step (gate stays, matrix untouched) models the recall delay.
        exact_correct = 0
        for index, pattern in enumerate(capacity_patterns):
            recall = memory.read(pattern, min_similarity=0.99)
            if recall is not None and recall.slot == index and recall.similarity >= 0.99:
                exact_correct += 1

        overload_patterns = random_patterns(2 * slots, dim, seed * 1000 + 500 + slots)
        overload = TNRMemory(slots, dim)
        stored = [int(overload.write(pattern)) for pattern in overload_patterns]
        overload_correct = 0
        for index, pattern in enumerate(overload_patterns):
            recall = overload.read(pattern, min_similarity=0.99)
            if recall is not None and recall.slot == stored[index] and recall.similarity >= 0.99:
                overload_correct += 1
        results.append(
            {
                "slots": slots,
                "capacity_accuracy": exact_correct / slots,
                "overload_patterns": 2 * slots,
                "overload_accuracy": overload_correct / (2 * slots),
                "footprint_bytes": memory.footprint_bytes(),
            }
        )
    return {"task": "tnr_capacity", "seed": seed, "dim": dim, "rows": results}


def tnr_gating_task(seed: int, *, dim: int = 32, targets: int = 4) -> dict:
    """Task 2: gated distractor writes protect stored targets; ungated writes overwrite."""
    target_patterns = random_patterns(targets, dim, seed * 2000 + 1)
    distractors = random_patterns(targets, dim, seed * 2000 + 2)

    def run(gate: float) -> float:
        memory = TNRMemory(targets, dim)
        for index, pattern in enumerate(target_patterns):
            memory.write(pattern, slot=index, gate=1.0)
        for index, distractor in enumerate(distractors):
            memory.write(distractor, slot=index, gate=gate)
        correct = 0
        for index, pattern in enumerate(target_patterns):
            recall = memory.read(pattern, min_similarity=0.9)
            if recall is not None and recall.slot == index:
                correct += 1
        return correct / targets

    protected = run(0.1)
    overwritten = run(1.0)
    memory = TNRMemory(targets, dim)
    return {
        "task": "tnr_gating",
        "seed": seed,
        "dim": dim,
        "targets": targets,
        "protected_gate": 0.1,
        "protected_accuracy": protected,
        "ungated_gate": 1.0,
        "ungated_accuracy": overwritten,
        "footprint_bytes": memory.footprint_bytes(),
    }
