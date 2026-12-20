"""TNM: sparse associative temporal memory with decay (small reference model).

Model
-----
One sparse weight map per source token: ``weights[a][b]`` counts/weights how
often token ``b`` followed token ``a``. Observing a sequence first decays every
stored weight by ``decay`` (pruning entries below ``prune``), then adds ``lr``
to each observed transition. Prediction picks the highest weight successor
(ties broken by the lower token id).

Only nonzero entries are stored, so the logical footprint is
``entries * (4 + 4)`` bytes (token id + float32 weight) instead of a dense
``vocab * vocab * 4`` byte matrix. All randomness comes from
``numpy.random.default_rng(seed)``. This is a reference model, not a trained
network; reported numbers are for the tasks in this folder only.
"""

from __future__ import annotations

import numpy as np


class TNMNetwork:
    """Sparse transition memory with optional decay and pruning."""

    def __init__(
        self,
        vocab: int,
        *,
        decay: float = 1.0,
        prune: float = 0.0,
        lr: float = 1.0,
    ) -> None:
        if vocab <= 0:
            raise ValueError("vocab must be positive")
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        if prune < 0.0 or lr <= 0.0:
            raise ValueError("prune must be >= 0 and lr > 0")
        self.vocab = vocab
        self.decay = float(decay)
        self.prune = float(prune)
        self.lr = float(lr)
        self.weights: list[dict[int, float]] = [dict() for _ in range(vocab)]

    def entries(self) -> int:
        return sum(len(row) for row in self.weights)

    def logical_bytes(self) -> int:
        """Sparse id(4) + float32(4) per entry; interpreter overhead excluded."""
        return self.entries() * 8

    def dense_bytes(self) -> int:
        return self.vocab * self.vocab * 4

    def density(self) -> float:
        total = self.vocab * self.vocab
        return self.entries() / total if total else 0.0

    def mass(self) -> float:
        return float(sum(sum(row.values()) for row in self.weights))

    def decay_step(self, factor: float | None = None) -> None:
        """Multiply all stored weights by ``factor`` and prune small entries."""
        factor = self.decay if factor is None else float(factor)
        if not 0.0 <= factor <= 1.0:
            raise ValueError("decay factor must be in [0, 1]")
        for source in range(self.vocab):
            row = self.weights[source]
            if not row:
                continue
            kept: dict[int, float] = {}
            for target, weight in row.items():
                value = weight * factor
                if value >= self.prune and value > 0.0:
                    kept[target] = value
            self.weights[source] = kept

    def observe(self, sequence: list[int] | tuple[int, ...] | np.ndarray) -> None:
        """Decay then reinforce every consecutive pair in ``sequence``."""
        sequence = [int(token) for token in sequence]
        for token in sequence:
            if not 0 <= token < self.vocab:
                raise ValueError(f"token {token} out of range 0..{self.vocab - 1}")
        if self.decay < 1.0:
            self.decay_step()
        for source, target in zip(sequence, sequence[1:]):
            row = self.weights[source]
            value = row.get(target, 0.0) + self.lr
            if value >= self.prune and value > 0.0:
                row[target] = value
            elif target in row:
                del row[target]

    def predict(self, token: int) -> int | None:
        if not 0 <= token < self.vocab:
            raise ValueError(f"token {token} out of range 0..{self.vocab - 1}")
        row = self.weights[token]
        if not row:
            return None
        return max(row.items(), key=lambda item: (item[1], -item[0]))[0]


def _sequence_accuracy(network: TNMNetwork, sequences: list[list[int]]) -> float:
    correct = 0
    total = 0
    for sequence in sequences:
        for source, target in zip(sequence, sequence[1:]):
            total += 1
            if network.predict(source) == target:
                correct += 1
    return correct / total if total else 0.0


def _make_transition_sequences(
    seed: int,
    *,
    vocab: int,
    count: int,
    length: int,
    table: np.ndarray | None = None,
) -> tuple[list[list[int]], np.ndarray]:
    rng = np.random.default_rng(seed)
    if table is None:
        # Random successor table; every source token has one deterministic successor.
        table = rng.integers(0, vocab, size=vocab)
    sequences = []
    for _ in range(count):
        token = int(rng.integers(0, vocab))
        sequence = [token]
        for _ in range(length - 1):
            token = int(table[token])
            sequence.append(token)
        sequences.append(sequence)
    return sequences, table


def tnm_prediction_task(
    seed: int,
    *,
    vocab: int = 24,
    train_sequences: int = 32,
    test_sequences: int = 16,
    length: int = 24,
) -> dict:
    """Task 1: learn a seeded successor table and predict held-out transitions."""
    train, table = _make_transition_sequences(
        seed * 3000 + 1,
        vocab=vocab,
        count=train_sequences,
        length=length,
    )
    test, _ = _make_transition_sequences(
        seed * 3000 + 2,
        vocab=vocab,
        count=test_sequences,
        length=length,
        table=table,
    )
    network = TNMNetwork(vocab, decay=1.0, prune=1e-6)
    for sequence in train:
        network.observe(sequence)
    accuracy = _sequence_accuracy(network, test)
    baseline = 1.0 / vocab
    return {
        "task": "tnm_prediction",
        "seed": seed,
        "vocab": vocab,
        "train_sequences": train_sequences,
        "test_sequences": test_sequences,
        "length": length,
        "accuracy": accuracy,
        "uniform_baseline": baseline,
        "entries": network.entries(),
        "density": network.density(),
        "logical_bytes": network.logical_bytes(),
        "dense_bytes": network.dense_bytes(),
    }


def tnm_forgetting_task(
    seed: int,
    *,
    vocab: int = 16,
    epochs: int = 3,
    steps: tuple[int, ...] = (0, 5, 10, 20, 30),
) -> dict:
    """Task 2: forgetting curve -- decay shrinks mass, prunes entries, drops old recall."""
    base = list(range(vocab)) + [0]
    network = TNMNetwork(vocab, decay=1.0, prune=1e-6)
    # Seeded rotation of the cyclic sequence keeps seeds distinct but learnable.
    rng = np.random.default_rng(seed * 4000 + 1)
    offset = int(rng.integers(0, vocab))
    sequence = [(token + offset) % vocab for token in base]
    for _ in range(epochs):
        network.observe(sequence)
    initial_mass = network.mass()
    initial_entries = network.entries()
    initial_accuracy = _sequence_accuracy(network, [sequence])

    rows = []
    for factor in (0.75, 0.95):
        probe = TNMNetwork(vocab, decay=factor, prune=0.03)
        for _ in range(epochs):
            probe.observe(sequence)
        mass0 = probe.mass()
        done = 0
        for target_step in steps:
            while done < target_step:
                probe.decay_step()
                done += 1
            rows.append(
                {
                    "decay": factor,
                    "step": target_step,
                    "retained_mass": probe.mass() / mass0 if mass0 else 0.0,
                    "entries": probe.entries(),
                    "accuracy": _sequence_accuracy(probe, [sequence]),
                }
            )
    return {
        "task": "tnm_forgetting",
        "seed": seed,
        "vocab": vocab,
        "epochs": epochs,
        "steps": list(steps),
        "initial_mass": initial_mass,
        "initial_entries": initial_entries,
        "initial_accuracy": initial_accuracy,
        "rows": rows,
    }
