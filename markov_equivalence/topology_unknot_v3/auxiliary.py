"""Cached Alexander targets and auxiliary regression utilities."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from core.permutation import num_components
from markov_equivalence.comparison.invariants import (
    alexander_feature_from_fingerprint,
    alexander_fingerprint,
)
from markov_equivalence.unknot.data import MAX_GENERATOR, _encode_word


def _word_hash(word):
    payload = json.dumps(list(map(int, word)), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parity_compatible_length(
        strands, requested, minimum_length, maximum_length):
    """Make word parity compatible with an n-cycle closure permutation."""
    required_parity = (strands - 1) % 2
    if requested % 2 == required_parity:
        return requested
    if requested + 1 <= maximum_length:
        return requested + 1
    if requested - 1 >= minimum_length:
        return requested - 1
    raise ValueError("length bounds contain no parity-compatible word")


def _random_knot_word(
        rng, minimum_length, maximum_length, maximum_strands,
        attempt_budget=10_000):
    if maximum_strands < 2 or maximum_strands > MAX_GENERATOR + 1:
        raise ValueError("maximum_strands is outside model support")
    for _ in range(attempt_budget):
        strands = rng.randint(2, maximum_strands)
        requested = rng.randint(
            max(minimum_length, strands - 1), maximum_length)
        length = _parity_compatible_length(
            strands, requested, max(minimum_length, strands - 1),
            maximum_length)
        word = tuple(
            rng.choice((-1, 1)) * rng.randint(1, strands - 1)
            for _ in range(length)
        )
        if num_components(word, strands) == 1:
            return word
    raise RuntimeError("failed to sample a knot closure within attempt budget")


def _random_knot_word_at_index(
        rng, minimum_length, maximum_length, braid_index,
        attempt_budget=10_000):
    """Sample a knot closure whose minimal word support is exactly ``B_n``."""
    braid_index = int(braid_index)
    if braid_index < 2 or braid_index > MAX_GENERATOR + 1:
        raise ValueError("braid index is outside model support")
    lower = max(int(minimum_length), braid_index - 1)
    upper = int(maximum_length)
    if upper < lower:
        raise ValueError("length bounds cannot represent the braid index")
    for _ in range(attempt_budget):
        requested = rng.randint(lower, upper)
        length = _parity_compatible_length(
            braid_index, requested, lower, upper)
        word = tuple(
            rng.choice((-1, 1)) * rng.randint(1, braid_index - 1)
            for _ in range(length)
        )
        if max(map(abs, word)) != braid_index - 1:
            continue
        if num_components(word, braid_index) == 1:
            return word
    raise RuntimeError(
        "failed to sample a knot closure at the requested braid index")


def build_alexander_corpus(
        examples, seed=42, minimum_length=5, maximum_length=30,
        maximum_strands=6, coefficient_width=31,
        validation_fraction=0.2):
    """Generate unique random knot closures with exact cached targets."""
    if examples < 10:
        raise ValueError("examples must be at least 10")
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be between 0.05 and 0.5")
    if minimum_length <= 0 or maximum_length < minimum_length:
        raise ValueError("invalid length bounds")
    rng = random.Random(seed)
    rows = []
    seen = set()
    attempts = 0
    maximum_attempts = examples * 100
    while len(rows) < examples and attempts < maximum_attempts:
        attempts += 1
        word = _random_knot_word(
            rng, minimum_length, maximum_length, maximum_strands)
        digest = _word_hash(word)
        if digest in seen:
            continue
        try:
            fingerprint = alexander_fingerprint(word)
            target = alexander_feature_from_fingerprint(
                fingerprint, width=coefficient_width)
        except (ArithmeticError, ValueError):
            continue
        seen.add(digest)
        rows.append({
            "example_id": digest,
            "word": list(word),
            "length": len(word),
            "strands": max(map(abs, word)) + 1,
            "alexander_fingerprint": list(fingerprint),
            "target": list(map(float, target)),
            "coefficient_mask": [
                1.0 if index < len(fingerprint) else 0.0
                for index in range(coefficient_width)
            ],
        })
    if len(rows) != examples:
        raise RuntimeError(
            f"generated only {len(rows)}/{examples} auxiliary examples")
    rng.shuffle(rows)
    validation_count = max(1, round(examples * validation_fraction))
    validation_count = min(validation_count, examples - 1)
    validation = rows[:validation_count]
    train = rows[validation_count:]
    overlap = (
        {row["example_id"] for row in train}
        & {row["example_id"] for row in validation}
    )
    if overlap:
        raise AssertionError("auxiliary train/validation word overlap")
    return {
        "protocol": "random_knot_alexander_auxiliary_v1",
        "configuration": {
            "examples": examples,
            "seed": seed,
            "minimum_length": minimum_length,
            "maximum_length": maximum_length,
            "maximum_strands": maximum_strands,
            "coefficient_width": coefficient_width,
            "validation_fraction": validation_fraction,
        },
        "metadata": {
            "generation_attempts": attempts,
            "train_examples": len(train),
            "validation_examples": len(validation),
            "exact_word_overlap": 0,
            "unique_fingerprints": len({
                tuple(row["alexander_fingerprint"]) for row in rows}),
        },
        "splits": {"train": train, "validation": validation},
    }


def save_alexander_corpus(corpus, path, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(corpus, indent=2) + "\n")
    return path


def load_alexander_corpus(path):
    artifact = json.loads(Path(path).read_text())
    if artifact.get("protocol") != "random_knot_alexander_auxiliary_v1":
        raise ValueError("unsupported Alexander corpus protocol")
    train_ids = {
        row["example_id"] for row in artifact["splits"]["train"]}
    validation_ids = {
        row["example_id"] for row in artifact["splits"]["validation"]}
    if train_ids & validation_ids:
        raise ValueError("Alexander corpus has split overlap")
    return artifact


class AlexanderAuxiliaryDataset(Dataset):
    def __init__(self, rows, maximum_length=30):
        self.rows = list(rows)
        self.maximum_length = int(maximum_length)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        word, mask = _encode_word(row["word"], self.maximum_length)
        return {
            "word": word,
            "word_mask": mask,
            "target": torch.tensor(row["target"], dtype=torch.float32),
            "coefficient_mask": torch.tensor(
                row["coefficient_mask"], dtype=torch.float32),
        }


class AlexanderAuxiliaryHead(nn.Module):
    def __init__(self, embedding_dimension=32, hidden_dimension=64,
                 coefficient_width=31):
        super().__init__()
        self.coefficient_width = int(coefficient_width)
        self.output_dimension = self.coefficient_width + 2
        self.network = nn.Sequential(
            nn.Linear(embedding_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, self.output_dimension),
        )

    def forward(self, embedding):
        return self.network(embedding)


@dataclass(frozen=True)
class AlexanderLossBreakdown:
    total: torch.Tensor
    coefficients: torch.Tensor
    metadata: torch.Tensor


def masked_alexander_loss(
        prediction, target, coefficient_mask, padding_weight=0.1):
    """Regress real coefficients without letting padded zeros dominate."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    width = coefficient_mask.shape[-1]
    if prediction.shape[-1] != width + 2:
        raise ValueError("target width does not match coefficient mask")
    weights = coefficient_mask + padding_weight * (1.0 - coefficient_mask)
    squared = (prediction[..., :width] - target[..., :width]).square()
    coefficient_loss = (squared * weights).sum() / weights.sum().clamp_min(1)
    metadata_loss = torch.mean(
        (prediction[..., width:] - target[..., width:]).square())
    total = coefficient_loss + 0.25 * metadata_loss
    return AlexanderLossBreakdown(total, coefficient_loss, metadata_loss)
