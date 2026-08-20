"""Headroom audit for lucas-laird/MatrixNet's committed S10 experiment.

The upstream notebook randomly splits word rows, even though many words
evaluate to the same permutation.  This audit reproduces its committed
checkpoint, isolates test permutations absent from training, and compares it
with an architecture-free lexical control on the same rows.  The primary unit
is a distinct S10 element, not a word spelling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from torch import nn
from torch.utils.data import Dataset, Subset


ORDERS = np.asarray(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 20, 21, 30],
    dtype=np.int64,
)
ORDER_TO_CLASS = {int(order): i for i, order in enumerate(ORDERS)}
PROTOCOL = "matrixnet_s10_committed_checkpoint_headroom_v1"


# These minimal classes allow weights_only=True to reconstruct the committed
# torch.utils.data.Subset objects without executing an unrestricted pickle.
class onehot_transform:  # noqa: N801 - names must match the notebook pickle
    def __init__(self, num_generators: int = 10):
        self.num_generators = num_generators


class target_prob_transform:  # noqa: N801
    def __init__(self, classes: int):
        self.classes = classes


class Sn_Dataset(Dataset):  # noqa: N801
    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, idx: int) -> Any:
        return self.data_list[idx]


class CommittedS10MatrixNet(nn.Module):
    """Source-compatible CPU evaluator for the committed notebook model."""

    def __init__(self) -> None:
        super().__init__()
        self.activation = nn.SiLU()
        self.res_activation = nn.SiLU()
        self.resinput = nn.Linear(10, 128)
        self.reslayers = nn.ModuleList([nn.Linear(128, 128) for _ in range(2)])
        self.resout = nn.Linear(128, 100)
        self.input = nn.Linear(100, 256)
        self.layers = nn.ModuleList([nn.Linear(256, 256) for _ in range(2)])
        self.out = nn.Linear(256, 16)

    def generator_matrices(self) -> torch.Tensor:
        x = self.resinput(torch.eye(10))
        for layer in self.reslayers:
            x = self.res_activation(layer(x))
        return torch.matrix_exp(self.resout(x).reshape(-1, 10, 10))

    def classify_products(self, matrices: torch.Tensor) -> torch.Tensor:
        x = self.input(matrices.reshape(-1, 100))
        for layer in self.layers:
            x = self.activation(layer(x))
        return self.out(x)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adjacent_word_permutations(words: np.ndarray, degree: int = 10) -> np.ndarray:
    """Evaluate words with symbol 0=identity and k=(k-1,k), 1<=k<degree."""
    words = np.asarray(words)
    if words.ndim != 2:
        raise ValueError("words must have shape (rows, word_length)")
    if words.size and (int(words.min()) < 0 or int(words.max()) >= degree):
        raise ValueError("generator symbol outside the adjacent-transposition range")
    permutations = np.tile(
        np.arange(degree, dtype=np.uint8), (words.shape[0], 1)
    )
    all_rows = np.arange(words.shape[0])
    for position in range(words.shape[1]):
        letters = words[:, position]
        for generator in range(1, degree):
            rows = all_rows[letters == generator]
            if rows.size == 0:
                continue
            left = permutations[rows, generator - 1].copy()
            permutations[rows, generator - 1] = permutations[rows, generator]
            permutations[rows, generator] = left
    return permutations


def permutation_orders(permutations: np.ndarray) -> np.ndarray:
    """Return the lcm of cycle lengths for each one-line permutation."""
    permutations = np.asarray(permutations)
    if permutations.ndim != 2:
        raise ValueError("permutations must have shape (rows, degree)")
    degree = permutations.shape[1]
    result = np.empty(permutations.shape[0], dtype=np.int64)
    expected = np.arange(degree)
    for row_index, permutation in enumerate(permutations):
        if not np.array_equal(np.sort(permutation), expected):
            raise ValueError("row is not a permutation")
        seen = np.zeros(degree, dtype=bool)
        order = 1
        for start in range(degree):
            if seen[start]:
                continue
            cursor = start
            cycle_length = 0
            while not seen[cursor]:
                seen[cursor] = True
                cursor = int(permutation[cursor])
                cycle_length += 1
            order = math.lcm(order, cycle_length)
        result[row_index] = order
    return result


def lexical_features(words: np.ndarray, num_generators: int = 10) -> np.ndarray:
    """Position, unigram-count, and adjacent-bigram spelling features."""
    words = np.asarray(words, dtype=np.int64)
    if words.ndim != 2:
        raise ValueError("words must have shape (rows, word_length)")
    if words.size and (
        int(words.min()) < 0 or int(words.max()) >= num_generators
    ):
        raise ValueError("word contains an out-of-range generator")
    rows, length = words.shape
    positional = np.eye(num_generators, dtype=np.uint8)[words].reshape(rows, -1)
    unigrams = np.zeros((rows, num_generators), dtype=np.uint8)
    row_ids = np.repeat(np.arange(rows), length)
    np.add.at(unigrams, (row_ids, words.reshape(-1)), 1)
    bigrams = np.zeros((rows, num_generators * num_generators), dtype=np.uint8)
    if length > 1:
        codes = words[:, :-1] * num_generators + words[:, 1:]
        bigram_rows = np.repeat(np.arange(rows), length - 1)
        np.add.at(bigrams, (bigram_rows, codes.reshape(-1)), 1)
    return np.concatenate((positional, unigrams, bigrams), axis=1)


def _load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as handle:
        payload = json.load(handle)
    rows = payload["data"]
    words = np.asarray([row[0] for row in rows], dtype=np.int64)
    labels = np.asarray(
        [ORDER_TO_CLASS[int(row[1])] for row in rows], dtype=np.int64
    )
    return words, labels


def _load_split_indices(train_path: Path, test_path: Path) -> tuple[np.ndarray, np.ndarray]:
    safe = [Subset, Sn_Dataset, onehot_transform, target_prob_transform]
    with torch.serialization.safe_globals(safe):
        train = torch.load(train_path, map_location="cpu", weights_only=True)
        test = torch.load(test_path, map_location="cpu", weights_only=True)
    return (
        np.asarray(train.indices, dtype=np.int64),
        np.asarray(test.indices, dtype=np.int64),
    )


def _checkpoint_logits(
    words: np.ndarray,
    checkpoint_path: Path,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    model = CommittedS10MatrixNet().eval()
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        generators = model.generator_matrices()
        for start in range(0, len(words), batch_size):
            word_batch = torch.from_numpy(words[start : start + batch_size])
            products = generators[word_batch[:, 0]]
            for position in range(1, word_batch.shape[1]):
                products = torch.bmm(products, generators[word_batch[:, position]])
            chunks.append(model.classify_products(products).numpy())
        identity = torch.eye(10)
        residuals = {
            "identity_symbol": float(torch.linalg.norm(generators[0] - identity)),
            "involution_max": max(
                float(torch.linalg.norm(generators[i] @ generators[i] - identity))
                for i in range(1, 10)
            ),
            "adjacent_relation_max": max(
                float(
                    torch.linalg.norm(
                        generators[i] @ generators[i + 1] @ generators[i]
                        - generators[i + 1] @ generators[i] @ generators[i + 1]
                    )
                )
                for i in range(1, 9)
            ),
            "far_commutation_max": max(
                float(
                    torch.linalg.norm(
                        generators[i] @ generators[j]
                        - generators[j] @ generators[i]
                    )
                )
                for i in range(1, 10)
                for j in range(i + 2, 10)
            ),
        }
    return np.concatenate(chunks), residuals


def _aggregate_by_element(
    permutations: np.ndarray,
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    elements, inverse = np.unique(permutations, axis=0, return_inverse=True)
    element_labels = np.full(len(elements), -1, dtype=np.int64)
    aggregated: dict[str, np.ndarray] = {}
    counts = np.bincount(inverse, minlength=len(elements)).astype(np.float64)
    for row_index, element_index in enumerate(inverse):
        label = int(labels[row_index])
        previous = int(element_labels[element_index])
        if previous not in (-1, label):
            raise ValueError("one group element has inconsistent labels")
        element_labels[element_index] = label
    for name, values in scores.items():
        values = np.asarray(values, dtype=np.float64)
        sums = np.zeros((len(elements), values.shape[1]), dtype=np.float64)
        np.add.at(sums, inverse, values)
        aggregated[name] = sums / counts[:, None]
    return element_labels, aggregated, counts.astype(np.int64)


def _accuracy_record(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    predictions = scores.argmax(axis=1)
    correct = predictions == labels
    recalls = [
        float(correct[labels == label].mean()) for label in np.unique(labels)
    ]
    return {
        "n": int(len(labels)),
        "accuracy": float(correct.mean()),
        "balanced_accuracy_present_classes": float(np.mean(recalls)),
        "correct": int(correct.sum()),
        "correct_vector": correct,
    }


def _paired_bootstrap(
    candidate: np.ndarray,
    baseline: np.ndarray,
    seed: int,
    resamples: int,
) -> dict[str, float]:
    candidate = np.asarray(candidate, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    if candidate.shape != baseline.shape:
        raise ValueError("paired vectors must have identical shape")
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=np.float64)
    chunk_size = 128
    for start in range(0, resamples, chunk_size):
        stop = min(start + chunk_size, resamples)
        sampled = rng.integers(0, len(candidate), size=(stop - start, len(candidate)))
        differences[start:stop] = (
            candidate[sampled].mean(axis=1) - baseline[sampled].mean(axis=1)
        )
    return {
        "observed_difference": float(candidate.mean() - baseline.mean()),
        "ci95_low": float(np.quantile(differences, 0.025)),
        "ci95_high": float(np.quantile(differences, 0.975)),
        "resamples": int(resamples),
        "seed": int(seed),
    }


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    data_path = Path(args.data).resolve()
    train_path = Path(args.train_split).resolve()
    test_path = Path(args.test_split).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    words, labels = _load_dataset(data_path)
    train_indices, test_indices = _load_split_indices(train_path, test_path)
    if np.intersect1d(train_indices, test_indices).size:
        raise ValueError("saved train and test row indices overlap")

    permutations = adjacent_word_permutations(words)
    unique_elements, inverse = np.unique(permutations, axis=0, return_inverse=True)
    exact_orders = permutation_orders(unique_elements)
    element_labels = np.empty(len(unique_elements), dtype=np.int64)
    for element_index, order in enumerate(exact_orders):
        element_labels[element_index] = ORDER_TO_CLASS[int(order)]
    if not np.array_equal(element_labels[inverse], labels):
        raise ValueError("stored labels disagree with exact permutation orders")

    train_element_ids = np.unique(inverse[train_indices])
    test_seen = np.isin(inverse[test_indices], train_element_ids)
    unseen_test_indices = test_indices[~test_seen]
    majority_class = int(np.bincount(labels[train_indices], minlength=16).argmax())

    matrixnet_test_logits, residuals = _checkpoint_logits(
        words[test_indices], checkpoint_path, args.batch_size
    )
    features = lexical_features(words)
    lexical = ExtraTreesClassifier(
        n_estimators=args.n_estimators,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=args.control_seed,
        n_jobs=-1,
    )
    lexical.fit(features[train_indices], labels[train_indices])
    lexical_test_probabilities = lexical.predict_proba(features[test_indices])
    if not np.array_equal(lexical.classes_, np.arange(16)):
        raise ValueError("lexical control did not observe all 16 classes")

    majority_scores = np.zeros((len(test_indices), 16), dtype=np.float64)
    majority_scores[:, majority_class] = 1.0
    row_records: dict[str, Any] = {}
    for name, scores in {
        "matrixnet": matrixnet_test_logits,
        "lexical_extratrees": lexical_test_probabilities,
        "majority": majority_scores,
    }.items():
        record = _accuracy_record(labels[test_indices], scores)
        record.pop("correct_vector")
        row_records[name] = record

    unseen_row_mask = ~test_seen
    unseen_labels, unseen_scores, spellings_per_element = _aggregate_by_element(
        permutations[unseen_test_indices],
        labels[unseen_test_indices],
        {
            "matrixnet": matrixnet_test_logits[unseen_row_mask],
            "lexical_extratrees": lexical_test_probabilities[unseen_row_mask],
            "majority": majority_scores[unseen_row_mask],
        },
    )
    element_records: dict[str, Any] = {}
    correct_vectors: dict[str, np.ndarray] = {}
    for name, scores in unseen_scores.items():
        record = _accuracy_record(unseen_labels, scores)
        correct_vectors[name] = record.pop("correct_vector")
        element_records[name] = record

    bootstrap = _paired_bootstrap(
        correct_vectors["matrixnet"],
        correct_vectors["lexical_extratrees"],
        args.bootstrap_seed,
        args.bootstrap_resamples,
    )
    lexical_accuracy = element_records["lexical_extratrees"]["accuracy"]
    matrixnet_accuracy = element_records["matrixnet"]["accuracy"]
    oracle_headroom = 1.0 - lexical_accuracy
    captured_headroom = (
        (matrixnet_accuracy - lexical_accuracy) / oracle_headroom
        if oracle_headroom > 0
        else 0.0
    )
    gates = {
        "minimum_unseen_elements": len(unseen_labels) >= args.min_unseen_elements,
        "material_oracle_headroom": oracle_headroom >= args.min_oracle_headroom,
        "minimum_matrixnet_gain": (
            matrixnet_accuracy - lexical_accuracy >= args.min_matrixnet_gain
        ),
        "paired_ci_excludes_zero": bootstrap["ci95_low"] > 0.0,
        "all_pass": False,
    }
    gates["all_pass"] = bool(all(value for key, value in gates.items() if key != "all_pass"))

    report = {
        "protocol": PROTOCOL,
        "upstream": {
            "repository": "https://github.com/lucas-laird/MatrixNet",
            "commit": "c6456c2b420bece15730ab4fa3ea69a990b21cb9",
        },
        "artifacts": {
            "data": {"path": str(data_path), "sha256": sha256_file(data_path)},
            "train_split": {"path": str(train_path), "sha256": sha256_file(train_path)},
            "test_split": {"path": str(test_path), "sha256": sha256_file(test_path)},
            "checkpoint": {
                "path": str(checkpoint_path),
                "sha256": sha256_file(checkpoint_path),
            },
        },
        "data_audit": {
            "rows": int(len(words)),
            "word_length": int(words.shape[1]),
            "unique_elements": int(len(unique_elements)),
            "train_rows": int(len(train_indices)),
            "test_rows": int(len(test_indices)),
            "test_rows_seen_in_train_fraction": float(test_seen.mean()),
            "unseen_test_rows": int(len(unseen_test_indices)),
            "unseen_test_elements": int(len(unseen_labels)),
            "unseen_spellings_per_element": {
                "min": int(spellings_per_element.min()),
                "median": float(np.median(spellings_per_element)),
                "max": int(spellings_per_element.max()),
            },
            "stored_labels_match_exact_order": True,
        },
        "controls": {
            "lexical_features": "16 positional one-hots + 10 unigrams + 100 adjacent bigrams",
            "extra_trees": {
                "n_estimators": int(args.n_estimators),
                "min_samples_leaf": 2,
                "max_features": "sqrt",
                "seed": int(args.control_seed),
            },
            "majority_order": int(ORDERS[majority_class]),
            "exact_oracle_accuracy": 1.0,
        },
        "saved_test_row_metrics": row_records,
        "primary_unseen_element_metrics": element_records,
        "paired_bootstrap_matrixnet_minus_lexical": bootstrap,
        "headroom": {
            "oracle_minus_lexical": float(oracle_headroom),
            "matrixnet_minus_lexical": float(matrixnet_accuracy - lexical_accuracy),
            "fraction_of_lexical_to_oracle_headroom_captured": float(captured_headroom),
        },
        "relation_residuals_raw_frobenius": residuals,
        "predeclared_gates": {
            "thresholds": {
                "min_unseen_elements": int(args.min_unseen_elements),
                "min_oracle_headroom": float(args.min_oracle_headroom),
                "min_matrixnet_gain": float(args.min_matrixnet_gain),
                "paired_ci95_low_must_exceed": 0.0,
            },
            "results": gates,
        },
        "verdict": (
            "positive_retrospective_headroom_diagnostic"
            if gates["all_pass"]
            else "no_positive_retrospective_headroom_result"
        ),
        "interpretation_boundary": (
            "The notebook evaluated its saved test loader during training; this is a "
            "retrospective diagnostic. Matrix exponential enforces invertibility and "
            "the product architecture, but the checkpoint does not satisfy the S10 "
            "presentation exactly. The exact permutation-order algorithm is also a "
            "cheap perfect solver, so predictive headroom is not practical algorithmic "
            "headroom."
        ),
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    base = root / "legacy" / "symmetric_group"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default=str(base / "datasets" / "S10_250k_smallword_data.json"),
    )
    parser.add_argument("--train-split", default=str(base / "datasets" / "working_train.pt"))
    parser.add_argument("--test-split", default=str(base / "datasets" / "working_test.pt"))
    parser.add_argument("--checkpoint", default=str(base / "models" / "S10_works"))
    parser.add_argument(
        "--output",
        default=str(root / "markov_equivalence" / "runs" / "matrixnet_s10_headroom.json"),
    )
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-estimators", type=int, default=256)
    parser.add_argument("--control-seed", type=int, default=20260816)
    parser.add_argument("--bootstrap-seed", type=int, default=20260817)
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    parser.add_argument("--min-unseen-elements", type=int, default=1000)
    parser.add_argument("--min-oracle-headroom", type=float, default=0.20)
    parser.add_argument("--min-matrixnet-gain", type=float, default=0.02)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_audit(args)
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    primary = report["primary_unseen_element_metrics"]
    print(json.dumps({
        "verdict": report["verdict"],
        "unseen_elements": report["data_audit"]["unseen_test_elements"],
        "matrixnet_accuracy": primary["matrixnet"]["accuracy"],
        "lexical_accuracy": primary["lexical_extratrees"]["accuracy"],
        "majority_accuracy": primary["majority"]["accuracy"],
        "headroom": report["headroom"],
        "bootstrap": report["paired_bootstrap_matrixnet_minus_lexical"],
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
