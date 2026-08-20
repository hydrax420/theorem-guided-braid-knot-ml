"""Prospective group-disjoint replication of the upstream S10 experiment."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from sklearn.ensemble import ExtraTreesClassifier
from torch import nn

from .audit import (
    ORDERS,
    PROTOCOL as AUDIT_PROTOCOL,
    _accuracy_record,
    _aggregate_by_element,
    _load_dataset,
    _paired_bootstrap,
    adjacent_word_permutations,
    lexical_features,
    permutation_orders,
    sha256_file,
)


PROTOCOL = "matrixnet_s10_group_disjoint_replication_v1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stratified_element_split(
    permutations: np.ndarray,
    labels: np.ndarray,
    seed: int,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, np.ndarray]:
    """Split rows while keeping every resulting permutation in one split."""
    elements, inverse = np.unique(permutations, axis=0, return_inverse=True)
    element_labels = np.full(len(elements), -1, dtype=np.int64)
    for row_index, element_index in enumerate(inverse):
        label = int(labels[row_index])
        previous = int(element_labels[element_index])
        if previous not in (-1, label):
            raise ValueError("one element has inconsistent labels")
        element_labels[element_index] = label
    rng = np.random.default_rng(seed)
    assignments = np.full(len(elements), "train", dtype="U5")
    for label in np.unique(element_labels):
        group_ids = np.flatnonzero(element_labels == label)
        rng.shuffle(group_ids)
        if len(group_ids) == 1:
            continue
        n_test = max(1, int(round(len(group_ids) * test_fraction)))
        n_validation = max(1, int(round(len(group_ids) * validation_fraction)))
        if n_test + n_validation >= len(group_ids):
            n_test = 1
            n_validation = 1 if len(group_ids) >= 3 else 0
        assignments[group_ids[:n_test]] = "test"
        assignments[group_ids[n_test : n_test + n_validation]] = "val"
    split = {
        name: np.flatnonzero(assignments[inverse] == name)
        for name in ("train", "val", "test")
    }
    element_sets = {
        name: set(inverse[indices].tolist()) for name, indices in split.items()
    }
    if (
        element_sets["train"] & element_sets["val"]
        or element_sets["train"] & element_sets["test"]
        or element_sets["val"] & element_sets["test"]
    ):
        raise AssertionError("element overlap across splits")
    return split


class ProductMatrixClassifier(nn.Module):
    """Upstream learned invertible product architecture with a CE readout."""

    def __init__(self) -> None:
        super().__init__()
        self.resinput = nn.Linear(10, 128)
        self.reslayers = nn.ModuleList([nn.Linear(128, 128) for _ in range(2)])
        self.resout = nn.Linear(128, 100)
        self.head = ThreeLayerHead(100)

    def generator_matrices(self) -> torch.Tensor:
        x = self.resinput(torch.eye(10, device=self.resinput.weight.device))
        for layer in self.reslayers:
            x = functional.silu(layer(x))
        return torch.matrix_exp(self.resout(x).reshape(-1, 10, 10))

    def forward(self, words: torch.Tensor) -> torch.Tensor:
        generators = self.generator_matrices()
        product = generators[words[:, 0]]
        for position in range(1, words.shape[1]):
            product = torch.bmm(product, generators[words[:, position]])
        return self.head(product.reshape(-1, 100))


class ThreeLayerHead(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.input = nn.Linear(input_size, 256)
        self.layers = nn.ModuleList([nn.Linear(256, 256) for _ in range(2)])
        self.out = nn.Linear(256, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = functional.silu(self.input(x))
        for layer in self.layers:
            x = functional.silu(layer(x))
        return self.out(x)


class PositionalWordMLP(nn.Module):
    """Architecture-free matched control on the flattened one-hot word."""

    def __init__(self, word_length: int = 16) -> None:
        super().__init__()
        self.head = ThreeLayerHead(word_length * 10)

    def forward(self, words: torch.Tensor) -> torch.Tensor:
        x = functional.one_hot(words, num_classes=10).to(torch.float32)
        return self.head(x.reshape(len(words), -1))


def _predict(model: nn.Module, words: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(words), batch_size):
            batch = torch.from_numpy(words[start : start + batch_size])
            outputs.append(model(batch).numpy())
    return np.concatenate(outputs)


def _element_metrics(
    permutations: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    element_labels, aggregated, _ = _aggregate_by_element(
        permutations, labels, {"scores": scores}
    )
    record = _accuracy_record(element_labels, aggregated["scores"])
    correct = record.pop("correct_vector")
    return record, correct


def _train_model(
    model: nn.Module,
    words: np.ndarray,
    labels: np.ndarray,
    permutations: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
    args: argparse.Namespace,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    set_seed(seed)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(seed)
    best_state = copy.deepcopy(model.state_dict())
    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    curve: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        order = train_indices.copy()
        rng.shuffle(order)
        model.train()
        train_loss_sum = 0.0
        for start in range(0, len(order), args.batch_size):
            indices = order[start : start + args.batch_size]
            word_batch = torch.from_numpy(words[indices])
            label_batch = torch.from_numpy(labels[indices])
            optimizer.zero_grad(set_to_none=True)
            logits = model(word_batch)
            loss = functional.cross_entropy(logits, label_batch)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.detach()) * len(indices)
        validation_logits = _predict(
            model, words[validation_indices], args.eval_batch_size
        )
        validation_loss = float(
            functional.cross_entropy(
                torch.from_numpy(validation_logits),
                torch.from_numpy(labels[validation_indices]),
            )
        )
        validation_record, _ = _element_metrics(
            permutations[validation_indices],
            labels[validation_indices],
            validation_logits,
        )
        validation_accuracy = float(validation_record["accuracy"])
        curve.append({
            "epoch": epoch,
            "train_loss": train_loss_sum / len(order),
            "validation_row_loss": validation_loss,
            "validation_element_accuracy": validation_accuracy,
        })
        improved = validation_accuracy > best_accuracy + 1e-12 or (
            abs(validation_accuracy - best_accuracy) <= 1e-12
            and validation_loss < best_loss
        )
        if improved:
            best_accuracy = validation_accuracy
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    return best_state, {
        "best_epoch": best_epoch,
        "stopped_after_epoch": len(curve),
        "best_validation_element_accuracy": best_accuracy,
        "best_validation_row_loss": best_loss,
        "curve": curve,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
    }


def _relation_residuals(model: ProductMatrixClassifier) -> dict[str, float]:
    model.eval()
    with torch.inference_mode():
        generators = model.generator_matrices()
        identity = torch.eye(10)
        return {
            "identity_symbol": float(torch.linalg.norm(generators[0] - identity)),
            "involution_max": max(
                float(torch.linalg.norm(generators[i] @ generators[i] - identity))
                for i in range(1, 10)
            ),
            "adjacent_relation_max": max(
                float(torch.linalg.norm(
                    generators[i] @ generators[i + 1] @ generators[i]
                    - generators[i + 1] @ generators[i] @ generators[i + 1]
                ))
                for i in range(1, 9)
            ),
            "far_commutation_max": max(
                float(torch.linalg.norm(
                    generators[i] @ generators[j] - generators[j] @ generators[i]
                ))
                for i in range(1, 10)
                for j in range(i + 2, 10)
            ),
        }


def run_replication(args: argparse.Namespace) -> dict[str, Any]:
    if args.protocol_reference != AUDIT_PROTOCOL:
        raise ValueError("unexpected committed-audit protocol reference")
    data_path = Path(args.data).resolve()
    words, labels = _load_dataset(data_path)
    permutations = adjacent_word_permutations(words)
    unique_elements, element_inverse = np.unique(
        permutations, axis=0, return_inverse=True
    )
    exact_orders = permutation_orders(unique_elements)
    if not set(exact_orders.tolist()).issubset(set(ORDERS.tolist())):
        raise ValueError("unexpected S10 order")
    exact_order_to_class = {int(order): i for i, order in enumerate(ORDERS)}
    exact_labels = np.asarray(
        [exact_order_to_class[int(order)] for order in exact_orders], dtype=np.int64
    )[element_inverse]
    if not np.array_equal(exact_labels, labels):
        raise ValueError("stored labels disagree with exact permutation orders")
    split = stratified_element_split(
        permutations,
        labels,
        seed=args.split_seed,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
    )

    features = lexical_features(words)
    extra_trees = ExtraTreesClassifier(
        n_estimators=args.n_estimators,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=args.control_seed,
        n_jobs=-1,
    )
    extra_trees.fit(features[split["train"]], labels[split["train"]])
    extra_val_scores = extra_trees.predict_proba(features[split["val"]])
    extra_val_record, _ = _element_metrics(
        permutations[split["val"]], labels[split["val"]], extra_val_scores
    )

    trained: dict[str, list[dict[str, Any]]] = {"matrixnet": [], "word_mlp": []}
    for seed in args.seeds:
        for name, factory in (
            ("matrixnet", ProductMatrixClassifier),
            ("word_mlp", lambda: PositionalWordMLP(words.shape[1])),
        ):
            set_seed(seed)
            model = factory()
            state, training = _train_model(
                model,
                words,
                labels,
                permutations,
                split["train"],
                split["val"],
                seed,
                args,
            )
            validation_scores = _predict(
                model, words[split["val"]], args.eval_batch_size
            )
            validation_record, _ = _element_metrics(
                permutations[split["val"]],
                labels[split["val"]],
                validation_scores,
            )
            trained[name].append({
                "seed": seed,
                "model": model,
                "state": state,
                "training": training,
                "validation": validation_record,
                "relation_residuals": (
                    _relation_residuals(model) if name == "matrixnet" else None
                ),
            })

    mean_word_val = float(np.mean([
        run["validation"]["accuracy"] for run in trained["word_mlp"]
    ]))
    control_family = (
        "word_mlp"
        if mean_word_val >= float(extra_val_record["accuracy"])
        else "lexical_extratrees"
    )

    # The test split is first scored only after validation chooses the control.
    extra_test_scores = extra_trees.predict_proba(features[split["test"]])
    extra_test_record, extra_correct = _element_metrics(
        permutations[split["test"]], labels[split["test"]], extra_test_scores
    )
    test_correct: dict[str, list[np.ndarray]] = {"matrixnet": [], "word_mlp": []}
    for name in ("matrixnet", "word_mlp"):
        for run in trained[name]:
            model = run.pop("model")
            run.pop("state")
            test_scores = _predict(model, words[split["test"]], args.eval_batch_size)
            test_record, correct = _element_metrics(
                permutations[split["test"]], labels[split["test"]], test_scores
            )
            run["test"] = test_record
            test_correct[name].append(correct)

    matrix_correct_mean = np.mean(np.stack(test_correct["matrixnet"]), axis=0)
    if control_family == "word_mlp":
        control_correct_by_seed = test_correct["word_mlp"]
        control_correct_mean = np.mean(np.stack(control_correct_by_seed), axis=0)
        control_test_accuracy = float(control_correct_mean.mean())
    else:
        control_correct_by_seed = [extra_correct for _ in args.seeds]
        control_correct_mean = extra_correct.astype(np.float64)
        control_test_accuracy = float(extra_test_record["accuracy"])
    matrix_test_accuracy = float(matrix_correct_mean.mean())
    bootstrap = _paired_bootstrap(
        matrix_correct_mean,
        control_correct_mean,
        args.bootstrap_seed,
        args.bootstrap_resamples,
    )
    per_seed_gains = [
        float(candidate.mean() - control.mean())
        for candidate, control in zip(
            test_correct["matrixnet"], control_correct_by_seed, strict=True
        )
    ]
    oracle_headroom = 1.0 - control_test_accuracy
    gates = {
        "material_oracle_headroom": oracle_headroom >= args.min_oracle_headroom,
        "minimum_mean_matrixnet_gain": (
            matrix_test_accuracy - control_test_accuracy >= args.min_matrixnet_gain
        ),
        "every_seed_gain": all(gain >= args.min_matrixnet_gain for gain in per_seed_gains),
        "paired_ci_excludes_zero": bootstrap["ci95_low"] > 0.0,
        "all_pass": False,
    }
    gates["all_pass"] = bool(all(value for key, value in gates.items() if key != "all_pass"))

    def split_summary(indices: np.ndarray) -> dict[str, int]:
        return {
            "rows": int(len(indices)),
            "elements": int(len(np.unique(permutations[indices], axis=0))),
        }

    report = {
        "protocol": PROTOCOL,
        "upstream": {
            "repository": "https://github.com/lucas-laird/MatrixNet",
            "commit": "c6456c2b420bece15730ab4fa3ea69a990b21cb9",
        },
        "data": {
            "path": str(data_path),
            "sha256": sha256_file(data_path),
            "split_seed": args.split_seed,
            "split": {name: split_summary(indices) for name, indices in split.items()},
            "element_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
            "identity_element_training_only": True,
        },
        "training_contract": {
            "seeds": args.seeds,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "loss": "unweighted_cross_entropy",
            "selection": "validation_element_accuracy_then_row_loss",
        },
        "validation_control_selection": {
            "lexical_extratrees_accuracy": float(extra_val_record["accuracy"]),
            "word_mlp_mean_accuracy": mean_word_val,
            "selected": control_family,
        },
        "runs": {
            name: [{k: v for k, v in run.items()} for run in runs]
            for name, runs in trained.items()
        },
        "test_controls": {
            "lexical_extratrees": extra_test_record,
            "selected_family": control_family,
            "selected_accuracy": control_test_accuracy,
            "exact_oracle_accuracy": 1.0,
        },
        "test_matrixnet": {
            "mean_element_accuracy": matrix_test_accuracy,
            "per_seed_accuracy": [
                float(correct.mean()) for correct in test_correct["matrixnet"]
            ],
        },
        "headroom": {
            "oracle_minus_selected_control": oracle_headroom,
            "matrixnet_minus_selected_control": (
                matrix_test_accuracy - control_test_accuracy
            ),
            "fraction_captured": (
                (matrix_test_accuracy - control_test_accuracy) / oracle_headroom
                if oracle_headroom > 0
                else 0.0
            ),
            "per_seed_gains": per_seed_gains,
        },
        "paired_bootstrap_seed_averaged_gain": bootstrap,
        "predeclared_gates": {
            "thresholds": {
                "min_oracle_headroom": args.min_oracle_headroom,
                "min_matrixnet_gain": args.min_matrixnet_gain,
                "every_seed_min_gain": args.min_matrixnet_gain,
                "paired_ci95_low_must_exceed": 0.0,
            },
            "results": gates,
        },
        "verdict": (
            "positive_group_disjoint_replication"
            if gates["all_pass"]
            else "no_positive_group_disjoint_replication"
        ),
        "interpretation_boundary": (
            "This tests predictive headroom on a finite S10 classification task. "
            "It does not make learning preferable to the cheap exact cycle-order "
            "algorithm, and matrix exponential enforces invertibility/product "
            "composition but not the S10 presentation."
        ),
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default=str(
            root / "legacy" / "symmetric_group" / "datasets"
            / "S10_250k_smallword_data.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=str(
            root / "markov_equivalence" / "runs"
            / "matrixnet_s10_group_disjoint_replication.json"
        ),
    )
    parser.add_argument("--protocol-reference", default=AUDIT_PROTOCOL)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=20260818)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--eval-batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--n-estimators", type=int, default=256)
    parser.add_argument("--control-seed", type=int, default=20260816)
    parser.add_argument("--bootstrap-seed", type=int, default=20260819)
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    parser.add_argument("--min-oracle-headroom", type=float, default=0.20)
    parser.add_argument("--min-matrixnet-gain", type=float, default=0.02)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    report = run_replication(args)
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "verdict": report["verdict"],
        "selected_control": report["test_controls"]["selected_family"],
        "control_accuracy": report["test_controls"]["selected_accuracy"],
        "matrixnet_mean_accuracy": report["test_matrixnet"]["mean_element_accuracy"],
        "matrixnet_per_seed": report["test_matrixnet"]["per_seed_accuracy"],
        "headroom": report["headroom"],
        "bootstrap": report["paired_bootstrap_seed_averaged_gain"],
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
