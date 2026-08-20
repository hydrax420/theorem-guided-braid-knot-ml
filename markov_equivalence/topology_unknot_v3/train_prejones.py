"""Train the deployment-eligible pre-Jones residual and a Jones upper bound.

Only the topology-free d=8 model can become the pre-Jones checkpoint.  The
Jones-feature run is reported as a research upper bound and is never selected
for deployment, because exact Jones evaluation belongs after the neural
estimate in this protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from markov_equivalence.topology_unknot_v3.features import (
    DEFAULT_JONES_POINTS,
    build_topology_feature_cache,
    feature_dimension,
    load_topology_feature_cache,
    save_topology_feature_cache,
)
from markov_equivalence.topology_unknot_v3.model import (
    TopologyFusedUnknotClassifier,
)
from markov_equivalence.topology_unknot_v3.prejones_data import PROTOCOL
from markov_equivalence.topology_unknot_v3.train_residual import (
    predict_probabilities,
    train_one_configuration,
)
from markov_equivalence.unknot.algebra_train import (
    metrics_from_probabilities,
    select_device,
)


TRAINING_PROTOCOL = "topology_unknot_v3_prejones_residual_v1"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _public_training_result(result):
    return {
        key: value for key, value in result.items()
        if key != "state_dict"
    }


def _restore_model(result, device):
    model = TopologyFusedUnknotClassifier(
        **result["configuration"]).to(device)
    model.load_state_dict(result["state_dict"], strict=True)
    model.eval()
    return model


def _aggregate_source_probabilities(rows, probabilities):
    grouped = defaultdict(list)
    metadata = {}
    for row, probability in zip(rows, probabilities):
        key = (str(row["source_pair_id"]), int(row["label"]))
        grouped[key].append(float(probability))
        metadata[key] = row
    aggregated_rows = []
    aggregated_probabilities = []
    for (source_pair_id, label), values in sorted(grouped.items()):
        row = metadata[(source_pair_id, label)]
        aggregated_rows.append({
            "pair_id": source_pair_id,
            "source_pair_id": source_pair_id,
            "target_name": row["target_name"],
            "label": float(label),
            "word": row["word"],
        })
        aggregated_probabilities.append(float(np.mean(values)))
    return aggregated_rows, np.asarray(aggregated_probabilities)


def evaluate_result(
        result, rows, cache, device, batch_size, threshold=None):
    model = _restore_model(result, device)
    probabilities = predict_probabilities(
        model, rows, device, result["padding_length"], cache,
        batch_size=batch_size)
    if threshold is None:
        threshold = result["threshold_selection"]["threshold"]
    row_metrics = metrics_from_probabilities(
        rows, probabilities, threshold=threshold)
    source_rows, source_probabilities = _aggregate_source_probabilities(
        rows, probabilities)
    source_metrics = metrics_from_probabilities(
        source_rows, source_probabilities, threshold=threshold)
    by_target = {}
    for target_name in sorted({row["target_name"] for row in rows}):
        indices = [
            index for index, row in enumerate(source_rows)
            if row["target_name"] == target_name]
        target_rows = [source_rows[index] for index in indices]
        target_probabilities = source_probabilities[indices]
        by_target[target_name] = metrics_from_probabilities(
            target_rows, target_probabilities, threshold=threshold)
    return {
        "row_level": row_metrics,
        "source_aggregated": source_metrics,
        "source_aggregated_by_target": by_target,
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=package_root / "runs" /
        "topology_v3_prejones_development.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument(
        "--curriculum", type=int, nargs="+",
        default=[10, 20, 30])
    parser.add_argument("--view_moves", type=int, default=6)
    parser.add_argument("--minimum_source_auc", type=float, default=0.65)
    parser.add_argument("--minimum_auc_advantage", type=float, default=0.10)
    parser.add_argument("--skip_jones_upper_bound", action="store_true")
    parser.add_argument("--alexander_pretraining", type=Path)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--run_name", default="topology_v3_prejones_seed42")
    parser.add_argument(
        "--output_dir", type=Path, default=package_root / "runs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("run_name contains invalid characters")
    if min(args.epochs, args.batch_size, args.view_moves) <= 0:
        parser.error("training parameters must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    report_path = args.output_dir / f"{args.run_name}.json"
    checkpoint_path = args.output_dir / f"{args.run_name}.pt"
    feature_path = args.output_dir / f"{args.run_name}_jones_features.json"
    prospective = [report_path, checkpoint_path]
    if not args.skip_jones_upper_bound:
        prospective.append(feature_path)
    collisions = [path for path in prospective if path.exists()]
    if collisions and not args.overwrite:
        raise FileExistsError(
            "refusing to overwrite " + ", ".join(map(str, collisions)))

    artifact = json.loads(args.data.read_text())
    if artifact.get("protocol") != PROTOCOL:
        raise ValueError("data is not the pre-Jones propensity corpus")
    data_gate = artifact["metadata"]["data_gate"]
    if not data_gate.get("passed", False):
        raise RuntimeError("pre-Jones data gate failed; refusing to train")
    if artifact["metadata"]["test_status"] != (
            "not_created_not_loaded_not_evaluated"):
        raise RuntimeError("pre-Jones development artifact exposed a test set")
    if set(artifact["splits"]) != {"train", "validation"}:
        raise ValueError("pre-Jones training accepts development splits only")

    train_rows = artifact["splits"]["train"]
    validation_rows = artifact["splits"]["validation"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    primary_configuration = {
        "matrix_size": 8,
        "scale_mode": "preserve",
        "topology_feature_dimension": 0,
    }
    print("Training deployment-eligible topology-free d=8 residual...",
          flush=True)
    primary = train_one_configuration(
        train_rows, validation_rows, None, primary_configuration,
        device, seed=args.seed, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        curriculum=args.curriculum, view_moves=args.view_moves,
        alexander_pretraining=args.alexander_pretraining)
    primary_evaluation = evaluate_result(
        primary, validation_rows, None, device, args.batch_size)
    print(
        "pre-Jones d=8: row_auc="
        f"{primary_evaluation['row_level']['auc']:.4f}, source_auc="
        f"{primary_evaluation['source_aggregated']['auc']:.4f}",
        flush=True)

    jones = None
    jones_evaluation = None
    if not args.skip_jones_upper_bound:
        print("Training non-deployment Jones-feature upper bound...",
              flush=True)
        cache_payload = build_topology_feature_cache(
            {"train": train_rows, "validation": validation_rows},
            mode="jones", jones_points=DEFAULT_JONES_POINTS)
        save_topology_feature_cache(
            cache_payload, feature_path, overwrite=args.overwrite)
        jones_cache = load_topology_feature_cache(feature_path)
        jones_configuration = {
            "matrix_size": 8,
            "scale_mode": "preserve",
            "topology_feature_dimension": feature_dimension("jones"),
        }
        jones = train_one_configuration(
            train_rows, validation_rows, jones_cache,
            jones_configuration, device, seed=args.seed + 1,
            epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            curriculum=args.curriculum, view_moves=args.view_moves)
        jones_evaluation = evaluate_result(
            jones, validation_rows, jones_cache, device, args.batch_size)
        print(
            "Jones upper bound: row_auc="
            f"{jones_evaluation['row_level']['auc']:.4f}, source_auc="
            f"{jones_evaluation['source_aggregated']['auc']:.4f}",
            flush=True)

    baseline_auc = float(
        artifact["metadata"]["spelling_auc_orientation_free"])
    primary_source_auc = float(
        primary_evaluation["source_aggregated"]["auc"])
    gate_checks = {
        "data_gate_passed": bool(data_gate["passed"]),
        "finite_model_diagnostics": bool(
            primary["diagnostics"]["finite"]),
        "minimum_source_aggregated_auc": bool(
            primary_source_auc >= args.minimum_source_auc),
        "minimum_advantage_over_orientation_free_spelling_baseline": bool(
            primary_source_auc - baseline_auc
            >= args.minimum_auc_advantage),
        "test_never_created_or_evaluated": True,
        "deployment_model_has_no_jones_input": bool(
            primary["configuration"]["topology_feature_dimension"] == 0),
    }
    gate_passed = all(gate_checks.values())
    configuration = {
        **vars(args),
        "data": str(args.data.resolve()),
        "data_sha256": _sha256(args.data),
        "device": str(device),
    }
    checkpoint = {
        "protocol": TRAINING_PROTOCOL,
        "stage": "after_prejones_exact_gates_before_exact_jones",
        "configuration": configuration,
        "model_configuration": primary["configuration"],
        "state_dict": primary["state_dict"],
        "selected_ablation": "stable_d8_preserve_topology_free",
        "feature_mode": "none",
        "padding_length": int(primary["padding_length"]),
        "validation": primary_evaluation,
        "threshold_selection": primary["threshold_selection"],
        "validation_gate": {
            "passed": gate_passed, "checks": gate_checks},
        "test_evaluated": False,
        "jones_used_by_deployment_model": False,
    }
    torch.save(checkpoint, checkpoint_path)
    report = {
        "protocol": TRAINING_PROTOCOL,
        "changes": [
            "Train only after Alexander/Fox/Bennequin/finite-group abstention.",
            "Use source-grouped propensity-matched Markov views with a 0.60 orientation-free shortcut ceiling.",
            "Use the stable determinant-one d=8 encoder with per-letter renormalization, EMA, cosine decay, curriculum, consistency, relation, ranking, diversity, and retained hard-negative mining.",
            "Keep the deployment residual topology-free; Jones features are an upper-bound ablation only.",
            "Aggregate validation predictions back to the 21 independent source pairs before opening the model gate.",
            "Run exact Jones after the neural estimate at inference; neural output remains a non-certificate.",
        ],
        "configuration": configuration,
        "data": {
            "protocol": artifact["protocol"],
            "source_pair_counts": artifact["metadata"][
                "source_pair_counts"],
            "selected_pair_counts": artifact["metadata"][
                "selected_pair_counts"],
            "spelling_auc_raw": artifact["metadata"][
                "spelling_auc_raw"],
            "spelling_auc_orientation_free": baseline_auc,
            "overlap_audit": artifact["metadata"]["overlap_audit"],
            "exact_prejones_audit": artifact["metadata"][
                "exact_prejones_audit"],
            "jones_after_neural_audit": artifact["metadata"][
                "jones_after_neural_audit"],
            "gate": data_gate,
        },
        "deployment_prejones_model": {
            **_public_training_result(primary),
            "evaluation": primary_evaluation,
            "uses_jones_features": False,
        },
        "jones_feature_upper_bound": (
            None if jones is None else {
                **_public_training_result(jones),
                "evaluation": jones_evaluation,
                "uses_jones_features": True,
                "deployment_eligible": False,
                "reason": (
                    "Exact Jones is deliberately reserved for the safety "
                    "gate after the neural estimate."),
                "feature_cache": str(feature_path.resolve()),
            }),
        "validation_gate": {
            "passed": gate_passed,
            "checks": gate_checks,
            "thresholds": {
                "minimum_source_aggregated_auc": args.minimum_source_auc,
                "minimum_auc_advantage": args.minimum_auc_advantage,
                "maximum_orientation_free_spelling_auc": 0.60,
            },
        },
        "checkpoint": str(checkpoint_path.resolve()),
        "test_status": "not_created_not_loaded_not_evaluated",
        "scientific_scope": (
            "Development validation on held-out source presentations from "
            "four named presentations of two knot families; not a blind "
            "unseen-family test."),
    }
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({
        "validation_gate": report["validation_gate"],
        "prejones_source_auc": primary_source_auc,
        "jones_upper_bound_source_auc": (
            None if jones_evaluation is None else
            jones_evaluation["source_aggregated"]["auc"]),
        "test_status": report["test_status"],
        "report": str(report_path.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
