"""Aggregate family-held-out pre-Jones runs and centered logits."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from markov_equivalence.topology_unknot_v3.model import (
    TopologyFusedUnknotClassifier,
)
from markov_equivalence.topology_unknot_v3.prejones_family_data import (
    load_family_development,
)
from markov_equivalence.topology_unknot_v3.train_prejones_family import (
    TRAINING_PROTOCOL,
    _aggregate,
    _aggregate_independent_sources,
)
from markov_equivalence.topology_unknot_v3.train_residual import (
    predict_probabilities,
)
from markov_equivalence.unknot.algebra_train import (
    metrics_from_probabilities,
    select_device,
)


METRICS = ("accuracy", "f1", "auc", "paired_ranking_accuracy")


def _summary(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "standard_deviation": float(values.std()),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def aggregate_reports(reports):
    if not reports:
        raise ValueError("at least one family report is required")
    for report in reports:
        if report.get("protocol") != TRAINING_PROTOCOL:
            raise ValueError("wrong family training protocol")
        if report.get("confirmation_status") != (
                "not_materialized_not_loaded_not_evaluated"):
            raise ValueError("a family report exposed confirmation data")
        if report.get("test_status") != "no_test_split_created":
            raise ValueError("a family report exposed test data")
    hashes = {report["configuration"]["data_sha256"] for report in reports}
    seeds = [int(report["configuration"]["seed"]) for report in reports]
    if len(hashes) != 1 or len(seeds) != len(set(seeds)):
        raise ValueError("reports do not share one frozen split and unique seeds")
    level_metrics = {
        "row_level": METRICS,
        "source_pair_aggregated": METRICS,
        "source_aggregated": ("accuracy", "f1", "auc"),
        "family_aggregated": METRICS,
    }
    aggregate = {
        level: {
            metric: _summary([
                report["training"]["validation"][level][metric]
                for report in reports])
            for metric in metrics}
        for level, metrics in level_metrics.items()}
    checks = {
        "three_unique_seeds": len(reports) == 3,
        "same_frozen_development_data": len(hashes) == 1,
        "all_validation_gates_passed": all(
            report["validation_gate"]["passed"] for report in reports),
        "confirmation_never_materialized_or_evaluated": True,
        "jones_never_used_as_deployment_input": all(
            report["training"]["model_configuration"][
                "topology_feature_dimension"] == 0 for report in reports),
    }
    return {
        "protocol": "topology_unknot_v3_prejones_family_replication_v1",
        "configuration": {"seeds": sorted(seeds),
                          "data_sha256": next(iter(hashes))},
        "per_seed": [{
            "seed": int(report["configuration"]["seed"]),
            "best_epoch": int(report["training"]["best_epoch"]),
            "validation_gate_passed": bool(
                report["validation_gate"]["passed"]),
            "validation": report["training"]["validation"],
            "checkpoint": report["checkpoint"],
        } for report in sorted(
            reports, key=lambda item: int(item["configuration"]["seed"]))],
        "aggregate": aggregate,
        "replication_gate": {"passed": all(checks.values()),
                             "checks": checks},
        "confirmation_status": "not_materialized_not_loaded_not_evaluated",
        "test_status": "no_test_split_created",
    }


def centered_ensemble(reports, data_path, device="auto", batch_size=128):
    artifact = load_family_development(data_path)
    rows = artifact["splits"]["validation"]
    resolved_device = select_device(device)
    centered = []
    for report in reports:
        checkpoint = torch.load(
            report["checkpoint"], map_location=resolved_device,
            weights_only=False)
        if not checkpoint["validation_gate"]["passed"]:
            raise RuntimeError("ungated checkpoint cannot enter ensemble")
        if checkpoint.get("confirmation_evaluated", True):
            raise RuntimeError("checkpoint exposed confirmation")
        model = TopologyFusedUnknotClassifier(
            **checkpoint["model_configuration"]).to(resolved_device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        probability = predict_probabilities(
            model, rows, resolved_device, checkpoint["padding_length"],
            batch_size=batch_size)
        probability = np.clip(probability, 1e-7, 1.0 - 1e-7)
        logits = np.log(probability / (1.0 - probability))
        threshold = float(checkpoint["threshold_selection"]["threshold"])
        threshold = min(max(threshold, 1e-7), 1.0 - 1e-7)
        threshold_logit = math.log(threshold / (1.0 - threshold))
        centered.append(logits - threshold_logit)
    ensemble_probability = 1.0 / (1.0 + np.exp(
        -np.mean(np.stack(centered), axis=0)))
    result = {}
    source_rows, source_probability = _aggregate_independent_sources(
        rows, ensemble_probability)
    result["source_aggregated"] = metrics_from_probabilities(
        source_rows, source_probability, threshold=0.5)
    result["source_aggregated"].pop("paired_ranking_accuracy", None)
    for level, key in (("source_pair_aggregated", "source_pair_id"),
                       ("family_aggregated", "family")):
        aggregate_rows, aggregate_probability = _aggregate(
            rows, ensemble_probability, key)
        result[level] = metrics_from_probabilities(
            aggregate_rows, aggregate_probability, threshold=0.5)
    result["row_level"] = metrics_from_probabilities(
        rows, ensemble_probability, threshold=0.5)
    result["views_per_source_label"] = int(
        artifact["configuration"]["views_per_source"])
    result["centering"] = "subtract_each_validation_threshold_logit"
    return result


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", default=[])
    parser.add_argument("--data", type=Path, default=package_root / "runs" /
                        "topology_v3_prejones_family_development.json")
    parser.add_argument("--output", type=Path, default=package_root / "runs" /
                        "topology_v3_prejones_family_seeds_42-43-44.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    reports = [json.loads(path.read_text()) for path in args.reports]
    aggregate = aggregate_reports(reports)
    if aggregate["replication_gate"]["passed"]:
        aggregate["centered_logit_ensemble"] = centered_ensemble(
            reports, args.data, device=args.device)
    else:
        aggregate["centered_logit_ensemble"] = None
    aggregate["source_reports"] = [str(path.resolve()) for path in args.reports]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps({
        "replication_gate": aggregate["replication_gate"],
        "source_auc": aggregate["aggregate"]["source_aggregated"]["auc"],
        "family_auc": aggregate["aggregate"]["family_aggregated"]["auc"],
        "ensemble": aggregate["centered_logit_ensemble"],
        "output": str(args.output.resolve()),
    }, indent=2))
    return aggregate


if __name__ == "__main__":
    main()
