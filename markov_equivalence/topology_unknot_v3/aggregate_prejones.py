"""Aggregate fixed-seed pre-Jones validation reports without opening test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from markov_equivalence.topology_unknot_v3.train_prejones import (
    TRAINING_PROTOCOL,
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
        raise ValueError("at least one report is required")
    for report in reports:
        if report.get("protocol") != TRAINING_PROTOCOL:
            raise ValueError("report is not a pre-Jones training result")
        if report.get("test_status") != (
                "not_created_not_loaded_not_evaluated"):
            raise ValueError("a pre-Jones report exposed test data")
        model = report["deployment_prejones_model"]
        if model.get("uses_jones_features") is not False:
            raise ValueError("deployment replication contains Jones features")
    data_hashes = {
        report["configuration"]["data_sha256"] for report in reports}
    if len(data_hashes) != 1:
        raise ValueError("replications did not use one frozen data artifact")
    seeds = [int(report["configuration"]["seed"]) for report in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError("replication seeds are not unique")

    levels = ("row_level", "source_aggregated")
    aggregate = {
        level: {
            metric: _summary([
                report["deployment_prejones_model"]["evaluation"][level][
                    metric]
                for report in reports])
            for metric in METRICS
        }
        for level in levels
    }
    targets = sorted(set.intersection(*(
        set(report["deployment_prejones_model"]["evaluation"][
            "source_aggregated_by_target"])
        for report in reports)))
    aggregate["source_aggregated_by_target"] = {
        target: {
            metric: _summary([
                report["deployment_prejones_model"]["evaluation"][
                    "source_aggregated_by_target"][target][metric]
                for report in reports])
            for metric in METRICS
        }
        for target in targets
    }
    per_seed = []
    for report in sorted(
            reports, key=lambda item: int(item["configuration"]["seed"])):
        per_seed.append({
            "seed": int(report["configuration"]["seed"]),
            "validation_gate_passed": bool(
                report["validation_gate"]["passed"]),
            "best_epoch": int(
                report["deployment_prejones_model"]["best_epoch"]),
            "row_level": report["deployment_prejones_model"][
                "evaluation"]["row_level"],
            "source_aggregated": report["deployment_prejones_model"][
                "evaluation"]["source_aggregated"],
            "checkpoint": report["checkpoint"],
        })
    gates = {
        "three_unique_seeds": len(reports) == 3 and len(set(seeds)) == 3,
        "same_frozen_development_data": len(data_hashes) == 1,
        "all_validation_gates_passed": all(
            report["validation_gate"]["passed"] for report in reports),
        "all_deployment_models_topology_free": all(
            report["deployment_prejones_model"]["uses_jones_features"]
            is False for report in reports),
        "test_never_created_or_evaluated": True,
    }
    return {
        "protocol": "topology_unknot_v3_prejones_replication_summary_v1",
        "changes": [
            "Replicate the topology-free d=8 pre-Jones model at seeds 42, 43, and 44.",
            "Aggregate both augmented-row and independent-source validation metrics.",
            "Require one frozen data hash, topology-free inputs, all validation gates, and no test materialization.",
        ],
        "configuration": {
            "seeds": sorted(seeds),
            "data_sha256": next(iter(data_hashes)),
            "replications": len(reports),
        },
        "per_seed": per_seed,
        "aggregate": aggregate,
        "replication_gate": {
            "passed": all(gates.values()), "checks": gates},
        "test_status": "not_created_not_loaded_not_evaluated",
        "interpretation": (
            "A fixed-development-split replication, not a blind test or an "
            "unseen-knot-family generalization claim."),
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reports", nargs="*", type=Path,
        default=[
            package_root / "runs" / f"topology_v3_prejones_seed{seed}.json"
            for seed in (42, 43, 44)
        ])
    parser.add_argument(
        "--output", type=Path,
        default=package_root / "runs" /
        "topology_v3_prejones_seeds_42-43-44.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    reports = [json.loads(path.read_text()) for path in args.reports]
    aggregate = aggregate_reports(reports)
    aggregate["source_reports"] = [
        str(path.resolve()) for path in args.reports]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps({
        "replication_gate": aggregate["replication_gate"],
        "row_auc": aggregate["aggregate"]["row_level"]["auc"],
        "source_auc": aggregate["aggregate"]["source_aggregated"]["auc"],
        "test_status": aggregate["test_status"],
        "output": str(args.output.resolve()),
    }, indent=2))
    return aggregate


if __name__ == "__main__":
    main()
