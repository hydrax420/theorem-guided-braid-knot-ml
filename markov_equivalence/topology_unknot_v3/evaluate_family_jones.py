"""Measure the exact Jones-feature ceiling on the frozen family split."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from markov_equivalence.topology_unknot_v3.features import (
    build_topology_feature_cache,
    feature_lookup,
    save_topology_feature_cache,
)
from markov_equivalence.topology_unknot_v3.jones import jones_polynomial
from markov_equivalence.topology_unknot_v3.prejones_family_data import (
    load_family_development,
)
from markov_equivalence.topology_unknot_v3.train_prejones_family import (
    _aggregate,
    _aggregate_independent_sources,
)
from markov_equivalence.unknot.algebra_train import (
    metrics_from_probabilities,
)


PROTOCOL = "topology_unknot_v3_family_jones_ceiling_v1"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_id(row):
    return str(row[
        "control_source_id" if int(row["label"]) else "negative_source_id"])


def _training_source_weights(rows):
    counts = Counter(_source_id(row) for row in rows)
    weights = np.asarray([1.0 / counts[_source_id(row)] for row in rows])
    return weights / weights.mean()


def _evaluate_levels(rows, probabilities):
    source_pair_rows, source_pair_probability = _aggregate(
        rows, probabilities, "source_pair_id")
    source_rows, source_probability = _aggregate_independent_sources(
        rows, probabilities)
    family_rows, family_probability = _aggregate(
        rows, probabilities, "family")
    source_metrics = metrics_from_probabilities(
        source_rows, source_probability, threshold=0.5)
    source_metrics.pop("paired_ranking_accuracy", None)
    return {
        "row_level": metrics_from_probabilities(
            rows, probabilities, threshold=0.5),
        "source_pair_aggregated": metrics_from_probabilities(
            source_pair_rows, source_pair_probability, threshold=0.5),
        "independent_source_aggregated": source_metrics,
        "family_aggregated": metrics_from_probabilities(
            family_rows, family_probability, threshold=0.5),
    }


def evaluate_family_jones(artifact):
    train_rows = artifact["splits"]["train"]
    validation_rows = artifact["splits"]["validation"]
    cache = build_topology_feature_cache(
        {"train": train_rows, "validation": validation_rows}, mode="jones")
    x_train = np.asarray([
        feature_lookup(cache, row["word"]) for row in train_rows])
    y_train = np.asarray([int(row["label"]) for row in train_rows])
    x_validation = np.asarray([
        feature_lookup(cache, row["word"]) for row in validation_rows])
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=5000,
            random_state=0),
    )
    model.fit(
        x_train, y_train,
        logisticregression__sample_weight=_training_source_weights(
            train_rows))
    probability = model.predict_proba(x_validation)[:, 1]
    exact_probability = np.asarray([
        float(jones_polynomial(row["word"]) == ((0, 1),))
        for row in validation_rows])
    coefficients = model.named_steps["logisticregression"].coef_[0]
    return {
        "cache": cache,
        "feature_logistic": {
            "configuration": {
                "features": "four_exact_signed_log_Jones_evaluations",
                "points": cache["configuration"]["jones_points"],
                "classifier": "standardized_logistic_regression",
                "C": 1.0,
                "source_reweighting": True,
            },
            "metrics": _evaluate_levels(validation_rows, probability),
            "validation_probability_ranges": {
                "unknot": [float(probability[
                    np.asarray([int(row["label"]) for row in validation_rows])
                    == 1].min()), float(probability[
                        np.asarray([int(row["label"]) for row in validation_rows])
                        == 1].max())],
                "nonunknot": [float(probability[
                    np.asarray([int(row["label"]) for row in validation_rows])
                    == 0].min()), float(probability[
                        np.asarray([int(row["label"]) for row in validation_rows])
                        == 0].max())],
            },
            "standardized_coefficients": coefficients.tolist(),
        },
        "exact_unit_nonunit_score": {
            "meaning": (
                "one for a unit Jones polynomial, zero for a certified "
                "nonunit polynomial; used only as a ceiling"),
            "metrics": _evaluate_levels(
                validation_rows, exact_probability),
        },
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=package_root / "runs" /
                        "topology_v3_prejones_family_development.json")
    parser.add_argument("--output", type=Path, default=package_root / "runs" /
                        "topology_v3_prejones_family_jones_ceiling.json")
    parser.add_argument("--feature_cache", type=Path, default=
                        package_root / "runs" /
                        "topology_v3_prejones_family_jones_features.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    collisions = [path for path in (args.output, args.feature_cache)
                  if path.exists()]
    if collisions and not args.overwrite:
        raise FileExistsError("refusing to overwrite " +
                              ", ".join(map(str, collisions)))
    artifact = load_family_development(args.data)
    evaluated = evaluate_family_jones(artifact)
    save_topology_feature_cache(
        evaluated.pop("cache"), args.feature_cache,
        overwrite=args.overwrite)
    report = {
        "protocol": PROTOCOL,
        "changes": [
            "Evaluate Jones on the unchanged family-held-out split.",
            "Fit only on training rows with inverse source-frequency weights.",
            "Aggregate validation by the same 30 unique sources as the pre-Jones ensemble.",
            "Keep Jones features ineligible for deployment and confirmation untouched.",
        ],
        "configuration": {
            "data": str(args.data.resolve()),
            "data_sha256": _sha256(args.data),
            "feature_cache": str(args.feature_cache.resolve()),
        },
        **evaluated,
        "comparison": {
            "prejones_centered_ensemble_source_auc": 0.7811111111111111,
            "jones_feature_source_auc": evaluated["feature_logistic"][
                "metrics"]["independent_source_aggregated"]["auc"],
            "validation_sources_per_class": 30,
            "source_pairwise_auc_denominator": 900,
            "prejones_pairwise_auc_credit": 703.0,
            "jones_pairwise_auc_credit": 900.0,
            "raw_ratio_to_jones_feature_auc": 0.7811111111111111,
            "fraction_of_auc_headroom_above_chance": (
                (0.7811111111111111 - 0.5) / (1.0 - 0.5)),
        },
        "confirmation_status": "not_materialized_not_loaded_not_evaluated",
        "test_status": "no_test_split_created",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "jones_feature_row_auc": report["feature_logistic"]["metrics"][
            "row_level"]["auc"],
        "jones_feature_source_auc": report["feature_logistic"]["metrics"][
            "independent_source_aggregated"]["auc"],
        "exact_jones_source_auc": report["exact_unit_nonunit_score"][
            "metrics"]["independent_source_aggregated"]["auc"],
        "prejones_fraction_of_ceiling": report["comparison"][
            "fraction_of_auc_headroom_above_chance"],
        "confirmation_status": report["confirmation_status"],
        "output": str(args.output.resolve()),
    }, indent=2))
    return report


if __name__ == "__main__":
    main()
