"""Reproduce the Hietarinta initialization-to-basin screening analysis.

The expensive optimization endpoints are read from the archived 1,024-restart
report.  Initial parameters are regenerated exactly from its stored seed and
configuration, then scored with raw coordinates, 19 conjugacy-invariant
features, and the single ``Re tr(A0) = log|det exp(A0)|`` feature.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import expm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROTOCOL = "topology_unknot_v3_hietarinta_basin_predictability_rebuild_v1"
TWO_TWO_LABELS = frozenset({"H2,2", "H0,2", "H1,2", "H1,1"})
RARE_THREE_LABELS = frozenset({"H0,2", "H1,2", "H1,1"})


def regenerate_initial_parameters(config):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(config["seed"]))
    parameters = torch.empty(
        int(config["restarts"]), 34, dtype=torch.float64)
    parameters[:, :32].normal_(
        mean=0.0, std=float(config["initialization_scale"]),
        generator=generator)
    parameters[:, 32].normal_(
        mean=0.0, std=float(config["log_q_scale"]), generator=generator)
    parameters[:, 33].uniform_(
        -math.pi, math.pi, generator=generator)
    return parameters.numpy()


def initial_matrix(parameters):
    parameters = np.asarray(parameters, dtype=np.float64)
    logarithm = (
        parameters[:16] + 1j * parameters[16:32]).reshape(4, 4)
    return expm(logarithm).astype(np.complex128)


def invariant_features(parameters):
    """Nineteen local-gauge/conjugacy invariants of ``(R0, q0)``."""
    parameters = np.asarray(parameters, dtype=np.float64)
    matrix = initial_matrix(parameters)
    values = []
    power = np.eye(4, dtype=np.complex128)
    for _ in range(8):
        power = power @ matrix
        trace = np.trace(power)
        values.extend((trace.real, trace.imag))
    values.extend((
        math.log(abs(np.linalg.det(matrix))),
        float(parameters[32]),
        float(parameters[33]),
    ))
    return np.asarray(values, dtype=np.float64)


def class_label(record):
    labels = record.get("class_assignment", {}).get("confirmed_labels") or []
    return labels[0] if len(labels) == 1 else "unassigned"


def target_labels(records, accepted):
    return np.asarray(
        [class_label(record) in accepted for record in records],
        dtype=np.int64)


def _model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=5000,
            random_state=0),
    )


def cross_validated_auc(features, labels, folds=5, seed=0):
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    scores = cross_val_predict(
        _model(), np.asarray(features), np.asarray(labels),
        cv=splitter, method="predict_proba")[:, 1]
    return float(roc_auc_score(labels, scores)), scores


def stratified_bootstrap_auc(labels, scores, resamples=5000, seed=20260812):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(seed)
    values = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = np.concatenate((
            rng.choice(positive, len(positive), replace=True),
            rng.choice(negative, len(negative), replace=True),
        ))
        values[index] = roc_auc_score(labels[sample], scores[sample])
    return [float(value) for value in np.quantile(values, (0.025, 0.975))]


def _quartile_table(trace_feature, labels):
    boundaries = np.quantile(trace_feature, (0.0, 0.25, 0.5, 0.75, 1.0))
    rows = []
    for index in range(4):
        if index == 3:
            mask = ((trace_feature >= boundaries[index])
                    & (trace_feature <= boundaries[index + 1]))
        else:
            mask = ((trace_feature >= boundaries[index])
                    & (trace_feature < boundaries[index + 1]))
        rows.append({
            "range": [float(boundaries[index]),
                      float(boundaries[index + 1])],
            "count": int(mask.sum()),
            "positive_rate": float(np.mean(labels[mask])),
        })
    return rows


def analyze(source_report, bootstrap_resamples=5000):
    source_report = Path(source_report)
    source = json.loads(source_report.read_text())
    parameters = regenerate_initial_parameters(source["config"])
    records = source["restarts"]
    if len(parameters) != len(records):
        raise ValueError("configuration and endpoint count disagree")
    invariants = np.stack([invariant_features(row) for row in parameters])
    two_two = target_labels(records, TWO_TWO_LABELS)
    rare_three = target_labels(records, RARE_THREE_LABELS)

    invariant_auc, invariant_scores = cross_validated_auc(
        invariants, two_two)
    raw_auc, _ = cross_validated_auc(parameters, two_two)
    rare_auc, rare_scores = cross_validated_auc(invariants, rare_three)
    trace_feature = invariants[:, 16]
    trace_auc = float(roc_auc_score(two_two, trace_feature))
    logarithms = (parameters[:, :16] + 1j * parameters[:, 16:32]).reshape(
        -1, 4, 4)
    trace_identity_error = float(np.max(np.abs(
        trace_feature - np.trace(logarithms, axis1=1, axis2=2).real)))

    return {
        "protocol": PROTOCOL,
        "source_report": str(source_report),
        "restart_count": len(records),
        "targets": {
            "two_two_branch": int(two_two.sum()),
            "rare_three": int(rare_three.sum()),
        },
        "features": {
            "raw_initialization_coordinates": 34,
            "conjugacy_invariants": 19,
        },
        "predictability": {
            "two_two_invariant_auc": invariant_auc,
            "two_two_invariant_ci95": stratified_bootstrap_auc(
                two_two, invariant_scores, bootstrap_resamples),
            "rare_three_invariant_auc": rare_auc,
            "rare_three_invariant_ci95": stratified_bootstrap_auc(
                rare_three, rare_scores, bootstrap_resamples),
            "raw_coordinate_auc": raw_auc,
            "single_trace_auc": trace_auc,
            "single_over_multivariate_auc_ratio": (
                trace_auc / invariant_auc),
        },
        "trace_rule": {
            "identity": "Re tr(A0) = log|det exp(A0)|",
            "maximum_numeric_identity_error": trace_identity_error,
            "quartiles": _quartile_table(trace_feature, two_two),
        },
    }


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-report", type=Path,
        default=root / "results" / "theorem_guided" /
        "topology_v3_hietarinta_ybe_1024.json")
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    parser.add_argument(
        "--output", type=Path,
        default=root / "results" /
        "recomputed_hietarinta_basin_predictability.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    report = analyze(args.source_report, args.bootstrap_resamples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["predictability"], indent=2))


if __name__ == "__main__":
    main()
