"""Build a spelling-matched v3 development subset without touching test.

The matching score uses the same fixed lexical feature map as the audit but
does not weaken that audit.  It retains whole positive/negative pairs whose
presentations are already close, rather than deleting baseline features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from markov_equivalence.unknot.baselines import (
    evaluate_baselines,
    spelling_features,
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def complete_pairs(rows):
    grouped = defaultdict(dict)
    for row in rows:
        pair_id = str(row["pair_id"])
        label = int(row["label"])
        if label in grouped[pair_id]:
            raise ValueError(f"duplicate label {label} in pair {pair_id}")
        grouped[pair_id][label] = row
    malformed = [
        pair_id for pair_id, pair in grouped.items()
        if set(pair) != {0, 1}
    ]
    if malformed:
        raise ValueError("every shortcut-matching pair must have both labels")
    return [
        (pair_id, pair[1], pair[0])
        for pair_id, pair in sorted(grouped.items())
    ]


def spelling_scale(train_rows):
    matrix = np.stack([
        spelling_features(row["word"]) for row in train_rows])
    scale = matrix.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return scale


def pair_spelling_distance(positive, negative, scale):
    difference = np.abs(
        spelling_features(positive["word"])
        - spelling_features(negative["word"])
    )
    return float(np.mean(difference / scale))


def pair_distances(rows, scale):
    pairs = complete_pairs(rows)
    distances = np.asarray([
        pair_spelling_distance(positive, negative, scale)
        for _, positive, negative in pairs
    ])
    return pairs, distances


def rows_within_threshold(pairs, distances, threshold):
    selected = []
    for (_, positive, negative), distance in zip(pairs, distances):
        if distance <= threshold:
            selected.extend([positive, negative])
    return selected


def stored_negative_certificate_audit(rows):
    negatives = [row for row in rows if int(row["label"]) == 0]
    positives = [row for row in rows if int(row["label"]) == 1]
    certificate_types = Counter()
    certified_negatives = 0
    for row in negatives:
        certificate = row.get("certificate")
        if isinstance(certificate, dict):
            certificate_type = str(certificate.get("type", "unknown"))
            certificate_types[certificate_type] += 1
            if (certificate_type.startswith("nontrivial_")
                    or certificate_type == "bennequin_inequality"):
                certified_negatives += 1
    residual_counts = {
        "negative": len(negatives) - certified_negatives,
        # Stored positive generation certificates are not assumed available to
        # deployment search, so positives remain in this conservative audit.
        "positive": len(positives),
    }
    return {
        "negative_rows": len(negatives),
        "positive_rows": len(positives),
        "stored_exact_negative_certificates": certified_negatives,
        "negative_certificate_coverage": (
            certified_negatives / len(negatives) if negatives else None),
        "certificate_types": dict(sorted(certificate_types.items())),
        "conservative_post_negative_gate_label_counts": residual_counts,
        "both_residual_classes_present": all(residual_counts.values()),
    }


def build_shortcut_matched_development(
        artifact, retain_fraction=0.15,
        maximum_spelling_auc=0.60, minimum_validation_pairs=100):
    if not 0.0 < retain_fraction <= 1.0:
        raise ValueError("retain fraction must lie in (0, 1]")
    source_splits = artifact["splits"]
    # Test is intentionally never bound or copied by this builder.
    train_rows = source_splits["train"]
    validation_rows = source_splits["validation"]
    scale = spelling_scale(train_rows)
    train_pairs, train_distances = pair_distances(train_rows, scale)
    validation_pairs, validation_distances = pair_distances(
        validation_rows, scale)
    threshold = float(np.quantile(
        train_distances, retain_fraction, method="linear"))
    selected_train = rows_within_threshold(
        train_pairs, train_distances, threshold)
    selected_validation = rows_within_threshold(
        validation_pairs, validation_distances, threshold)
    baselines = evaluate_baselines(selected_train, selected_validation)
    certificate_audit = {
        "train": stored_negative_certificate_audit(selected_train),
        "validation": stored_negative_certificate_audit(
            selected_validation),
    }
    validation_pair_count = len(selected_validation) // 2
    spelling_auc = baselines["spelling_logistic"]["auc"]
    gate_checks = {
        "minimum_validation_pairs": bool(
            validation_pair_count >= minimum_validation_pairs),
        "maximum_spelling_auc": bool(
            spelling_auc <= maximum_spelling_auc),
        "complete_balanced_pairs": bool(
            len(selected_train) == 2 * len(complete_pairs(selected_train))
            and len(selected_validation) == 2 * len(
                complete_pairs(selected_validation))),
    }
    gate_checks["both_residual_classes_present"] = bool(
        certificate_audit["train"]["both_residual_classes_present"]
        and certificate_audit["validation"][
            "both_residual_classes_present"])
    return {
        "protocol": "topology_v3_shortcut_matched_development_v1",
        "configuration": {
            "retain_fraction": float(retain_fraction),
            "distance": (
                "mean absolute standardized difference in the unchanged "
                "spelling_features vector"),
            "threshold_fitted_on": "training pairs only",
            "quantile_method": "linear",
            "maximum_spelling_auc": float(maximum_spelling_auc),
            "minimum_validation_pairs": int(minimum_validation_pairs),
        },
        "metadata": {
            "source_protocol": artifact["metadata"].get("protocol"),
            "source_pair_counts": {
                "train": len(train_pairs),
                "validation": len(validation_pairs),
            },
            "selected_pair_counts": {
                "train": len(selected_train) // 2,
                "validation": validation_pair_count,
            },
            "training_distance_threshold": threshold,
            "validation_distance_summary": {
                "minimum": float(validation_distances.min()),
                "median": float(np.median(validation_distances)),
                "maximum": float(validation_distances.max()),
            },
            "baselines": baselines,
            "exact_certificate_audit": certificate_audit,
            "gate": {
                "pre_cascade_shortcut_passed": all(
                    gate_checks[key] for key in (
                        "minimum_validation_pairs",
                        "maximum_spelling_auc",
                        "complete_balanced_pairs")),
                "learned_residual_ready": all(gate_checks.values()),
                "checks": gate_checks,
            },
            "test_status": "not_loaded_not_copied_not_evaluated",
            "interpretation": (
                "The matched subset lowers pre-cascade spelling leakage. "
                "It does not manufacture exact-cascade-resistant negatives."),
        },
        "splits": {
            "train": selected_train,
            "validation": selected_validation,
        },
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=package_root / "runs" /
        "unknot_grid_generalization_data.json")
    parser.add_argument("--retain_fraction", type=float, default=0.15)
    parser.add_argument("--maximum_spelling_auc", type=float, default=0.60)
    parser.add_argument("--minimum_validation_pairs", type=int, default=100)
    parser.add_argument(
        "--output", type=Path,
        default=package_root / "runs" /
        "topology_v3_shortcut_matched_development.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    source = json.loads(args.source.read_text())
    result = build_shortcut_matched_development(
        source, retain_fraction=args.retain_fraction,
        maximum_spelling_auc=args.maximum_spelling_auc,
        minimum_validation_pairs=args.minimum_validation_pairs)
    result["metadata"]["source"] = {
        "path": str(args.source.resolve()),
        "sha256": _sha256(args.source),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    summary = {
        "selected_pair_counts": result["metadata"][
            "selected_pair_counts"],
        "spelling_auc": result["metadata"]["baselines"][
            "spelling_logistic"]["auc"],
        "pre_cascade_shortcut_passed": result["metadata"]["gate"][
            "pre_cascade_shortcut_passed"],
        "learned_residual_ready": result["metadata"]["gate"][
            "learned_residual_ready"],
        "test_status": result["metadata"]["test_status"],
        "output": str(args.output.resolve()),
    }
    print(json.dumps(summary, indent=2))
    return result


if __name__ == "__main__":
    main()
