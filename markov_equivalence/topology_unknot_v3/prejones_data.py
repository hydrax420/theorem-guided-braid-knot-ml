"""Build a shortcut-resistant development corpus for a pre-Jones residual.

The source pairs are the locked same-grid benchmark: every positive has a
replayable grid certificate and every negative is a named Conway or
Kinoshita--Terasaka presentation.  Source pairs are split before any Markov
views are generated.  Candidate views are selected by out-of-fold propensity
matching under the unchanged spelling-only baseline.

This module intentionally creates train and validation splits only.  It does
not manufacture or open a test split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from markov_equivalence.embed.markov_moves import random_markov_view
from markov_equivalence.topology_unknot.certificates import (
    topology_certificate_cascade,
)
from markov_equivalence.topology_unknot_v3.jones import jones_polynomial
from markov_equivalence.unknot.baselines import (
    evaluate_baselines,
    spelling_features,
)
from markov_equivalence.unknot.data import (
    MAX_GENERATOR,
    bennequin_certifies_nonunknot,
)


PROTOCOL = "topology_unknot_v3_prejones_propensity_matched_v1"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(seed, *parts):
    payload = json.dumps([int(seed), *map(str, parts)], separators=(",", ":"))
    return int.from_bytes(
        hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest(),
        "big",
    )


def _source_pairs(report, certificate_artifact):
    certificates = {
        str(item["pair_id"]): item
        for item in certificate_artifact["certificates"]
    }
    grouped = defaultdict(dict)
    for row in report["presentation_predictions"]:
        pair_id = str(row["presentation_id"])
        label = int(row["label"])
        if label in grouped[pair_id]:
            raise ValueError(f"duplicate label {label} in {pair_id}")
        grouped[pair_id][label] = {
            "source_pair_id": pair_id,
            "target_name": str(row["target_name"]),
            "label": label,
            "word": list(map(int, row["word"])),
        }
    if any(set(pair) != {0, 1} for pair in grouped.values()):
        raise ValueError("locked report does not contain complete source pairs")
    if set(grouped) != set(certificates):
        raise ValueError("locked report and positive certificates disagree")
    for pair_id, pair in grouped.items():
        positive = pair[1]
        certificate = certificates[pair_id]
        if positive["word"] != list(map(int, certificate["word"])):
            raise ValueError(f"positive certificate word changed for {pair_id}")
        payload = {
            key: value for key, value in certificate.items() if key != "sha256"
        }
        actual = hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        if actual != certificate["sha256"]:
            raise ValueError(f"positive certificate hash failed for {pair_id}")
        positive["source_certificate_sha256"] = certificate["sha256"]
    return dict(grouped)


def stratified_source_split(pairs, seed=20_260_803, validation_fraction=0.25):
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must lie in (0, 1)")
    by_target = defaultdict(list)
    for pair_id, pair in pairs.items():
        target_names = {row["target_name"] for row in pair.values()}
        if len(target_names) != 1:
            raise ValueError(f"source pair target mismatch for {pair_id}")
        by_target[next(iter(target_names))].append(pair_id)
    train_ids = []
    validation_ids = []
    rng = random.Random(seed)
    for target_name in sorted(by_target):
        identifiers = sorted(by_target[target_name])
        rng.shuffle(identifiers)
        validation_count = max(1, round(
            validation_fraction * len(identifiers)))
        validation_ids.extend(identifiers[:validation_count])
        train_ids.extend(identifiers[validation_count:])
    if set(train_ids) & set(validation_ids):
        raise AssertionError("source split overlaps")
    return tuple(sorted(train_ids)), tuple(sorted(validation_ids))


def _candidate_views(row, pool_size, move_count, maximum_length, seed):
    rng = random.Random(_stable_seed(
        seed, row["source_pair_id"], row["label"], "candidate-pool"))
    candidates = []
    for index in range(pool_size):
        word = random_markov_view(
            row["word"], rng, n_moves=move_count,
            max_len=maximum_length, max_gen_allowed=MAX_GENERATOR,
            weights=(3, 3, 2, 2, 1, 1, 0),
        )
        candidates.append({
            **row,
            "candidate_index": index,
            "word": list(map(int, word)),
        })
    return candidates


def _propensity_pipeline():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced", max_iter=3000, random_state=0),
    )


def _fit_propensities(train_candidates, validation_candidates, folds=5):
    x_train = np.stack([
        spelling_features(row["word"]) for row in train_candidates])
    y_train = np.asarray([
        int(row["label"]) for row in train_candidates], dtype=int)
    groups = np.asarray([
        row["source_pair_id"] for row in train_candidates])
    unique_groups = len(set(groups))
    if unique_groups < folds:
        raise ValueError("not enough source groups for propensity folds")
    oof = np.empty(len(train_candidates), dtype=float)
    for fit_indices, held_indices in GroupKFold(folds).split(
            x_train, y_train, groups):
        model = _propensity_pipeline()
        model.fit(x_train[fit_indices], y_train[fit_indices])
        oof[held_indices] = model.predict_proba(x_train[held_indices])[:, 1]
    final = _propensity_pipeline()
    final.fit(x_train, y_train)
    x_validation = np.stack([
        spelling_features(row["word"]) for row in validation_candidates])
    validation = final.predict_proba(x_validation)[:, 1]
    return oof, validation


def _select_source_views(
        candidates, probabilities, views_per_source, spelling_scale,
        propensity_extremeness_weight=0.0, lexical_weight=0.1):
    by_label = defaultdict(list)
    by_probability = defaultdict(list)
    for row, probability in zip(candidates, probabilities):
        label = int(row["label"])
        by_label[label].append(row)
        by_probability[label].append(float(probability))
    if any(len(by_label[label]) < views_per_source for label in (0, 1)):
        raise ValueError("candidate pool is too small for disjoint matching")
    positive_features = np.stack([
        spelling_features(row["word"]) for row in by_label[1]])
    negative_features = np.stack([
        spelling_features(row["word"]) for row in by_label[0]])
    lexical = np.mean(np.abs(
        positive_features[:, None, :] - negative_features[None, :, :]
    ) / spelling_scale[None, None, :], axis=-1)
    positive_probability = np.asarray(by_probability[1])[:, None]
    negative_probability = np.asarray(by_probability[0])[None, :]
    cost = (
        np.abs(positive_probability - negative_probability)
        + propensity_extremeness_weight * (
            np.abs(positive_probability - 0.5)
            + np.abs(negative_probability - 0.5))
        + lexical_weight * lexical
    )
    positive_indices, negative_indices = linear_sum_assignment(cost)
    assignment = sorted(
        zip(cost[positive_indices, negative_indices],
            positive_indices, negative_indices),
        key=lambda item: (float(item[0]), int(item[1]), int(item[2])),
    )[:views_per_source]
    selected = []
    diagnostics = []
    source_pair_id = candidates[0]["source_pair_id"]
    for view_number, (pair_cost, positive_index, negative_index) in enumerate(
            assignment):
        pair_id = f"{source_pair_id}:matched-view:{view_number}"
        for label, index in ((1, positive_index), (0, negative_index)):
            source = by_label[label][index]
            selected.append({
                "pair_id": pair_id,
                "source_pair_id": source_pair_id,
                "target_name": source["target_name"],
                "label": float(label),
                "word": source["word"],
                "candidate_index": int(source["candidate_index"]),
                "ground_truth": (
                    "markov_view_of_grid_certified_unknot" if label == 1
                    else "named_alexander_trivial_nonunknot"),
                "source_certificate_sha256": source.get(
                    "source_certificate_sha256"),
            })
        diagnostics.append({
            "pair_id": pair_id,
            "cost": float(pair_cost),
            "positive_propensity": float(
                by_probability[1][positive_index]),
            "negative_propensity": float(
                by_probability[0][negative_index]),
            "lexical_distance": float(
                lexical[positive_index, negative_index]),
        })
    return selected, diagnostics


def _select_split(
        candidates, probabilities, source_ids, views_per_source,
        spelling_scale, propensity_extremeness_weight, lexical_weight):
    indices = defaultdict(list)
    for index, row in enumerate(candidates):
        indices[row["source_pair_id"]].append(index)
    selected = []
    diagnostics = []
    for source_pair_id in source_ids:
        source_indices = indices[source_pair_id]
        rows, details = _select_source_views(
            [candidates[index] for index in source_indices],
            probabilities[source_indices], views_per_source, spelling_scale,
            propensity_extremeness_weight, lexical_weight)
        selected.extend(rows)
        diagnostics.extend(details)
    return selected, diagnostics


def _negative_source_cascade_audit(pairs, assignment_budget):
    outcomes = {}
    for pair_id in sorted(pairs):
        word = pairs[pair_id][0]["word"]
        result = topology_certificate_cascade(
            word, finite_groups=("S3", "A4"),
            assignment_budget=assignment_budget, collect_all=True)
        outcomes[pair_id] = [
            certificate["type"] for certificate in result["certificates"]]
    return {
        "audited": len(outcomes),
        "certified": sum(bool(value) for value in outcomes.values()),
        "certificate_types": dict(sorted(Counter(
            kind for values in outcomes.values() for kind in values
        ).items())),
        "all_prejones_gates_abstain": not any(outcomes.values()),
    }


def build_prejones_development(
        report, certificate_artifact, seed=20_260_803,
        validation_fraction=0.25, candidate_pool_size=96,
        markov_moves=20, views_per_source=4, maximum_length=30,
        propensity_folds=5, propensity_extremeness_weight=0.0,
        lexical_weight=0.1, maximum_shortcut_strength_auc=0.60,
        assignment_budget=100_000, run_exact_source_audit=True):
    pairs = _source_pairs(report, certificate_artifact)
    train_ids, validation_ids = stratified_source_split(
        pairs, seed=seed, validation_fraction=validation_fraction)
    candidates = {"train": [], "validation": []}
    for split_name, source_ids in (
            ("train", train_ids), ("validation", validation_ids)):
        for pair_id in source_ids:
            for label in (1, 0):
                candidates[split_name].extend(_candidate_views(
                    pairs[pair_id][label], candidate_pool_size,
                    markov_moves, maximum_length, seed))
    oof, validation_probability = _fit_propensities(
        candidates["train"], candidates["validation"],
        folds=propensity_folds)
    train_feature_matrix = np.stack([
        spelling_features(row["word"]) for row in candidates["train"]])
    spelling_scale = train_feature_matrix.std(axis=0)
    spelling_scale[spelling_scale < 1e-6] = 1.0
    selected = {}
    matching = {}
    selected["train"], matching["train"] = _select_split(
        candidates["train"], oof, train_ids, views_per_source,
        spelling_scale, propensity_extremeness_weight, lexical_weight)
    selected["validation"], matching["validation"] = _select_split(
        candidates["validation"], validation_probability, validation_ids,
        views_per_source, spelling_scale, propensity_extremeness_weight,
        lexical_weight)
    baseline = evaluate_baselines(
        selected["train"], selected["validation"])
    spelling_auc = float(baseline["spelling_logistic"]["auc"])
    shortcut_strength_auc = max(spelling_auc, 1.0 - spelling_auc)

    train_words = {tuple(row["word"]) for row in selected["train"]}
    validation_words = {
        tuple(row["word"]) for row in selected["validation"]}
    source_overlap = set(train_ids) & set(validation_ids)
    generated_overlap = train_words & validation_words
    selected_bennequin = {
        split_name: sum(
            bennequin_certifies_nonunknot(row["word"])
            for row in rows)
        for split_name, rows in selected.items()
    }
    source_audit = (
        _negative_source_cascade_audit(pairs, assignment_budget)
        if run_exact_source_audit else {
            "audited": 0, "certified": None,
            "certificate_types": {},
            "all_prejones_gates_abstain": None,
        })
    jones_audit = {
        "unit_positive_sources": sum(
            jones_polynomial(pair[1]["word"]) == ((0, 1),)
            for pair in pairs.values()),
        "nonunit_negative_sources": sum(
            jones_polynomial(pair[0]["word"]) != ((0, 1),)
            for pair in pairs.values()),
        "source_pairs": len(pairs),
        "role": "exact safety gate after the pre-Jones neural estimate",
    }
    gate_checks = {
        "both_labels_in_each_split": all(
            set(Counter(int(row["label"]) for row in rows)) == {0, 1}
            for rows in selected.values()),
        "source_pairs_disjoint": not source_overlap,
        "generated_words_disjoint": not generated_overlap,
        "selected_bennequin_abstains": not any(
            selected_bennequin.values()),
        "prejones_negative_source_gates_abstain": bool(
            source_audit["all_prejones_gates_abstain"]),
        "maximum_orientation_free_spelling_auc": bool(
            shortcut_strength_auc <= maximum_shortcut_strength_auc),
        "jones_separates_source_classes": bool(
            jones_audit["unit_positive_sources"] == len(pairs)
            and jones_audit["nonunit_negative_sources"] == len(pairs)),
    }
    return {
        "protocol": PROTOCOL,
        "changes": [
            "Use named Alexander-trivial Conway/Kinoshita-Terasaka negatives that survive the pre-Jones exact cascade.",
            "Use independently grid-certified complex unknots as positives.",
            "Split by source presentation before generating any Markov views.",
            "Select disjoint views with out-of-fold spelling-propensity matching.",
            "Gate the orientation-free spelling AUC, so an invertible below-chance shortcut cannot pass.",
            "Reserve exact Jones for the post-neural safety/certificate stage.",
        ],
        "configuration": {
            "seed": int(seed),
            "validation_fraction": float(validation_fraction),
            "candidate_pool_size_per_label_per_source": int(
                candidate_pool_size),
            "markov_moves": int(markov_moves),
            "views_per_source": int(views_per_source),
            "maximum_length": int(maximum_length),
            "propensity_folds": int(propensity_folds),
            "propensity_extremeness_weight": float(
                propensity_extremeness_weight),
            "lexical_weight": float(lexical_weight),
            "maximum_shortcut_strength_auc": float(
                maximum_shortcut_strength_auc),
            "finite_group_assignment_budget": int(assignment_budget),
        },
        "metadata": {
            "source_pair_counts": {
                "train": len(train_ids), "validation": len(validation_ids)},
            "selected_pair_counts": {
                split_name: len(rows) // 2
                for split_name, rows in selected.items()},
            "selected_row_counts": {
                split_name: len(rows)
                for split_name, rows in selected.items()},
            "target_counts": {
                split_name: dict(sorted(Counter(
                    pairs[pair_id][0]["target_name"]
                    for pair_id in source_ids
                ).items()))
                for split_name, source_ids in (
                    ("train", train_ids), ("validation", validation_ids))
            },
            "baseline": baseline,
            "spelling_auc_raw": spelling_auc,
            "spelling_auc_orientation_free": shortcut_strength_auc,
            "overlap_audit": {
                "source_pair_overlap": len(source_overlap),
                "generated_word_overlap": len(generated_overlap),
                "unique_train_words": len(train_words),
                "unique_validation_words": len(validation_words),
            },
            "exact_prejones_audit": {
                "negative_sources": source_audit,
                "selected_bennequin_certificates": selected_bennequin,
                "topology_invariance_note": (
                    "Alexander, Fox, and finite-group outcomes are invariant "
                    "under the generated Markov moves; Bennequin was also "
                    "rechecked on every selected view."),
            },
            "jones_after_neural_audit": jones_audit,
            "matching_summary": {
                split_name: {
                    "mean_cost": float(np.mean([
                        row["cost"] for row in rows])),
                    "mean_absolute_propensity_gap": float(np.mean([
                        abs(row["positive_propensity"]
                            - row["negative_propensity"])
                        for row in rows])),
                    "maximum_absolute_propensity_gap": float(np.max([
                        abs(row["positive_propensity"]
                            - row["negative_propensity"])
                        for row in rows])),
                }
                for split_name, rows in matching.items()
            },
            "data_gate": {
                "passed": all(gate_checks.values()),
                "checks": gate_checks,
            },
            "test_status": "not_created_not_loaded_not_evaluated",
        },
        "source_split": {
            "train": list(train_ids), "validation": list(validation_ids)},
        "splits": selected,
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path,
        default=package_root / "runs" /
        "unknot_same_grid_pipeline_frozen.json")
    parser.add_argument(
        "--certificates", type=Path,
        default=package_root / "runs" /
        "unknot_same_grid_pipeline_certificates.json")
    parser.add_argument(
        "--output", type=Path,
        default=package_root / "runs" /
        "topology_v3_prejones_development.json")
    parser.add_argument("--seed", type=int, default=20_260_803)
    parser.add_argument("--candidate_pool_size", type=int, default=96)
    parser.add_argument("--markov_moves", type=int, default=20)
    parser.add_argument("--views_per_source", type=int, default=4)
    parser.add_argument("--maximum_length", type=int, default=30)
    parser.add_argument("--skip_exact_source_audit", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    report = json.loads(args.report.read_text())
    certificates = json.loads(args.certificates.read_text())
    expected_hash = report["control_certificate_artifact"]["sha256"]
    if _sha256(args.certificates) != expected_hash:
        raise ValueError("locked positive certificate artifact hash changed")
    artifact = build_prejones_development(
        report, certificates, seed=args.seed,
        candidate_pool_size=args.candidate_pool_size,
        markov_moves=args.markov_moves,
        views_per_source=args.views_per_source,
        maximum_length=args.maximum_length,
        run_exact_source_audit=not args.skip_exact_source_audit)
    artifact["metadata"]["source"] = {
        "report": str(args.report.resolve()),
        "report_sha256": _sha256(args.report),
        "certificates": str(args.certificates.resolve()),
        "certificates_sha256": _sha256(args.certificates),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps({
        "data_gate": artifact["metadata"]["data_gate"],
        "source_pair_counts": artifact["metadata"]["source_pair_counts"],
        "selected_pair_counts": artifact["metadata"]["selected_pair_counts"],
        "spelling_auc_raw": artifact["metadata"]["spelling_auc_raw"],
        "spelling_auc_orientation_free": artifact["metadata"][
            "spelling_auc_orientation_free"],
        "test_status": artifact["metadata"]["test_status"],
        "output": str(args.output.resolve()),
    }, indent=2))
    return artifact


if __name__ == "__main__":
    main()
