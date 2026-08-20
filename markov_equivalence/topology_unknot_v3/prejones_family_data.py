"""Family-held-out pre-Jones corpus from the sanctioned grid sources.

Only Alexander-trivial, exact-Jones-nonunit knot presentations are used as
negatives.  Replayably certified complex unknots provide positive controls.
Knot families and control certificates are split before any Markov views are
generated.  The confirmation split is named and counted but never materialized
by this development builder.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.permutation import num_components
from markov_equivalence.comparison.invariants import alexander_fingerprint
from markov_equivalence.topology_unknot.certificates import (
    topology_certificate_cascade,
)
from markov_equivalence.topology_unknot_v3.jones import jones_polynomial
from markov_equivalence.topology_unknot_v3.prejones_data import (
    _candidate_views,
    _sha256,
)
from markov_equivalence.unknot.baselines import (
    evaluate_baselines,
    spelling_features,
)
from markov_equivalence.unknot.data import (
    MAX_GENERATOR,
    bennequin_certifies_nonunknot,
)


PROTOCOL = "topology_unknot_v3_prejones_family_holdout_v1"


def _word_hash(word):
    payload = json.dumps(list(map(int, word)), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_word(value):
    parsed = ast.literal_eval(str(value))
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("braid field is not a sequence")
    word = tuple(int(generator) for generator in parsed)
    if not word or any(
            generator == 0 or abs(generator) > MAX_GENERATOR
            for generator in word):
        raise ValueError("braid is empty or outside model support")
    strands = max(map(abs, word)) + 1
    if num_components(word, strands) != 1:
        raise ValueError("braid closure is not a knot")
    return word


def load_sanctioned_neutral_negatives(paths, maximum_length=60):
    """Load and independently verify every usable Alexander-unit row."""
    rows = []
    exclusions = Counter()
    seen_words = set()
    source_hashes = {}
    for path in map(Path, paths):
        source_hashes[str(path.resolve())] = _sha256(path)
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"index", "A", "knot name", "mirror", "braid"}
            if not required <= set(reader.fieldnames or ()):
                raise ValueError(f"sanctioned source schema changed: {path}")
            for row in reader:
                if str(row["A"]).strip() != "1":
                    exclusions["not_source_alexander_unit"] += 1
                    continue
                try:
                    word = _parse_word(row["braid"])
                except (SyntaxError, TypeError, ValueError):
                    exclusions["invalid_braid"] += 1
                    continue
                if len(word) > maximum_length:
                    exclusions["overlength"] += 1
                    continue
                if word in seen_words:
                    exclusions["duplicate_exact_word"] += 1
                    continue
                fingerprint = alexander_fingerprint(word)
                if fingerprint != (1,):
                    raise AssertionError("source A=1 disagrees with exact Alexander")
                polynomial = jones_polynomial(word)
                if polynomial == ((0, 1),):
                    exclusions["jones_unit_abstention"] += 1
                    continue
                seen_words.add(word)
                family = str(row["knot name"]).strip()
                mirror = str(row["mirror"]).strip()
                source_id = f"{path.name}:{row['index']}:{_word_hash(word)[:12]}"
                rows.append({
                    "negative_source_id": source_id,
                    "family": family,
                    "identity": f"{family}:{mirror}",
                    "mirror": mirror,
                    "word": list(word),
                    "source_file": str(path.resolve()),
                    "source_index": str(row["index"]),
                    "word_sha256": _word_hash(word),
                    "jones_sha256": hashlib.sha256(json.dumps(
                        polynomial, separators=(",", ":")
                    ).encode("utf-8")).hexdigest(),
                })
    if len({row["negative_source_id"] for row in rows}) != len(rows):
        raise AssertionError("negative source IDs are not unique")
    return rows, {
        "source_sha256": source_hashes,
        "exclusions": dict(sorted(exclusions.items())),
        "verified_rows": len(rows),
        "families": len({row["family"] for row in rows}),
        "identities": len({row["identity"] for row in rows}),
        "exact_alexander_mismatches": 0,
        "jones_unit_rows_excluded": exclusions["jones_unit_abstention"],
    }


def split_families(rows, seed=20_260_803):
    """Choose a deterministic 16/3/3 family split balanced by row count."""
    counts = Counter(row["family"] for row in rows)
    families = sorted(counts)
    if len(families) < 9:
        raise ValueError("not enough independent families for a holdout")
    split_sizes = {
        "train": len(families) - 6,
        "validation": 3,
        "confirmation": 3,
    }
    target = {"train": 0.70, "validation": 0.15, "confirmation": 0.15}
    best = None
    rng = random.Random(seed)
    for _ in range(20_000):
        shuffled = families[:]
        rng.shuffle(shuffled)
        assignment = {
            "train": tuple(sorted(shuffled[:split_sizes["train"]])),
            "validation": tuple(sorted(shuffled[
                split_sizes["train"]:split_sizes["train"] + 3])),
            "confirmation": tuple(sorted(shuffled[-3:])),
        }
        fractions = {
            name: sum(counts[family] for family in members) / len(rows)
            for name, members in assignment.items()
        }
        error = sum((fractions[name] - target[name]) ** 2 for name in target)
        tie = tuple(assignment[name] for name in sorted(assignment))
        candidate = (error, tie, assignment, fractions)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    return best[2], best[3]


def _split_controls(certificates, negative_splits, seed):
    controls = sorted(certificates, key=lambda row: str(row["pair_id"]))
    rng = random.Random(seed)
    rng.shuffle(controls)
    # Preserve one independent certified control per held-out negative whenever
    # the inventory permits it. Reuse is confined to training; source metrics
    # on validation and any future confirmation set are then not inflated by
    # duplicate positive sources.
    counts = {name: len(rows) for name, rows in negative_splits.items()}
    validation_count = min(counts["validation"], len(controls) - 2)
    confirmation_count = min(
        counts["confirmation"], len(controls) - validation_count - 1)
    train_count = len(controls) - validation_count - confirmation_count
    if train_count < 1:
        raise ValueError("not enough certified controls")
    validation_assignment = _assign_controls(
        negative_splits["validation"], controls)
    validation_ids = {
        str(control["pair_id"]) for control in validation_assignment.values()}
    if len(validation_ids) != validation_count:
        raise AssertionError("validation controls were not assigned uniquely")
    validation = [control for control in controls
                  if str(control["pair_id"]) in validation_ids]
    remaining = [control for control in controls
                 if str(control["pair_id"]) not in validation_ids]
    rng.shuffle(remaining)
    confirmation = remaining[:confirmation_count]
    train = remaining[confirmation_count:]
    return {
        "train": train,
        "validation": validation,
        "confirmation": confirmation,
    }


def _assign_controls(negatives, controls):
    """Minimum-cost spelling matching with near-uniform control reuse."""
    repeats = math.ceil(len(negatives) / len(controls))
    slots = [control for control in controls for _ in range(repeats)]
    negative_features = np.stack([
        spelling_features(row["word"]) for row in negatives])
    slot_features = np.stack([
        spelling_features(row["word"]) for row in slots])
    scale = np.vstack([negative_features, slot_features]).std(axis=0)
    scale[scale < 1e-6] = 1.0
    weights = np.ones(negative_features.shape[1], dtype=float)
    weights[:3] = 50.0
    weights[3:3 + 2 * MAX_GENERATOR] = 5.0
    weights[-3:] = 10.0
    cost = np.average(np.abs(
        negative_features[:, None, :] - slot_features[None, :, :]
    ) / scale[None, None, :], axis=-1, weights=weights)
    negative_indices, slot_indices = linear_sum_assignment(cost)
    return {
        negatives[index]["negative_source_id"]: slots[slot_index]
        for index, slot_index in zip(negative_indices, slot_indices)
    }


def _nonlinear_baselines(train_rows, validation_rows):
    x_train = np.stack([spelling_features(row["word"]) for row in train_rows])
    y_train = np.asarray([int(row["label"]) for row in train_rows])
    x_validation = np.stack([
        spelling_features(row["word"]) for row in validation_rows])
    y_validation = np.asarray([int(row["label"]) for row in validation_rows])
    results = {}
    models = {
        "spelling_random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=4, class_weight="balanced",
            random_state=17, n_jobs=1),
        "spelling_extra_trees": ExtraTreesClassifier(
            n_estimators=400, min_samples_leaf=4, class_weight="balanced",
            random_state=19, n_jobs=1),
    }
    for name, model in models.items():
        model.fit(x_train, y_train)
        probability = model.predict_proba(x_validation)[:, 1]
        auc = float(roc_auc_score(y_validation, probability))
        results[name] = {
            "auc": auc,
            "orientation_free_auc": max(auc, 1.0 - auc),
            "accuracy_at_0.5": float(accuracy_score(
                y_validation, probability >= 0.5)),
        }
    return results


def _nuisance_models():
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=3000, random_state=11)),
        "random_forest": RandomForestClassifier(
            n_estimators=240, min_samples_leaf=4,
            class_weight="balanced", random_state=17, n_jobs=1),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=240, min_samples_leaf=4,
            class_weight="balanced", random_state=19, n_jobs=1),
    }


def _fit_nuisance_vectors(train_candidates, validation_candidates, folds=5):
    """Return OOF/final predictions from complementary spelling models."""
    x_train = np.stack([
        spelling_features(row["word"]) for row in train_candidates])
    y_train = np.asarray([
        int(row["label"]) for row in train_candidates], dtype=int)
    groups = np.asarray([
        row["source_pair_id"] for row in train_candidates])
    x_validation = np.stack([
        spelling_features(row["word"]) for row in validation_candidates])
    splitter = list(GroupKFold(folds).split(x_train, y_train, groups))
    train_columns = []
    validation_columns = []
    for prototype in _nuisance_models().values():
        oof = np.empty(len(train_candidates), dtype=float)
        for fit_indices, held_indices in splitter:
            model = prototype.__class__(**prototype.get_params()) if not (
                hasattr(prototype, "steps")) else make_pipeline(
                    StandardScaler(), LogisticRegression(
                        class_weight="balanced", max_iter=3000,
                        random_state=11))
            model.fit(x_train[fit_indices], y_train[fit_indices])
            oof[held_indices] = model.predict_proba(
                x_train[held_indices])[:, 1]
        prototype.fit(x_train, y_train)
        train_columns.append(oof)
        validation_columns.append(
            prototype.predict_proba(x_validation)[:, 1])
    return np.stack(train_columns, axis=1), np.stack(
        validation_columns, axis=1)


def _select_source_views_multi(
        candidates, nuisance_scores, views_per_source, spelling_scale,
        lexical_weight):
    by_label = defaultdict(list)
    scores = defaultdict(list)
    for row, vector in zip(candidates, nuisance_scores):
        label = int(row["label"])
        by_label[label].append(row)
        scores[label].append(np.asarray(vector, dtype=float))
    positive_features = np.stack([
        spelling_features(row["word"]) for row in by_label[1]])
    negative_features = np.stack([
        spelling_features(row["word"]) for row in by_label[0]])
    feature_weights = np.ones(positive_features.shape[1], dtype=float)
    # Length, writhe, and braid index are the easiest nonlinear handles and
    # must not be diluted by the much wider sparse bigram block.
    feature_weights[:3] = 50.0
    feature_weights[3:3 + 2 * MAX_GENERATOR] = 5.0
    feature_weights[-3:] = 10.0
    lexical = np.average(np.abs(
        positive_features[:, None, :] - negative_features[None, :, :]
    ) / spelling_scale[None, None, :], axis=-1,
        weights=feature_weights)
    positive_scores = np.stack(scores[1])
    negative_scores = np.stack(scores[0])
    nuisance = np.mean(np.abs(
        positive_scores[:, None, :] - negative_scores[None, :, :]), axis=-1)
    cost = nuisance + lexical_weight * lexical
    positive_indices, negative_indices = linear_sum_assignment(cost)
    assignment = sorted(zip(
        cost[positive_indices, negative_indices], positive_indices,
        negative_indices), key=lambda item: (
            float(item[0]), int(item[1]), int(item[2])))[:views_per_source]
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
                    else "sanctioned_alexander_trivial_nonunknot"),
                "source_certificate_sha256": source.get(
                    "source_certificate_sha256"),
            })
        diagnostics.append({
            "pair_id": pair_id,
            "cost": float(pair_cost),
            "mean_absolute_nuisance_score_gap": float(nuisance[
                positive_index, negative_index]),
            "lexical_distance": float(lexical[
                positive_index, negative_index]),
        })
    return selected, diagnostics


def _select_split_multi(
        candidates, nuisance_scores, source_ids, views_per_source,
        spelling_scale, lexical_weight):
    indices = defaultdict(list)
    for index, row in enumerate(candidates):
        indices[row["source_pair_id"]].append(index)
    selected = []
    diagnostics = []
    for source_id in source_ids:
        source_indices = indices[source_id]
        rows, details = _select_source_views_multi(
            [candidates[index] for index in source_indices],
            nuisance_scores[source_indices], views_per_source,
            spelling_scale, lexical_weight)
        selected.extend(rows)
        diagnostics.extend(details)
    return selected, diagnostics


def _source_cascade_audit(rows, assignment_budget):
    outcomes = {}
    for row in rows:
        result = topology_certificate_cascade(
            row["word"], finite_groups=("S3", "A4"),
            assignment_budget=assignment_budget, collect_all=True)
        outcomes[row["negative_source_id"]] = [
            certificate["type"] for certificate in result["certificates"]]
    kinds = Counter(kind for values in outcomes.values() for kind in values)
    return {
        "audited": len(outcomes),
        "certified": sum(bool(value) for value in outcomes.values()),
        "certificate_types": dict(sorted(kinds.items())),
        "all_prejones_gates_abstain": not any(outcomes.values()),
    }


def build_family_development(
        negative_paths, certificate_path, seed=20_260_803,
        candidate_pool_size=96, markov_moves=30, views_per_source=4,
        maximum_length=60, propensity_folds=5, lexical_weight=0.5,
        maximum_shortcut_strength_auc=0.60,
        assignment_budget=100_000, run_exact_source_audit=True):
    negatives, source_audit = load_sanctioned_neutral_negatives(
        negative_paths, maximum_length=maximum_length)
    family_split, row_fractions = split_families(negatives, seed=seed)
    family_to_split = {
        family: split for split, members in family_split.items()
        for family in members}
    negative_splits = {
        split: sorted(
            [row for row in negatives if family_to_split[row["family"]] == split],
            key=lambda row: row["negative_source_id"])
        for split in family_split}
    certificate_artifact = json.loads(Path(certificate_path).read_text())
    controls = certificate_artifact["certificates"]
    for control in controls:
        payload = {key: value for key, value in control.items() if key != "sha256"}
        actual = hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        if actual != control["sha256"]:
            raise ValueError("positive control certificate hash failed")
        if jones_polynomial(tuple(control["word"])) != ((0, 1),):
            raise AssertionError("certified unknot has nonunit Jones polynomial")
    control_splits = _split_controls(
        controls, negative_splits, seed=seed + 1)

    source_pairs = {}
    for split in ("train", "validation"):
        assignments = _assign_controls(
            negative_splits[split], control_splits[split])
        for negative in negative_splits[split]:
            control = assignments[negative["negative_source_id"]]
            pair_id = f"family-prejones:{negative['negative_source_id']}"
            source_pairs[pair_id] = {
                "split": split,
                "family": negative["family"],
                "identity": negative["identity"],
                "negative_source_id": negative["negative_source_id"],
                "control_source_id": str(control["pair_id"]),
                0: {
                    "source_pair_id": pair_id,
                    "target_name": negative["family"],
                    "label": 0,
                    "word": negative["word"],
                },
                1: {
                    "source_pair_id": pair_id,
                    "target_name": negative["family"],
                    "label": 1,
                    "word": list(map(int, control["word"])),
                    "source_certificate_sha256": control["sha256"],
                },
            }

    candidates = {"train": [], "validation": []}
    source_ids = {"train": [], "validation": []}
    for pair_id, pair in source_pairs.items():
        split = pair["split"]
        source_ids[split].append(pair_id)
        for label in (1, 0):
            candidates[split].extend(_candidate_views(
                pair[label], candidate_pool_size, markov_moves,
                maximum_length, seed))
    for split in source_ids:
        source_ids[split].sort()
    oof, validation_probability = _fit_nuisance_vectors(
        candidates["train"], candidates["validation"], folds=propensity_folds)
    train_features = np.stack([
        spelling_features(row["word"]) for row in candidates["train"]])
    spelling_scale = train_features.std(axis=0)
    spelling_scale[spelling_scale < 1e-6] = 1.0
    selected = {}
    matching = {}
    selected["train"], matching["train"] = _select_split_multi(
        candidates["train"], oof, source_ids["train"], views_per_source,
        spelling_scale, lexical_weight)
    selected["validation"], matching["validation"] = _select_split_multi(
        candidates["validation"], validation_probability,
        source_ids["validation"], views_per_source, spelling_scale,
        lexical_weight)
    for split, rows in selected.items():
        for row in rows:
            pair = source_pairs[row["source_pair_id"]]
            row.update({
                "family": pair["family"],
                "identity": pair["identity"],
                "negative_source_id": pair["negative_source_id"],
                "control_source_id": pair["control_source_id"],
                "split": split,
            })

    baseline = evaluate_baselines(selected["train"], selected["validation"])
    logistic_auc = float(baseline["spelling_logistic"]["auc"])
    nonlinear = _nonlinear_baselines(
        selected["train"], selected["validation"])
    shortcut_strengths = {
        "spelling_logistic": max(logistic_auc, 1.0 - logistic_auc),
        **{name: result["orientation_free_auc"]
           for name, result in nonlinear.items()},
    }
    train_words = {tuple(row["word"]) for row in selected["train"]}
    validation_words = {tuple(row["word"]) for row in selected["validation"]}
    train_negative_ids = {
        pair["negative_source_id"] for pair in source_pairs.values()
        if pair["split"] == "train"}
    validation_negative_ids = {
        pair["negative_source_id"] for pair in source_pairs.values()
        if pair["split"] == "validation"}
    train_control_ids = {
        str(row["pair_id"]) for row in control_splits["train"]}
    validation_control_ids = {
        str(row["pair_id"]) for row in control_splits["validation"]}
    confirmation_control_ids = {
        str(row["pair_id"]) for row in control_splits["confirmation"]}
    selected_bennequin = {
        split: sum(bennequin_certifies_nonunknot(row["word"]) for row in rows)
        for split, rows in selected.items()}
    exact_cascade = _source_cascade_audit(negatives, assignment_budget) if (
        run_exact_source_audit) else {
            "audited": 0, "certified": None,
            "certificate_types": {}, "all_prejones_gates_abstain": None}
    overlap = {
        "family_train_validation": len(
            set(family_split["train"]) & set(family_split["validation"])),
        "family_development_confirmation": len(
            (set(family_split["train"]) | set(family_split["validation"]))
            & set(family_split["confirmation"])),
        "negative_source_train_validation": len(
            train_negative_ids & validation_negative_ids),
        "control_source_train_validation": len(
            train_control_ids & validation_control_ids),
        "control_source_development_confirmation": len(
            (train_control_ids | validation_control_ids)
            & confirmation_control_ids),
        "generated_word_train_validation": len(train_words & validation_words),
    }
    gate_checks = {
        "family_groups_disjoint": overlap["family_train_validation"] == 0,
        "confirmation_families_unmaterialized": (
            overlap["family_development_confirmation"] == 0
            and not any(row["family"] in family_split["confirmation"]
                        for rows in selected.values() for row in rows)),
        "negative_sources_disjoint": overlap[
            "negative_source_train_validation"] == 0,
        "control_sources_disjoint": (
            overlap["control_source_train_validation"] == 0
            and overlap["control_source_development_confirmation"] == 0),
        "generated_words_disjoint": overlap[
            "generated_word_train_validation"] == 0,
        "both_labels_in_development_splits": all(
            {int(row["label"]) for row in rows} == {0, 1}
            for rows in selected.values()),
        "all_spelling_baselines_below_ceiling": all(
            value <= maximum_shortcut_strength_auc
            for value in shortcut_strengths.values()),
        "selected_bennequin_abstains": not any(selected_bennequin.values()),
        "all_negative_prejones_gates_abstain": bool(
            exact_cascade["all_prejones_gates_abstain"]),
        "exact_jones_separates_source_classes": True,
    }
    return {
        "protocol": PROTOCOL,
        "changes": [
            "Expand from 83 named cases to sanctioned Alexander-trivial presentations.",
            "Hold out entire canonical knot families before generating views.",
            "Train on certified Markov orbits up to braid length 60.",
            "Gate linear and nonlinear spelling-only shortcut baselines.",
            "Keep confirmation families named but completely unmaterialized.",
        ],
        "configuration": {
            "seed": seed,
            "candidate_pool_size_per_label_per_source": candidate_pool_size,
            "markov_moves": markov_moves,
            "views_per_source": views_per_source,
            "maximum_length": maximum_length,
            "propensity_folds": propensity_folds,
            "lexical_weight": lexical_weight,
            "maximum_shortcut_strength_auc": maximum_shortcut_strength_auc,
            "finite_group_assignment_budget": assignment_budget,
        },
        "metadata": {
            "source_audit": source_audit,
            "family_split": {name: list(values)
                             for name, values in family_split.items()},
            "family_row_fractions": row_fractions,
            "negative_source_counts": {
                name: len(values) for name, values in negative_splits.items()},
            "control_source_counts": {
                name: len(values) for name, values in control_splits.items()},
            "selected_row_counts": {
                name: len(values) for name, values in selected.items()},
            "selected_source_pair_counts": {
                name: len(source_ids[name]) for name in source_ids},
            "baseline": baseline,
            "nonlinear_baselines": nonlinear,
            "shortcut_orientation_free_auc": shortcut_strengths,
            "matching_summary": {
                name: {
                    "mean_cost": float(np.mean([row["cost"] for row in values])),
                    "mean_absolute_nuisance_score_gap": float(np.mean([
                        row["mean_absolute_nuisance_score_gap"]
                        for row in values])),
                } for name, values in matching.items()},
            "overlap_audit": overlap,
            "selected_bennequin_certificates": selected_bennequin,
            "exact_prejones_negative_audit": exact_cascade,
            "jones_audit": {
                "nonunit_negative_sources": len(negatives),
                "unit_positive_control_sources": len(controls),
                "deployment_role": "post-neural exact safety gate only",
            },
            "data_gate": {"passed": all(gate_checks.values()),
                          "checks": gate_checks},
            "confirmation_status": "not_materialized_not_loaded_not_evaluated",
            "test_status": "no_test_split_created",
            "certificate_artifact": str(Path(certificate_path).resolve()),
            "certificate_sha256": _sha256(certificate_path),
        },
        "source_split": {
            "train": source_ids["train"],
            "validation": source_ids["validation"],
            "confirmation_families_only": list(family_split["confirmation"]),
        },
        "splits": selected,
    }


def load_family_development(path):
    artifact = json.loads(Path(path).read_text())
    if artifact.get("protocol") != PROTOCOL:
        raise ValueError("unsupported family pre-Jones protocol")
    if set(artifact.get("splits", {})) != {"train", "validation"}:
        raise ValueError("family development artifact exposed another split")
    if artifact["metadata"].get("confirmation_status") != (
            "not_materialized_not_loaded_not_evaluated"):
        raise ValueError("confirmation boundary was not preserved")
    if not artifact["metadata"]["data_gate"]["passed"]:
        raise RuntimeError("family pre-Jones artifact failed its data gate")
    return artifact


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative_sources", type=Path, nargs="+", default=[
        package_root.parent / "Data" / "NegativeGrids_Master_35v4-braid-psi.csv",
        package_root.parent / "Data" / "ZeroGrids_Master_35v4-braid-psi.csv",
    ])
    parser.add_argument("--certificates", type=Path, default=
                        package_root / "runs" /
                        "unknot_same_grid_pipeline_certificates.json")
    parser.add_argument("--output", type=Path, default=
                        package_root / "runs" /
                        "topology_v3_prejones_family_development.json")
    parser.add_argument("--seed", type=int, default=20_260_803)
    parser.add_argument("--candidate_pool_size", type=int, default=96)
    parser.add_argument("--markov_moves", type=int, default=30)
    parser.add_argument("--views_per_source", type=int, default=4)
    parser.add_argument("--maximum_length", type=int, default=60)
    parser.add_argument("--lexical_weight", type=float, default=0.5)
    parser.add_argument("--skip_exact_source_audit", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    artifact = build_family_development(
        args.negative_sources, args.certificates, seed=args.seed,
        candidate_pool_size=args.candidate_pool_size,
        markov_moves=args.markov_moves,
        views_per_source=args.views_per_source,
        maximum_length=args.maximum_length,
        lexical_weight=args.lexical_weight,
        run_exact_source_audit=not args.skip_exact_source_audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps({
        "data_gate": artifact["metadata"]["data_gate"],
        "negative_source_counts": artifact["metadata"]["negative_source_counts"],
        "shortcut_orientation_free_auc": artifact["metadata"][
            "shortcut_orientation_free_auc"],
        "confirmation_status": artifact["metadata"]["confirmation_status"],
        "output": str(args.output.resolve()),
    }, indent=2))
    return artifact


if __name__ == "__main__":
    main()
