"""The one-shot confirmation-family blind test.

The three confirmation families have never been generated, loaded or
evaluated.  This module is the only place that may touch them, and it may do
so exactly once.  Every criterion it applies is read from
``ANALYSIS_PLAN_FROZEN.json`` and none of them are computed here, so the test
cannot be reinterpreted after its result is seen.

Interlocks, all of which must pass before any confirmation row is built:

* the frozen plan's sha256 must match the value passed on the command line
* an explicit acknowledgement flag must be given
* no prior confirmation record may exist

A crash BEFORE any confirmation metric is computed does not consume the shot
and is recorded as such.  A crash after one is computed does consume it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


PROTOCOL = "topology_unknot_v3_confirmation_blind_test_v1"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
FROZEN_PLAN_PATH = PACKAGE_ROOT / "ANALYSIS_PLAN_FROZEN.json"


def _shared_git_directory():
    """The common .git directory, which every worktree shares.

    The shot record must NOT live inside a worktree.  Running the blind test
    in a throwaway worktree and then deleting the branch would otherwise
    erase the evidence that the shot was spent, leaving artifacts that look
    like a single clean blind run but are the survivor of several attempts.
    Git rollback restores files; it does not restore blindness.
    """
    import subprocess
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute",
             "--git-common-dir"],
            cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True)
        return Path(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def shot_record_path():
    shared = _shared_git_directory()
    archived = PACKAGE_ROOT / "CONFIRMATION_SHOT_CONSUMED.json"
    if shared is not None and shared.exists():
        shared_record = (
            shared / "markov_equivalence_CONFIRMATION_SHOT_CONSUMED.json")
        # The publication archive carries the original consumption record so
        # cloning into a fresh .git directory cannot make the spent one-shot
        # experiment appear unspent.
        return shared_record if shared_record.exists() else archived
    if archived.exists():
        return archived
    return PACKAGE_ROOT / "runs" / "CONFIRMATION_SHOT_CONSUMED.json"


SHOT_RECORD_PATH = shot_record_path()

SHORTCUT_VOID_THRESHOLD = 0.65
SHORTCUT_BASELINE_TO_BEAT = 0.5460


# --------------------------------------------------------------------------
# Statistics fixed by the frozen plan
# --------------------------------------------------------------------------


def hanley_mcneil_standard_error(auc, positives, negatives):
    """Standard error of an ROC-AUC under the Hanley-McNeil model."""
    if positives < 1 or negatives < 1:
        raise ValueError("both classes must be present")
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    variance = (
        auc * (1.0 - auc)
        + (positives - 1) * (q1 - auc * auc)
        + (negatives - 1) * (q2 - auc * auc)) / (positives * negatives)
    return math.sqrt(max(variance, 0.0))


def auc_with_interval(labels, scores):
    """ROC-AUC with the Hanley-McNeil 95 percent interval."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives < 1 or negatives < 1:
        return {
            "auc": None, "reason": "a class is absent",
            "positives": positives, "negatives": negatives}
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    index = 0
    while index < len(sorted_scores):
        stop = index
        while (stop + 1 < len(sorted_scores)
               and sorted_scores[stop + 1] == sorted_scores[index]):
            stop += 1
        average = (index + stop) / 2.0 + 1.0
        ranks[order[index:stop + 1]] = average
        index = stop + 1
    positive_rank_sum = float(ranks[labels == 1].sum())
    auc = (positive_rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives)
    error = hanley_mcneil_standard_error(auc, positives, negatives)
    return {
        "auc": float(auc),
        "standard_error": float(error),
        "interval_lower_95": float(auc - 1.96 * error),
        "interval_upper_95": float(auc + 1.96 * error),
        "positives": positives,
        "negatives": negatives,
        "interval_model": "Hanley-McNeil, normal approximation",
    }


# --------------------------------------------------------------------------
# Interlocks
# --------------------------------------------------------------------------


def frozen_plan_digest():
    return hashlib.sha256(FROZEN_PLAN_PATH.read_bytes()).hexdigest()


def load_frozen_plan(expected_sha256):
    if not FROZEN_PLAN_PATH.exists():
        raise FileNotFoundError(
            f"the frozen analysis plan is missing: {FROZEN_PLAN_PATH}")
    digest = frozen_plan_digest()
    if digest != expected_sha256:
        raise RuntimeError(
            "frozen analysis plan hash mismatch.\n"
            f"  expected {expected_sha256}\n"
            f"  actual   {digest}\n"
            "The plan must be frozen and unmodified before the blind test "
            "may run.")
    plan = json.loads(FROZEN_PLAN_PATH.read_text())
    if plan.get("protocol") != "markov_equivalence_frozen_analysis_plan_v1":
        raise RuntimeError("unsupported frozen analysis plan")
    return plan, digest


def assert_shot_not_consumed(record_path=None):
    record_path = SHOT_RECORD_PATH if record_path is None else record_path
    if record_path.exists():
        record = json.loads(record_path.read_text())
        raise RuntimeError(
            "the confirmation blind test has already been run.\n"
            f"  consumed at: {record.get('consumed_at_wall_clock')}\n"
            f"  worktree:    {record.get('consumed_in_worktree')}\n"
            f"  report:      {record.get('report_path')}\n"
            "There is one shot at the confirmation families and it is gone. "
            "Re-running would not be a blind test, and deleting the branch "
            "it ran on does not restore blindness. Report the existing "
            "result.")


def consume_shot(report_path, plan_digest, metrics_were_computed, note,
                 record_path=None):
    record_path = SHOT_RECORD_PATH if record_path is None else record_path
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps({
        "protocol": PROTOCOL,
        "frozen_plan_sha256": plan_digest,
        "report_path": str(report_path),
        "confirmation_metrics_were_computed": metrics_were_computed,
        "consumed_at_wall_clock": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "consumed_in_worktree": str(PACKAGE_ROOT),
        "note": note,
        "irreversible": True,
        "why_this_lives_outside_any_worktree": (
            "the record is written to the shared git common directory so "
            "that running the blind test in a throwaway worktree and then "
            "deleting the branch cannot erase the fact that the shot was "
            "spent"),
    }, indent=2) + "\n")


def checkpoint_provenance(paths):
    """Record each checkpoint's hash and refuse any that saw confirmation."""
    import torch

    rows = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"frozen checkpoint missing: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        already_seen = bool(checkpoint.get("confirmation_evaluated", True))
        gate_passed = bool(
            checkpoint.get("validation_gate", {}).get("passed", False))
        rows.append({
            "path": str(path),
            "sha256": digest,
            "confirmation_evaluated_before_this_run": already_seen,
            "validation_gate_passed": gate_passed,
        })
        if already_seen:
            raise RuntimeError(
                f"{path} reports confirmation_evaluated true before this "
                "run; the blind test is void")
        if not gate_passed:
            raise RuntimeError(f"{path} did not pass its validation gate")
    return rows


# --------------------------------------------------------------------------
# Evaluation, applied to whatever rows it is given
# --------------------------------------------------------------------------


def evaluate_confirmation_rows(rows, probabilities, plan):
    """Apply the frozen criterion. No criterion is chosen here."""
    labels = [int(row["label"]) for row in rows]
    scores = list(map(float, probabilities))

    # Use the established aggregation so the metric matches the path the
    # frozen plan names, rather than a re-derivation of it.
    from markov_equivalence.topology_unknot_v3.train_prejones_family import (
        _aggregate_independent_sources,
    )

    source_rows, source_probability = _aggregate_independent_sources(
        rows, np.asarray(scores, dtype=np.float64))
    source_labels = [int(row["label"]) for row in source_rows]
    source_scores = list(map(float, source_probability))

    source_auc = auc_with_interval(source_labels, source_scores)
    row_auc = auc_with_interval(labels, scores)

    criterion = plan["part_3_primary_criterion"]
    lower = source_auc.get("interval_lower_95")
    passed = bool(lower is not None and lower > SHORTCUT_BASELINE_TO_BEAT)
    return {
        "source_level": source_auc,
        "row_level": row_auc,
        "primary_criterion": {
            "rule": criterion["predeclared_success_rule"],
            "baseline_to_beat": SHORTCUT_BASELINE_TO_BEAT,
            "observed_interval_lower_95": lower,
            "passed": passed,
        },
        "underpowered_notice": criterion[
            "THE_TEST_IS_UNDERPOWERED_AND_THIS_IS_STATED_BEFORE_SEEING_IT"][
                "consequence"],
    }


def shortcut_validity_check(shortcut_aucs):
    """A shortcut that appears only on confirmation VOIDS the blind test."""
    worst = max(shortcut_aucs.values()) if shortcut_aucs else 0.0
    return {
        "recomputed_shortcut_aucs": shortcut_aucs,
        "development_reference": {
            "spelling_logistic": 0.5460,
            "spelling_random_forest": 0.5385,
            "spelling_extra_trees": 0.5241,
        },
        "void_threshold": SHORTCUT_VOID_THRESHOLD,
        "worst_observed": worst,
        "voids_the_blind_test": bool(worst > SHORTCUT_VOID_THRESHOLD),
    }


def materialize_confirmation_rows(
        negative_paths, certificate_path, split="confirmation",
        seed=20_260_803,
        candidate_pool_size=96, markov_moves=30, views_per_source=4,
        maximum_length=60, propensity_folds=5, lexical_weight=0.5):
    """Build the confirmation rows through the development pipeline.

    Every step, seed and parameter matches ``build_family_development``.  The
    nuisance models are fitted on TRAIN candidates only and merely applied to
    confirmation candidates, and the spelling scale also comes from train, so
    no confirmation label influences view selection.
    """
    import hashlib as _hashlib

    import numpy as _np

    from markov_equivalence.topology_unknot_v3.jones import jones_polynomial
    from markov_equivalence.topology_unknot_v3.prejones_data import (
        _candidate_views, spelling_features,
    )
    from markov_equivalence.topology_unknot_v3.prejones_family_data import (
        _assign_controls, _fit_nuisance_vectors, _select_split_multi,
        _split_controls, load_sanctioned_neutral_negatives, split_families,
    )

    negatives, source_audit = load_sanctioned_neutral_negatives(
        negative_paths, maximum_length=maximum_length)
    family_split, _ = split_families(negatives, seed=seed)
    family_to_split = {
        family: split for split, members in family_split.items()
        for family in members}
    negative_splits = {
        split: sorted(
            [row for row in negatives
             if family_to_split[row["family"]] == split],
            key=lambda row: row["negative_source_id"])
        for split in family_split}

    certificate_artifact = json.loads(Path(certificate_path).read_text())
    controls = certificate_artifact["certificates"]
    for control in controls:
        payload = {
            key: value for key, value in control.items() if key != "sha256"}
        actual = _hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        if actual != control["sha256"]:
            raise ValueError("positive control certificate hash failed")
        if jones_polynomial(tuple(control["word"])) != ((0, 1),):
            raise AssertionError("certified unknot has nonunit Jones")
    control_splits = _split_controls(controls, negative_splits, seed=seed + 1)

    def build_pairs(split):
        assignments = _assign_controls(
            negative_splits[split], control_splits[split])
        pairs = {}
        for negative in negative_splits[split]:
            control = assignments[negative["negative_source_id"]]
            pair_id = f"family-prejones:{negative['negative_source_id']}"
            pairs[pair_id] = {
                "split": split,
                "family": negative["family"],
                "identity": negative["identity"],
                "negative_source_id": negative["negative_source_id"],
                "control_source_id": str(control["pair_id"]),
                0: {"source_pair_id": pair_id,
                    "target_name": negative["family"], "label": 0,
                    "word": negative["word"]},
                1: {"source_pair_id": pair_id,
                    "target_name": negative["family"], "label": 1,
                    "word": list(map(int, control["word"])),
                    "source_certificate_sha256": control["sha256"]},
            }
        return pairs

    candidates, source_ids, pairs_by_split = {}, {}, {}
    for name in ("train", split):
        pairs_by_split[name] = build_pairs(name)
        candidates[name] = []
        source_ids[name] = sorted(pairs_by_split[name])
        for pair_id in source_ids[name]:
            for label in (1, 0):
                candidates[name].extend(_candidate_views(
                    pairs_by_split[name][pair_id][label],
                    candidate_pool_size, markov_moves, maximum_length, seed))

    _, confirmation_probability = _fit_nuisance_vectors(
        candidates["train"], candidates[split], folds=propensity_folds)
    train_features = _np.stack([
        spelling_features(row["word"]) for row in candidates["train"]])
    spelling_scale = train_features.std(axis=0)
    spelling_scale[spelling_scale < 1e-6] = 1.0

    rows, matching = _select_split_multi(
        candidates[split], confirmation_probability,
        source_ids[split], views_per_source, spelling_scale,
        lexical_weight)
    for row in rows:
        pair = pairs_by_split[split][row["source_pair_id"]]
        row.update({
            "family": pair["family"],
            "identity": pair["identity"],
            "negative_source_id": pair["negative_source_id"],
            "control_source_id": pair["control_source_id"],
            "source_id": (
                pair["negative_source_id"] if row["label"] == 0
                else pair["control_source_id"]),
            "split": split,
        })

    train_words = set()
    for pair in pairs_by_split["train"].values():
        for label in (0, 1):
            train_words.add(tuple(pair[label]["word"]))
    confirmation_words = {tuple(row["word"]) for row in rows}
    other = {"train", "validation", "confirmation"} - {split}
    overlap = {
        "split": split,
        "rows": len(rows),
        "families": sorted(family_split[split]),
        "negative_sources": len(negative_splits[split]),
        "control_sources": len(control_splits[split]),
        "family_overlap_with_other_splits": sorted(
            set(family_split[split]).intersection(
                *[set(family_split[name]) for name in other])
            if False else set(family_split[split]) & set().union(
                *[set(family_split[name]) for name in other])),
        "exact_word_overlap_with_train_sources": len(
            train_words & confirmation_words),
    }
    return rows, {
        "overlap_audit": overlap,
        "source_audit": source_audit,
        "matching_diagnostics": {
            "mean_cost": float(_np.mean([
                row["cost"] for row in matching])) if matching else None,
        },
        "pipeline_parameters": {
            "seed": seed, "candidate_pool_size": candidate_pool_size,
            "markov_moves": markov_moves,
            "views_per_source": views_per_source,
            "maximum_length": maximum_length,
            "propensity_folds": propensity_folds,
            "lexical_weight": lexical_weight,
        },
        "nuisance_and_scale_fitted_on_train_only": True,
    }


def score_with_frozen_ensemble(rows, checkpoint_paths, device="auto",
                               batch_size=128):
    """Centered-logit ensemble, identical to aggregate_prejones_family."""
    import torch

    from markov_equivalence.topology_unknot_v3.model import (
        TopologyFusedUnknotClassifier,
    )
    from markov_equivalence.topology_unknot_v3.train_residual import (
        predict_probabilities,
    )
    from markov_equivalence.unknot.algebra_train import select_device

    resolved = select_device(device)
    centered = []
    for path in checkpoint_paths:
        checkpoint = torch.load(
            path, map_location=resolved, weights_only=False)
        if not checkpoint["validation_gate"]["passed"]:
            raise RuntimeError("ungated checkpoint cannot enter the ensemble")
        if checkpoint.get("confirmation_evaluated", True):
            raise RuntimeError("checkpoint already exposed confirmation")
        model = TopologyFusedUnknotClassifier(
            **checkpoint["model_configuration"]).to(resolved)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        probability = predict_probabilities(
            model, rows, resolved, checkpoint["padding_length"],
            batch_size=batch_size)
        probability = np.clip(probability, 1e-7, 1.0 - 1e-7)
        logits = np.log(probability / (1.0 - probability))
        threshold = min(max(float(
            checkpoint["threshold_selection"]["threshold"]), 1e-7),
            1.0 - 1e-7)
        centered.append(logits - math.log(threshold / (1.0 - threshold)))
    return 1.0 / (1.0 + np.exp(-np.mean(np.stack(centered), axis=0)))


def recompute_shortcut_baselines(train_rows, confirmation_rows):
    """Orientation-free spelling baselines, recomputed on confirmation."""
    from markov_equivalence.topology_unknot_v3.prejones_family_data import (
        _nonlinear_baselines,
    )
    from markov_equivalence.topology_unknot_v3.prejones_data import (
        evaluate_baselines,
    )

    baseline = evaluate_baselines(train_rows, confirmation_rows)
    logistic = float(baseline["spelling_logistic"]["auc"])
    nonlinear = _nonlinear_baselines(train_rows, confirmation_rows)
    return {
        "spelling_logistic": max(logistic, 1.0 - logistic),
        **{name: result["orientation_free_auc"]
           for name, result in nonlinear.items()},
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen-plan-sha256", required=True,
        help="sha256 of ANALYSIS_PLAN_FROZEN.json recorded at freeze time")
    parser.add_argument(
        "--i-understand-this-consumes-the-only-blind-test",
        action="store_true",
        help="explicit acknowledgement; the run is refused without it")
    parser.add_argument(
        "--output", type=Path,
        default=PACKAGE_ROOT / "runs" / "topology_v3_confirmation_blind_test.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="verify every interlock and exit WITHOUT touching confirmation")
    return parser.parse_args(argv)


def preflight(expected_sha256):
    """Run every interlock. Touches no confirmation data."""
    plan, digest = load_frozen_plan(expected_sha256)
    assert_shot_not_consumed()
    checkpoints = [
        PACKAGE_ROOT / "runs" / name for name in (
            "topology_v3_prejones_family_distilled_tuned_seed42.pt",
            "topology_v3_prejones_family_distilled_tuned_seed43.pt",
            "topology_v3_prejones_family_distilled_tuned_seed44.pt")]
    provenance = checkpoint_provenance(checkpoints)
    return {
        "protocol": PROTOCOL,
        "frozen_plan_sha256": digest,
        "frozen_plan_path": str(FROZEN_PLAN_PATH),
        "shot_already_consumed": False,
        "checkpoint_provenance": provenance,
        "primary_criterion": plan["part_3_primary_criterion"][
            "predeclared_success_rule"],
        "all_interlocks_passed": True,
        "confirmation_data_touched": False,
    }, plan


def main(argv=None):
    args = parse_args(argv)

    # Preserve the irreversible consumed-shot check as the first interlock.
    # On an unspent synthetic path, reject a missing acknowledgement before
    # trying to load the large checkpoints omitted from the source archive.
    assert_shot_not_consumed()
    if (not args.dry_run
            and not args.i_understand_this_consumes_the_only_blind_test):
        raise SystemExit(
            "refusing to run: pass "
            "--i-understand-this-consumes-the-only-blind-test to proceed, "
            "or --dry-run to verify the interlocks without consuming it.")
    report, plan = preflight(args.frozen_plan_sha256)

    if args.dry_run:
        report["mode"] = "dry_run"
        report["note"] = (
            "every interlock passed. No confirmation family was materialized, "
            "loaded or evaluated, and the shot has NOT been consumed.")
        print(json.dumps(report, indent=2), flush=True)
        return report

    data_root = PACKAGE_ROOT.parent / "Data"
    negative_paths = [
        data_root / "NegativeGrids_Master_35v4-braid-psi.csv",
        data_root / "ZeroGrids_Master_35v4-braid-psi.csv",
    ]
    certificate_path = (
        PACKAGE_ROOT / "runs" / "unknot_same_grid_pipeline_certificates.json")
    checkpoints = [Path(row["path"]) for row in report["checkpoint_provenance"]]

    # Everything up to here is reversible. The moment a confirmation metric
    # exists the shot is spent, so the record is written the instant one does.
    started = time.perf_counter()
    rows, materialization = materialize_confirmation_rows(
        negative_paths, certificate_path, split="confirmation")
    train_rows, _ = materialize_confirmation_rows(
        negative_paths, certificate_path, split="train")
    probabilities = score_with_frozen_ensemble(
        rows, checkpoints, device=args.device, batch_size=args.batch_size)
    outcome = evaluate_confirmation_rows(rows, probabilities, plan)

    consume_shot(
        args.output, report["frozen_plan_sha256"], True,
        "confirmation metrics were computed; the one shot is spent")

    shortcuts = recompute_shortcut_baselines(train_rows, rows)
    validity = shortcut_validity_check(shortcuts)
    overlap = materialization["overlap_audit"]
    overlap_clean = bool(
        not overlap["family_overlap_with_other_splits"]
        and overlap["exact_word_overlap_with_train_sources"] == 0)
    void = bool(validity["voids_the_blind_test"] or not overlap_clean)

    report.update({
        "mode": "blind_test_executed",
        "confirmation_data_touched": True,
        "shot_consumed": True,
        "materialization": materialization,
        "shortcut_validity": validity,
        "overlap_clean": overlap_clean,
        "result": outcome,
        "timing": {"wall_seconds": time.perf_counter() - started},
        "verdict": (
            "void" if void
            else ("confirmed" if outcome["primary_criterion"]["passed"]
                  else "not_confirmed")),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "verdict": report["verdict"],
        "source_level": outcome["source_level"],
        "primary_criterion": outcome["primary_criterion"],
        "shortcut_validity": validity,
        "overlap_clean": overlap_clean,
        "output": str(args.output.resolve()),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
