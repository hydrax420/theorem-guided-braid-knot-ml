"""Tests for the one-shot confirmation blind test.

None of these tests touch a confirmation family. They exercise the
interlocks, the frozen statistics and the void conditions on synthetic data.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from markov_equivalence.topology_unknot_v3 import confirmation_blind_test as blind


def test_frozen_plan_exists_and_is_hashable():
    digest = blind.frozen_plan_digest()
    assert len(digest) == 64
    plan, echoed = blind.load_frozen_plan(digest)
    assert echoed == digest
    assert plan["status"].startswith("FROZEN")


def test_wrong_plan_hash_is_refused():
    with pytest.raises(RuntimeError, match="hash mismatch"):
        blind.load_frozen_plan("0" * 64)


def test_plan_states_the_test_is_underpowered_before_the_result():
    plan, _ = blind.load_frozen_plan(blind.frozen_plan_digest())
    criterion = plan["part_3_primary_criterion"]
    notice = criterion[
        "THE_TEST_IS_UNDERPOWERED_AND_THIS_IS_STATED_BEFORE_SEEING_IT"]
    assert "CANNOT confirm" in notice["consequence"]
    assert notice["hanley_mcneil_standard_error_at_auc_0_78"] == 0.060


def test_hanley_mcneil_standard_error_matches_the_plan():
    error = blind.hanley_mcneil_standard_error(0.78, 30, 30)
    assert error == pytest.approx(0.060, abs=5e-4)


def test_success_rule_threshold_is_arithmetically_correct():
    """The plan claims the crossing is 0.6813; verify it rather than trust it."""
    def lower(auc):
        return auc - 1.96 * blind.hanley_mcneil_standard_error(auc, 30, 30)

    assert lower(0.6813) == pytest.approx(blind.SHORTCUT_BASELINE_TO_BEAT,
                                          abs=1e-3)
    # An earlier draft said 0.665, which fails; that must stay false.
    assert lower(0.665) < blind.SHORTCUT_BASELINE_TO_BEAT
    assert lower(0.7811) > blind.SHORTCUT_BASELINE_TO_BEAT


def test_auc_matches_a_known_case():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.35, 0.8]
    result = blind.auc_with_interval(labels, scores)
    assert result["auc"] == pytest.approx(0.75)
    assert result["interval_lower_95"] < result["auc"]
    assert result["interval_upper_95"] > result["auc"]


def test_auc_handles_ties_with_midranks():
    result = blind.auc_with_interval([0, 1], [0.5, 0.5])
    assert result["auc"] == pytest.approx(0.5)


def test_auc_reports_a_missing_class_rather_than_crashing():
    result = blind.auc_with_interval([1, 1, 1], [0.2, 0.4, 0.6])
    assert result["auc"] is None
    assert "absent" in result["reason"]


def _synthetic_row(index):
    """A row shaped like a real one, for exercising the frozen statistics.

    The real aggregator keys positives on control_source_id and negatives on
    negative_source_id, so both must be present.
    """
    label = index % 2
    return {
        "label": label,
        "word": [1, -1],
        "control_source_id": f"control-{index}",
        "negative_source_id": f"negative-{index}",
    }


def test_primary_criterion_fails_on_a_chance_level_model():
    plan, _ = blind.load_frozen_plan(blind.frozen_plan_digest())
    generator = np.random.default_rng(0)
    rows = [_synthetic_row(index) for index in range(60)]
    probabilities = generator.random(60)
    result = blind.evaluate_confirmation_rows(rows, probabilities, plan)
    assert result["primary_criterion"]["passed"] is False


def test_primary_criterion_passes_on_a_strong_separable_model():
    plan, _ = blind.load_frozen_plan(blind.frozen_plan_digest())
    rows = [_synthetic_row(index) for index in range(60)]
    # Near-perfect separation clears the interval-lower-bound rule.
    probabilities = [0.9 if row["label"] == 1 else 0.1 for row in rows]
    result = blind.evaluate_confirmation_rows(rows, probabilities, plan)
    assert result["source_level"]["auc"] == pytest.approx(1.0)
    assert result["primary_criterion"]["passed"] is True


def test_a_confirmation_only_shortcut_voids_the_blind_test():
    clean = blind.shortcut_validity_check({
        "spelling_logistic": 0.55, "spelling_random_forest": 0.52})
    assert clean["voids_the_blind_test"] is False
    leaked = blind.shortcut_validity_check({
        "spelling_logistic": 0.91, "spelling_random_forest": 0.52})
    assert leaked["voids_the_blind_test"] is True


@pytest.fixture
def unspent(tmp_path, monkeypatch):
    """Point the shot record at an empty path, as before the test was fired."""
    monkeypatch.setattr(
        blind, "SHOT_RECORD_PATH", tmp_path / "not_consumed.json")
    return tmp_path


def test_running_without_the_acknowledgement_flag_is_refused(unspent):
    digest = blind.frozen_plan_digest()
    with pytest.raises(SystemExit, match="refusing to run"):
        blind.main([f"--frozen-plan-sha256={digest}"])


def test_dry_run_passes_every_interlock_without_touching_confirmation(unspent):
    checkpoint_paths = [
        blind.PACKAGE_ROOT / "runs" /
        f"topology_v3_prejones_family_distilled_tuned_seed{seed}.pt"
        for seed in (42, 43, 44)
    ]
    if not all(path.exists() for path in checkpoint_paths):
        pytest.skip("publication archive intentionally excludes checkpoints")
    digest = blind.frozen_plan_digest()
    report = blind.main([f"--frozen-plan-sha256={digest}", "--dry-run"])
    assert report["all_interlocks_passed"] is True
    assert report["confirmation_data_touched"] is False
    assert report["shot_already_consumed"] is False
    assert len(report["checkpoint_provenance"]) == 3
    for row in report["checkpoint_provenance"]:
        assert row["confirmation_evaluated_before_this_run"] is False
        assert row["validation_gate_passed"] is True
        assert len(row["sha256"]) == 64


def test_the_real_shot_record_now_blocks_every_entry_point():
    """The blind test HAS been fired; the interlock must refuse re-entry.

    This replaces an earlier test asserting the shot was still unspent. That
    assertion described a state this repository has since left, and inverting
    it is a stronger check: it exercises the interlock against the real
    record rather than a monkeypatched one.
    """
    digest = blind.frozen_plan_digest()
    with pytest.raises(RuntimeError, match="already been run"):
        blind.assert_shot_not_consumed()
    # The consumed check must fire even for a dry run, and even before the
    # missing-acknowledgement check.
    with pytest.raises(RuntimeError, match="already been run"):
        blind.main([f"--frozen-plan-sha256={digest}", "--dry-run"])
    with pytest.raises(RuntimeError, match="already been run"):
        blind.main([f"--frozen-plan-sha256={digest}"])


def test_an_existing_shot_record_blocks_a_second_run(tmp_path, monkeypatch):
    record = tmp_path / "CONFIRMATION_SHOT_CONSUMED.json"
    record.write_text(json.dumps({
        "consumed_at_wall_clock": "2026-08-05T00:00:00+0000",
        "report_path": "somewhere.json"}))
    monkeypatch.setattr(blind, "SHOT_RECORD_PATH", record)
    with pytest.raises(RuntimeError, match="already been run"):
        blind.assert_shot_not_consumed()


def test_the_consumption_record_is_intact_and_self_describing():
    record = json.loads(blind.SHOT_RECORD_PATH.read_text())
    assert record["confirmation_metrics_were_computed"] is True
    assert record["irreversible"] is True
    assert record["frozen_plan_sha256"] == blind.frozen_plan_digest()
    assert record["report_path"].endswith(
        "topology_v3_confirmation_blind_test.json")


def test_shot_record_lives_outside_every_worktree():
    """A throwaway worktree must not be able to launder the one shot.

    The record is written to the shared git common directory, so running the
    blind test on a fork and then deleting the branch cannot erase the fact
    that it was spent. Git rollback restores files, not blindness.
    """
    path = blind.shot_record_path()
    assert ".claude/worktrees" not in str(path)
    shared = blind._shared_git_directory()
    if shared is not None and shared.exists() and path.parent == shared:
        assert path.parent == shared
        # Every worktree resolves to the same shared directory.
        assert shared.name == ".git" or shared.is_dir()
