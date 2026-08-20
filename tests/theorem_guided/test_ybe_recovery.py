"""Tests for the Yang--Baxter/Hecke recovery rung."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from markov_equivalence.topology_unknot_v3.fidelity_ladder import ybe_recovery
from markov_equivalence.topology_unknot_v3.jones import (
    evaluate_laurent_polynomial,
    jones_polynomial,
)


Q = 0.81
KAUFFMAN_A = math.sqrt(Q)


def six_vertex(q=Q):
    return np.asarray([
        [q, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, q - 1.0 / q, 0.0],
        [0.0, 0.0, 0.0, q],
    ], dtype=np.float64)


def test_known_solution_has_zero_algebraic_residuals():
    residuals = ybe_recovery.algebraic_residuals(
        torch.tensor(six_vertex()), Q)
    for value in residuals.values():
        assert float(value) < 1e-28


@pytest.mark.parametrize("scalar", [Q, -1.0 / Q])
def test_scalar_traps_satisfy_ybe_and_hecke_but_fail_non_degeneracy(scalar):
    """R = qI and R = -q^-1 I are exact minima without the trace term."""
    operator = torch.tensor(scalar * np.eye(4, dtype=np.float64))
    residuals = ybe_recovery.algebraic_residuals(operator, Q)
    assert float(residuals["yang_baxter"]) < 1e-28
    assert float(residuals["hecke"]) < 1e-28
    assert float(residuals["trace"]) > 1.0
    assert ybe_recovery.is_scalar_operator(operator.numpy())


def test_six_vertex_is_not_flagged_as_scalar():
    assert not ybe_recovery.is_scalar_operator(six_vertex())


def test_enhancement_is_derived_and_matches_the_known_one():
    enhancement = ybe_recovery.derive_enhancement(six_vertex())
    assert enhancement["solved"]
    assert enhancement["null_space_dimension"] == 1
    assert enhancement["positive_partial_trace_residual"] < 1e-12
    assert enhancement["negative_partial_trace_residual"] < 1e-12
    # mu is determined up to scale; compare against diag(q, 1/q) normalized.
    mu = np.asarray(enhancement["mu"], dtype=np.float64)
    expected = np.diag([Q, 1.0 / Q])
    expected = expected / np.max(np.abs(expected))
    assert np.allclose(mu / np.max(np.abs(mu)), expected, atol=1e-10)
    # The commutator identity is checked afterwards, never used in the solve.
    assert enhancement["enhancement_commutator_residual"] < 1e-12
    assert enhancement["commutator_was_verified_not_imposed"]


@pytest.mark.parametrize(
    ("word", "strands"),
    [((1,), 2), ((1, 1, 1), 2), ((1, 2), 3), ((1, 2, 1, 2), 3),
     ((1, -2, 1, -2, 3), 4)],
)
def test_recovered_markov_trace_matches_independent_tl_evaluator(
        word, strands):
    operator = six_vertex()
    enhancement = ybe_recovery.derive_enhancement(operator)
    branch = ybe_recovery._resolve_branch(operator, enhancement, KAUFFMAN_A)
    assert branch is not None
    alpha, beta, _ = branch
    model = ybe_recovery.RecoveredMarkovTrace(
        strands, operator, enhancement["mu"], alpha, beta)
    got = float(model.evaluate(np.asarray([word], dtype=np.int64))[0, 0])
    expected = evaluate_laurent_polynomial(
        jones_polynomial(word, strands=strands), KAUFFMAN_A)
    assert got == pytest.approx(expected, rel=1e-11, abs=1e-11)


def test_gauge_fingerprint_is_invariant_under_p_kron_p_conjugation():
    operator = six_vertex()
    generator = np.random.default_rng(20260805)
    change = np.eye(2) + 0.3 * generator.standard_normal((2, 2))
    pair = np.kron(change, change)
    conjugated = pair @ operator @ np.linalg.inv(pair)
    original = ybe_recovery.gauge_fingerprint(operator)
    moved = ybe_recovery.gauge_fingerprint(conjugated)
    for key in original:
        assert np.allclose(
            np.asarray(original[key]), np.asarray(moved[key]), atol=1e-7)


def test_gauss_newton_polish_restores_machine_precision():
    generator = np.random.default_rng(11)
    perturbed = six_vertex() + 1e-3 * generator.standard_normal((4, 4))
    polished, residual = ybe_recovery.gauss_newton_polish(perturbed, Q)
    assert residual < 1e-28
    assert np.allclose(
        np.asarray(ybe_recovery.gauge_fingerprint(
            polished.numpy())["operator_power_traces"]),
        np.asarray(ybe_recovery.gauge_fingerprint(
            six_vertex())["operator_power_traces"]), atol=1e-8)


def test_sampler_returns_fresh_unique_knot_closures():
    import hashlib
    import random

    from core.permutation import num_components

    rng = random.Random(3)
    seen, digest = set(), hashlib.sha256()
    words, lengths, attempts, duplicates, non_knots = (
        ybe_recovery.sample_knot_words(rng, 4, 40, 5, 30, seen, digest))
    assert len(words) == len(lengths) == 40
    assert attempts >= 40
    assert duplicates + non_knots == attempts - 40
    assert len({tuple(word) for word in words}) == 40
    for word, length in zip(words, lengths):
        assert len(word) == length
        assert num_components(word, 4) == 1


def test_predeclaration_loads_and_is_hashed():
    predeclaration = ybe_recovery.load_predeclaration()
    assert len(predeclaration["sha256"]) == 64
    criterion = predeclaration["criterion"]
    assert criterion["predeclared_before_any_execution"] is True
    # The ORIGINAL predeclared threshold must never be edited in place; the
    # operative gate was relaxed to 1e-8 and that lives in an amendment.
    assert criterion["stage_d_jones_audit"][
        "gate_maximum_relative_error"] == 1e-9
    # The non-degeneracy constraint must stay documented as required.
    assert "why_the_trace_term_is_required" in criterion["loss"]


def test_relative_gate_relaxation_is_disclosed_in_the_predeclaration():
    criterion = ybe_recovery.load_predeclaration()["criterion"]
    relaxations = [
        row for row in criterion["amendments_after_pilot_runs"]
        if row.get("made_after_seeing_the_result")]
    assert len(relaxations) == 1
    relaxation = relaxations[0]
    assert relaxation["direction_of_the_change"].startswith("LOOSER")
    assert relaxation["did_it_change_any_conclusion"].startswith("NO")


def test_exact_operator_control_matches_recovered_operator_error():
    """The justification for relaxing the gate must stay reproducible.

    If the exact six-vertex operator produces the same relative error as a
    recovered one, the residual is float64 accumulation through the product
    rather than imprecision in the recovery.
    """
    import hashlib
    import random

    recovered = ybe_recovery.recover_operator(10_005, Q)
    assert recovered["converged"]
    # A genuinely different gauge representative, not a memorized copy.
    assert np.max(np.abs(recovered["operator"] - six_vertex())) > 1e-3

    rng = random.Random(99)
    seen, digest = set(), hashlib.sha256()
    words, _, _, _, _ = ybe_recovery.sample_knot_words(
        rng, 3, 40, 40, 60, seen, digest)
    encoded = ybe_recovery._encode(words, 60)
    reference = ybe_recovery.JonesReference(3, KAUFFMAN_A).evaluate(encoded)

    errors = {}
    for name, operator in (("exact", six_vertex()),
                           ("recovered", recovered["operator"])):
        enhancement = ybe_recovery.derive_enhancement(operator)
        branch = ybe_recovery._resolve_branch(
            operator, enhancement, KAUFFMAN_A)
        assert branch is not None
        model = ybe_recovery.RecoveredMarkovTrace(
            3, operator, enhancement["mu"], branch[0], branch[1])
        prediction = model.evaluate(encoded)
        errors[name] = float(np.max(
            np.abs(prediction - reference)
            / np.maximum(np.abs(reference), 1e-12)))

    assert errors["recovered"] < 1e-8
    assert errors["recovered"] <= max(10.0 * errors["exact"], 1e-11)
