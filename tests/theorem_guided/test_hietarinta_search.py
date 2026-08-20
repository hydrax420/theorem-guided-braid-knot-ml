from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from markov_equivalence.topology_unknot_v3.hietarinta import (
    CLASS_LABELS,
    braided_representative,
    braided_ybe_residual,
    convention_audit,
    permutation_operator,
    to_braided,
    to_unbraided,
    unbraided_ybe_residual,
)
from markov_equivalence.topology_unknot_v3.search_hietarinta import (
    SearchConfig,
    _numpy_decode,
    _torch_decode,
    assign_hietarinta_class,
    equation_metrics,
    polish_candidate,
    projective_spectrum_distance,
    run_search,
    solve_local_intertwiner,
    spectral_family_prefilter,
)


def test_hietarinta_convention_conversion_is_machine_zero_and_round_trips():
    audit = convention_audit()
    assert audit["source_equation"] == "check_R = P @ R"
    assert audit["passed"] is True
    assert audit["unbraided_ybe_frobenius"] < 1e-12
    assert audit["braided_ybe_frobenius"] < 1e-12
    assert audit["round_trip_max_absolute_error"] < 1e-12
    assert audit["wrong_side_round_trip_error"] > 1e-3


@pytest.mark.parametrize("label", CLASS_LABELS)
def test_source_representatives_are_invertible_braid_solutions(label):
    matrix = braided_representative(label)
    assert matrix.shape == (4, 4)
    assert abs(np.linalg.det(matrix)) > 1e-8
    assert np.linalg.norm(braided_ybe_residual(matrix)) < 1e-10


def test_conversion_formulas_use_left_permutation_and_are_mutual_inverses():
    braided = braided_representative("H2,3")
    unbraided = to_unbraided(braided)
    assert np.allclose(unbraided, permutation_operator() @ braided)
    assert np.allclose(to_braided(unbraided), braided)
    assert np.linalg.norm(unbraided_ybe_residual(unbraided)) < 1e-12


def test_complex_parameterization_is_invertible_and_numpy_torch_agree():
    rng = np.random.default_rng(71)
    parameters = rng.normal(0.0, 0.2, size=(3, 34))
    torch_matrix, torch_q = _torch_decode(
        torch.tensor(parameters, dtype=torch.float64))
    for index, row in enumerate(parameters):
        numpy_matrix, numpy_q = _numpy_decode(row)
        assert abs(np.linalg.det(numpy_matrix)) > 1e-8
        assert np.allclose(
            torch_matrix[index].detach().numpy(), numpy_matrix,
            rtol=2e-12, atol=2e-12)
        assert torch_q[index].item() == pytest.approx(numpy_q, abs=2e-12)


def test_lm_polish_recovers_an_exact_hecke_braid_solution():
    # log(P) is awkward at the negative eigenvalue; use the analytic Hecke R
    # and a numerically computed complex logarithm as the invertible seed.
    from scipy.linalg import logm

    q = 0.83
    matrix = np.asarray([
        [q, 0, 0, 0], [0, 0, 1, 0],
        [0, 1, q - 1 / q, 0], [0, 0, 0, q],
    ], dtype=np.complex128)
    logarithm = logm(matrix)
    parameters = np.concatenate([
        logarithm.real.reshape(-1), logarithm.imag.reshape(-1),
        [math.log(q), 0.0],
    ])
    parameters[:32] += np.random.default_rng(73).normal(0.0, 2e-4, size=32)
    record = polish_candidate(
        0, parameters,
        SearchConfig(restarts=1, adam_steps=1, polish_max_nfev=300,
                     polish_workers=1))
    assert record["polish"]["exact_invertible_zero"] is True
    assert len(record["raw_endpoint"]["parameters"]) == 34
    assert np.asarray(record["raw_endpoint"]["matrix"]).shape == (4, 4, 2)
    assert record["polish"]["maximum_equation_residual"] < 1e-9
    assert record["jacobian"]["rank"] <= 34
    assert record["jacobian"]["nullity"] >= 0


def test_spectrum_is_prefilter_and_local_intertwiner_is_confirmation():
    from scipy.linalg import expm

    source = braided_representative("H2,3")
    local_q = expm(np.asarray([
        [0.2 + 0.1j, -0.3j], [0.15, -0.1 + 0.2j]],
        dtype=np.complex128))
    local = np.kron(local_q, local_q)
    target = (0.7 - 0.4j) * local @ source.T @ np.linalg.inv(local)
    prefilter = projective_spectrum_distance(source, target)
    # H2,3 is defective at these parameters, so eigenvalue recovery is much
    # less stable than the subsequent full-matrix intertwiner solve.
    assert prefilter["distance"] < 2e-3
    solved = solve_local_intertwiner(
        source, target, starts=4, seed=79, maximum_evaluations=800)
    assert solved["best"]["variant"] == "I"
    assert solved["best"]["absolute_det_Q"] > 1e-8
    assert solved["best"]["maximum_normalized_residual"] < 1e-8
    assert equation_metrics(target, 1.0)["minimum_singular_value"] > 1e-8


def test_hecke_spectrum_prefilter_and_family_solver_recover_h21():
    from scipy.linalg import expm

    hecke_q = 0.77 + 0.13j
    majority = hecke_q
    minority = -1.0 / hecke_q
    canonical = braided_representative(
        "H2,1", {"k": np.sqrt(majority), "p": 1.0,
                  "q": -minority})
    gauge = expm(np.asarray(
        [[0.12j, 0.18 - 0.05j], [-0.11j, -0.08]],
        dtype=np.complex128))
    local = np.kron(gauge, gauge)
    target = local @ canonical @ np.linalg.inv(local)
    prefilter = spectral_family_prefilter(target, hecke_q)
    assert "H2,1" in prefilter["eligible_labels"]
    assert "H2,3" not in prefilter["eligible_labels"]
    assignment = assign_hietarinta_class(
        target, hecke_q,
        SearchConfig(restarts=1, adam_steps=1, polish_workers=1,
                     class_match_starts=5, class_match_max_nfev=900),
        seed=83)
    assert "H2,1" in assignment["confirmed_labels"]
    assert assignment["attempts"]["H2,1"][
        "maximum_normalized_residual"] < 2e-7


def test_end_to_end_smoke_keeps_every_restart_and_uses_no_data():
    report = run_search(
        SearchConfig(
            restarts=4, seed=89, adam_steps=20, polish_max_nfev=80,
            polish_workers=1, class_match_starts=1,
            class_match_max_nfev=100),
        classify=True, progress=False)
    assert report["verdict"] == "smoke_only"
    assert report["convention_audit"]["passed"] is True
    assert report["summary"]["restart_count"] == 4
    assert report["summary"]["lm_polished_count"] == 4
    assert report["optimization"]["lm_applied_to_every_candidate"] is True
    assert report["optimization"]["data_examples"] == 0
    assert report["optimization"]["objective_terms_only"] == [
        "braided_YBE", "Hecke"]
    assert len(report["restarts"]) == 4
    assert all("raw_endpoint" in row and "jacobian" in row
               for row in report["restarts"])
