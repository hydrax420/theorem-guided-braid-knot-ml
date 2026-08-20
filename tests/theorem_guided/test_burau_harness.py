from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from markov_equivalence.topology_unknot_v3.burau_harness import (
    PREDECLARED_CRITERION,
    burau_jones_features_batch,
    burau_relation_residuals,
    crosscheck_independent_teacher,
    running_renormalized_burau_batch,
    unit_circle_features,
)
from markov_equivalence.topology_unknot_v3.jones import (
    multi_point_jones_features,
)


@pytest.mark.parametrize("theta", [0.2, 0.7, 1.3, 2.1])
def test_exact_burau_parametrization_satisfies_braid_and_inverse(theta):
    q = complex(math.cos(theta), math.sin(theta))
    residuals = burau_relation_residuals(q)
    assert residuals["q_modulus"] == pytest.approx(1.0, abs=2e-16)
    assert residuals["braid_relation_frobenius"] < 1e-14
    assert residuals["r1_inverse_frobenius"] < 1e-14
    assert residuals["r2_inverse_frobenius"] < 1e-14
    assert residuals["r1_determinant_error"] < 1e-14
    assert residuals["r2_determinant_error"] < 1e-14


def test_burau_running_renormalization_reconstructs_direct_product():
    q = complex(0.71, 0.29)
    words = torch.tensor([
        [1, 2, -1, -2, 1, 0],
        [2, 1, 2, -2, -1, 1],
    ], dtype=torch.long)
    normalized, log_scale = running_renormalized_burau_batch(words, q)
    reconstructed = normalized * torch.exp(log_scale)[:, None, None]

    from markov_equivalence.topology_unknot_v3.burau_harness import (
        _generator_lookup,
    )
    lookup = _generator_lookup(q)
    expected = []
    for word in words:
        product = torch.eye(2, dtype=torch.complex128)
        for token in word:
            if token:
                product = product @ lookup[int(token.item()) + 2]
        expected.append(product)
    assert torch.allclose(
        reconstructed, torch.stack(expected), rtol=2e-14, atol=2e-14)


def test_exact_burau_readout_matches_independent_jones_teacher():
    words = ((1, 2), (1, 2, 1, 2), (1, -2, 1, 2, 2, 2))
    encoded = torch.tensor([
        list(word) + [0] * (6 - len(word)) for word in words],
        dtype=torch.long)
    prediction, numerics = burau_jones_features_batch(encoded)
    target = np.asarray([
        multi_point_jones_features(word, strands=3) for word in words])
    assert prediction.dtype == torch.float64
    assert np.allclose(prediction.numpy(), target, rtol=2e-11, atol=2e-11)
    assert numerics["maximum_fixed_linear_readout_residual"] == 0.0


def test_unit_circle_feature_contract_and_predeclaration():
    features = unit_circle_features((1, 2, -1, 2), theta=0.7)
    assert features.shape == (4,)
    assert features.dtype == torch.float64
    assert torch.isfinite(features).all()
    assert features[2].item() == pytest.approx(0.0, abs=1e-15)
    assert PREDECLARED_CRITERION[
        "minimum_variance_explained_exclusive"] == 0.99


def test_twenty_word_independent_crosscheck_passes():
    report = crosscheck_independent_teacher(examples=20, seed=71)
    assert report["random_words_checked"] == 20
    assert report["all_channels_within_1e-9"] is True
    assert report["known_closures"][
        "sigma1_sigma2_squared_is_trefoil"] is True
    assert report["passed"] is True
