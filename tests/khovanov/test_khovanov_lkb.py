"""
Tests for the exact Lawrence-Krammer-Bigelow representation.

The whole point of this arm is that the braid relations hold by construction
rather than by training, so the relations themselves are the test. A wrong
coefficient would give a non-representation whose "exactness" claim is empty,
and nothing else in the pipeline would notice.
"""

import random

import numpy as np
import pytest

from khovanov.lkb import (
    LKBFeatures,
    basis,
    check_braid_relations,
    default_points,
    generator_matrix,
    generators,
    power_traces,
)


@pytest.mark.parametrize('n', [3, 4, 5, 6])
def test_braid_relations_hold_exactly(n):
    for q, t in default_points():
        residuals = check_braid_relations(n, q, t)
        assert max(residuals.values()) < 1e-8, (n, q, t, residuals)


def test_dimension_is_n_choose_2():
    for n in (3, 4, 5, 6):
        assert len(basis(n)) == n * (n - 1) // 2
    assert len(basis(5)) == 10          # the B_5 case this project uses


def test_generators_are_invertible():
    positive, negative = generators(5, *default_points()[0])
    for p, m in zip(positive, negative):
        assert np.abs(p @ m - np.eye(10)).max() < 1e-8


def test_power_traces_stop_at_the_dimension():
    """Cayley-Hamilton: beyond dim, powers add no independent invariant."""
    matrix = generator_matrix(5, 2, *default_points()[0])
    assert len(power_traces(matrix, 10)) == 10


def _moves(word):
    def artin(x):
        for k in range(len(x) - 2):
            a, b, c = x[k:k + 3]
            if a > 0 and b > 0 and c > 0 and a == c and abs(a - b) == 1:
                return x[:k] + [b, a, b] + x[k + 3:]
        return None

    def far(x):
        for k in range(len(x) - 1):
            if abs(abs(x[k]) - abs(x[k + 1])) >= 2:
                return x[:k] + [x[k + 1], x[k]] + x[k + 2:]
        return None

    return {
        'artin': artin(word),
        'far_commutation': far(word),
        'free_insertion': word[:3] + [3, -3] + word[3:],
        'cyclic_rotation': word[5:] + word[:5],
        'conjugation': [2] + word + [-2],
    }


def test_features_are_invariant_under_every_braid_preserving_move():
    """This is the property the whole arm exists to provide."""
    features = LKBFeatures(5, default_points())
    rng = random.Random(7)
    for _ in range(12):
        word = [rng.choice([-1, 1]) * rng.randint(1, 4) for _ in range(18)]
        base = features(word)
        scale = max(np.abs(base).max(), 1.0)
        for name, variant in _moves(word).items():
            if variant is None:
                continue
            deviation = np.abs(features(variant) - base).max() / scale
            assert deviation < 1e-8, f'{name} changed features by {deviation}'


def test_features_stay_bounded():
    """Spectral-radius normalisation must bound traces by the dimension.

    Without it an 18-letter product reaches a norm of order 1e21 -- the same
    overflow that produced NaN in the learned expert, reached by a different
    route.
    """
    features = LKBFeatures(5, default_points())
    rng = random.Random(11)
    worst = 0.0
    for _ in range(20):
        word = [rng.choice([-1, 1]) * rng.randint(1, 4) for _ in range(18)]
        worst = max(worst, np.abs(features(word)).max())
    assert worst <= 10.0 + 1e-6, worst


def test_unnormalised_features_really_do_blow_up():
    """Pins the reason normalisation is not optional."""
    features = LKBFeatures(5, default_points(), normalise=False)
    rng = random.Random(11)
    word = [rng.choice([-1, 1]) * rng.randint(1, 4) for _ in range(18)]
    assert np.abs(features(word)).max() > 1e12


def test_features_distinguish_different_braids():
    """Invariance must not come from ignoring the input."""
    features = LKBFeatures(5, default_points())
    a = features([1, 2, 3, 4, 1, 2])
    b = features([1, -2, 3, -4, 1, -2])
    assert np.abs(a - b).max() > 1e-3


def test_feature_count_matches_the_design():
    features = LKBFeatures(5, default_points())
    assert features.n_features == 60          # 10 traces x 3 points x re/im
