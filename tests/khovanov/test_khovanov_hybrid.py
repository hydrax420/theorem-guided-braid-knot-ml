"""
Tests for the classical hybrid: compute what is computable.

The Jones polynomial and the thin reconstruction are both exact procedures,
so they are tested against the independent naive-cube oracle rather than
against themselves.
"""

import pytest

from khovanov.jones_tl import bracket, euler_characteristic
from khovanov.reference import (
    graded_euler_characteristic,
    khovanov_homology,
    strand_count,
)
from khovanov.thin import thin_table


KNOTS = [
    [1],                      # unknot
    [1, 1, 1],                # right trefoil
    [-1, -1, -1],             # left trefoil
    [1, -2, 1, -2],           # figure eight
    [1, 1, 1, 1, 1],          # T(2,5)
    [1, 1, 1, -2, 1, -2],     # 6_2
]


def test_bracket_of_the_one_crossing_unknot():
    """<D> = A*delta + A^-1 = -A^3 for the closure of sigma_1 in B_2."""
    assert bracket([1], 2) == {3: -1}


def test_bracket_of_the_trefoil():
    """The standard value -A^5 - A^-3 + A^-7."""
    assert bracket([1, 1, 1], 2) == {5: -1, -3: -1, -7: 1}


@pytest.mark.parametrize('word', KNOTS)
def test_euler_characteristic_matches_the_reference_oracle(word):
    """Jones from the braid word must equal Kh's alternating column sums."""
    expected = graded_euler_characteristic(khovanov_homology(word))
    assert euler_characteristic(word, strand_count(word)) == expected


@pytest.mark.parametrize('word', KNOTS)
def test_thin_reconstruction_is_exact_on_thin_knots(word):
    """All six of these are thin, so the table is fully determined."""
    truth = khovanov_homology(word)
    diagonals = {j - 2 * i for i, j in truth}
    if len(diagonals) != 2:
        pytest.skip('not thin')
    s = (min(diagonals) + max(diagonals)) // 2
    euler = graded_euler_characteristic(truth)
    assert thin_table(euler, s) == truth


def test_reconstruction_covers_negative_homological_degrees():
    """Mirror knots live in negative degrees.

    An earlier version started its recursion at degree 0, which silently
    dropped the entire table for the left trefoil and the figure-eight while
    still returning a plausible-looking answer.
    """
    for word in ([-1, -1, -1], [1, -2, 1, -2]):
        truth = khovanov_homology(word)
        diagonals = {j - 2 * i for i, j in truth}
        s = (min(diagonals) + max(diagonals)) // 2
        built = thin_table(graded_euler_characteristic(truth), s)
        assert built == truth
        assert any(i < 0 for i, _j in built)


def test_thin_reconstruction_refuses_impossible_input():
    """A negative rank means the input is not a thin knot; say so."""
    assert thin_table({0: -5}, 0) is None
    assert thin_table({}, 0) is None


def test_thickness_features_are_finite_and_shaped():
    """Feature extraction must not emit NaN/inf into a tree model."""
    import numpy as np
    from khovanov.thickness import FEATURE_NAMES, features_for
    from khovanov.reference import (graded_euler_characteristic,
                                    khovanov_homology, strand_count)
    for word in ([1, 1, 1], [1, -2, 1, -2], [1, 1, 1, -2, 1, -2]):
        kh = khovanov_homology(word)
        record = {'braid_word': str(word), 'strands': strand_count(word),
                  'width': len({j - 2 * i for i, j in kh})}
        vector = features_for(record)
        assert vector is not None
        assert vector.shape == (len(FEATURE_NAMES),)
        assert np.all(np.isfinite(vector))


def test_jones_sign_pattern_feature_is_descriptive_not_theorematic():
    """The right trefoil is alternating but its Jones coefficients are not.

    Kept as a standing correction: an earlier version justified this feature
    by claiming alternating knots have sign-alternating Jones coefficients.
    The trefoil's are [1, 1, -1], so the claim is false; the feature is an
    empirical statistic and is documented as one.
    """
    from khovanov.thickness import FEATURE_NAMES, features_for
    index = FEATURE_NAMES.index('jones_alternating')
    record = {'braid_word': '[1, 1, 1]', 'strands': 2, 'width': 2}
    assert features_for(record)[index] == 0.0
