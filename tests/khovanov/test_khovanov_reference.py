"""
Fast correctness tests for the Khovanov reference oracle.

These are the cheap subset of the Phase 0 gate (`khovanov/audit_phase0.py`),
kept small enough to run on every commit. The full gate, including the khoca
cross-check and the randomised Markov sweep, is the script; this file is the
tripwire that stops an edit to `khovanov/reference.py` from silently changing
the ground truth every downstream label depends on.
"""

import pytest

from khovanov.reference import (
    TooLarge,
    chain_dimension,
    graded_euler_characteristic,
    has_full_support,
    homological_width,
    khovanov_homology,
    total_rank,
)
from khovanov.invariants import (
    NotDivisible,
    determinant_from_euler,
    evaluate_at_i,
    jones_key,
    mirror,
    reduced_jones_from_euler,
)


# Published integral/rational tables.
PUBLISHED = [
    ([1], {(0, -1): 1, (0, 1): 1}),
    ([1, 1, 1], {(0, 1): 1, (0, 3): 1, (2, 5): 1, (3, 9): 1}),
    ([-1, -1, -1], {(0, -1): 1, (0, -3): 1, (-2, -5): 1, (-3, -9): 1}),
    ([1, -2, 1, -2], {(-2, -5): 1, (-1, -1): 1, (0, -1): 1,
                      (0, 1): 1, (1, 1): 1, (2, 5): 1}),
]

SAMPLE_WORDS = [
    [1, 1, 1],
    [1, -2, 1, -2],
    [1, 1, 1, 1, 1],
    [1, 1, 1, -2, 1, -2],
    [1, 2, -3, 1, -2],
    [-1, 2, -1, 2],
]


@pytest.mark.parametrize('word,expected', PUBLISHED)
def test_published_tables(word, expected):
    assert khovanov_homology(word) == expected


@pytest.mark.parametrize('n', [3, 5, 7])
def test_torus_2n_total_rank(n):
    """dim Kh(T(2,n)) = n + 1, and T(2,n) is thin."""
    kh = khovanov_homology([1] * n)
    assert total_rank(kh) == n + 1
    assert homological_width(kh) == 2


@pytest.mark.parametrize('word', SAMPLE_WORDS)
def test_mirror_symmetry(word):
    """Kh^{i,j}(mirror) = Kh^{-i,-j}(K)."""
    kh = khovanov_homology(word)
    assert khovanov_homology(mirror(word)) == {
        (-i, -j): d for (i, j), d in kh.items()
    }


@pytest.mark.parametrize('word', SAMPLE_WORDS)
def test_euler_characteristic_divisible(word):
    """The graded Euler characteristic must be (q + q^-1) * V(q^2)."""
    euler = graded_euler_characteristic(khovanov_homology(word))
    reduced = reduced_jones_from_euler(euler)
    _re, im = evaluate_at_i(reduced)
    assert im == 0


def test_non_divisible_euler_is_rejected():
    """A polynomial that is not (q + q^-1)-divisible must raise, not hang.

    The long division terminates by construction, but an unbounded version of
    it loops forever on a remainder, so this pins the guard down.
    """
    with pytest.raises(NotDivisible):
        reduced_jones_from_euler({0: 1})


def test_conjugation_invariance():
    """Kh is unchanged by conjugation of the braid word."""
    word = [1, 1, -2, 1]
    base = khovanov_homology(word)
    for g in (1, -1, 2, -2):
        assert khovanov_homology([g] + word + [-g]) == base


def test_stabilisation_invariance():
    """Kh is unchanged by positive and negative Markov stabilisation.

    This is the symmetry paper 2 is built on, and the one psi does not have:
    psi survives only positive stabilisation, Kh survives both.
    """
    word = [1, -2, 1]
    base = khovanov_homology(word)
    assert khovanov_homology(word + [3]) == base
    assert khovanov_homology(word + [-3]) == base


def test_budget_raises_rather_than_returning_wrong_answer():
    word = [1] * 12
    dimension = chain_dimension(word)
    with pytest.raises(TooLarge):
        khovanov_homology(word, max_dimension=dimension - 1)


@pytest.mark.parametrize('word', SAMPLE_WORDS + [[1, 1, 1, -2, 1, -2],
                                                 [-1, -1, -1]])
def test_euler_coefficients_are_exact_integers(word):
    """No floats may leak into the Euler characteristic.

    `(-1) ** i` is a float when i < 0, which is invisible to == but changes
    how jones_key() renders a polynomial ("1.0" vs "1"). That would scatter
    one knot's braid words across two group keys and defeat the knot-aware
    split, so the types are pinned rather than left to chance.
    """
    euler = graded_euler_characteristic(khovanov_homology(word))
    assert all(isinstance(c, int) for c in euler.values())
    assert isinstance(determinant_from_euler(euler), int)
    assert '.' not in jones_key(euler)


def test_mirror_pairs_get_distinct_jones_keys():
    """A chiral knot and its mirror must not collide as one group."""
    trefoil = graded_euler_characteristic(khovanov_homology([1, 1, 1]))
    mirrored = graded_euler_characteristic(khovanov_homology(mirror([1, 1, 1])))
    assert jones_key(trefoil) != jones_key(mirrored)


def test_log_rank_error_is_multiplicative():
    """Equal fold-errors score equally, regardless of knot size.

    This is the whole point of the log metric: absolute rank error is
    dominated by the tail (median 8, max 1586), so being 2x wrong on a small
    knot must count the same as being 2x wrong on a huge one.
    """
    from khovanov.metrics import log_rank_error
    small = log_rank_error(2 * 7 + 1, 7)      # ~2x on rank 7
    large = log_rank_error(2 * 700 + 1, 700)  # ~2x on rank 700
    assert abs(small - large) < 0.02
    # and absolute error would have called these wildly different
    assert abs((2 * 700 + 1 - 700) - (2 * 7 + 1 - 7)) > 600


def test_rank_fold_error_is_one_when_exact():
    from khovanov.metrics import evaluate
    tables = [{(0, 1): 1, (0, 3): 1}, {(1, 2): 3}]
    scores = evaluate(tables, tables, [False, False])
    assert scores['log_rank_mae'] == 0.0
    assert scores['rank_fold_error'] == 1.0


def test_rank_fold_error_reports_the_typical_factor():
    from khovanov.metrics import evaluate
    truth = [{(0, 1): 9}]                 # rank 9  -> log1p(9)
    pred = [{(0, 1): 19}]                 # rank 19 -> log1p(19), exactly 2x
    scores = evaluate(pred, truth, [False])
    assert abs(scores['rank_fold_error'] - 2.0) < 0.01


def test_full_support_detection():
    assert has_full_support([1, 1, 1])
    assert has_full_support([1, -2, 1, -2])
    assert not has_full_support([2, 2, 2])         # strand 0 never crosses
    assert not has_full_support([-3, 3, -2, -3])   # generator 1 unused


def test_split_unknot_component_is_kept():
    """[2,2,2] is the trefoil split-union an unknot, not the trefoil.

    Under the minimal-support convention this word lives in B_3 and its first
    strand never crosses anything. spherogram and khoca instead drop
    crossing-free strands and read it as the trefoil alone. Both readings are
    defensible; what is not defensible is mixing them. This pins ours, and is
    why datasets are restricted to full-support words.
    """
    trefoil = khovanov_homology([1, 1, 1])
    split = khovanov_homology([2, 2, 2])
    expected = {}
    for (i, j), dim in trefoil.items():          # tensor with Kh(unknot)
        for shift in (-1, 1):
            expected[(i, j + shift)] = expected.get((i, j + shift), 0) + dim
    assert split == expected
    assert total_rank(split) == 2 * total_rank(trefoil)


def test_prime_and_exact_ranks_agree():
    """F_p ranks match exact Q ranks on the sample (differentials are 0, +-1)."""
    for word in SAMPLE_WORDS[:4]:
        assert khovanov_homology(word) == khovanov_homology(word, prime=0)
