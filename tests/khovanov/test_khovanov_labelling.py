"""
Tests for the shared labeller and the corpus sampler's constraints.

The parity rule and the knot test are what stop the sampler from spinning
forever at a zero acceptance rate, so they are pinned here rather than left
to be rediscovered by a stalled run.
"""

import pytest

from khovanov.labelling import (
    closure_is_knot,
    cyclic_canonical,
    knots_possible,
    label_word,
)
from khovanov.build_corpus import sample_words


@pytest.mark.parametrize('word,strands,expected', [
    ([1, 1, 1], 2, True),          # trefoil
    ([1, 1], 2, False),            # Hopf link, 2 components
    ([1, 2, 3], 4, True),
    ([1, 1, -2, -2], 3, False),
])
def test_closure_is_knot(word, strands, expected):
    assert closure_is_knot(word, strands) is expected


@pytest.mark.parametrize('strands,length,expected', [
    (4, 7, True), (4, 6, False), (4, 12, False), (4, 13, True),
    (5, 12, True), (5, 18, True), (5, 17, False),
    (6, 7, True), (6, 16, False),
    (7, 24, True), (7, 13, False),
])
def test_parity_rule(strands, length, expected):
    """Knots exist iff L = n-1 (mod 2).

    Verified empirically against sampled knot rates: at the wrong parity the
    rate is exactly 0%, which is why four cells of the first diversity sweep
    came back empty.
    """
    assert knots_possible(strands, length) is expected


def test_parity_rule_matches_brute_force():
    """The rule must agree with actually testing closures, not just itself."""
    import random
    rng = random.Random(0)
    for strands in (4, 5, 6):
        for length in (6, 7, 8, 9):
            found = any(
                closure_is_knot(
                    [rng.choice([-1, 1]) * rng.randint(1, strands - 1)
                     for _ in range(length)], strands)
                for _ in range(400)
            )
            assert found == knots_possible(strands, length), (
                f'B_{strands}, L={length}: rule says '
                f'{knots_possible(strands, length)}, sampling says {found}'
            )


def test_cyclic_canonical_is_rotation_invariant():
    word = [1, -2, 3, -2]
    rotations = [word[i:] + word[:i] for i in range(len(word))]
    canonical = {cyclic_canonical(r) for r in rotations}
    assert len(canonical) == 1


def test_label_word_on_the_trefoil():
    record = label_word([1, 1, 1])
    assert 'error' not in record
    assert record['total_rank'] == 4
    assert record['width'] == 2
    assert record['determinant'] == 3
    assert record['kh'] == [[0, 1, 1], [0, 3, 1], [2, 5, 1], [3, 9, 1]]
    assert record['torsion'] == [[3, 7, 2, 1]]


def test_label_word_rejects_partial_support():
    record = label_word([2, 2, 2])
    assert record['error'] == 'not full support'


def test_label_word_carries_extra_columns():
    record = label_word([1, 1, 1], extra={'psi_zero': 'False'})
    assert record['psi_zero'] == 'False'


def test_sampler_returns_only_full_support_knots():
    words, attempts = sample_words(5, 12, target=40, seed=3)
    assert len(words) == 40
    assert attempts >= 40
    for word in words:
        assert closure_is_knot(word, 5)
        assert set(abs(g) for g in word) == {1, 2, 3, 4}


def test_sampler_deduplicates():
    words, _attempts = sample_words(4, 7, target=200, seed=5)
    assert len({tuple(w) for w in words}) == len(words)
