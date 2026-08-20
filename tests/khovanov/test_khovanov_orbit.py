"""
Tests for the equivalence-orbit stress test.

The measurement is only meaningful if the respellings really are equivalent,
so the moves are tested for closure-preservation directly: a generator that
silently changed the knot would make every consistency number meaningless
while looking perfectly healthy.
"""

import random

import pytest

from khovanov.orbit_test import (
    MOVES,
    apply_move,
    artin,
    conjugate,
    cyclic,
    far_commute,
    free_cancel,
    free_insert,
    make_orbit,
    orbit_metrics,
)
from khovanov.labelling import closure_is_knot
from khovanov.reference import has_full_support, khovanov_homology


RNG = random.Random(3)


def test_artin_relation_preserves_the_braid_element():
    """sigma_i sigma_j sigma_i = sigma_j sigma_i sigma_j for |i-j| = 1."""
    word = [1, 2, 1, -3]
    got = artin(word, RNG)
    assert got == [2, 1, 2, -3]


def test_far_commutation_only_fires_on_distant_generators():
    assert far_commute([1, 3, 2], RNG) == [3, 1, 2]
    assert far_commute([1, 2], RNG) is None          # adjacent, not allowed


def test_free_insert_and_cancel_are_inverse():
    word = [1, -2, 3]
    longer = free_insert(word, random.Random(0), max_gen=4)
    assert len(longer) == len(word) + 2
    assert free_cancel(longer, random.Random(0)) == word


def test_cyclic_and_conjugate_shapes():
    assert sorted(cyclic([1, 2, 3], random.Random(0))) == [1, 2, 3]
    conj = conjugate([1, 2], random.Random(0), max_gen=4)
    assert conj[0] == -conj[-1] and conj[1:-1] == [1, 2]


@pytest.mark.parametrize('move', MOVES)
def test_every_move_preserves_the_closure_being_a_knot(move):
    """A move that changed the number of components would change the target."""
    rng = random.Random(11)
    checked = 0
    for _ in range(60):
        word = [rng.choice([-1, 1]) * rng.randint(1, 4) for _ in range(8)]
        if not (has_full_support(word) and closure_is_knot(word, 5)):
            continue
        variant = apply_move(word, move, rng, max_gen=4)
        if variant is None or not has_full_support(variant):
            continue
        checked += 1
        assert closure_is_knot(variant, 5), (move, word, variant)
    assert checked > 0, f'{move} never applied'


def test_moves_preserve_khovanov_homology_exactly():
    """The strong check: the label must be constant on an orbit.

    Verified here with the independent naive-cube oracle on short words, and
    against khoca on corpus-length words in the orbit-test script itself.
    """
    rng = random.Random(2)
    word = [1, 2, 1, -3, 2]
    base = khovanov_homology(word)
    for move in MOVES:
        variant = apply_move(word, move, rng, max_gen=4)
        if variant is None or not has_full_support(variant):
            continue
        assert khovanov_homology(variant) == base, move


def test_make_orbit_returns_distinct_equivalent_words():
    rng = random.Random(4)
    word = [1, 2, -3, 1, 4, -2, 3, 1]
    orbit = make_orbit(word, rng, max_gen=4, size=10, max_len=20)
    assert orbit[0] == word                       # canonical first
    assert len(orbit) == len({tuple(w) for w in orbit})
    assert all(has_full_support(w) for w in orbit)
    assert all(len(w) <= 20 for w in orbit)


def test_orbit_metrics_detect_perfect_and_broken_consistency():
    constant = [{(0, 1): 1, (2, 5): 1}] * 6
    stats = orbit_metrics(constant)
    assert stats['agreement'] == 1.0
    assert stats['changed'] is False
    assert stats['rank_std'] == 0.0

    varying = [{(0, 1): 1}, {(0, 1): 1}, {(0, 1): 1, (2, 5): 3}]
    stats = orbit_metrics(varying)
    assert stats['changed'] is True
    assert stats['agreement'] < 1.0
    assert stats['rank_std'] > 0.0
