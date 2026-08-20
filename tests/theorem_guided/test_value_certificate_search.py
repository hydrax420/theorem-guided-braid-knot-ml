"""Tests for value-guided unknotting-certificate search."""

from __future__ import annotations

import random

import pytest

from markov_equivalence.unknot.path_search import (
    TRIVIAL_UNKNOT,
    BraidMove,
    BraidState,
    PathCertificate,
    verify_certificate,
)
from markov_equivalence.unknot import value_certificate_search as search


def test_scrambles_are_reachable_from_the_trivial_braid():
    """Every generated instance is a certified unknot by construction."""
    rng = random.Random(5)
    for moves in (1, 3, 6, 10):
        state = search.scramble(rng, moves)
        assert isinstance(state, BraidState)
        assert len(state.word) <= search.MAX_WORD_LENGTH
        assert state.strands <= search.MAX_STRANDS


def test_scramble_length_is_an_upper_bound_never_a_lower_bound():
    """The whole premise correction: k >= true distance, never k < true."""
    rng = random.Random(17)
    checked = 0
    for moves in (2, 3, 4):
        for _ in range(12):
            state = search.scramble(rng, moves)
            if state == TRIVIAL_UNKNOT:
                continue
            distance = search.exact_distance(state, max_depth=moves)
            if distance is None:
                continue
            checked += 1
            assert distance <= moves
    assert checked > 0


def test_length_local_minimum_matches_its_definition():
    """The flag must agree with the definition on both branches.

    Length-local-minima are rare in the random-scramble distribution — about
    0.3 percent — which is itself why the plain length heuristic does so well,
    so the positive branch is drawn from the hard-only generator rather than
    hoped for by chance.
    """
    rng = random.Random(23)
    found_descent = 0
    for _ in range(120):
        state = search.scramble(rng, rng.randint(3, 9))
        if state == TRIVIAL_UNKNOT or search.is_length_local_minimum(state):
            continue
        found_descent += 1
        best = min(search.length_score(following)
                   for _, following in search_neighbors(state))
        assert best < search.length_score(state)
    assert found_descent > 0

    hard, _, _, _ = search.generate_instances(
        random.Random(24), {6: 3, 8: 3}, hard_only=True)
    assert len(hard) == 6
    for item in hard:
        state = item["state"]
        assert item["length_local_minimum"] is True
        assert search.is_length_local_minimum(state)
        assert all(
            search.length_score(following) >= search.length_score(state)
            for _, following in search_neighbors(state))


def search_neighbors(state):
    from markov_equivalence.unknot.path_search import enumerate_neighbors
    return enumerate_neighbors(
        state, search.MAX_WORD_LENGTH, search.MAX_STRANDS, True)


@pytest.mark.parametrize("method", ["breadth_first", "length_greedy"])
def test_returned_certificates_verify(method):
    rng = random.Random(31)
    runner = {
        "breadth_first": search.breadth_first_baseline,
        "length_greedy": search.length_greedy_baseline,
    }[method]
    solved = 0
    for _ in range(10):
        state = search.scramble(rng, 6)
        if state == TRIVIAL_UNKNOT:
            continue
        certificate, _ = runner(state, 2_000)
        if certificate is None:
            continue
        solved += 1
        assert verify_certificate(certificate, state, TRIVIAL_UNKNOT)
    assert solved > 0


def test_a_deliberately_terrible_scorer_cannot_produce_a_false_certificate():
    """Soundness does not depend on the value function being any good.

    The scorer changes only the ORDER of expansion, so an adversarial one can
    waste the budget but can never make an invalid path verify.
    """
    rng = random.Random(41)
    state = search.scramble(rng, 5)
    if state == TRIVIAL_UNKNOT:
        state = BraidState.from_word((1, 1, -1, -1))

    def adversarial(states):
        # Rank states in exactly the wrong order.
        return [-float(search.length_score(item)) for item in states]

    certificate, _ = search.best_first_search(state, adversarial, 1_500)
    if certificate is not None:
        assert verify_certificate(certificate, state, TRIVIAL_UNKNOT)


def test_tampered_certificate_is_rejected():
    rng = random.Random(53)
    state = search.scramble(rng, 5)
    if state == TRIVIAL_UNKNOT:
        state = BraidState.from_word((1, -1, 1, -1))
    certificate, _ = search.length_greedy_baseline(state, 2_000)
    if certificate is None or certificate.length < 1:
        pytest.skip("no multi-move certificate produced for this seed")
    tampered = PathCertificate(
        states=list(certificate.states),
        moves=[BraidMove("far_commute", index=0)] + certificate.moves[1:],
        states_explored=certificate.states_explored,
        shortest_within_bounds=False)
    assert not verify_certificate(tampered, state, TRIVIAL_UNKNOT)


def test_generation_reports_shortfalls_instead_of_looping():
    rng = random.Random(61)
    # One move from the trivial braid reaches very few distinct states, so
    # this bucket cannot be filled and the shortfall must be reported.
    instances, _, digest, generation = search.generate_instances(
        rng, {1: 500})
    assert len(instances) < 500
    assert generation["exhausted_buckets"]["1"]["requested"] == 500
    assert generation["exhausted_buckets"]["1"]["produced"] == len(instances)
    assert len(digest) == 64


def test_generation_excludes_previously_seen_states():
    rng = random.Random(71)
    first, keys, _, _ = search.generate_instances(rng, {6: 30})
    second, _, _, _ = search.generate_instances(
        random.Random(72), {6: 30}, exclude=keys)
    first_keys = {search.state_key(item["state"]) for item in first}
    second_keys = {search.state_key(item["state"]) for item in second}
    assert not (first_keys & second_keys)


def test_conjugate_is_the_only_move_without_a_one_move_inverse():
    """The move graph is not symmetric, which is why gaps can go negative.

    Undoing w -> g w g^-1 needs a cyclic rotation and then a free
    cancellation, so the distance back to the trivial braid can exceed the
    number of moves used to generate a state.
    """
    starts = [
        BraidState.from_word((1, 2, -1)),
        BraidState.from_word((1, 1, 2)),
        BraidState.from_word((2, -1, 2, 1)),
    ]
    reversible = {}
    for state in starts:
        for move, following in search_neighbors(state):
            back = any(
                candidate == state
                for _, candidate in search_neighbors(following))
            reversible.setdefault(move.kind, []).append(back)

    assert "conjugate" in reversible
    assert not any(reversible["conjugate"])
    for kind, flags in reversible.items():
        if kind != "conjugate":
            assert all(flags), f"{kind} unexpectedly lacks a one-move inverse"


def test_predeclaration_loads_and_records_the_premise_correction():
    predeclaration = search.load_predeclaration()
    assert len(predeclaration["sha256"]) == 64
    criterion = predeclaration["criterion"]
    assert criterion["predeclared_before_any_training_or_search_run"] is True
    correction = criterion["premise_correction_made_before_any_run"]
    assert "upper bound" in correction["measured_before_predeclaring"].lower()
    # Recovering k must NOT be the success criterion.
    assert "not adopted" in correction["consequence"].lower()
