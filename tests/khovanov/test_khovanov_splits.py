"""
Tests for the Phase 1 knot-aware split logic.

The property that matters is leakage: no knot may appear in two splits. These
run on synthetic records so they test the partitioning itself rather than any
particular corpus.
"""

import pytest

from khovanov.build_splits import (
    build_splits,
    check_group_consistency,
    check_row_balance,
)


def make_records(n_knots, per_knot):
    """Synthetic labels: `per_knot` braid words for each of `n_knots` knots."""
    records = []
    for knot in range(n_knots):
        for rep in range(per_knot):
            records.append({
                'braid_word': f'[{knot}, {rep}]',
                'jones_key': f'knot{knot}',
                'kh': [[0, 1, 1], [0, 3, 1]],
            })
    return records


def test_no_knot_spans_two_splits():
    records = make_records(50, 7)
    splits, groups, assignment = build_splits(records, 0.2, 0.2, seed=42)

    where = {}
    for split, indices in splits.items():
        for index in indices:
            key = records[index]['jones_key']
            if key in where:
                assert where[key] == split, (
                    f'knot {key} appears in both {where[key]} and {split}'
                )
            where[key] = split
    assert len(where) == 50


def test_every_row_is_assigned_exactly_once():
    records = make_records(30, 5)
    splits, _groups, _assignment = build_splits(records, 0.2, 0.2, seed=1)
    assigned = [i for indices in splits.values() for i in indices]
    assert sorted(assigned) == list(range(len(records)))


def test_split_is_deterministic_and_order_independent():
    """Same seed, same split -- even if rows arrive in a different order.

    Labels are produced by `imap_unordered`, so row order varies between
    runs. Sorting the group keys before shuffling is what makes the split
    reproducible anyway; this pins that.
    """
    records = make_records(40, 3)
    shuffled = list(reversed(records))

    _s1, _g1, a1 = build_splits(records, 0.2, 0.2, seed=7)
    _s2, _g2, a2 = build_splits(shuffled, 0.2, 0.2, seed=7)
    assert a1 == a2


def test_refuses_to_build_an_empty_split():
    """Too few knot groups must raise, not silently return an empty split."""
    records = make_records(2, 100)
    with pytest.raises(ValueError, match='empty'):
        build_splits(records, 0.2, 0.2, seed=42)


def test_row_shares_hold_despite_one_dominant_group():
    """A group holding a sixth of the corpus must not skew the row shares.

    This is the real B_5/L18 shape: the unknot alone is 17% of rows, and
    assigning groups by count rather than size put train at 40% and test at
    39% against a requested 60/20/20.
    """
    records = make_records(300, 2)                    # 600 rows in small groups
    for i in range(120):                              # one 120-row group
        records.append({'braid_word': f'[big, {i}]',
                        'jones_key': 'dominant',
                        'kh': [[0, 1, 1]]})
    splits, _groups, _assignment = build_splits(records, 0.2, 0.2, seed=42)

    n_rows = len(records)
    shares = {name: len(idx) / n_rows for name, idx in splits.items()}
    assert abs(shares['train'] - 0.6) < 0.05, shares
    assert abs(shares['val'] - 0.2) < 0.05, shares
    assert abs(shares['test'] - 0.2) < 0.05, shares


def test_dominant_group_is_not_split_across_partitions():
    """Balancing rows must never break a group apart -- that would leak."""
    records = make_records(300, 2)
    for i in range(120):
        records.append({'braid_word': f'[big, {i}]',
                        'jones_key': 'dominant',
                        'kh': [[0, 1, 1]]})
    splits, _groups, _assignment = build_splits(records, 0.2, 0.2, seed=42)
    homes = {
        split for split, idx in splits.items()
        if any(records[i]['jones_key'] == 'dominant' for i in idx)
    }
    assert len(homes) == 1


def test_group_consistency_flags_disagreeing_tables():
    """Two different Kh tables under one knot key is a failure, not a vote."""
    records = make_records(3, 2)
    records[0]['kh'] = [[0, 1, 1]]              # differs from its group-mate
    failures, n_groups = check_group_consistency(records)
    assert n_groups == 3
    assert len(failures) == 1
    assert failures[0]['jones_key'] == 'knot0'


REQUESTED = {'train': 0.6, 'val': 0.2, 'test': 0.2}


def test_row_balance_accepts_an_even_split():
    splits = {'train': list(range(600)), 'val': list(range(200)),
              'test': list(range(200))}
    _realised, problems = check_row_balance(splits, 1000, REQUESTED)
    assert problems == []


def test_row_balance_flags_a_lopsided_split():
    """The real B_4 census shape: one group swallows the corpus.

    Group-level fractions were honoured exactly here -- it is the row shares
    that are unusable, which is precisely what a group-count check misses.
    """
    splits = {'train': list(range(42444)), 'val': list(range(67544)),
              'test': list(range(1932))}
    _realised, problems = check_row_balance(splits, 111920, REQUESTED)
    assert len(problems) == 2
    assert any('test' in p for p in problems)
    assert any('val' in p for p in problems)


def test_group_consistency_passes_on_clean_records():
    failures, n_groups = check_group_consistency(make_records(5, 4))
    assert failures == []
    assert n_groups == 5


def test_split_seed_actually_changes_the_split():
    """The seed must move groups between splits.

    It did not: packing groups by (-size, key) is a total order that ignored
    the shuffle, so every seed produced a byte-identical assignment and the
    reported seed spread measured only training stochasticity, never split
    variance.
    """
    records = make_records(200, 3)
    assignments = [build_splits(records, 0.2, 0.2, seed=s)[2]
                   for s in (1, 2, 3, 42)]
    assert any(a != assignments[0] for a in assignments[1:])


def test_split_is_still_reproducible_for_a_fixed_seed():
    """Varying with the seed must not cost determinism."""
    records = make_records(120, 2)
    a = build_splits(records, 0.2, 0.2, seed=7)[2]
    b = build_splits(list(reversed(records)), 0.2, 0.2, seed=7)[2]
    assert a == b


def test_row_balance_survives_the_seed_fix():
    """Seeded tie-breaking must not reintroduce lopsided row shares."""
    records = make_records(300, 2)
    for i in range(120):
        records.append({'braid_word': f'[big, {i}]', 'jones_key': 'dominant',
                        'kh': [[0, 1, 1]]})
    for seed in (1, 2, 3, 42):
        splits, _g, _a = build_splits(records, 0.2, 0.2, seed=seed)
        n = len(records)
        assert abs(len(splits['train']) / n - 0.6) < 0.06, seed
        assert abs(len(splits['test']) / n - 0.2) < 0.06, seed
