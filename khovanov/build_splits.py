#!/usr/bin/env python3
"""
khovanov/build_splits.py -- Phase 1: knot-aware splits and the label audit.

Two jobs, both gates on the labels produced by ``build_dataset.py``.

**Splits.** Braid words are grouped by the knot they close to and whole groups
are assigned to train/val/test, so no knot appears in two splits. The group
key is the Jones polynomial, read off each label's own graded Euler
characteristic. That is a genuine knot-type key here: every closure in the
B_4, L <= 7 census has at most 7 crossings, well inside the range where the
Jones polynomial separates knots.

This is strictly stronger than the psi pipeline's ``split_by_knot``, which
groups only cyclic rotations of a word and therefore leaves the *same knot*
sitting in train and test under a different braid word. Paper 1 measured the
consequence: the deployed ensemble disagreed with itself across
representatives of one knot in 54% of groups.

**Audit.** Three checks the labels must survive before anything trains on
them:

  1. every label's Euler characteristic divides by q + q^-1 (re-checked here,
     independently of the builder);
  2. a random sample is recomputed with ``khovanov.reference`` -- the naive
     cube, which shares no code with khoca -- and must agree exactly;
  3. Khovanov homology is a knot invariant, so every braid word within a
     knot group must carry an identical table. Any group containing two
     different tables is either a labelling error or proof that the Jones
     key merged two distinct knots; either way it invalidates the split, so
     it is reported as a failure rather than averaged away.

Check 3 is the strong one. It runs over the whole corpus, not a sample, and
nothing in the pipeline forces it to pass.

Usage::

    python3 -m khovanov.build_splits --sample 400
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import time
from collections import defaultdict

from khovanov.invariants import NotDivisible, reduced_jones_from_euler
from khovanov.reference import TooLarge, khovanov_homology


def load_labels(path):
    records = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def check_divisibility(records):
    failures = []
    for record in records:
        euler = {int(j): int(c) for j, c in record['euler']}
        try:
            reduced_jones_from_euler(euler)
        except NotDivisible as exc:
            failures.append({'braid_word': record['braid_word'],
                             'error': str(exc)})
    return failures


def check_against_reference(records, sample_size, rng, budget=60000):
    """Recompute a sample with the independent naive-cube oracle."""
    sample = rng.sample(records, min(sample_size, len(records)))
    failures = []
    compared = 0
    skipped = 0
    for record in sample:
        word = ast.literal_eval(record['braid_word'])
        try:
            ours = khovanov_homology(word, max_dimension=budget)
        except TooLarge:
            skipped += 1
            continue
        compared += 1
        theirs = {(i, j): d for i, j, d in record['kh']}
        if ours != theirs:
            failures.append({
                'braid_word': record['braid_word'],
                'reference': sorted(ours.items()),
                'khoca': record['kh'],
            })
    return failures, compared, skipped


def group_key(record, scheme):
    """The value braid words are grouped by before splitting.

    ``jones`` -- the Jones polynomial, read off the Euler characteristic.
    Valid only where Jones separates the knots in play. It does for the
    exhaustive B_4, L <= 7 census (at most 7 crossings); it does **not** at
    L = 18, where 150 of 3,745 Jones classes were found to contain two or
    more distinct Kh tables, i.e. genuinely different knots sharing a Jones
    polynomial. Kept for the census and for comparison, not for new corpora.

    ``kh`` -- the full bigraded table. Strictly finer than Jones, so it never
    merges knots that Kh can tell apart, and it is conservative for leakage:
    no braid word whose homology matches a test knot's can sit in train.
    The cost is that the group key *is* the prediction target, so every test
    group's table is unseen during training; exact-match accuracy has to be
    reported separately for seen and unseen tables or it will read as zero.
    """
    if scheme == 'jones':
        return record['jones_key']
    if scheme == 'kh':
        return json.dumps(record['kh'], sort_keys=True)
    raise ValueError(f'unknown group key scheme: {scheme}')


def check_group_consistency(records, scheme='jones'):
    """Every braid word in a group must carry the same Kh table.

    Under ``scheme='kh'`` this holds by construction and the check is
    vacuous; it is the ``jones`` scheme it actually tests.
    """
    tables = defaultdict(set)
    for record in records:
        key = group_key(record, scheme)
        tables[key].add(json.dumps(record['kh'], sort_keys=True))
    failures = []
    for key, distinct in tables.items():
        if len(distinct) > 1:
            failures.append({
                'jones_key': key,
                'distinct_tables': len(distinct),
                'examples': sorted(distinct)[:2],
            })
    return failures, len(tables)


class UnusableSplit(Exception):
    """Groups partition cleanly but the resulting row counts are unusable."""


def check_row_balance(splits, n_rows, requested, tolerance=0.5):
    """Refuse a split whose realised row shares betray the requested ones.

    Splitting by group is what prevents leakage, but the *fractions* are then
    over groups, not rows. When group sizes are wildly unequal -- as in the
    B_4 census, where the unknot alone is 58% of rows -- a clean 20% of groups
    can be 1.7% of rows or 60% of them, decided by which groups the shuffle
    happens to pick.

    Without this check the audit reports "passed" while handing back a test
    set of 1.7%. A gate that passes an unusable artefact is worse than no
    gate, so this turns it into a refusal.
    """
    realised = {name: len(indices) / n_rows for name, indices in splits.items()}
    problems = []
    for name, want in requested.items():
        got = realised.get(name, 0.0)
        if got < want * tolerance or got > 1 - (1 - want) * tolerance:
            problems.append(
                f'{name}: asked for {want:.0%} of rows, got {got:.1%}'
            )
    return realised, problems


def build_splits(records, val_frac, test_frac, seed, scheme='jones'):
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[group_key(record, scheme)].append(index)

    keys = sorted(groups)                 # sort first so the shuffle is
    rng = random.Random(seed)             # reproducible regardless of the
    rng.shuffle(keys)                     # order rows arrived from workers
    # The shuffled position is the tie-break below. Without it the seed is
    # inert: packing groups by (-size, key) is a total order that ignores the
    # shuffle entirely, so every seed produced a byte-identical split and the
    # reported seed spread measured only training stochasticity.
    shuffled_rank = {key: rank for rank, key in enumerate(keys)}

    n_groups = len(keys)
    if n_groups < 3:
        raise ValueError(
            f'cannot split {n_groups} knot groups into train/val/test: some '
            f'split would be empty.'
        )

    # Assign whole groups, largest first, each to whichever split is furthest
    # below its target row count. Splitting by group is what prevents leakage;
    # doing it by *group count* leaves the row shares to luck, and with one
    # group holding 17% of the corpus that lands train at 40% and test at 39%
    # against a requested 60/20/20. Packing by size keeps groups intact and
    # hits the requested row fractions closely.
    targets = {'train': 1 - val_frac - test_frac,
               'val': val_frac, 'test': test_frac}
    n_rows = len(records)
    filled = {name: 0 for name in targets}
    assignment = {}
    for key in sorted(keys, key=lambda k: (-len(groups[k]), shuffled_rank[k])):
        name = min(targets, key=lambda s: (filled[s] - targets[s] * n_rows, s))
        assignment[key] = name
        filled[name] += len(groups[key])

    empty = [name for name, count in filled.items() if count == 0]
    if empty:
        raise ValueError(
            f'splits {empty} came out empty from {n_groups} groups: the '
            f'corpus has too few distinct knots to partition this way.'
        )

    splits = defaultdict(list)
    for key, indices in groups.items():
        splits[assignment[key]].extend(indices)
    return dict(splits), groups, assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',
                        default='runs/khovanov_b4_L7_labels.jsonl')
    # Derived from --labels rather than fixed, so running this on a second
    # corpus cannot silently overwrite the first one's audit report.
    parser.add_argument('--out', default=None)
    parser.add_argument('--report', default=None)
    parser.add_argument('--sample', type=int, default=400,
                        help='rows to recompute with the reference oracle')
    parser.add_argument('--val-frac', type=float, default=0.2)
    parser.add_argument('--test-frac', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--group-key', choices=('jones', 'kh'), default='kh',
                        help="what defines a knot group: 'kh' (the full "
                             "bigraded table, conservative and correct at any "
                             "braid size) or 'jones' (valid only where the "
                             "Jones polynomial separates the knots in play)")
    parser.add_argument('--budget', type=int, default=60000,
                        help='max chain dimension the reference oracle will '
                             'attempt during the cross-check')
    args = parser.parse_args()

    stem = os.path.basename(args.labels)
    for suffix in ('_labels.jsonl', '.jsonl'):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    if args.out is None:
        args.out = f'runs/{stem}_splits.json'
    if args.report is None:
        args.report = f'runs/{stem}_split_audit.json'

    if not os.path.exists(args.labels):
        print(f'labels not found: {args.labels}')
        print('Run: python3 -m khovanov.build_dataset')
        return 2

    started = time.time()
    records = load_labels(args.labels)
    print(f'labels loaded: {len(records)}')
    rng = random.Random(args.seed)
    results = {}

    print('1. Euler divisibility ... ', end='', flush=True)
    failures = check_divisibility(records)
    results['divisibility'] = {'failures': failures[:20],
                               'failure_count': len(failures),
                               'cases': len(records)}
    print(f'{len(failures)} failures over {len(records)} labels')

    print('2. reference cross-check ... ', end='', flush=True)
    failures, compared, skipped = check_against_reference(
        records, args.sample, rng, budget=args.budget)
    results['reference_crosscheck'] = {
        'failures': failures[:20],
        'failure_count': len(failures),
        'compared': compared,
        'skipped_over_budget': skipped,
        # A check that verified nothing must not read as a check that passed.
        'independently_verified': compared > 0,
    }
    if compared == 0:
        results['reference_crosscheck']['warning'] = (
            'the naive-cube oracle cannot reach any word in this corpus, so '
            'these labels rest on khoca alone; independent verification for '
            'this braid size has to come from the internal invariance checks '
            'and from cross-checks at shorter lengths'
        )
        print(f'NOT RUN: all {skipped} sampled rows exceed the reference '
              f'oracle budget')
    else:
        print(f'{len(failures)} failures over {compared} rows '
              f'({skipped} over budget)')

    print(f'3. within-knot consistency (key={args.group_key}) ... ',
          end='', flush=True)
    failures, n_groups = check_group_consistency(records, args.group_key)
    results['group_consistency'] = {'failures': failures[:20],
                                    'failure_count': len(failures),
                                    'knot_groups': n_groups}
    print(f'{len(failures)} inconsistent groups over {n_groups} knot groups')

    label_failures = sum(v['failure_count'] for v in results.values())
    total_failures = label_failures

    splits = None
    if label_failures == 0:
        print('4. building splits ... ', end='', flush=True)
        try:
            splits, groups, assignment = build_splits(
                records, args.val_frac, args.test_frac, args.seed,
                args.group_key)
        except ValueError as exc:
            results['splits'] = {'error': str(exc)}
            print(f'REFUSED: {exc}')
        else:
            sizes = {k: len(v) for k, v in splits.items()}
            group_counts = defaultdict(int)
            for split in assignment.values():
                group_counts[split] += 1
            requested = {'train': 1 - args.val_frac - args.test_frac,
                         'val': args.val_frac, 'test': args.test_frac}
            realised, problems = check_row_balance(
                splits, len(records), requested)
            results['splits'] = {
                'rows': sizes,
                'row_fractions': {k: round(v, 4) for k, v in realised.items()},
                'knot_groups': dict(group_counts),
                'val_frac': args.val_frac,
                'test_frac': args.test_frac,
                'seed': args.seed,
                'group_key': args.group_key,
                'balance_problems': problems,
                'written': not problems,
            }
            if problems:
                # Do not write an unusable split to disk: a file on disk gets
                # trained on, and a warning in a log does not.
                print('REFUSED (row imbalance)')
                for problem in problems:
                    print(f'    {problem}')
                results['splits']['error'] = (
                    'group-level split produced unusable row shares; the '
                    'corpus has too few and too unequal knot groups'
                )
                total_failures += 1
            else:
                with open(args.out, 'w') as handle:
                    json.dump({'seed': args.seed,
                               'assignment': assignment,
                               'sizes': sizes}, handle, indent=2)
                print(f'rows {sizes}, knot groups {dict(group_counts)}')
    else:
        print('4. building splits ... skipped (audit failed)')

    results['summary'] = {
        'labels': len(records),
        'total_failures': total_failures,
        'label_gate_passed': label_failures == 0,
        'gate_passed': total_failures == 0,
        'splits_written': bool(results.get('splits', {}).get('written')),
        'elapsed_seconds': round(time.time() - started, 1),
    }
    with open(args.report, 'w') as handle:
        json.dump(results, handle, indent=2)

    print()
    print(f'total failures : {total_failures}')
    print(f'gate passed    : {total_failures == 0}')
    print(f'report         : {args.report}')
    for name, block in results.items():
        for failure in block.get('failures', [])[:3]:
            print(f'  [{name}] {failure}')
    return 0 if total_failures == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
