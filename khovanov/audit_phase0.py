#!/usr/bin/env python3
"""
khovanov/audit_phase0.py -- the Phase 0 oracle gate.

Paper 1's headline "psi splits in 59% of groups" was a label-parsing artefact
that survived all the way to a draft. The lesson taken from that audit is that
the oracle must be gated *before* any labels are generated, against checks the
oracle cannot satisfy by accident. This script is that gate.

Six independent checks, in increasing strength:

  1. published   -- exact bigraded tables for knots whose Kh is in the
                    literature (unknot, both trefoils, figure-8) and the
                    total-rank law for the torus knots T(2,n).
  2. mirror      -- Kh^{i,j}(mirror) = Kh^{-i,-j}(K), over Q.
  3. markov      -- Kh is constant on Markov orbits. This is the strong one:
                    the closure's link type is preserved by conjugation and
                    (de)stabilisation, so every view of a word must give a
                    bit-identical table. Nothing about the implementation
                    forces this, so passing it is real evidence.
  4. euler       -- the graded Euler characteristic is divisible by q + q^-1
                    (it must be (q+q^-1) * V(q^2)), and the resulting reduced
                    Jones polynomial at q = i reproduces the determinant
                    computed independently from spherogram's Seifert matrix.
  5. thin        -- alternating knots are thin (Lee): width 2 and total rank
                    det + 1.
  6. khoca       -- agreement with khoca, an independent C++ implementation,
                    when it is installed.

Checks 4 and 5 compare against spherogram/SnapPy code that shares nothing
with this package. Check 6 compares against a different research group's
implementation. Run:

    python3 -m khovanov.audit_phase0
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict

from khovanov.invariants import (
    NotDivisible,
    evaluate_at_i,
    mirror,
    reduced_jones_from_euler,
)
from khovanov.reference import (
    TooLarge,
    chain_dimension,
    format_poincare,
    graded_euler_characteristic,
    has_full_support,
    homological_width,
    khovanov_homology,
    total_rank,
)

# ---------------------------------------------------------------------
# published values
# ---------------------------------------------------------------------
# Tables as (i, j) -> dim over Q. The trefoil and figure-8 tables are the
# standard ones; the unknot is forced. Torus knots T(2,n) are checked by the
# total-rank law dim Kh(T(2,n)) = n + 1 rather than a full table.

PUBLISHED = {
    'unknot': ([1], {(0, -1): 1, (0, 1): 1}),
    'trefoil_rh': ([1, 1, 1], {(0, 1): 1, (0, 3): 1, (2, 5): 1, (3, 9): 1}),
    'trefoil_lh': ([-1, -1, -1],
                   {(0, -1): 1, (0, -3): 1, (-2, -5): 1, (-3, -9): 1}),
    'figure_8': ([1, -2, 1, -2],
                 {(-2, -5): 1, (-1, -1): 1, (0, -1): 1,
                  (0, 1): 1, (1, 1): 1, (2, 5): 1}),
}

TORUS_2N = [3, 5, 7, 9]


# ---------------------------------------------------------------------
# helpers that do not touch khovanov.reference internals
# ---------------------------------------------------------------------

def seifert_determinant(word):
    """|det(V + V^T)| from spherogram's Seifert matrix -- fully independent."""
    import numpy as np
    import snappy  # noqa: F401  (spherogram needs it loaded for exteriors)
    from spherogram import Link
    link = Link(braid_closure=list(word))
    matrix = np.array(link.seifert_matrix(), dtype=float)
    if matrix.size == 0:
        return 1
    return abs(round(float(np.linalg.det(matrix + matrix.T))))


def link_facts(word):
    """(components, is_alternating) for the closure, via spherogram."""
    import snappy  # noqa: F401
    from spherogram import Link
    link = Link(braid_closure=list(word))
    return len(link.link_components), bool(link.is_alternating())


def random_braid(rng, max_strands=4, max_len=7):
    """A random full-support braid word.

    Full support is required so that this package, spherogram and khoca all
    read the word as the same link -- see ``reference.has_full_support``.
    Returns None if the draw did not have full support, so the caller
    resamples rather than silently comparing different links.
    """
    n = rng.randint(2, max_strands)
    length = rng.randint(2, max_len)
    word = [rng.choice([-1, 1]) * rng.randint(1, n - 1) for _ in range(length)]
    return word if has_full_support(word) else None


def random_alternating_braid(rng, max_strands=5, max_len=8):
    """A random braid word whose closure is an alternating diagram.

    Uniform sampling almost never produces alternating diagrams, which left
    the thinness check running on two knots -- close to vacuous. Fixing each
    generator's sign by the parity of its index gives an alternating closure
    by construction (verified: 31 of 31 sampled words came back alternating
    from spherogram), so the check gets real coverage.
    """
    n = rng.randint(3, max_strands)
    length = rng.randint(3, max_len)
    word = []
    for _ in range(length):
        i = rng.randint(1, n - 1)
        word.append(i if i % 2 else -i)
    return word if has_full_support(word) else None


# ---------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------

def check_published():
    failures = []
    for name, (word, expected) in PUBLISHED.items():
        got = khovanov_homology(word)
        if got != expected:
            failures.append({
                'case': name, 'word': word,
                'expected': format_poincare(expected),
                'got': format_poincare(got),
            })
    for n in TORUS_2N:
        word = [1] * n
        got = khovanov_homology(word)
        if total_rank(got) != n + 1 or homological_width(got) != 2:
            failures.append({
                'case': f'T(2,{n})', 'word': word,
                'expected': f'total rank {n + 1}, width 2',
                'got': f'total rank {total_rank(got)}, '
                       f'width {homological_width(got)}',
            })
    return failures


def check_mirror(words):
    failures = []
    for word in words:
        kh = khovanov_homology(word)
        kh_m = khovanov_homology(mirror(word))
        expected = {(-i, -j): d for (i, j), d in kh.items()}
        if kh_m != expected:
            failures.append({
                'word': word,
                'expected': format_poincare(expected),
                'got': format_poincare(kh_m),
            })
    return failures


def check_markov(words, rng, budget, views=4):
    """Kh must be bit-identical across Markov views of the same word.

    Views too big for the naive cube are counted and reported, never dropped
    quietly: a skipped view must not read as a passing one.
    """
    sys.path.insert(0, '.')
    from markov_equivalence.embed.markov_moves import random_markov_view

    failures = []
    checked = 0
    skipped = 0
    for word in words:
        base = khovanov_homology(word)
        for _ in range(views):
            view = random_markov_view(
                list(word), rng, n_moves=4, max_len=12, max_gen_allowed=5,
            )
            if not view or view == list(word):
                continue
            try:
                got = khovanov_homology(view, max_dimension=budget)
            except TooLarge:
                skipped += 1
                continue
            checked += 1
            if got != base:
                failures.append({
                    'word': word, 'view': view,
                    'expected': format_poincare(base),
                    'got': format_poincare(got),
                })
    return failures, checked, skipped


def check_euler_and_determinant(words):
    """Divisibility for every closure; determinant comparison for knots.

    The determinant leg is restricted to one-component closures, where
    det(K) = |V(-1)| is unambiguous, and skips words on which spherogram's
    Seifert routine fails (it does not handle split diagrams). Skips are
    counted and reported rather than folded into the pass count.
    """
    failures = []
    determinant_checked = 0
    skipped = []
    for word in words:
        kh = khovanov_homology(word)
        euler = graded_euler_characteristic(kh)
        try:
            reduced = reduced_jones_from_euler(euler)
        except NotDivisible as exc:
            failures.append({'word': word,
                             'error': f'Euler char not divisible: {exc}'})
            continue

        try:
            components, _ = link_facts(word)
        except Exception as exc:
            skipped.append({'word': word, 'reason': f'link_facts: {exc}'})
            continue
        if components != 1:
            skipped.append({'word': word, 'reason': f'{components} components'})
            continue

        re, im = evaluate_at_i(reduced)
        if im != 0:
            failures.append({
                'word': word, 'error': 'V(q^2) at q=i is not a real integer',
                'got': f'{re}+{im}i',
            })
            continue
        try:
            expected = seifert_determinant(word)
        except Exception as exc:
            skipped.append({'word': word, 'reason': f'seifert_matrix: {exc}'})
            continue
        determinant_checked += 1
        if abs(re) != expected:
            failures.append({
                'word': word,
                'expected': f'determinant {expected}',
                'got': f'|V(-1)| = {abs(re)}',
            })
    return failures, determinant_checked, skipped


def check_thin_alternating(words, budget=None):
    failures = []
    checked = 0
    for word in words:
        if budget is not None:
            try:
                khovanov_homology(word, max_dimension=budget)
            except TooLarge:
                continue
        try:
            components, alternating = link_facts(word)
        except Exception:
            continue
        if components != 1 or not alternating:
            continue
        kh = khovanov_homology(word)
        try:
            det = seifert_determinant(word)
        except Exception:
            continue
        checked += 1
        if homological_width(kh) != 2 or total_rank(kh) != det + 1:
            failures.append({
                'word': word,
                'expected': f'width 2, total rank {det + 1}',
                'got': f'width {homological_width(kh)}, '
                       f'total rank {total_rank(kh)}',
            })
    return failures, checked


def check_khoca(words):
    """Agreement with khoca, if it is installed.

    Checks khoca's own grading convention against published integral tables
    first: a convention drift in a future khoca release would otherwise show
    up as thousands of silently mirrored labels.
    """
    try:
        from khovanov.oracle_khoca import (
            khoca_available, khovanov_via_khoca, verify_convention,
        )
    except ImportError:
        return None, 'khovanov.oracle_khoca not present'
    if not khoca_available():
        return None, 'khoca not installed'

    ok, detail = verify_convention()
    if not ok:
        return [{'error': f'khoca convention check failed: {detail}'}], detail

    failures = []
    compared = 0
    skipped = []
    for word in words:
        ours = khovanov_homology(word)
        try:
            theirs = khovanov_via_khoca(word)
        except Exception as exc:
            # khoca rejects some diagrams outright; that is a coverage gap to
            # report, not a disagreement to hide.
            skipped.append({'word': word, 'reason': f'{type(exc).__name__}'})
            continue
        if theirs is None:
            skipped.append({'word': word, 'reason': 'khoca returned nothing'})
            continue
        compared += 1
        if ours != theirs:
            failures.append({
                'word': word,
                'khoca': format_poincare(theirs),
                'reference': format_poincare(ours),
            })
    return failures, {
        'compared': compared,
        'skipped': skipped,
        'convention': detail,
    }


# ---------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--samples', type=int, default=60,
                        help='random braid words for the structural checks')
    parser.add_argument('--max-len', type=int, default=7)
    parser.add_argument('--max-strands', type=int, default=4)
    parser.add_argument('--budget', type=int, default=60000,
                        help='max chain dimension the reference oracle will '
                             'attempt (~1.5 s per word at the default)')
    parser.add_argument('--report', default='runs/khovanov_phase0_audit.json')
    args = parser.parse_args()

    rng = random.Random(args.seed)
    words = []
    seen = set()
    while len(words) < args.samples:
        word = random_braid(rng, args.max_strands, args.max_len)
        if not word:
            continue
        key = tuple(word)
        if key in seen:
            continue
        seen.add(key)
        words.append(word)

    started = time.time()
    results = {}

    print('1. published tables ... ', end='', flush=True)
    failures = check_published()
    results['published'] = {'failures': failures,
                            'cases': len(PUBLISHED) + len(TORUS_2N)}
    print(f'{len(failures)} failures')

    print('2. mirror symmetry ... ', end='', flush=True)
    failures = check_mirror(words)
    results['mirror'] = {'failures': failures, 'cases': len(words)}
    print(f'{len(failures)} failures over {len(words)} words')

    print('3. Markov invariance ... ', end='', flush=True)
    failures, checked, skipped = check_markov(words, rng, args.budget)
    results['markov'] = {'failures': failures, 'cases': checked,
                         'skipped_over_budget': skipped}
    print(f'{len(failures)} failures over {checked} views '
          f'({skipped} skipped over budget)')

    print('4. Euler char / determinant ... ', end='', flush=True)
    failures, det_checked, det_skipped = check_euler_and_determinant(words)
    results['euler_determinant'] = {
        'failures': failures,
        'divisibility_cases': len(words),
        'determinant_cases': det_checked,
        'skipped': det_skipped,
    }
    print(f'{len(failures)} failures; divisibility on {len(words)} words, '
          f'determinant on {det_checked} knots ({len(det_skipped)} skipped)')

    print('5. alternating knots thin ... ', end='', flush=True)
    alternating = []
    while len(alternating) < args.samples:
        word = random_alternating_braid(rng, args.max_strands + 1)
        if word and tuple(word) not in seen:
            seen.add(tuple(word))
            alternating.append(word)
    failures, checked = check_thin_alternating(words + alternating, args.budget)
    results['thin_alternating'] = {'failures': failures, 'cases': checked}
    print(f'{len(failures)} failures over {checked} alternating knots')

    print('6. khoca agreement ... ', end='', flush=True)
    outcome, note = check_khoca(words[:25])
    if outcome is None:
        results['khoca'] = {'unavailable': note}
        print(f'skipped ({note})')
    else:
        results['khoca'] = {'failures': outcome, **note}
        print(f'{len(outcome)} failures over {note["compared"]} words '
              f'({len(note["skipped"])} rejected by khoca)')

    total_failures = sum(
        len(v.get('failures', [])) for v in results.values()
    )
    results['summary'] = {
        'seed': args.seed,
        'words': len(words),
        'budget': args.budget,
        'total_failures': total_failures,
        'gate_passed': total_failures == 0,
        'khoca_ran': 'unavailable' not in results['khoca'],
        'elapsed_seconds': round(time.time() - started, 1),
    }

    import os
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, 'w') as handle:
        json.dump(results, handle, indent=2)

    print()
    print(f'total failures : {total_failures}')
    print(f'gate passed    : {results["summary"]["gate_passed"]}')
    print(f'khoca ran      : {results["summary"]["khoca_ran"]}')
    print(f'report         : {args.report}')
    for name, block in results.items():
        for failure in block.get('failures', [])[:3]:
            print(f'  [{name}] {failure}')
    return 0 if total_failures == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
