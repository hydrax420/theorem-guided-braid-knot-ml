#!/usr/bin/env python3
"""
khovanov/build_corpus.py -- the sampled corpus paper 2 actually needs.

Phase 1 established that the exhaustive B_4, L <= 7 census cannot carry this
paper: 22 knot types, 58% unknot, uniformly thin, and a knot-aware split that
lands at 1.7% of rows in test. The diversity sweep pointed at B_5 with length
around 18, where roughly half of sampled knots are distinct types, thick knots
appear, and the unknot has stopped dominating.

That regime cannot be enumerated -- B_5 at L = 18 has 8^18 words -- so this
samples instead. Sampling is uniform over words, which means the corpus
inherits whatever knot distribution random braids induce; it is *not* a
uniform sample over knot types, and the long tail of rare knots is
correspondingly thin. The summary reports the realised distribution rather
than implying otherwise.

Two constraints are enforced up front rather than discovered by a stalled run:

* **parity** -- knots exist only when L = n-1 (mod 2), so a wrong-parity
  request is rejected immediately instead of sampling forever at a 0% rate;
* **full support** -- every generator must occur, so that this package,
  spherogram and khoca all agree which link a word denotes.

Note there are no psi labels here. Baldwin's solver is exponential and stalls
past L ~ 15, so the cross-paper psi questions stay on the census; this corpus
is Khovanov-only by necessity, not by choice.

Usage::

    python3 -m khovanov.build_corpus --smoke
    python3 -m khovanov.build_corpus --target 60000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from multiprocessing import Pool

from khovanov.labelling import (
    closure_is_knot,
    knots_possible,
    label_word,
)
from khovanov.reference import has_full_support


def label_in_batches(words, workers, batch_size=2000, stall_seconds=300):
    """Label words, surviving khoca crashing a worker process.

    khoca's native extension has a heap bug that aborts the process
    (SIGABRT in ``KrasnerCobo::guaranteeMultVector`` during deloop) on some
    inputs at this braid size. ``Pool`` quietly replaces the dead worker, but
    the task it was holding never produces a result, so a plain
    ``imap_unordered`` over the whole corpus blocks forever at the end
    waiting for results that will never arrive.

    So: work in batches with a fresh pool each time, and treat a stall as a
    crash. Words in a batch that never came back are reported as failures
    with an explicit reason -- they are lost labels, not labels of zero, and
    must not be confused with a clean run.

    Yields records one at a time.
    """
    from multiprocessing import TimeoutError as MPTimeoutError

    for start in range(0, len(words), batch_size):
        batch = words[start:start + batch_size]
        returned = set()
        pool = Pool(workers)
        try:
            iterator = pool.imap_unordered(label_word, batch, chunksize=8)
            for _ in range(len(batch)):
                try:
                    record = iterator.next(timeout=stall_seconds)
                except MPTimeoutError:
                    break
                returned.add(record['braid_word'])
                yield record
        finally:
            pool.terminate()
            pool.join()

        for word in batch:
            if str(list(word)) not in returned:
                yield {
                    'braid_word': str(list(word)),
                    'error': 'lost: khoca aborted the worker process',
                }


def sample_words(strands, length, target, seed, max_attempts_factor=200):
    """Distinct full-support words in B_n whose closure is a knot."""
    rng = random.Random(seed)
    seen = set()
    words = []
    attempts = 0
    limit = target * max_attempts_factor
    while len(words) < target and attempts < limit:
        attempts += 1
        word = [rng.choice([-1, 1]) * rng.randint(1, strands - 1)
                for _ in range(length)]
        key = tuple(word)
        if key in seen:
            continue
        if not has_full_support(word) or not closure_is_knot(word, strands):
            continue
        seen.add(key)
        words.append(word)
    return words, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strands', type=int, default=5)
    parser.add_argument('--length', type=int, default=18)
    parser.add_argument('--target', type=int, default=60000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    parser.add_argument('--out', default=None)
    parser.add_argument('--summary', default=None)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    if args.smoke:
        args.target = 400
    tag = f'b{args.strands}_L{args.length}'
    out = args.out or f'runs/khovanov_{tag}_labels.jsonl'
    summary_path = args.summary or f'runs/khovanov_{tag}_summary.json'

    if not knots_possible(args.strands, args.length):
        parser.error(
            f'no word of length {args.length} in B_{args.strands} closes to a '
            f'knot: an n-cycle has parity n-1 = {(args.strands - 1) % 2} but a '
            f'length-{args.length} word has parity {args.length % 2}. '
            f'Use length {args.length + 1} or {args.length - 1}.'
        )

    print(f'sampling {args.target} knots from B_{args.strands}, '
          f'L={args.length} ...', flush=True)
    started = time.time()
    words, attempts = sample_words(
        args.strands, args.length, args.target, args.seed)
    print(f'  sampled {len(words)} distinct knot words from {attempts} draws '
          f'({100 * len(words) / attempts:.1f}% yield, '
          f'{time.time() - started:.0f}s)')
    if len(words) < args.target:
        print(f'  WARNING: asked for {args.target}, got {len(words)} before '
              f'hitting the attempt cap')

    os.makedirs(os.path.dirname(out), exist_ok=True)
    label_started = time.time()
    labelled = 0
    failures = []
    widths = Counter()
    ranks = Counter()
    knots = Counter()
    torsion_rows = 0

    with open(out, 'w') as handle:
        for record in label_in_batches(words, args.workers):
            if 'error' in record:
                failures.append(record)
                continue
            labelled += 1
            widths[record['width']] += 1
            ranks[record['total_rank']] += 1
            knots[record['jones_key']] += 1
            if record['torsion']:
                torsion_rows += 1
            handle.write(json.dumps(record) + '\n')
            if labelled % 5000 == 0:
                rate = labelled / (time.time() - label_started)
                print(f'  {labelled} labelled ({rate:.0f}/s)', flush=True)

    elapsed = time.time() - label_started
    group_sizes = sorted(knots.values(), reverse=True)
    summary = {
        'strands': args.strands,
        'length': args.length,
        'seed': args.seed,
        'requested': args.target,
        'sampled': len(words),
        'sampling_attempts': attempts,
        'labelled': labelled,
        'failures': len(failures),
        'failure_examples': failures[:10],
        'distinct_jones_keys': len(knots),
        'largest_knot_group': group_sizes[0] if group_sizes else 0,
        'largest_group_share': (round(group_sizes[0] / labelled, 4)
                                if labelled else None),
        'singleton_knot_groups': sum(1 for v in group_sizes if v == 1),
        'groups_with_at_least_20': sum(1 for v in group_sizes if v >= 20),
        'width_distribution': dict(sorted(widths.items())),
        'thick_fraction': (round(sum(c for w, c in widths.items() if w > 2)
                                 / labelled, 4) if labelled else None),
        'unknot_fraction': round(ranks.get(2, 0) / labelled, 4) if labelled else None,
        'max_total_rank': max(ranks) if ranks else 0,
        'rows_with_torsion': torsion_rows,
        'elapsed_seconds': round(elapsed, 1),
        'rate_per_second': round(labelled / elapsed, 1) if elapsed else None,
        'note': 'no psi labels: Baldwin solver stalls past L~15',
    }
    with open(summary_path, 'w') as handle:
        json.dump(summary, handle, indent=2)

    print()
    print(f'labelled            : {labelled}')
    print(f'failures            : {len(failures)}')
    print(f'distinct knot types : {len(knots)}')
    print(f'largest group share : {summary["largest_group_share"]}')
    print(f'groups with >=20    : {summary["groups_with_at_least_20"]}')
    print(f'singleton groups    : {summary["singleton_knot_groups"]}')
    print(f'thick fraction      : {summary["thick_fraction"]}')
    print(f'unknot fraction     : {summary["unknot_fraction"]}')
    print(f'max total rank      : {summary["max_total_rank"]}')
    print(f'elapsed             : {elapsed:.0f}s ({summary["rate_per_second"]}/s)')
    print(f'labels              : {out}')
    for failure in failures[:5]:
        print('  FAILURE', failure)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
