#!/usr/bin/env python3
"""
khovanov/build_dataset.py -- Phase 1: Khovanov labels for the B_4 census.

Labels every braid word in the exhaustive B_4, L <= 7 census (111,920 knots)
with its bigraded Khovanov homology, computed by khoca. Paper 1 used this
same census as its unbiased test set and it already carries verified psi
labels, so the output is a joint psi/Kh corpus: every cross-paper question
("does a Kh-trained encoder help predict psi?") becomes a column join.

Every row is checked as it is produced:

  * the word must have full support (see reference.has_full_support), so that
    this package, spherogram and khoca all agree on which link it denotes;
  * the graded Euler characteristic must be exactly divisible by q + q^-1;
  * the resulting V(-1) must be a real integer -- the census is all knots, so
    a complex value means the row is not what the census claims.

A row failing any of these is written to the failure list, never silently
dropped and never silently kept.

Usage::

    python3 -m khovanov.build_dataset --smoke          # 500 rows
    python3 -m khovanov.build_dataset                  # the full census

Output is JSONL (one record per braid word) plus a summary JSON. The heavy
label file is deliberately not committed; regenerate it with this script.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

from khovanov.labelling import label_word

DEFAULT_CENSUS = os.environ.get(
    "KHOVANOV_CENSUS",
    "data/exhaustive_b4_L7_knots_with_psi.csv",
)


def _label_one(row):
    """Label a single census row. Runs in a worker process.

    Delegates to the shared labeller so the census and the sampled corpus
    write the same schema and run the same checks; the only difference is
    paper 1's psi columns, carried through here so the two corpora join on
    one row.
    """
    word = ast.literal_eval(row['braid_word'])
    return label_word(word, extra={'psi_zero': row.get('psi_zero'),
                                   'psi': row.get('psi')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--census', default=DEFAULT_CENSUS)
    parser.add_argument('--out', default='runs/khovanov_b4_L7_labels.jsonl')
    parser.add_argument('--summary',
                        default='runs/khovanov_b4_L7_summary.json')
    parser.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    parser.add_argument('--smoke', action='store_true',
                        help='label only the first 500 rows')
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    if not os.path.exists(args.census):
        print(f'census not found: {args.census}', file=sys.stderr)
        print('It is untracked and lives in the main checkout, not the '
              'worktree.', file=sys.stderr)
        return 2

    with open(args.census) as handle:
        rows = list(csv.DictReader(handle))
    limit = 500 if args.smoke else args.limit
    if limit:
        rows = rows[:limit]
    print(f'census rows: {len(rows)}  workers: {args.workers}')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    started = time.time()
    labelled = 0
    failures = []
    lengths = Counter()
    widths = Counter()
    ranks = Counter()
    torsion_rows = 0
    knots = defaultdict(int)

    with open(args.out, 'w') as out, Pool(args.workers) as pool:
        for record in pool.imap_unordered(_label_one, rows, chunksize=64):
            if 'error' in record:
                failures.append(record)
                continue
            labelled += 1
            lengths[record['length']] += 1
            widths[record['width']] += 1
            ranks[record['total_rank']] += 1
            if record['torsion']:
                torsion_rows += 1
            knots[record['jones_key']] += 1
            out.write(json.dumps(record) + '\n')
            if labelled % 10000 == 0:
                rate = labelled / (time.time() - started)
                print(f'  {labelled} labelled  ({rate:.0f}/s)', flush=True)

    elapsed = time.time() - started
    summary = {
        'census': args.census,
        'rows_read': len(rows),
        'labelled': labelled,
        'failures': len(failures),
        'failure_examples': failures[:10],
        'distinct_jones_keys': len(knots),
        'largest_knot_group': max(knots.values()) if knots else 0,
        'singleton_knot_groups': sum(1 for v in knots.values() if v == 1),
        'length_distribution': dict(sorted(lengths.items())),
        'width_distribution': dict(sorted(widths.items())),
        'total_rank_distribution': dict(sorted(ranks.items())),
        'rows_with_torsion': torsion_rows,
        'elapsed_seconds': round(elapsed, 1),
        'rate_per_second': round(labelled / elapsed, 1) if elapsed else None,
    }
    with open(args.summary, 'w') as handle:
        json.dump(summary, handle, indent=2)

    print()
    print(f'labelled            : {labelled}')
    print(f'failures            : {len(failures)}')
    print(f'distinct knot types : {len(knots)} (by Jones polynomial)')
    print(f'largest knot group  : {summary["largest_knot_group"]}')
    print(f'rows with torsion   : {torsion_rows}')
    print(f'width distribution  : {summary["width_distribution"]}')
    print(f'elapsed             : {elapsed:.0f}s '
          f'({summary["rate_per_second"]}/s)')
    print(f'labels              : {args.out}')
    print(f'summary             : {args.summary}')
    for failure in failures[:5]:
        print('  FAILURE', failure)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
