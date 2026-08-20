#!/usr/bin/env python3
"""
khovanov/summarise.py -- recompute a corpus summary from a labels file.

Labelling runs are long and khoca can abort a worker process partway through
(a heap bug in its native extension). The labels already written are still
valid, so this recomputes the summary from whatever is on disk rather than
forcing a rerun to recover a few statistics.

Usage::

    python3 -m khovanov.summarise runs/khovanov_b5_L18_labels.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter


def summarise(path):
    widths = Counter()
    ranks = Counter()
    knots = Counter()
    lengths = Counter()
    torsion_rows = 0
    malformed = 0
    labelled = 0

    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # A run killed mid-write can leave a truncated final line.
                malformed += 1
                continue
            if 'error' in record or 'kh' not in record:
                malformed += 1
                continue
            labelled += 1
            widths[record['width']] += 1
            ranks[record['total_rank']] += 1
            knots[record['jones_key']] += 1
            lengths[record['length']] += 1
            if record['torsion']:
                torsion_rows += 1

    group_sizes = sorted(knots.values(), reverse=True)
    return {
        'source': path,
        'labelled': labelled,
        'malformed_or_error_lines': malformed,
        'length_distribution': dict(sorted(lengths.items())),
        'distinct_jones_keys': len(knots),
        'largest_knot_group': group_sizes[0] if group_sizes else 0,
        'largest_group_share': (round(group_sizes[0] / labelled, 4)
                                if labelled else None),
        'singleton_knot_groups': sum(1 for v in group_sizes if v == 1),
        'groups_with_at_least_20': sum(1 for v in group_sizes if v >= 20),
        'groups_with_at_least_100': sum(1 for v in group_sizes if v >= 100),
        'width_distribution': dict(sorted(widths.items())),
        'thick_fraction': (round(sum(c for w, c in widths.items() if w > 2)
                                 / labelled, 4) if labelled else None),
        'unknot_fraction': (round(ranks.get(2, 0) / labelled, 4)
                            if labelled else None),
        'max_total_rank': max(ranks) if ranks else 0,
        'median_total_rank': (sorted(ranks.elements())[labelled // 2]
                              if labelled else None),
        'rows_with_torsion': torsion_rows,
        'torsion_fraction': (round(torsion_rows / labelled, 4)
                             if labelled else None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    summary = summarise(args.labels)
    out = args.out or args.labels.replace('_labels.jsonl', '_summary.json')
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)

    for key, value in summary.items():
        if key != 'width_distribution' and key != 'length_distribution':
            print(f'{key:26s}: {value}')
    print(f'{"width_distribution":26s}: {summary["width_distribution"]}')
    print(f'summary written to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
