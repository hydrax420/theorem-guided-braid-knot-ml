#!/usr/bin/env python3
"""
khovanov/collapse_rate.py -- how often does a configuration fail to train?

The trace expert sometimes settles into a degenerate solution scoring almost
exactly the lexical baseline, with the loss plateauing rather than diverging.
At d=8 that happened on one seed in three. Reporting a mean and standard
deviation over seeds hides this: a bimodal "works or doesn't" distribution is
not summarised by mean +- std, and a configuration that fails a third of the
time should be described by its failure rate, not by its good runs.

"Zero failures in N seeds" is also not "never". With no observed failures the
rule of three gives a 95% upper bound of about 3/N, which this reports so the
claim stays proportionate to the evidence.

Usage::

    python3 -m khovanov.collapse_rate --tag sqrt_d32 --seeds 42 1 2 3 4 5
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics

# A run counts as collapsed if it lands within this margin of the lexical
# baseline; the collapsed runs seen so far sit almost exactly on it.
BASELINE = 0.3943
MARGIN = 0.03


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stem', default='runs/khovanov_b5_L18')
    parser.add_argument('--tag', default='sqrt_d32')
    parser.add_argument('--seeds', type=int, nargs='*', default=None,
                        help='default: every seed found on disk')
    parser.add_argument('--baseline', type=float, default=BASELINE)
    parser.add_argument('--margin', type=float, default=MARGIN)
    args = parser.parse_args()

    pattern = f'{args.stem}_phase3_{args.tag}_seed*.json'
    found = {}
    for path in sorted(glob.glob(pattern)):
        match = re.search(r'_seed(\d+)\.json$', os.path.basename(path))
        if not match:
            continue
        seed = int(match.group(1))
        if args.seeds and seed not in args.seeds:
            continue
        try:
            found[seed] = json.load(open(path))['test']['support_f1']
        except (KeyError, json.JSONDecodeError):
            continue

    if not found:
        print(f'no runs matching {pattern}')
        return 2

    collapsed = {s: v for s, v in found.items()
                 if v <= args.baseline + args.margin}
        # noqa: E501
    healthy = {s: v for s, v in found.items() if s not in collapsed}

    n = len(found)
    k = len(collapsed)
    print(f'tag {args.tag}: {n} seeds')
    print(f'  collapsed : {k}  {sorted(collapsed) if collapsed else ""}')
    print(f'  healthy   : {len(healthy)}')
    if healthy:
        values = list(healthy.values())
        print(f'  healthy F1: mean {statistics.mean(values):.4f}'
              + (f' +- {statistics.stdev(values):.4f}' if len(values) > 1
                 else ''))
        print(f'              min {min(values):.4f} max {max(values):.4f}')
    if collapsed:
        print(f'  collapsed F1: {sorted(round(v, 4) for v in collapsed.values())}')

    rate = k / n
    if k == 0:
        # Rule of three: with 0/n failures the 95% upper bound is ~3/n.
        print(f'  collapse rate: 0/{n}; 95% upper bound ~{3 / n:.1%} '
              f'-- consistent with rare, NOT evidence of never')
    else:
        print(f'  collapse rate: {k}/{n} = {rate:.1%}')

    json.dump({
        'tag': args.tag,
        'seeds': sorted(found),
        'per_seed_support_f1': {str(s): v for s, v in sorted(found.items())},
        'collapsed_seeds': sorted(collapsed),
        'n': n,
        'collapsed': k,
        'collapse_rate': round(rate, 4),
        'upper_bound_95_if_zero': round(3 / n, 4) if k == 0 else None,
        'baseline': args.baseline,
        'margin': args.margin,
    }, open(f'{args.stem}_phase3_{args.tag}_collapse.json', 'w'), indent=2)
    print(f'  written: {args.stem}_phase3_{args.tag}_collapse.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
