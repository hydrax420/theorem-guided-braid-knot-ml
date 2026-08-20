#!/usr/bin/env python3
"""
khovanov/aggregate.py -- combine per-seed Phase 3 runs.

Paper 1 reported multi-seed means because single-seed numbers on this kind of
task move by more than the effects being claimed. This aggregates the per-seed
reports into mean +- std and, crucially, restates the Phase 2 baseline bars
next to them so a result cannot be read without its reference.

Usage::

    python3 -m khovanov.aggregate --seeds 42 1 2
"""

from __future__ import annotations

import argparse
import json
import statistics

# Metrics where a smaller number is a better model. Getting this wrong
# silently inverts the verdict on every error metric, which it did: a
# trace-only ablation with fold error 2.69 against the fusion's 2.10 was
# printed as "BETTER".
LOWER_IS_BETTER = {'rank_fold_error', 'log_rank_mae', 'rank_mae'}

HEADLINE = [
    'support_f1',
    'rank_fold_error',
    'log_rank_mae',
    'rank_mae',
    'exact_match_unseen',
    'thickness_accuracy',
    'thick_precision',
    'thick_recall',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stem', default='runs/khovanov_b5_L18')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 1, 2])
    parser.add_argument('--tag', default=None,
                        help='ablation tag, e.g. no_euler; omit for the '
                             'unablated fusion')
    parser.add_argument('--compare-to', default=None,
                        help='another summary json to difference against')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    suffix = f'_{args.tag}' if args.tag else ''
    out_path = args.out or f'{args.stem}_phase3{suffix}_summary.json'

    reports = {}
    for seed in args.seeds:
        path = f'{args.stem}_phase3{suffix}_seed{seed}.json'
        try:
            reports[seed] = json.load(open(path))
        except FileNotFoundError:
            print(f'missing: {path}')
    if not reports:
        print('no per-seed reports found')
        return 2

    baselines = {}
    try:
        baselines = json.load(open(f'{args.stem}_baselines.json'))
    except FileNotFoundError:
        pass

    aggregate = {}
    for key in HEADLINE:
        values = [r['test'][key] for r in reports.values()
                  if r['test'].get(key) is not None]
        if not values:
            aggregate[key] = None
            continue
        aggregate[key] = {
            'mean': round(statistics.mean(values), 4),
            'std': round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            'per_seed': {s: r['test'][key] for s, r in reports.items()},
        }

    best_baseline = {}
    for name, scores in baselines.get('results', {}).items():
        for key in ('support_f1', 'rank_fold_error'):
            value = scores.get(key)
            if value is None:
                continue
            better = (value > best_baseline.get(key, (None, -1e9))[1]
                      if key == 'support_f1'
                      else value < best_baseline.get(key, (None, 1e9))[1])
            if key not in best_baseline or better:
                best_baseline[key] = (name, value)

    reference = baselines.get('rank_reference', {})
    summary = {
        'seeds': list(reports),
        'test': aggregate,
        'baseline_best': {k: {'name': v[0], 'value': v[1]}
                          for k, v in best_baseline.items()},
        'trivial_rank_reference': {
            'rank_fold_error': reference.get(
                'rank_fold_error_predicting_geometric_mean'),
            'rank_mae': reference.get('rank_mae_predicting_mean'),
        },
        'thresholds': {s: r.get('decision_threshold')
                       for s, r in reports.items()},
        'checkpoints': {s: r.get('checkpoint') for s, r in reports.items()},
    }
    with open(out_path, 'w') as handle:
        json.dump(summary, handle, indent=2)

    print(f'seeds: {list(reports)}\n')
    print(f'{"metric":24s} {"mean":>10s} {"std":>8s}   reference')
    for key in HEADLINE:
        entry = aggregate.get(key)
        if entry is None:
            continue
        note = ''
        if key == 'support_f1' and 'support_f1' in best_baseline:
            name, value = best_baseline['support_f1']
            note = f'best baseline {value:.4f} ({name})'
        elif key == 'rank_fold_error':
            trivial = summary['trivial_rank_reference']['rank_fold_error']
            note = f'trivial constant {trivial}'
        elif key == 'rank_mae':
            trivial = summary['trivial_rank_reference']['rank_mae']
            note = f'trivial constant {trivial}'
        elif key == 'thickness_accuracy':
            note = 'majority baseline 0.9332'
        print(f'{key:24s} {entry["mean"]:10.4f} {entry["std"]:8.4f}   {note}')
    if args.compare_to:
        try:
            other = json.load(open(args.compare_to))
        except FileNotFoundError:
            print(f'\ncompare-to not found: {args.compare_to}')
        else:
            print(f'\nversus {args.compare_to}:')
            print(f'{"metric":24s} {"this":>10s} {"other":>10s} '
                  f'{"delta":>9s}  verdict')
            for key in HEADLINE:
                mine = aggregate.get(key)
                theirs = (other.get('test') or {}).get(key)
                if not mine or not theirs:
                    continue
                delta = mine['mean'] - theirs['mean']
                # Call a difference real only if it clears the combined
                # seed spread; single-seed ablations misled us once already.
                spread = max(mine['std'], theirs['std'], 1e-9)
                improved = (delta < 0 if key in LOWER_IS_BETTER else delta > 0)
                verdict = ('within noise' if abs(delta) < 2 * spread
                           else ('BETTER' if improved else 'WORSE'))
                print(f'{key:24s} {mine["mean"]:10.4f} {theirs["mean"]:10.4f} '
                      f'{delta:+9.4f}  {verdict}')
    print(f'\nsummary: {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
