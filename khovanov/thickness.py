#!/usr/bin/env python3
"""
khovanov/thickness.py -- is this knot thin? the hybrid's routing decision.

The classical hybrid reconstructs a thin knot's Khovanov homology exactly,
and is wrong on 1.4% of a corpus -- thick knots that happen to reconstruct as
plausible thin tables. It cannot detect them itself: the reconstruction is
built from the Euler characteristic and the determinant is determined by that
same characteristic, so ``rank == det + 1`` holds automatically and catches
nothing.

So thickness needs a real classifier, and this is the one place in the project
where a learned model has a well-posed job. It also has good features
available for free, because the hybrid already computes them:

  * the **Jones polynomial**, via Temperley-Lieb (1.8 ms), summarised by its
    span, weight, and sign pattern. These are empirical statistics: an
    earlier version of this file justified the sign-pattern feature by
    claiming alternating knots have sign-alternating Jones coefficients, but
    the right trefoil is alternating and its coefficients are [1, 1, -1], so
    that justification is simply false and has been removed. The features
    earn their place by the measured AUC, not by a theorem.
  * the **signature** (17 ms), which with Jones determines the whole table on
    the thin branch.
  * whether the thin reconstruction succeeds at all -- a hard negative when
    it does not.

The operating point matters more than accuracy here. A false "thick" costs
coverage: a knot we could have answered exactly is declined. A false "thin"
costs correctness: a wrong table is returned silently. The second is far
worse, so the threshold is chosen for high recall on thick and the report
gives the whole coverage/error curve rather than one number.

Usage::

    python3 -m khovanov.thickness --build      # cache features (~3 min)
    python3 -m khovanov.thickness              # train and evaluate
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np


def features_for(record):
    """Cheap classical invariants plus word statistics."""
    from khovanov.jones_tl import euler_characteristic
    from khovanov.invariants import determinant_from_euler
    from khovanov.thin import signature, thin_table

    word = ast.literal_eval(record['braid_word'])
    strands = record['strands']
    try:
        euler = euler_characteristic(word, strands)
    except Exception:
        return None
    try:
        sigma = signature(word)
    except Exception:
        return None

    degrees = sorted(euler)
    coefficients = [euler[d] for d in degrees]
    # An empirical sign-pattern statistic, not a theorem-backed one -- see the
    # module docstring.
    alternating = all(a * b < 0 for a, b in zip(coefficients, coefficients[1:]))
    sign_changes = sum(1 for a, b in zip(coefficients, coefficients[1:])
                       if a * b < 0)

    try:
        determinant = determinant_from_euler(euler)
    except Exception:
        determinant = 0

    built = thin_table(euler, sigma)
    reconstructible = built is not None
    built_rank = sum(built.values()) if built else 0

    n_plus = sum(1 for g in word if g > 0)
    histogram = defaultdict(int)
    for g in word:
        histogram[abs(g)] += 1

    return np.array([
        max(degrees) - min(degrees),          # Jones span
        len(degrees),
        sum(abs(c) for c in coefficients),
        max(abs(c) for c in coefficients),
        float(alternating),
        sign_changes,
        sign_changes / max(len(coefficients) - 1, 1),
        determinant,
        np.log1p(determinant),
        sigma,
        abs(sigma),
        float(reconstructible),
        built_rank,
        np.log1p(built_rank),
        len(word),
        n_plus - (len(word) - n_plus),        # writhe
        n_plus,
        strands,
        len(set(abs(g) for g in word)),
        max(histogram.values()),
    ], dtype=np.float32)


FEATURE_NAMES = [
    'jones_span', 'jones_terms', 'jones_l1', 'jones_max', 'jones_alternating',
    'jones_sign_changes', 'jones_sign_change_rate', 'determinant',
    'log_determinant', 'signature', 'abs_signature', 'thin_reconstructible',
    'thin_rank', 'log_thin_rank', 'length', 'writhe', 'n_plus', 'strands',
    'distinct_generators', 'max_generator_count',
]


def _one(record):
    vector = features_for(record)
    return None if vector is None else (vector, int(record['width'] > 2))


def build_features(records, cache, workers=10):
    if os.path.exists(cache):
        blob = np.load(cache)
        return blob['x'], blob['y'], blob['ok']
    rows, labels, ok = [], [], []
    with Pool(workers) as pool:
        for index, result in enumerate(pool.imap(_one, records, chunksize=64)):
            if result is None:
                ok.append(False)
                rows.append(np.zeros(len(FEATURE_NAMES), dtype=np.float32))
                labels.append(0)
            else:
                ok.append(True)
                rows.append(result[0])
                labels.append(result[1])
            if (index + 1) % 10000 == 0:
                print(f'  {index + 1} featurised', flush=True)
    x = np.stack(rows)
    y = np.array(labels, dtype=np.int64)
    ok = np.array(ok)
    np.savez_compressed(cache, x=x, y=y, ok=ok)
    return x, y, ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stem', default='runs/khovanov_b5_L18')
    parser.add_argument('--split-seed', type=int, default=0)
    parser.add_argument('--build', action='store_true',
                        help='only build the feature cache, then stop')
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()

    from khovanov.build_splits import group_key, load_labels
    records = load_labels(f'{args.stem}_labels.jsonl')
    x, y, ok = build_features(records, f'{args.stem}_thickness_features.npz',
                              args.workers)
    print(f'featurised {ok.sum()}/{len(records)}  thick rate '
          f'{100 * y[ok].mean():.2f}%')
    if args.build:
        return 0

    assignment = json.load(
        open(f'{args.stem}_splits_seed{args.split_seed}.json'))['assignment']
    split_of = np.array([assignment.get(group_key(r, 'kh'), 'train')
                         for r in records])
    train = ok & (split_of == 'train')
    test = ok & (split_of == 'test')

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    model = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.08, max_depth=6,
        class_weight={0: 1.0, 1: 8.0}, random_state=0)
    model.fit(x[train], y[train])
    probability = model.predict_proba(x[test])[:, 1]

    auc = roc_auc_score(y[test], probability)
    print(f'\ntrain {train.sum()}  test {test.sum()}  ROC-AUC {auc:.4f}\n')

    print(f'{"threshold":>9} {"thick recall":>13} {"declined":>9} '
          f'{"missed thick":>13}  (missed = silently wrong tables)')
    curve = []
    for threshold in (0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
        flagged = probability >= threshold
        thick = y[test] == 1
        recall = flagged[thick].mean() if thick.any() else 0.0
        declined = flagged.mean()
        missed = int((~flagged & thick).sum())
        curve.append({'threshold': threshold, 'thick_recall': round(recall, 4),
                      'declined_fraction': round(float(declined), 4),
                      'missed_thick': missed})
        print(f'{threshold:9.2f} {100 * recall:12.1f}% {100 * declined:8.1f}% '
              f'{missed:13d}')

    order = np.argsort(model.feature_importances_)[::-1] \
        if hasattr(model, 'feature_importances_') else None
    summary = {'roc_auc': round(float(auc), 4), 'curve': curve,
               'train': int(train.sum()), 'test': int(test.sum()),
               'thick_rate': round(float(y[test].mean()), 4),
               'split_seed': args.split_seed}
    with open(f'{args.stem}_thickness.json', 'w') as handle:
        json.dump(summary, handle, indent=2)
    print(f'\nreport: {args.stem}_thickness.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
