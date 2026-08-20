#!/usr/bin/env python3
"""
khovanov/hybrid.py -- compute what is computable, learn only the rest.

Every model in this project predicts a Khovanov table exactly 0.0% of the
time. That is not mysterious: at support F1 around 0.6 a model gets roughly
60% of cells right, and a table has about eight of them, so getting all of
them right is hopeless. Raising exact match needs F1 near 0.99, not a better
optimiser.

The way out is that the target is not free. For a *thin* knot, rational
Khovanov homology is determined by the Jones polynomial and the signature
(Lee), and both are classically computable from the braid word:

    Jones      Temperley-Lieb, ~1.5 ms  (khovanov.jones_tl)
    signature  Seifert matrix           (khovanov.thin)

and 95.8% of the B_5/L18 corpus is thin. So most of the "learning problem"
is a theorem. This module routes: reconstruct exactly where the mathematics
determines the answer, and leave the thick remainder -- where the interesting
topology lives -- to a model.

The honest caveat is that this changes the claim. It is no longer "predict
Khovanov homology from a braid word"; it is "compute the decategorification
and learn the gap". That gap is the thick minority plus the torsion, which is
a better-posed question than the one we started with.

Usage::

    python3 -m khovanov.hybrid --knots 2000
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import time

from khovanov.jones_tl import euler_characteristic
from khovanov.thin import signature, thin_table


def predict(word, strands=None, signature_of=None):
    """Exact Khovanov table if the knot is thin, else None.

    Returns (table, reason). ``reason`` is 'thin' on success, or the reason
    the classical route declined, so a caller can route to a model rather
    than receive a wrong answer silently.
    """
    try:
        euler = euler_characteristic(word, strands)
    except Exception as exc:
        return None, f'jones failed: {type(exc).__name__}'
    try:
        sigma = signature_of(word) if signature_of else signature(word)
    except Exception as exc:
        return None, f'signature failed: {type(exc).__name__}'

    table = thin_table(euler, sigma)
    if table is None:
        return None, 'not reconstructible as thin'
    return table, 'thin'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',
                        default='runs/khovanov_b5_L18_labels.jsonl')
    parser.add_argument('--knots', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out',
                        default='runs/khovanov_b5_L18_hybrid.json')
    args = parser.parse_args()

    records = [json.loads(line) for line in open(args.labels) if line.strip()]
    rng = random.Random(args.seed)
    sample = rng.sample(records, min(args.knots, len(records)))

    started = time.time()
    exact = wrong = declined = 0
    thin_exact = thin_total = 0
    thick_declined = thick_wrong = thick_total = 0
    failures = []

    for record in sample:
        word = ast.literal_eval(record['braid_word'])
        truth = {(i, j): d for i, j, d in record['kh']}
        is_thin = record['width'] == 2
        table, reason = predict(word, record['strands'])

        if is_thin:
            thin_total += 1
        else:
            thick_total += 1

        if table is None:
            declined += 1
            if not is_thin:
                thick_declined += 1
            continue
        if table == truth:
            exact += 1
            if is_thin:
                thin_exact += 1
        else:
            wrong += 1
            if not is_thin:
                thick_wrong += 1
            if len(failures) < 5:
                failures.append({'braid_word': record['braid_word'],
                                 'width': record['width'], 'reason': reason})

    elapsed = time.time() - started
    n = len(sample)
    summary = {
        'knots': n,
        'exact': exact,
        'exact_pct': round(100 * exact / n, 2),
        'wrong': wrong,
        'wrong_pct': round(100 * wrong / n, 2),
        'declined': declined,
        'declined_pct': round(100 * declined / n, 2),
        'thin': {'n': thin_total, 'exact': thin_exact,
                 'exact_pct': round(100 * thin_exact / thin_total, 2)
                 if thin_total else None},
        'thick': {'n': thick_total, 'declined': thick_declined,
                  'wrong': thick_wrong,
                  'declined_pct': round(100 * thick_declined / thick_total, 2)
                  if thick_total else None},
        'ms_per_knot': round(1000 * elapsed / n, 2),
        'failure_examples': failures,
        'note': 'model exact match on the same task is 0.00% in every '
                'configuration tried',
    }
    with open(args.out, 'w') as handle:
        json.dump(summary, handle, indent=2)

    print(f'knots            : {n}')
    print(f'exactly correct  : {exact} ({summary["exact_pct"]}%)')
    print(f'wrong            : {wrong} ({summary["wrong_pct"]}%)')
    print(f'declined         : {declined} ({summary["declined_pct"]}%)')
    print(f'  thin           : {thin_exact}/{thin_total} exact '
          f'({summary["thin"]["exact_pct"]}%)')
    print(f'  thick          : {thick_total} total, '
          f'{thick_declined} declined, {thick_wrong} wrong')
    print(f'speed            : {summary["ms_per_knot"]} ms/knot '
          f'(khoca full homology: ~67 ms)')
    print(f'report           : {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
