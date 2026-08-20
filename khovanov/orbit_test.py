#!/usr/bin/env python3
"""
khovanov/orbit_test.py -- does a model give the same answer for the same knot?

Support F1 measures whether a model is right. This measures whether it is
*consistent*: every braid word has infinitely many equivalent spellings, all
closing to the same knot with literally the same Khovanov homology, and a
model that changes its answer when the spelling changes has not learned the
topology, whatever its accuracy.

Each held-out word is expanded into an orbit of equivalent spellings under

    Artin relations         sigma_i sigma_j sigma_i = sigma_j sigma_i sigma_j
    far commutation         sigma_i sigma_j = sigma_j sigma_i,  |i-j| >= 2
    free insertion          w -> w with sigma_i sigma_i^{-1} inserted
    free cancellation       the inverse of the above
    cyclic rotation         w -> a rotation of w
    conjugation             w -> g w g^{-1}

All six preserve the conjugacy class in B_n and therefore the closure, so the
true label is constant on an orbit by construction. ``verify_orbit_labels``
checks that against khoca rather than trusting the argument.

The predicted quantities are then:

  * **orbit agreement** -- mean support F1 between an orbit member's
    prediction and the orbit's modal prediction;
  * **orbit instability** -- the share of orbits on which the predicted table
    is not constant;
  * **rank spread** -- standard deviation of predicted total rank within an
    orbit, which should be 0.

The exactly invariant LKB arm should score 1.0 / 0% / 0 to numerical
precision. The learned trace arm is exactly invariant to the conjugation-type
moves only, so it should hold under rotation and conjugation but move under
Artin respelling. The sequence arm has no guarantee at all.

Usage::

    python3 -m khovanov.orbit_test --tags arm_seq arm_trace arm_lkb \\
        --seeds 0 1 2 --knots 500
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import statistics
from collections import Counter, defaultdict

import numpy as np
import torch

from khovanov.metrics import evaluate, support_f1, table_key, total_rank, width
from khovanov.model import GatedKhovanovNet
from khovanov.train import Corpus, frame_table, lkb_feature_matrix


# ---------------------------------------------------------------------
# the moves
# ---------------------------------------------------------------------

def artin(word, rng):
    sites = [k for k in range(len(word) - 2)
             if word[k] == word[k + 2] and abs(abs(word[k]) - abs(word[k + 1])) == 1
             and (word[k] > 0) == (word[k + 1] > 0)]
    if not sites:
        return None
    k = rng.choice(sites)
    a, b = word[k], word[k + 1]
    return word[:k] + [b, a, b] + word[k + 3:]


def far_commute(word, rng):
    sites = [k for k in range(len(word) - 1)
             if abs(abs(word[k]) - abs(word[k + 1])) >= 2]
    if not sites:
        return None
    k = rng.choice(sites)
    return word[:k] + [word[k + 1], word[k]] + word[k + 2:]


def free_insert(word, rng, max_gen):
    k = rng.randrange(len(word) + 1)
    g = rng.randint(1, max_gen) * rng.choice([-1, 1])
    return word[:k] + [g, -g] + word[k:]


def free_cancel(word, rng):
    sites = [k for k in range(len(word) - 1) if word[k] == -word[k + 1]]
    if not sites:
        return None
    k = rng.choice(sites)
    return word[:k] + word[k + 2:]


def cyclic(word, rng):
    if len(word) < 2:
        return None
    k = rng.randrange(1, len(word))
    return word[k:] + word[:k]


def conjugate(word, rng, max_gen):
    g = rng.randint(1, max_gen) * rng.choice([-1, 1])
    return [g] + word + [-g]


MOVES = ('artin', 'far_commute', 'free_insert', 'free_cancel',
         'cyclic', 'conjugate')


def apply_move(word, name, rng, max_gen):
    if name == 'artin':
        return artin(word, rng)
    if name == 'far_commute':
        return far_commute(word, rng)
    if name == 'free_insert':
        return free_insert(word, rng, max_gen)
    if name == 'free_cancel':
        return free_cancel(word, rng)
    if name == 'cyclic':
        return cyclic(word, rng)
    if name == 'conjugate':
        return conjugate(word, rng, max_gen)
    raise ValueError(name)


def make_orbit(word, rng, max_gen, size=20, max_len=26, walk=3):
    """Distinct equivalent spellings, including the original first.

    Words must keep full support and stay inside the length the encoder can
    represent, so moves that would violate either are rejected and retried.
    """
    from khovanov.reference import has_full_support
    orbit = [list(word)]
    seen = {tuple(word)}
    attempts = 0
    while len(orbit) < size and attempts < size * 60:
        attempts += 1
        candidate = list(word)
        for _ in range(rng.randint(1, walk)):
            move = rng.choice(MOVES)
            nxt = apply_move(candidate, move, rng, max_gen)
            if nxt is not None and len(nxt) <= max_len and len(nxt) >= 2:
                candidate = nxt
        key = tuple(candidate)
        if key in seen or not has_full_support(candidate):
            continue
        seen.add(key)
        orbit.append(candidate)
    return orbit


def verify_orbit_labels(orbit, expected_kh):
    """Confirm with khoca that every spelling really has the same homology."""
    from khovanov.oracle_khoca import khovanov_via_khoca
    expected = {(i, j): d for i, j, d in expected_kh}
    for candidate in orbit:
        got = khovanov_via_khoca(candidate)
        if got != expected:
            return False, candidate
    return True, None


# ---------------------------------------------------------------------
# model loading and prediction
# ---------------------------------------------------------------------

def load_model(stem, tag, seed):
    """Rebuild a trained model from its checkpoint and paired report."""
    report = json.load(open(f'{stem}_phase3_{tag}_seed{seed}.json'))
    blob = torch.load(f'{stem}_phase3_{tag}_seed{seed}.pt', weights_only=False)
    cells = [tuple(c) for c in blob['cells']]
    model = GatedKhovanovNet(
        blob['n_generators'], out_cells=len(cells),
        experts=report.get('experts', 'both'),
        dim=report.get('trace_dim', 8),
        parameterisation=report.get('trace_parameterisation', 'orthogonal'),
        init_scaling=report.get('trace_init_scaling', 'fixed'),
        n_lkb_features=60,
    )
    model.load_state_dict(blob['state_dict'])
    model.eval()
    return model, cells, blob, report


def braid_relation_residual(model, report):
    """How far the model's own generator matrices miss the Artin relations.

    Zero by construction for the LKB arm; whatever training produced for the
    learned trace arm; undefined for the sequence arm, which has no matrices.
    """
    if report.get('experts') == 'lkb':
        from khovanov.lkb import check_braid_relations, default_points
        q, t = default_points()[0]
        strands = report.get('strands', 5)
        return max(check_braid_relations(strands, q, t).values())
    if model.trace is None:
        return None
    with torch.no_grad():
        bank = model.trace.generator_matrices()
    half = bank.shape[0] // 2
    positive = bank[:half]
    worst = 0.0
    for i in range(half - 1):
        left = positive[i] @ positive[i + 1] @ positive[i]
        right = positive[i + 1] @ positive[i] @ positive[i + 1]
        worst = max(worst, (left - right).abs().max().item())
    return worst


@torch.no_grad()
def predict_words(model, words, scalars_row, cells, max_gen, max_len,
                  threshold, lkb=None, batch=256):
    """Predicted tables for a list of braid words."""
    from khovanov.train import encode
    out = []
    for start in range(0, len(words), batch):
        chunk = words[start:start + batch]
        tokens = np.zeros((len(chunk), max_len), dtype=np.int64)
        mask = np.zeros((len(chunk), max_len), dtype=np.float32)
        for k, word in enumerate(chunk):
            tokens[k], mask[k] = encode(word, max_gen, max_len)
        features = None
        if lkb is not None:
            features = torch.from_numpy(
                np.stack([lkb(w) for w in chunk]).astype(np.float32))
        scalars = torch.from_numpy(
            np.repeat(scalars_row[None, :], len(chunk), axis=0))
        result = model(torch.from_numpy(tokens), torch.from_numpy(mask),
                       scalars, features=features)
        occupied = torch.sigmoid(result['support_logit']) > threshold
        dims = torch.round(result['magnitude']).clamp(min=1)
        matrix = (occupied * dims).to(torch.int32).numpy()
        for row in matrix:
            out.append({cells[k]: int(v) for k, v in enumerate(row) if v})
    return out


# ---------------------------------------------------------------------
# metrics over an orbit
# ---------------------------------------------------------------------

def orbit_metrics(predictions):
    """Consistency of one orbit's predictions.

    ``agreement`` is mean support F1 against the modal prediction, so it
    degrades gracefully; ``changed`` is the strict question -- is the table
    constant across the orbit at all.
    """
    keys = [table_key(p) for p in predictions]
    modal_key = Counter(keys).most_common(1)[0][0]
    modal = dict(((i, j), d) for i, j, d in modal_key)
    agreement = statistics.mean(support_f1(p, modal) for p in predictions)
    ranks = [total_rank(p) for p in predictions]
    return {
        'agreement': agreement,
        'changed': len(set(keys)) > 1,
        'distinct_tables': len(set(keys)),
        'rank_std': statistics.pstdev(ranks) if len(ranks) > 1 else 0.0,
    }


def run(stem, tag, seed, records, knots, orbit_size, rng_seed, frame):
    model, cells, blob, report = load_model(stem, tag, seed)
    threshold = report.get('decision_threshold', 0.5)
    max_gen = blob['max_gen']
    rng = random.Random(rng_seed)

    lkb = None
    if report.get('experts') == 'lkb':
        from khovanov.lkb import LKBFeatures, default_points
        lkb = LKBFeatures(max_gen + 1, default_points())

    assignment = json.load(
        open(f'{stem}_splits_seed{seed}.json'))['assignment']
    from khovanov.build_splits import group_key
    test = [r for r in records
            if assignment.get(group_key(r, 'kh')) == 'test']
    sample = rng.sample(test, min(knots, len(test)))

    # orbits need a wider encoding window than the corpus length, since
    # insertion and conjugation lengthen words
    max_len = max(blob['max_len'], 26)

    per_knot = []
    canonical_pred, canonical_true = [], []
    for record in sample:
        word = ast.literal_eval(record['braid_word'])
        orbit = make_orbit(word, rng, max_gen, size=orbit_size, max_len=max_len)
        scalars = np.array([record['writhe'] / 10.0,
                            record['strands'] / 10.0], dtype=np.float32)
        preds = predict_words(model, orbit, scalars, cells, max_gen, max_len,
                              threshold, lkb=lkb)
        truth = frame_table(record, frame)
        canonical_pred.append(preds[0])
        canonical_true.append(truth)
        stats = orbit_metrics(preds)
        stats['orbit_size'] = len(orbit)
        stats['group'] = json.dumps(record['kh'], sort_keys=True)
        stats['f1'] = support_f1(preds[0], truth)
        per_knot.append(stats)

    seen = [False] * len(canonical_true)
    scores = evaluate(canonical_pred, canonical_true, seen)

    by_group = defaultdict(list)
    for stats in per_knot:
        by_group[stats['group']].append(stats['f1'])

    return {
        'tag': tag, 'seed': seed,
        'knots': len(sample),
        'mean_orbit_size': round(
            statistics.mean(s['orbit_size'] for s in per_knot), 1),
        'support_f1': scores['support_f1'],
        'support_f1_by_group': round(statistics.mean(
            statistics.mean(v) for v in by_group.values()), 4),
        'n_groups': len(by_group),
        'orbit_agreement': round(
            statistics.mean(s['agreement'] for s in per_knot), 4),
        'orbit_changed_pct': round(100 * statistics.mean(
            s['changed'] for s in per_knot), 2),
        'orbit_rank_std': round(
            statistics.mean(s['rank_std'] for s in per_knot), 4),
        'rank_fold_error': scores['rank_fold_error'],
        'exact_match': scores['exact_match_unseen'],
        'thickness_accuracy': scores['thickness_accuracy'],
        'thick_precision': scores['thick_precision'],
        'thick_recall': scores['thick_recall'],
        'braid_relation_residual': braid_relation_residual(model, report),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stem', default='runs/khovanov_b5_L18')
    parser.add_argument('--tags', nargs='+',
                        default=['arm_seq', 'arm_trace', 'arm_lkb'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--knots', type=int, default=400)
    parser.add_argument('--orbit-size', type=int, default=20)
    parser.add_argument('--frame', default='raw')
    parser.add_argument('--rng-seed', type=int, default=1234)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    out_path = args.out or f'{args.stem}_orbit_test.json'

    from khovanov.build_splits import load_labels
    records = load_labels(f'{args.stem}_labels.jsonl')

    rows = []
    for tag in args.tags:
        for seed in args.seeds:
            if not os.path.exists(f'{args.stem}_phase3_{tag}_seed{seed}.pt'):
                print(f'skip {tag} seed {seed}: no checkpoint')
                continue
            row = run(args.stem, tag, seed, records, args.knots,
                      args.orbit_size, args.rng_seed, args.frame)
            rows.append(row)
            print(f'{tag:10s} seed {seed:2d}  F1 {row["support_f1"]:.4f}  '
                  f'byGroup {row["support_f1_by_group"]:.4f}  '
                  f'agree {row["orbit_agreement"]:.4f}  '
                  f'changed {row["orbit_changed_pct"]:5.1f}%  '
                  f'rankStd {row["orbit_rank_std"]:.3f}  '
                  f'braidRes {row["braid_relation_residual"]}', flush=True)

    summary = defaultdict(dict)
    for tag in args.tags:
        mine = [r for r in rows if r['tag'] == tag]
        if not mine:
            continue
        for key in ('support_f1', 'support_f1_by_group', 'orbit_agreement',
                    'orbit_changed_pct', 'orbit_rank_std', 'rank_fold_error',
                    'exact_match', 'thickness_accuracy'):
            values = [r[key] for r in mine if r[key] is not None]
            if values:
                summary[tag][key] = {
                    'mean': round(statistics.mean(values), 4),
                    'std': round(statistics.stdev(values), 4)
                    if len(values) > 1 else 0.0}
        summary[tag]['braid_relation_residual'] = mine[0][
            'braid_relation_residual']
        summary[tag]['seeds'] = [r['seed'] for r in mine]

    json.dump({'rows': rows, 'summary': dict(summary)},
              open(out_path, 'w'), indent=2)
    print(f'\nwritten: {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
