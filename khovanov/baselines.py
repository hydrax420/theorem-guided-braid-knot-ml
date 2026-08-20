#!/usr/bin/env python3
"""
khovanov/baselines.py -- Phase 2: what a neural model has to beat.

The repository's standing rule is that a neural model is not interesting if
it cannot beat a signed unigram/bigram logistic baseline. This is that rule
applied to a structured target.

Four honest baselines, all reading only the braid word:

  majority              always predict the most common training table
  conditional_majority  most common table among training rows of equal writhe
  nearest_neighbour     1-NN on signed unigram+bigram counts
  ridge                 per-cell ridge regression on the same features

and one **privileged** probe, reported separately and never as a baseline:

  jones_oracle          look the answer up by Jones polynomial

The Jones probe is given a function of the label, so it is not a from-the-word
baseline at all. It answers a different, mathematical question: how much of
Khovanov homology is already determined by its own decategorification? On this
corpus 150 Jones classes are known to contain more than one Kh table, so the
probe cannot reach 100%, and where it falls short is exactly where
categorification carries information the Jones polynomial does not.

Usage::

    python3 -m khovanov.baselines --labels runs/khovanov_b5_L18_labels.jsonl
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from collections import Counter, defaultdict

import numpy as np

from khovanov.metrics import evaluate, table_key, to_normalised


# ---------------------------------------------------------------------
# features -- braid word only
# ---------------------------------------------------------------------

def ngram_features(word, max_gen):
    """Signed unigram and bigram counts, plus length/writhe scalars.

    The repository's standard lexical baseline, lifted to this task. If a
    model cannot beat counts of letters and letter pairs, it has not learned
    anything about the topology.
    """
    gens = list(range(-max_gen, 0)) + list(range(1, max_gen + 1))
    uni_index = {g: k for k, g in enumerate(gens)}
    n_uni = len(gens)
    vector = np.zeros(n_uni + n_uni * n_uni + 3, dtype=np.float32)
    for g in word:
        if g in uni_index:
            vector[uni_index[g]] += 1
    for a, b in zip(word, word[1:]):
        if a in uni_index and b in uni_index:
            vector[n_uni + uni_index[a] * n_uni + uni_index[b]] += 1
    writhe = sum(1 if g > 0 else -1 for g in word)
    vector[-3] = len(word)
    vector[-2] = writhe
    vector[-1] = sum(1 for g in word if g > 0)
    return vector


def build_features(records, max_gen):
    return np.stack([ngram_features(ast.literal_eval(r['braid_word']), max_gen)
                     for r in records])


# ---------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------

def fit_majority(train_tables):
    counts = Counter(table_key(t) for t in train_tables)
    best = counts.most_common(1)[0][0]
    table = {(i, j): d for i, j, d in best}
    return lambda _record, _feature: table


def fit_conditional_majority(train_records, train_tables, key_fn):
    buckets = defaultdict(Counter)
    for record, table in zip(train_records, train_tables):
        buckets[key_fn(record)][table_key(table)] += 1
    fallback = Counter(table_key(t) for t in train_tables).most_common(1)[0][0]
    resolved = {k: c.most_common(1)[0][0] for k, c in buckets.items()}

    def predict(record, _feature):
        best = resolved.get(key_fn(record), fallback)
        return {(i, j): d for i, j, d in best}
    return predict


def fit_nearest_neighbour(train_features, train_tables):
    norms = np.linalg.norm(train_features, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = train_features / norms

    def predict_batch(features):
        f_norm = np.linalg.norm(features, axis=1, keepdims=True)
        f_norm[f_norm == 0] = 1.0
        out = []
        block = 512
        for start in range(0, len(features), block):
            chunk = features[start:start + block] / f_norm[start:start + block]
            best = (chunk @ normed.T).argmax(axis=1)
            out.extend(train_tables[b] for b in best)
        return out
    return predict_batch


def fit_ridge(train_features, train_tables, min_support=20, alpha=1.0):
    """Per-cell ridge regression on the cells that occur often enough.

    Restricted to cells appearing in at least ``min_support`` training rows:
    fitting all 779 grid cells is mostly fitting zeros, and the rare cells
    cannot be estimated from a handful of examples anyway. Cells outside the
    set are predicted zero, which is counted honestly by the metrics rather
    than excluded.
    """
    cell_counts = Counter()
    for table in train_tables:
        for cell, dim in table.items():
            if dim:
                cell_counts[cell] += 1
    cells = sorted(c for c, n in cell_counts.items() if n >= min_support)
    if not cells:
        return lambda features: [{} for _ in features], []
    index = {c: k for k, c in enumerate(cells)}

    targets = np.zeros((len(train_tables), len(cells)), dtype=np.float32)
    for row, table in enumerate(train_tables):
        for cell, dim in table.items():
            if cell in index:
                targets[row, index[cell]] = dim

    design = np.hstack([train_features,
                        np.ones((len(train_features), 1), dtype=np.float32)])
    gram = design.T @ design + alpha * np.eye(design.shape[1], dtype=np.float32)
    weights = np.linalg.solve(gram, design.T @ targets)

    def predict_batch(features):
        padded = np.hstack([features,
                            np.ones((len(features), 1), dtype=np.float32)])
        raw = padded @ weights
        raw = np.rint(raw).astype(int)
        raw[raw < 0] = 0
        return [{cells[k]: int(v) for k, v in enumerate(row) if v}
                for row in raw]
    return predict_batch, cells


def jones_determinacy(records):
    """How far the Jones polynomial already determines Khovanov homology.

    Measured directly rather than through a model. A lookup-by-Jones "oracle"
    is worthless once splits are keyed by the Kh table: each Jones class then
    sits almost entirely inside one split, so at test time the lookup nearly
    always misses and the probe just reproduces the majority baseline. The
    quantity of interest is a property of the corpus, not of a predictor, so
    count it.
    """
    tables_per_jones = defaultdict(set)
    rows_per_jones = Counter()
    for record in records:
        tables_per_jones[record['jones_key']].add(
            json.dumps(record['kh'], sort_keys=True))
        rows_per_jones[record['jones_key']] += 1
    impure = {k for k, v in tables_per_jones.items() if len(v) > 1}
    rows_in_impure = sum(rows_per_jones[k] for k in impure)
    return {
        'jones_classes': len(tables_per_jones),
        'classes_with_multiple_kh': len(impure),
        'class_purity': round(
            1 - len(impure) / len(tables_per_jones), 4),
        'row_purity': round(1 - rows_in_impure / len(records), 4),
        'max_kh_tables_in_one_class': max(
            len(v) for v in tables_per_jones.values()),
        'note': 'fraction of Jones classes on which Kh is NOT determined by '
                'its own decategorification; the gap is where categorification '
                'carries strictly more information',
    }


def rank_reference(train_tables, test_tables):
    """What predicting a constant total rank achieves.

    Without this the rank errors are unreadable: the rank distribution is
    heavy-tailed (median 8, mean 21, max 1586), so a constant predictor is
    far stronger than it sounds and a model can look reasonable while losing
    to it.
    """
    import math
    from khovanov.metrics import log_rank_error, total_rank
    train_ranks = sorted(total_rank(t) for t in train_tables)
    median = train_ranks[len(train_ranks) // 2]
    mean = sum(train_ranks) / len(train_ranks)
    # The constant minimising *log* error is the geometric mean, not the
    # arithmetic one, so the log metric needs its own reference or the bar is
    # set too low.
    geometric = math.expm1(
        sum(math.log1p(r) for r in train_ranks) / len(train_ranks))
    test_ranks = [total_rank(t) for t in test_tables]

    def log_mae(constant):
        return round(sum(log_rank_error(constant, r) for r in test_ranks)
                     / len(test_ranks), 4)

    return {
        'train_median_rank': median,
        'train_mean_rank': round(mean, 2),
        'train_geometric_mean_rank': round(geometric, 3),
        'rank_mae_predicting_median': round(
            sum(abs(r - median) for r in test_ranks) / len(test_ranks), 3),
        'rank_mae_predicting_mean': round(
            sum(abs(r - mean) for r in test_ranks) / len(test_ranks), 3),
        'log_rank_mae_predicting_median': log_mae(median),
        'log_rank_mae_predicting_geometric_mean': log_mae(geometric),
        'rank_fold_error_predicting_geometric_mean': round(
            math.exp(log_mae(geometric)), 3),
    }


# ---------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',
                        default='runs/khovanov_b5_L18_labels.jsonl')
    parser.add_argument('--splits', default=None)
    parser.add_argument('--report', default=None)
    parser.add_argument('--group-key', choices=('jones', 'kh'), default='kh')
    args = parser.parse_args()

    stem = args.labels.replace('_labels.jsonl', '')
    splits_path = args.splits or f'{stem}_splits.json'
    report_path = args.report or f'{stem}_baselines.json'

    records = [json.loads(line) for line in open(args.labels) if line.strip()]
    split_data = json.load(open(splits_path))
    assignment = split_data['assignment']

    from khovanov.build_splits import group_key
    buckets = defaultdict(list)
    for record in records:
        buckets[assignment[group_key(record, args.group_key)]].append(record)
    train, test = buckets['train'], buckets['test']
    print(f'train {len(train)}  val {len(buckets["val"])}  test {len(test)}')

    max_gen = max(max(abs(g) for g in ast.literal_eval(r['braid_word']))
                  for r in records)

    def tables(rows):
        return [to_normalised(r['kh'], r['n_plus'], r['n_minus']) for r in rows]

    train_tables, test_tables = tables(train), tables(test)
    train_keys = {table_key(t) for t in train_tables}
    seen_flags = [table_key(t) in train_keys for t in test_tables]
    print(f'test rows whose exact table appears in train: '
          f'{sum(seen_flags)} / {len(seen_flags)} '
          f'({100 * sum(seen_flags) / len(seen_flags):.1f}%)')

    started = time.time()
    print('featurising ... ', end='', flush=True)
    train_features = build_features(train, max_gen)
    test_features = build_features(test, max_gen)
    print(f'{train_features.shape[1]} features ({time.time() - started:.0f}s)')

    results = {}

    def record_result(name, predictions, privileged=False):
        scores = evaluate(predictions, test_tables, seen_flags)
        scores['privileged'] = privileged
        results[name] = scores
        print(f'  {name:22s} F1={scores["support_f1"]:.3f} '
              f'rankMAE={scores["rank_mae"]:6.2f} '
              f'logMAE={scores["log_rank_mae"]:.3f} '
              f'fold={scores["rank_fold_error"]:.2f} '
              f'thickP/R={scores["thick_precision"]}/{scores["thick_recall"]} '
              f'exact={scores["exact_match_unseen"]}')

    print('baselines:')
    predict = fit_majority(train_tables)
    record_result('majority', [predict(r, None) for r in test])

    predict = fit_conditional_majority(train, train_tables,
                                       lambda r: r['writhe'])
    record_result('conditional_majority', [predict(r, None) for r in test])

    predict_batch = fit_nearest_neighbour(train_features, train_tables)
    record_result('nearest_neighbour', predict_batch(test_features))

    predict_batch, cells = fit_ridge(train_features, train_tables)
    record_result('ridge', predict_batch(test_features))
    results['ridge']['cells_modelled'] = len(cells)

    reference = rank_reference(train_tables, test_tables)
    print('trivial references -- any model must beat these:')
    print(f'  constant rank       rankMAE='
          f'{reference["rank_mae_predicting_mean"]:6.2f} (arithmetic mean)  '
          f'logMAE={reference["log_rank_mae_predicting_geometric_mean"]:.3f} '
          f'fold={reference["rank_fold_error_predicting_geometric_mean"]:.2f} '
          f'(geometric mean)')

    determinacy = jones_determinacy(records)
    print(f'Jones determinacy: Kh is determined by Jones on '
          f'{determinacy["class_purity"]:.1%} of Jones classes '
          f'({determinacy["classes_with_multiple_kh"]} of '
          f'{determinacy["jones_classes"]} carry more than one table)')

    summary = {
        'rank_reference': reference,
        'jones_determinacy': determinacy,
        'labels': args.labels,
        'group_key': args.group_key,
        'train_rows': len(train),
        'test_rows': len(test),
        'test_seen_table_fraction': round(sum(seen_flags) / len(seen_flags), 4),
        'features': int(train_features.shape[1]),
        'results': results,
        'elapsed_seconds': round(time.time() - started, 1),
    }
    with open(report_path, 'w') as handle:
        json.dump(summary, handle, indent=2)
    print(f'\nreport: {report_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
