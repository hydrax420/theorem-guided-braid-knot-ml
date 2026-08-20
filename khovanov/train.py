#!/usr/bin/env python3
"""
khovanov/train.py -- Phase 3 training.

Trains ``GatedKhovanovNet`` against the metric set fixed in Phase 2, before
any model existed: support F1 > 0.394, rank fold error < 2.90, and any
nonzero exact match at all. Those numbers are recorded in
``runs/khovanov_b5_L18_baselines.json`` and are not to be renegotiated here.

Cyclic rotation of a braid word does not change its closure, so it is used as
augmentation. Note this is *not* free information for the trace expert, whose
readout is already exactly invariant to it -- paper 1 established that with a
falsified experiment. It is there for the sequence expert, which has no such
guarantee.

Usage::

    python3 -m khovanov.train --epochs 30
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import time
from collections import defaultdict

import numpy as np
import torch

from khovanov.metrics import evaluate, table_key, to_normalised, to_raw
from khovanov.model import GatedKhovanovNet, euler_consistency_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode(word, max_gen, max_len):
    """Signed generators to token ids in [0, 2*max_gen); 0 is reserved by mask."""
    tokens = np.zeros(max_len, dtype=np.int64)
    mask = np.zeros(max_len, dtype=np.float32)
    for k, g in enumerate(word[:max_len]):
        tokens[k] = (g - 1) if g > 0 else (max_gen - g - 1)
        mask[k] = 1.0
    return tokens, mask


def frame_table(record, frame):
    """The prediction target in the requested frame."""
    if frame == 'raw':
        return to_raw(record['kh'])
    return to_normalised(record['kh'], record['n_plus'], record['n_minus'])


def frame_scalars(record, frame):
    """Scalar inputs, restricted to invariants when predicting raw.

    Under the braid-preserving moves the stress test uses, writhe is invariant
    (conjugation and free-pair insertion each add one positive and one
    negative crossing) but n_- is not -- both of those raise it by one. Feeding
    n_- would therefore let a model with exactly invariant matrix features
    still produce different answers for equivalent spellings, which is the one
    thing the raw frame exists to prevent.
    """
    if frame == 'raw':
        return [record['writhe'] / 10.0, record['strands'] / 10.0]
    return [record['writhe'] / 10.0, record['n_minus'] / 10.0]


def lkb_feature_matrix(records, strands, cache_path=None):
    # NOTE: the cache must key on the record list, never on the split name.
    # Each seed now draws a different split, so a per-split cache would serve
    # one seed's rows to another seed silently. Callers pass the full corpus.
    """Precompute LKB features for every record, once.

    The features are exactly invariant under cyclic rotation, so unlike the
    learned expert this arm gains nothing from re-deriving them per epoch
    under augmentation -- computing them once is not a shortcut but a
    consequence of the architecture.
    """
    import os
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    from khovanov.lkb import LKBFeatures, default_points
    extractor = LKBFeatures(strands, default_points())
    out = np.zeros((len(records), extractor.n_features), dtype=np.float32)
    for row, record in enumerate(records):
        out[row] = extractor(ast.literal_eval(record['braid_word']))
    if cache_path:
        np.save(cache_path, out)
    return out


class Corpus:
    def __init__(self, records, cells, max_gen, max_len, frame='raw',
                 features=None):
        self.cells = cells
        self.index = {c: k for k, c in enumerate(cells)}
        self.max_gen = max_gen
        self.max_len = max_len
        self.words = [ast.literal_eval(r['braid_word']) for r in records]
        self.records = records

        self.targets = np.zeros((len(records), len(cells)), dtype=np.float32)
        self.dropped = 0
        for row, record in enumerate(records):
            table = frame_table(record, frame)
            for cell, dim in table.items():
                if cell in self.index:
                    self.targets[row, self.index[cell]] = dim
                else:
                    # A test cell the training grid never saw. Counted, not
                    # hidden: it is an error the model cannot even express.
                    self.dropped += 1
        self.frame = frame
        self.features = features
        self.scalars = np.array([frame_scalars(r, frame) for r in records],
                                dtype=np.float32)
        self.n_minus = np.array([r['n_minus'] for r in records],
                                dtype=np.int64)

    def __len__(self):
        return len(self.records)

    def batch(self, idx, rotate=False):
        tokens = np.zeros((len(idx), self.max_len), dtype=np.int64)
        mask = np.zeros((len(idx), self.max_len), dtype=np.float32)
        for k, row in enumerate(idx):
            word = self.words[row]
            if rotate and len(word) > 1:
                cut = random.randrange(len(word))
                word = word[cut:] + word[:cut]
            tokens[k], mask[k] = encode(word, self.max_gen, self.max_len)
        features = (torch.from_numpy(self.features[idx])
                    if self.features is not None else None)
        return (torch.from_numpy(tokens), torch.from_numpy(mask),
                torch.from_numpy(self.scalars[idx]),
                torch.from_numpy(self.targets[idx]),
                torch.from_numpy(self.n_minus[idx]), features)


def to_tables(matrix, cells):
    out = []
    for row in matrix:
        out.append({cells[k]: int(v) for k, v in enumerate(row) if v})
    return out


@torch.no_grad()
def predict(model, corpus, threshold=0.5, batch_size=512):
    """Occupied cells get a rounded magnitude of at least 1; others zero.

    A cell that carries homology carries at least one dimension, so a
    magnitude head that rounds to 0 on a cell the support head selected would
    be self-contradictory. Clamping at 1 removes that inconsistency.
    """
    model.eval()
    chunks = []
    for start in range(0, len(corpus), batch_size):
        idx = list(range(start, min(start + batch_size, len(corpus))))
        tokens, mask, scalars, _target, _nm, features = corpus.batch(idx)
        out = model(tokens, mask, scalars, features=features)
        occupied = torch.sigmoid(out['support_logit']) > threshold
        dims = torch.round(out['magnitude']).clamp(min=1)
        chunks.append((occupied * dims).to(torch.int32).numpy())
    return np.concatenate(chunks, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',
                        default='runs/khovanov_b5_L18_labels.jsonl')
    parser.add_argument('--splits', default=None)
    parser.add_argument('--report', default=None)
    parser.add_argument('--group-key', choices=('jones', 'kh'), default='kh')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--euler-weight', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-rotate', action='store_true')
    parser.add_argument('--frame', choices=('raw', 'normalised'), default='raw',
                        help="'raw' is the frame that is actually a knot "
                             "invariant; 'normalised' is smaller but shifts "
                             "under conjugation and free-pair insertion")
    parser.add_argument('--experts',
                        choices=('both', 'trace', 'sequence', 'lkb'),
                        default='both')
    parser.add_argument('--trace-parameterisation',
                        choices=('orthogonal', 'general'), default='orthogonal',
                        help="'general' overflows for d >= 32; kept only to "
                             "reproduce the invalid runs")
    parser.add_argument('--trace-init-scaling', choices=('fixed', 'sqrt'),
                        default='fixed',
                        help="'sqrt' holds the generator rotation angle "
                             "constant across d instead of letting it grow")
    parser.add_argument('--trace-dim', type=int, default=8,
                        help='matrix size d for the trace expert. Also the '
                             'number of power traces Tr(M^k), k=1..d, since '
                             'Cayley-Hamilton makes later ones dependent -- '
                             'so this is exactly the width of the invariant '
                             'bottleneck being tested.')
    parser.add_argument('--tag', default=None,
                        help='names the report/checkpoint, for ablations')
    args = parser.parse_args()

    stem = args.labels.replace('_labels.jsonl', '')
    splits_path = args.splits or f'{stem}_splits.json'
    suffix = f'_{args.tag}' if args.tag else ''
    report_path = args.report or f'{stem}_phase3{suffix}_seed{args.seed}.json'
    set_seed(args.seed)

    records = [json.loads(line) for line in open(args.labels) if line.strip()]
    assignment = json.load(open(splits_path))['assignment']
    from khovanov.build_splits import group_key
    buckets = defaultdict(list)
    for record in records:
        buckets[assignment[group_key(record, args.group_key)]].append(record)
    train, val, test = buckets['train'], buckets['val'], buckets['test']

    max_gen = max(max(abs(g) for g in ast.literal_eval(r['braid_word']))
                  for r in records)
    max_len = max(len(ast.literal_eval(r['braid_word'])) for r in records)

    # The output grid is fixed from TRAIN only. Cells that only ever occur in
    # val/test are unreachable by construction and are reported, not ignored.
    train_cells = set()
    for record in train:
        train_cells.update(frame_table(record, args.frame))
    cells = sorted(train_cells)
    quantum = sorted({j for _i, j in cells})
    quantum_index = {q: k for k, q in enumerate(quantum)}
    cell_i = [i for i, _j in cells]
    cell_j = [quantum_index[j] for _i, j in cells]

    strands = max_gen + 1
    if args.experts == 'lkb':
        print('precomputing LKB features ... ', end='', flush=True)
        started_lkb = time.time()
        # One array over the whole corpus, then indexed per split -- so the
        # cache is valid for every seed's split rather than one of them.
        all_features = lkb_feature_matrix(
            records, strands, f'{stem}_lkb_all_n{strands}.npy')
        row_of = {id(record): row for row, record in enumerate(records)}
        feature_bank = {
            name: all_features[[row_of[id(r)] for r in rows]]
            for name, rows in (('train', train), ('val', val), ('test', test))
        }
        print(f'{all_features.shape[1]} features '
              f'({time.time() - started_lkb:.0f}s)')
    else:
        feature_bank = {'train': None, 'val': None, 'test': None}

    train_corpus = Corpus(train, cells, max_gen, max_len, args.frame,
                          feature_bank['train'])
    val_corpus = Corpus(val, cells, max_gen, max_len, args.frame,
                        feature_bank['val'])
    test_corpus = Corpus(test, cells, max_gen, max_len, args.frame,
                         feature_bank['test'])
    print(f'train {len(train)}  val {len(val)}  test {len(test)}')
    print(f'output cells {len(cells)}  (test cells outside grid: '
          f'{test_corpus.dropped})')

    occupancy = (train_corpus.targets > 0).mean()
    pos_weight = torch.tensor(float((1 - occupancy) / occupancy))
    print(f'cell occupancy {occupancy:.3%}  ->  support pos_weight '
          f'{pos_weight.item():.1f}')

    model = GatedKhovanovNet(
        2 * max_gen, out_cells=len(cells), experts=args.experts,
        dim=args.trace_dim, parameterisation=args.trace_parameterisation,
        init_scaling=args.trace_init_scaling,
        n_lkb_features=(feature_bank['train'].shape[1]
                        if feature_bank['train'] is not None else 60))
    params = sum(p.numel() for p in model.parameters())
    print(f'parameters {params:,}')
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr,
        total_steps=args.epochs * max(1, len(train_corpus) // args.batch_size))

    def score(corpus, threshold=0.5):
        matrix = predict(model, corpus, threshold)
        predicted = to_tables(matrix, cells)
        truths = [frame_table(r, args.frame) for r in corpus.records]
        train_keys = {table_key(frame_table(r, args.frame)) for r in train}
        seen = [table_key(t) in train_keys for t in truths]
        return evaluate(predicted, truths, seen)

    best = None
    best_state = None
    history = []
    started = time.time()
    order = list(range(len(train_corpus)))

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(order)
        total = 0.0
        steps = 0
        for start in range(0, len(order) - args.batch_size + 1,
                           args.batch_size):
            idx = order[start:start + args.batch_size]
            tokens, mask, scalars, target, n_minus, features = \
                train_corpus.batch(idx, rotate=not args.no_rotate)
            out = model(tokens, mask, scalars, features=features)
            occupied = (target > 0).float()

            def head_loss(support_logit, magnitude):
                # Class-balanced support, plus magnitude on occupied cells
                # only -- training the magnitude on empty cells just teaches
                # it to output zero, which is what collapsed the first
                # single-head version.
                support = torch.nn.functional.binary_cross_entropy_with_logits(
                    support_logit, occupied, pos_weight=pos_weight)
                count = (torch.nn.functional.smooth_l1_loss(
                    magnitude, target, reduction='none') * occupied).sum()
                return support + count / occupied.sum().clamp(min=1)

            loss = head_loss(out['support_logit'], out['magnitude'])
            if args.experts == 'both':
                # keep both experts honest on their own, not just via the gate
                loss = loss + 0.3 * (head_loss(*out['trace'])
                                     + head_loss(*out['sequence']))
            if args.euler_weight:
                loss = loss + args.euler_weight * euler_consistency_loss(
                    out['expected'], target, cell_i, cell_j,
                    None if args.frame == 'raw' else n_minus, len(quantum))
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            total += loss.item()
            steps += 1

        val_scores = score(val_corpus)
        history.append({'epoch': epoch, 'loss': round(total / steps, 4),
                        **{k: val_scores[k] for k in
                           ('support_f1', 'rank_fold_error',
                            'exact_match_unseen')}})
        marker = ''
        if best is None or val_scores['support_f1'] > best['support_f1']:
            best = val_scores
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            marker = ' *'
        print(f'epoch {epoch:3d}  loss {total / steps:7.4f}  '
              f'val F1 {val_scores["support_f1"]:.4f}  '
              f'fold {val_scores["rank_fold_error"]:.3f}  '
              f'exact {val_scores["exact_match_unseen"]}{marker}', flush=True)

    model.load_state_dict(best_state)
    # Save the selected weights. Without this any post-hoc analysis -- error
    # breakdowns, threshold sweeps, ablations -- costs a full retrain.
    checkpoint_path = f'{stem}_phase3{suffix}_seed{args.seed}.pt'
    torch.save({'state_dict': best_state, 'cells': cells,
                'max_gen': max_gen, 'max_len': max_len,
                'n_generators': 2 * max_gen}, checkpoint_path)

    grid = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    sweep = {t: score(val_corpus, t) for t in grid}
    thresholds = {t: s['support_f1'] for t, s in sweep.items()}
    thickness_sweep = {t: {'support_f1': s['support_f1'],
                           'thickness_accuracy': s['thickness_accuracy'],
                           'thick_precision': s['thick_precision'],
                           'thick_recall': s['thick_recall']}
                       for t, s in sweep.items()}
    best_threshold = max(thresholds, key=thresholds.get)
    print(f'threshold tuned on val: {best_threshold} '
          f'(val F1 {thresholds[best_threshold]:.4f})')
    test_scores = score(test_corpus, best_threshold)
    elapsed = time.time() - started

    baselines = {}
    try:
        baselines = json.load(open(f'{stem}_baselines.json'))
    except FileNotFoundError:
        pass

    report = {
        'seed': args.seed,
        'epochs': args.epochs,
        'parameters': params,
        'output_cells': len(cells),
        'test_cells_outside_grid': test_corpus.dropped,
        'experts': args.experts,
        'trace_dim': args.trace_dim,
        'trace_parameterisation': args.trace_parameterisation,
        'frame': args.frame,
        'trace_init_scaling': args.trace_init_scaling,
        'tag': args.tag,
        'euler_weight': args.euler_weight,
        'cyclic_rotation': not args.no_rotate,
        'val_best': best,
        'checkpoint': checkpoint_path,
        'decision_threshold': best_threshold,
        'threshold_search_val_f1': thresholds,
        'threshold_sweep_val': thickness_sweep,
        'test': test_scores,
        'history': history,
        'baseline_targets': {
            'support_f1_to_beat': 0.3943,
            'rank_fold_error_to_beat': 2.90,
        },
        'baselines': baselines.get('results', {}),
        'elapsed_seconds': round(elapsed, 1),
    }
    with open(report_path, 'w') as handle:
        json.dump(report, handle, indent=2)

    print()
    print('TEST')
    for key in ('support_f1', 'rank_mae', 'log_rank_mae', 'rank_fold_error',
                'exact_match_unseen', 'thickness_accuracy', 'thick_precision',
                'thick_recall', 'thick_base_rate'):
        print(f'  {key:22s} {test_scores[key]}')
    print(f'\nbaseline bar: support_f1 > 0.3943, fold < 2.90')
    print(f'report: {report_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
