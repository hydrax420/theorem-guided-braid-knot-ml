#!/usr/bin/env python3
"""
khovanov/metrics.py -- how a predicted Khovanov table is scored.

Splits are keyed by the Kh table itself, so every test group's table is
unseen during training and a single exact-match number would read as ~0 and
tell you nothing. The metric set therefore separates two different abilities:

* **recall** -- reproducing a table the model saw in training;
* **extrapolation** -- producing a table it never saw.

``exact_match`` is reported for each of those populations separately, never
pooled. Alongside it sit metrics that degrade gracefully rather than
collapsing: agreement on the *support* of the table, error in total rank, and
thickness classification.

**Caveat on the seen/unseen split.** When groups are keyed by the Kh table
itself -- the setting that is safe against leakage -- the "seen" population
is empty *by construction*, so ``exact_match_seen`` is always None and the
decomposition carries no information. It only becomes meaningful under a
coarser group key. Under Kh keying, ``exact_match_unseen`` is simply the
exact-match rate, and reaching anything above zero on it means genuine
extrapolation to homology the model never saw.

Everything is computed in the writhe-normalised frame
``i' = i + n_-``, ``j' = j - n_+ + 2 n_-``, which is a per-row bijection, so
scores are identical to the raw frame while the grid stays small.
"""

from __future__ import annotations

import math


def to_normalised(kh, n_plus, n_minus):
    """{(i', j'): dim} in the writhe-independent frame."""
    return {(i + n_minus, j - n_plus + 2 * n_minus): d for i, j, d in kh}


def from_normalised(table, n_plus, n_minus):
    """Back to the raw (i, j) frame."""
    return {(i - n_minus, j + n_plus - 2 * n_minus): d
            for (i, j), d in table.items()}


def to_raw(kh):
    """{(i, j): dim} in the raw bigraded frame.

    The raw frame is the one that is actually a knot invariant, so two braid
    words with the same closure have identical raw tables. The normalised
    frame is smaller but shifts by (1,1) whenever n_+ and n_- both increase --
    which is exactly what conjugation and free-pair insertion do. A model with
    exactly invariant features therefore cannot be correct on both members of
    such a pair while predicting in the normalised frame, so invariance
    experiments must use this one.
    """
    return {(i, j): d for i, j, d in kh}


def table_key(table):
    """Hashable canonical form, for seen/unseen bookkeeping."""
    return tuple(sorted((i, j, d) for (i, j), d in table.items() if d))


def total_rank(table):
    return sum(table.values())


def width(table):
    """Number of distinct diagonals j - 2i carrying nonzero homology."""
    return len({j - 2 * i for (i, j), d in table.items() if d})


def support_f1(pred, true):
    """F1 between predicted and true sets of nonzero cells."""
    p = {cell for cell, d in pred.items() if d}
    t = {cell for cell, d in true.items() if d}
    if not p and not t:
        return 1.0
    overlap = len(p & t)
    if not overlap:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(t)
    return 2 * precision * recall / (precision + recall)


def log_rank_error(pred_rank, true_rank):
    """|log(1 + predicted) - log(1 + true)|.

    Total rank is heavy-tailed on this corpus -- median 8, mean 21, max 1586 --
    so absolute rank error is dominated by a handful of enormous knots and a
    model can be badly wrong on typical inputs while looking respectable.
    Working in logs makes the error multiplicative: being out by 4 on a
    rank-8 knot counts the same as being out by 400 on a rank-800 one, which
    is the comparison that actually reflects understanding.

    log1p rather than log because a degenerate prediction can be rank 0.
    """
    return abs(math.log1p(pred_rank) - math.log1p(true_rank))


def cell_l1(pred, true):
    """Sum of |predicted - true| over the union of cells."""
    cells = set(pred) | set(true)
    return sum(abs(pred.get(c, 0) - true.get(c, 0)) for c in cells)


def evaluate(predictions, truths, seen_flags):
    """Score a batch.

    ``seen_flags[k]`` says whether truth k's table also occurs in training.
    Exact match is reported per population and never pooled into one figure.
    """
    n = len(truths)
    if n == 0:
        return {}

    exact = [table_key(p) == table_key(t) for p, t in zip(predictions, truths)]
    seen_idx = [k for k in range(n) if seen_flags[k]]
    unseen_idx = [k for k in range(n) if not seen_flags[k]]

    def share(idx):
        return round(sum(exact[k] for k in idx) / len(idx), 4) if idx else None

    f1 = [support_f1(p, t) for p, t in zip(predictions, truths)]
    rank_err = [abs(total_rank(p) - total_rank(t))
                for p, t in zip(predictions, truths)]
    true_ranks = [total_rank(t) for t in truths]
    log_err = [log_rank_error(total_rank(p), total_rank(t))
               for p, t in zip(predictions, truths)]
    log_mae = sum(log_err) / n
    log_rmse = math.sqrt(sum(e * e for e in log_err) / n)
    l1 = [cell_l1(p, t) for p, t in zip(predictions, truths)]

    thick_true = [width(t) > 2 for t in truths]
    thick_pred = [width(p) > 2 for p in predictions]
    tp = sum(1 for a, b in zip(thick_pred, thick_true) if a and b)
    fp = sum(1 for a, b in zip(thick_pred, thick_true) if a and not b)
    fn = sum(1 for a, b in zip(thick_pred, thick_true) if not a and b)

    return {
        'n': n,
        'n_seen_table': len(seen_idx),
        'n_unseen_table': len(unseen_idx),
        'exact_match_seen': share(seen_idx),
        'exact_match_unseen': share(unseen_idx),
        'support_f1': round(sum(f1) / n, 4),
        'rank_mae': round(sum(rank_err) / n, 3),
        'rank_median_ae': round(sorted(rank_err)[n // 2], 3),
        'rank_mae_over_mean_rank': round(
            (sum(rank_err) / n) / (sum(true_ranks) / n), 4),
        'log_rank_mae': round(log_mae, 4),
        'log_rank_rmse': round(log_rmse, 4),
        # exp of the mean log error: the typical *multiplicative* miss.
        # 1.0 is perfect; 2.0 means a typical prediction is out by a factor
        # of two, in either direction, regardless of the knot's size.
        'rank_fold_error': round(math.exp(log_mae), 3),
        'cell_l1_mean': round(sum(l1) / n, 3),
        'thickness_accuracy': round(
            sum(1 for a, b in zip(thick_pred, thick_true) if a == b) / n, 4),
        'thick_precision': round(tp / (tp + fp), 4) if tp + fp else None,
        'thick_recall': round(tp / (tp + fn), 4) if tp + fn else None,
        'thick_base_rate': round(sum(thick_true) / n, 4),
    }
