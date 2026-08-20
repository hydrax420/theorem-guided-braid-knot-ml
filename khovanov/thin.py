#!/usr/bin/env python3
"""
khovanov/thin.py -- reconstruct a thin knot's Khovanov homology exactly.

For a thin knot, rational Khovanov homology is determined by the Jones
polynomial and the signature (Lee). Both are classically computable, so for
the thin majority of a corpus there is nothing to learn: the table can be
*constructed*. This module does that, and the learned model is then needed
only for the thick remainder.

The structure used is Lee's: over Q a knot's homology is one exceptional pair
in homological degree 0, at quantum degrees s-1 and s+1, plus knight-move
pairs joining (i, j) to (i+1, j+4). Thinness confines everything to the two
diagonals j - 2i in {s-1, s+1}, and the knight move carries the lower
diagonal to the upper one.

Writing A_m for the rank at homological degree m on the lower diagonal and
B_m for the upper, and k_m for the number of knight pairs whose lower cell
sits at degree m:

    A_m = k_m + [m = 0],        B_m = k_{m-1} + [m = 0]

so the graded Euler characteristic at j = (s-1) + 2m is

    E(j) = (-1)^m (k_m - k_{m-2} + [m = 0] - [m = 1]),

which inverts to a two-step recursion for k. Everything else follows.

The sign convention relating s to the signature is *fitted to the data* by
``calibrate``, not assumed -- conventions differ between sources and a wrong
sign would silently produce mirrored tables.
"""

from __future__ import annotations

import numpy as np


def signature(word):
    """Knot signature from the Seifert matrix: sign sum of V + V^T."""
    import snappy  # noqa: F401  (spherogram needs it importable)
    from spherogram import Link
    matrix = np.array(Link(braid_closure=list(word)).seifert_matrix(),
                      dtype=float)
    if matrix.size == 0:
        return 0
    symmetric = matrix + matrix.T
    return int(np.sum(np.sign(np.linalg.eigvalsh(symmetric))))


def thin_table(euler, s):
    """Build the thin Kh table from a graded Euler characteristic and s.

    ``euler`` is {quantum degree: coefficient}. Returns {(i, j): dim}, or
    None if the reconstruction is inconsistent -- a negative rank means the
    inputs do not describe a thin knot, which is a useful signal rather than
    something to clamp away.
    """
    if not euler:
        return None
    lower = s - 1
    degrees = list(euler)
    # The recursion must run over NEGATIVE homological degrees too. Starting
    # it at m = 0 silently discards everything below, which drops the whole
    # table for mirror-image knots: the left trefoil and the figure-eight
    # live entirely in negative degrees and reconstructed as two cells and
    # zero cells respectively.
    m_lo = (min(degrees) - lower) // 2 - 2
    m_hi = (max(degrees) - lower) // 2 + 2

    k = {}
    for m in range(m_lo, m_hi + 1):
        j = lower + 2 * m
        sign = 1 if m % 2 == 0 else -1
        value = (sign * euler.get(j, 0) + k.get(m - 2, 0)
                 - (1 if m == 0 else 0) + (1 if m == 1 else 0))
        if value < 0:
            return None
        k[m] = value

    table = {}
    for m, count in k.items():
        a = count + (1 if m == 0 else 0)          # lower diagonal
        if a:
            table[(m, lower + 2 * m)] = a
        b = k.get(m - 1, 0) + (1 if m == 0 else 0)   # upper diagonal
        if b:
            table[(m, lower + 2 + 2 * m)] = b
    return table or None


def calibrate(records, euler_of, candidates=((-1, 0), (1, 0), (-1, 1),
                                             (1, -1), (-1, -1), (1, 1))):
    """Find the (sign, offset) mapping signature to s that fits the data.

    Sources differ on the sign of the signature and on whether s = -sigma or
    sigma; rather than pick one and hope, every candidate is scored against
    ground truth and the best is returned with its accuracy.
    """
    best = None
    for sign, offset in candidates:
        hits = 0
        total = 0
        for record, sigma, truth in records:
            euler = euler_of(record)
            s = sign * sigma + offset
            built = thin_table(euler, s)
            total += 1
            if built == truth:
                hits += 1
        score = hits / total if total else 0.0
        if best is None or score > best[2]:
            best = (sign, offset, score)
    return best
