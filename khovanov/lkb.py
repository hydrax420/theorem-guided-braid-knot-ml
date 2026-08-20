#!/usr/bin/env python3
"""
khovanov/lkb.py -- the Lawrence-Krammer-Bigelow representation of B_n.

The learned trace expert *approximates* a braid group representation: its
generator matrices are trained, so the Artin relations hold only as well as
optimisation makes them hold. This module supplies the exact alternative. LKB
is a genuine representation of $B_n$ of dimension $n(n-1)/2$, so

    sigma_i sigma_{i+1} sigma_i = sigma_{i+1} sigma_i sigma_{i+1},
    sigma_i sigma_j = sigma_j sigma_i    for |i - j| >= 2,
    sigma_i sigma_i^{-1} = 1

hold *architecturally*, to floating-point precision, for any valid $(q,t)$.
A readout built from its power traces is therefore invariant under every
braid-preserving rewriting of a word -- Artin relations, far commutation,
free cancellation, cyclic rotation and conjugation alike -- which the learned
expert achieves only for the conjugation-type moves.

Action on the basis $v_{j,k}$, $1 \\le j < k \\le n$ (Krammer; see the
Lawrence-Krammer representation):

    i not in {j-1, j, k-1, k}   v_{j,k}
    i = j-1                     q v_{i,k} + (q^2 - q) v_{i,j} + (1-q) v_{j,k}
    i = j != k-1                v_{j+1,k}
    i = k-1 != j                q v_{j,i} + (1-q) v_{j,k} - (q^2 - q) t v_{i,k}
    i = k                       v_{j,k+1}
    i = j = k-1                 -t q^2 v_{j,k}

These are transcribed from a reference rather than recalled, and
``check_braid_relations`` verifies them numerically -- a wrong coefficient
would give a non-representation that silently invalidates the whole
experiment, so the relations are tested, never assumed.
"""

from __future__ import annotations

import itertools

import numpy as np


def basis(n):
    """Ordered basis [(j, k)] with 1 <= j < k <= n."""
    return [(j, k) for j, k in itertools.combinations(range(1, n + 1), 2)]


def generator_matrix(n, i, q, t):
    """Matrix of sigma_i acting on the LKB basis, as a dense array.

    Column ``c`` holds the image of the ``c``-th basis vector.
    """
    order = basis(n)
    index = {cell: c for c, cell in enumerate(order)}
    dim = len(order)
    matrix = np.zeros((dim, dim), dtype=np.complex128)

    for column, (j, k) in enumerate(order):
        def put(a, b, coefficient):
            matrix[index[(a, b)], column] += coefficient

        if i not in (j - 1, j, k - 1, k):
            put(j, k, 1.0)
        elif i == j - 1:
            put(i, k, q)
            put(i, j, q * q - q)
            put(j, k, 1.0 - q)
        elif i == j and i != k - 1:
            put(j + 1, k, 1.0)
        elif i == k - 1 and i != j:
            put(j, i, q)
            put(j, k, 1.0 - q)
            put(i, k, -(q * q - q) * t)
        elif i == k:
            put(j, k + 1, 1.0)
        elif i == j and i == k - 1:
            put(j, k, -t * q * q)
        else:                                    # pragma: no cover
            raise AssertionError(f'unhandled case: i={i}, (j,k)=({j},{k})')
    return matrix


def generators(n, q, t):
    """[sigma_1, ..., sigma_{n-1}] and their inverses, as dense arrays."""
    positive = [generator_matrix(n, i, q, t) for i in range(1, n)]
    negative = [np.linalg.inv(m) for m in positive]
    return positive, negative


def check_braid_relations(n, q, t, tolerance=1e-8):
    """Verify the Artin relations, far commutation, and invertibility.

    Returns {name: worst residual}. Every entry must be below ``tolerance``
    or the matrices are not a representation of B_n.
    """
    positive, negative = generators(n, q, t)
    dim = positive[0].shape[0]
    identity = np.eye(dim)
    residuals = {}

    worst = 0.0
    for i in range(n - 2):                       # sigma_i sigma_{i+1} sigma_i
        left = positive[i] @ positive[i + 1] @ positive[i]
        right = positive[i + 1] @ positive[i] @ positive[i + 1]
        worst = max(worst, np.abs(left - right).max())
    residuals['artin'] = float(worst)

    worst = 0.0
    for i in range(n - 1):
        for j in range(n - 1):
            if abs(i - j) >= 2:
                worst = max(worst, np.abs(
                    positive[i] @ positive[j]
                    - positive[j] @ positive[i]).max())
    residuals['far_commutation'] = float(worst)

    worst = 0.0
    for i in range(n - 1):
        worst = max(worst, np.abs(positive[i] @ negative[i] - identity).max())
    residuals['inverse'] = float(worst)

    return residuals


def word_matrix(word, n, positive, negative):
    """Ordered product of generator matrices for a signed braid word."""
    product = np.eye(positive[0].shape[0], dtype=np.complex128)
    for letter in word:
        bank = positive if letter > 0 else negative
        product = product @ bank[abs(letter) - 1]
    return product


def power_traces(matrix, count):
    """[Tr(M), Tr(M^2), ..., Tr(M^count)].

    Cayley-Hamilton makes traces beyond the matrix dimension dependent on the
    earlier ones, so ``count`` should not exceed it: extra powers add no
    information and only cost magnitude. More invariants come from evaluating
    at additional (q, t), which is why the feature builder sweeps points
    rather than powers.
    """
    traces = []
    power = matrix
    for _ in range(count):
        traces.append(np.trace(power))
        power = power @ matrix
    return traces


class LKBFeatures:
    """Fixed invariant features for braid words in B_n.

    Concatenates ``dim`` power traces from each (q, t) point, split into real
    and imaginary parts. For B_5 that is 10 traces per point.
    """

    def __init__(self, n, points, normalise=True):
        self.n = n
        self.points = list(points)
        self.dim = n * (n - 1) // 2
        self.normalise = normalise
        self.banks = [generators(n, q, t) for q, t in self.points]

    @property
    def n_features(self):
        return 2 * self.dim * len(self.points)

    def __call__(self, word):
        out = []
        for positive, negative in self.banks:
            matrix = word_matrix(word, self.n, positive, negative)
            if self.normalise:
                # Divide by the spectral radius. It is conjugation invariant,
                # so the rescaling preserves exact invariance, and it bounds
                # every eigenvalue by 1 so that |Tr(M^k)| <= dim at all powers.
                #
                # |det|^(1/dim) does NOT suffice, and unit-modulus (q,t) does
                # not either: LKB is not unitary there, so eigenvalues still
                # spread and an 18-letter product reaches ||M|| ~ 1e21 with
                # traces to match. This is the same failure that produced NaN
                # in the learned expert, arriving by a different route.
                radius = np.abs(np.linalg.eigvals(matrix)).max()
                if radius > 0:
                    matrix = matrix / radius
            traces = power_traces(matrix, self.dim)
            for value in traces:
                out.append(value.real)
                out.append(value.imag)
        return np.array(out, dtype=np.float64)


def default_points():
    """Three generic (q, t) on the unit circle.

    The angles are irrational multiples of pi, so the points are generic
    rather than roots of unity, where the representation degenerates.

    Unit modulus does NOT by itself keep the traces finite: LKB is not
    unitary at these points, eigenvalues still spread, and an 18-letter
    product reaches a norm of order 1e21. Boundedness comes from the
    spectral-radius normalisation in ``LKBFeatures``, not from the choice of
    points.
    """
    return [
        (np.exp(1j * 0.7), np.exp(1j * 1.3)),
        (np.exp(1j * 1.9), np.exp(1j * 0.4)),
        (np.exp(1j * 2.6), np.exp(1j * 2.2)),
    ]


if __name__ == '__main__':
    for n in (3, 4, 5, 6):
        for q, t in default_points():
            residuals = check_braid_relations(n, q, t)
            worst = max(residuals.values())
            status = 'PASS' if worst < 1e-8 else 'FAIL'
            print(f'B_{n}  q={q:.3f} t={t:.3f}  dim={n*(n-1)//2:2d}  '
                  f'{status}  artin {residuals["artin"]:.2e}  '
                  f'far {residuals["far_commutation"]:.2e}  '
                  f'inv {residuals["inverse"]:.2e}')
