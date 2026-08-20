"""
core/permutation.py — Braid → permutation utilities for closure analysis.

A braid word on n strands induces a permutation in S_n: each generator σ_i
(and its inverse σ_i^{-1}) acts as the transposition swapping strands i and
i+1. The closure of the braid as a knot/link has

    number of components = number of cycles of that permutation.

In particular, the closure is a knot (single component) iff the permutation
is a single n-cycle.

Used by Data/filter_to_knots.py to filter random braids to those whose
closure is a knot. Pure stdlib — no sympy dependency.
"""

from __future__ import annotations

from typing import Iterable, Sequence


def braid_to_permutation(word: Iterable[int], n: int) -> tuple:
    """
    Compute the strand permutation induced by a braid word in B_n.

    σ_i and σ_i^{-1} both induce the transposition (i, i+1) on strands —
    the inverse only flips the crossing's sign, not the strand
    connectivity.

    Args:
        word: signed-integer braid word. +i means σ_i, -i means σ_i^{-1};
              i ranges over [1, n-1]. Zero entries are treated as padding
              and ignored.
        n:    braid index (number of strands), n >= 2.

    Returns:
        Tuple `perm` of length n with `perm[k]` = the strand id that ends
        up at position k after the braid is applied. `perm` and its
        inverse share cycle structure, so either convention works for
        counting components.

    Raises:
        ValueError: if n < 2 or any |g| is outside [1, n-1].
    """
    if n < 2:
        raise ValueError(f"braid index n must be >= 2, got {n}")
    perm = list(range(n))
    for g in word:
        if g == 0:
            continue
        idx = abs(int(g)) - 1
        if idx < 0 or idx + 1 >= n:
            raise ValueError(
                f"generator {g} out of range for B_{n} "
                f"(allowed: ±1..±{n-1})"
            )
        perm[idx], perm[idx + 1] = perm[idx + 1], perm[idx]
    return tuple(perm)


def count_cycles(perm: Sequence[int]) -> int:
    """Count the cycles of a permutation given as p with p[i] = image of i."""
    perm = tuple(perm)
    n = len(perm)
    seen = [False] * n
    cycles = 0
    for start in range(n):
        if seen[start]:
            continue
        cycles += 1
        i = start
        while not seen[i]:
            seen[i] = True
            i = perm[i]
    return cycles


def num_components(word: Iterable[int], n: int) -> int:
    """
    Component count of the closure of a braid word in B_n.

    Returns 1 iff the closure is a knot.
    """
    return count_cycles(braid_to_permutation(word, n))
