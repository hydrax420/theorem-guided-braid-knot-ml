#!/usr/bin/env python3
"""
khovanov/invariants.py -- quantities derived from a Khovanov table.

These are the decategorification side of the project: the graded Euler
characteristic of Kh is the unnormalised Jones polynomial, so every Khovanov
table carries a Jones polynomial inside it, exactly and for free.

That fact does double duty in this project:

* as a **check** -- the division by (q + q^-1) must be exact, and almost any
  error in the cube, the gradings, or the differential destroys it;
* as a **knot-type key** -- for the small knots in the exhaustive B_4 census
  (at most 7 crossings) the Jones polynomial separates knot types, so it
  groups braid words by the knot they close to;
* and, in Phase 3, as a **self-certifying constraint** on predictions: a
  predicted table whose Euler characteristic is not (q + q^-1) times a
  Laurent polynomial is provably wrong, with no ground truth consulted.
"""

from __future__ import annotations

from collections import defaultdict


class NotDivisible(Exception):
    """The graded Euler characteristic is not (q + q^-1) times anything."""


def mirror(word):
    """Mirror image of the closure: invert every generator."""
    return [-g for g in word]


def reduced_jones_from_euler(euler):
    """Divide the graded Euler characteristic by (q + q^-1).

    Returns {exponent: coeff} for V(q^2). Raises ``NotDivisible`` if the
    division leaves a remainder.
    """
    if not euler:
        return {}
    poly = dict(euler)
    quotient = {}
    # Long division by q + q^-1, top term first. Each step kills the current
    # top term and creates one two degrees lower, so the span bounds the
    # iteration count; exceeding it means there is a remainder.
    steps = max(euler) - min(euler) + 3
    for _ in range(steps):
        if not poly:
            break
        top = max(poly)
        coeff = poly[top]
        deg = top - 1                      # q^deg * q = q^top
        quotient[deg] = quotient.get(deg, 0) + coeff
        for shift in (1, -1):
            key = deg + shift
            poly[key] = poly.get(key, 0) - coeff
            if poly[key] == 0:
                del poly[key]
    if poly:
        raise NotDivisible(f'remainder {dict(sorted(poly.items()))}')

    # Verify by multiplying back -- cheap, and turns a subtle division bug
    # into a loud failure.
    check = defaultdict(int)
    for deg, coeff in quotient.items():
        check[deg + 1] += coeff
        check[deg - 1] += coeff
    check = {k: v for k, v in check.items() if v}
    if check != dict(euler):
        raise NotDivisible(f'product mismatch: {check} != {dict(euler)}')
    return {k: v for k, v in quotient.items() if v}


def evaluate_at_i(poly):
    """Evaluate a Laurent polynomial at q = i, exactly, as a Gaussian integer.

    Returns (real, imag). |value| is the knot determinant when ``poly`` is the
    reduced Jones polynomial V(q^2) written in q.
    """
    powers = [(1, 0), (0, 1), (-1, 0), (0, -1)]   # i^0, i^1, i^2, i^3
    re = im = 0
    for exp, coeff in poly.items():
        pr, pi = powers[exp % 4]
        re += coeff * pr
        im += coeff * pi
    return re, im


def jones_key(euler):
    """A canonical, hashable string for the reduced Jones polynomial.

    Used to group braid words by the knot they close to. This is a valid
    knot-type key only where the Jones polynomial separates the knots in
    play; for the exhaustive B_4, L <= 7 census every closure has at most 7
    crossings, which is well inside the range where it does. Anywhere else,
    verify before relying on it.
    """
    reduced = reduced_jones_from_euler(euler)
    return ';'.join(f'{deg}:{coeff}'
                    for deg, coeff in sorted(reduced.items()))


def determinant_from_euler(euler):
    """|V(-1)| from the graded Euler characteristic.

    Raises ``NotDivisible`` if the Euler characteristic is malformed, and
    ValueError if the value at q = i is not real -- which happens for
    multi-component links and means the caller passed something that is not
    a knot.
    """
    re, im = evaluate_at_i(reduced_jones_from_euler(euler))
    if im != 0:
        raise ValueError(f'V(-1) is not real ({re}+{im}i): not a knot?')
    return abs(re)
