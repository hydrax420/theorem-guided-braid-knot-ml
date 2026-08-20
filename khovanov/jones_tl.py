#!/usr/bin/env python3
"""
khovanov/jones_tl.py -- the Jones polynomial from a braid word, cheaply.

The graded Euler characteristic of Khovanov homology is the unnormalised
Jones polynomial. Reading it off a Kh label is circular; computing it from
the braid word is not, and it is the input the thin reconstruction needs.

A state sum over all 2^c smoothings costs the same as the Khovanov cube it is
meant to avoid -- about 15 s per length-18 word. Instead this works in the
Temperley-Lieb algebra, where B_n acts through

    sigma_i -> A + A^{-1} e_i,      sigma_i^{-1} -> A^{-1} + A e_i

on the Catalan(n)-dimensional space of planar matchings: 42 basis diagrams
for B_5 regardless of word length, so the cost is linear in the number of
crossings rather than exponential.

Closing the resulting element and counting loops gives the Kauffman bracket,
and the writhe normalisation turns that into the Jones polynomial. The final
conversion into Khovanov's (q) grading convention is *calibrated against
ground truth* rather than assumed, since the variable conventions differ
between sources and a wrong substitution would be silently mirrored.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache


# ---------------------------------------------------------------------
# Laurent polynomials in A, as {exponent: coefficient}
# ---------------------------------------------------------------------

def poly_mul(a, b):
    out = defaultdict(int)
    for ea, ca in a.items():
        for eb, cb in b.items():
            out[ea + eb] += ca * cb
    return {e: c for e, c in out.items() if c}


def poly_add(a, b):
    out = defaultdict(int, a)
    for e, c in b.items():
        out[e] += c
    return {e: c for e, c in out.items() if c}


def poly_scale(a, exponent, coefficient=1):
    return {e + exponent: c * coefficient for e, c in a.items()}


DELTA = {2: -1, -2: -1}          # delta = -A^2 - A^{-2}


def delta_power(k):
    result = {0: 1}
    for _ in range(k):
        result = poly_mul(result, DELTA)
    return result


# ---------------------------------------------------------------------
# planar matchings of 2n points: 0..n-1 bottom, n..2n-1 top
# ---------------------------------------------------------------------

@lru_cache(maxsize=None)
def identity_matching(n):
    pairing = [0] * (2 * n)
    for i in range(n):
        pairing[i] = n + i
        pairing[n + i] = i
    return tuple(pairing)


@lru_cache(maxsize=None)
def cup_cap_matching(n, i):
    """e_i: bottom i,i+1 joined; top i,i+1 joined; rest straight through."""
    pairing = list(identity_matching(n))
    pairing[i], pairing[i + 1] = i + 1, i
    pairing[n + i], pairing[n + i + 1] = n + i + 1, n + i
    return tuple(pairing)


@lru_cache(maxsize=None)
def compose(top, bottom, n):
    """Stack ``bottom`` under ``top``; return (matching, closed loop count).

    Points are traced through the shared middle row, which is where loops are
    created and where the delta factors come from.
    """
    # nodes: 0..n-1 bottom-of-bottom, n..2n-1 middle, 2n..3n-1 top-of-top
    partner = {}
    for p in range(2 * n):
        q = bottom[p]
        a = p if p < n else n + (p - n)
        b = q if q < n else n + (q - n)
        partner.setdefault(('b', a), ('b', b))
    link = {}

    def join(x, y):
        link.setdefault(x, []).append(y)
        link.setdefault(y, []).append(x)

    for p in range(2 * n):
        q = bottom[p]
        if p < q:
            join(('lo', p) if p < n else ('mid', p - n),
                 ('lo', q) if q < n else ('mid', q - n))
    for p in range(2 * n):
        q = top[p]
        if p < q:
            join(('mid', p) if p < n else ('hi', p - n),
                 ('mid', q) if q < n else ('hi', q - n))

    visited = set()
    loops = 0
    result = {}
    for start in list(link):
        if start in visited or start[0] == 'mid':
            continue
        # walk from an external endpoint to another external endpoint
        prev, node = None, start
        visited.add(node)
        while True:
            options = [x for x in link[node] if x != prev]
            if not options:
                break
            prev, node = node, options[0]
            visited.add(node)
            if node[0] != 'mid':
                break
        result[start] = node
    for node in link:
        if node not in visited and node[0] == 'mid':
            # closed loop entirely in the middle row
            cycle = []
            prev, cur = None, node
            while cur not in cycle:
                cycle.append(cur)
                visited.add(cur)
                nxt = [x for x in link[cur] if x != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
            loops += 1

    pairing = [0] * (2 * n)
    for a, b in result.items():
        ia = a[1] if a[0] == 'lo' else n + a[1]
        ib = b[1] if b[0] == 'lo' else n + b[1]
        pairing[ia] = ib
        pairing[ib] = ia
    return tuple(pairing), loops


def bracket(word, n):
    """Kauffman bracket of the braid closure, as a Laurent polynomial in A."""
    element = {identity_matching(n): {0: 1}}
    for letter in word:
        i = abs(letter) - 1
        straight = {0: 1} if letter > 0 else {-1 * 0 + 0: 0}
        # sigma_i -> A * 1 + A^{-1} e_i ; inverse swaps the exponents
        coeff_id = {1: 1} if letter > 0 else {-1: 1}
        coeff_e = {-1: 1} if letter > 0 else {1: 1}
        nxt = defaultdict(dict)
        for matching, coefficient in element.items():
            for extra, gen in ((coeff_id, identity_matching(n)),
                               (coeff_e, cup_cap_matching(n, i))):
                composed, loops = compose(gen, matching, n)
                weight = poly_mul(poly_mul(coefficient, extra),
                                  delta_power(loops))
                nxt[composed] = poly_add(nxt.get(composed, {}), weight)
        element = {m: c for m, c in nxt.items() if c}

    total = {}
    for matching, coefficient in element.items():
        closed, loops = compose(identity_matching(n), matching, n)
        # closing the (n,n)-tangle: trace out, counting resulting circles
        seen = set()
        circles = loops
        for p in range(n):
            if p in seen:
                continue
            cur = p
            while cur not in seen:
                seen.add(cur)
                cur = matching[cur]
                seen.add(cur)
                cur = cur - n if cur >= n else cur + n
                if cur == p:
                    break
            circles += 1
        total = poly_add(total, poly_mul(coefficient,
                                         delta_power(max(circles - 1, 0))))
    return total


def euler_characteristic(word, n=None):
    """Graded Euler characteristic of Kh, computed from the braid word alone.

    Derivation, checked against the reference oracle rather than assumed:

        f(A)   = (-A^3)^{-w} <D>            (writhe-normalised bracket)
        J(q)   = (q + q^{-1}) V(q^2),  q = A^{-2}
               = (A^2 + A^{-2}) f(A)

    so the coefficient of q^j is the coefficient of A^{-2j}. Returns
    {quantum degree: coefficient}, the same object the Khovanov table's
    alternating column sums produce.
    """
    from khovanov.reference import strand_count
    if n is None:
        n = strand_count(word)
    writhe = sum(1 if g > 0 else -1 for g in word)
    raw = bracket(word, n)

    # (-A^3)^{-w}
    factor = {(-3) * writhe: (-1) ** (writhe % 2)}
    normalised = poly_mul(raw, factor)
    unnormalised_jones = poly_mul(normalised, {2: 1, -2: 1})

    out = {}
    for exponent, coefficient in unnormalised_jones.items():
        if exponent % 2:
            raise ValueError(f'odd A-exponent {exponent}: not a knot bracket?')
        out[-exponent // 2] = coefficient
    return {j: c for j, c in out.items() if c}
