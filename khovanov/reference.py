#!/usr/bin/env python3
"""
khovanov/reference.py -- a deliberately naive Khovanov homology calculator.

This is the *reference* oracle for the Kh project: it is slow (it builds the
full cube of 2^c resolutions) but it is short enough to audit line by line,
and it shares no code with khoca. Its job is to be the independent second
opinion, not the workhorse.

Conventions
-----------
A braid word is a list of nonzero ints over {+-1, ..., +-(n-1)}, living in
B_n with n = max|g| + 1 (the repository's minimal-support convention, as in
``markov_equivalence/embed/markov_moves.py``).

For a diagram with n_+ positive and n_- negative crossings, and a resolution
r in {0,1}^c with |r| ones and k(r) circles:

    homological grading   i = |r| - n_-
    quantum grading       j = deg(v) + |r| + n_+ - 2 n_-

where V = Q{1, x}, deg(1) = +1, deg(x) = -1, and deg on V^{otimes k} is the
sum. The 0-smoothing of a *positive* braid generator is the identity tangle
and the 1-smoothing is the cup-cap; for a negative generator it is the other
way round. That choice is what puts the oriented resolution of a braid
closure at homological grading 0, which is the convention Plamenevskaya's
element psi lives in (psi = x tensor ... tensor x there); see the psi paper's
Section "Khovanov homology and the invariant psi, informally".

The differential is the usual sign-corrected sum over cube edges, with
    m: 1(x)1 -> 1,  1(x)x -> x,  x(x)1 -> x,  x(x)x -> 0
    D: 1 -> 1(x)x + x(x)1,  x -> x(x)x
and edge sign (-1)^{number of ones strictly before the flipped coordinate}.

Coefficients
------------
``prime=0`` computes over Q using exact Fractions (slow, used for audits).
``prime=p`` computes over F_p. The differential has entries in {0, +-1}, so
a large prime agrees with Q in every case we have checked; F_2 vs Q is how
2-torsion is detected.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from itertools import product

# A large prime. Kh differentials have entries in {0, +-1}, so rank over F_p
# equals rank over Q unless p divides an elementary divisor; this one is far
# larger than any elementary divisor seen at the braid sizes we compute.
DEFAULT_PRIME = 2147483647  # 2^31 - 1


# ---------------------------------------------------------------------
# braid word helpers
# ---------------------------------------------------------------------

def strand_count(word):
    """Ambient strand count under the minimal-support convention."""
    return max((abs(g) for g in word), default=0) + 1


def crossing_signs(word):
    """(n_plus, n_minus) for the braid word."""
    n_plus = sum(1 for g in word if g > 0)
    return n_plus, len(word) - n_plus


def has_full_support(word):
    """True if every generator 1..max|g| actually occurs in the word.

    This matters more than it looks. Under the minimal-support convention a
    word like [2, 2, 2] lives in B_3, strand 0 never crosses anything, and the
    closure is the trefoil *split union an unknot* -- so its Khovanov homology
    is Kh(trefoil) tensor Kh(unknot), of rank 8 rather than 4.

    spherogram and khoca do not follow that convention: both effectively drop
    crossing-free strands, so they read [2, 2, 2] as the trefoil alone. Neither
    reading is wrong, but they are different links, and mixing them silently
    would corrupt every downstream label. Restricting datasets to full-support
    words makes all three tools agree, and costs nothing: closures with split
    unknot components are degenerate for our purposes anyway, since their
    homology is determined by the smaller link.

    khoca enforces the same condition itself ("all strands of a braid must
    have at least one crossing").
    """
    if not word:
        return False
    used = {abs(g) for g in word}
    return used == set(range(1, max(used) + 1))


# ---------------------------------------------------------------------
# the cube of resolutions
# ---------------------------------------------------------------------

def _circles(word, n, bits):
    """Circles of the closure of ``word`` in resolution ``bits``.

    Returns (n_circles, point_to_circle) where points are indexed t*n + k for
    level t in 0..c and strand k in 0..n-1. Circle ids are assigned in order
    of least point index, which fixes the tensor-factor ordering.
    """
    c = len(word)
    parent = list(range((c + 1) * n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for t, g in enumerate(word):
        i = abs(g)              # acts on 0-indexed strands i-1 and i
        bit = (bits >> t) & 1
        # 0-smoothing of a positive crossing is the identity tangle.
        identity_smoothing = (bit == 0) if g > 0 else (bit == 1)
        if identity_smoothing:
            union(t * n + (i - 1), (t + 1) * n + (i - 1))
            union(t * n + i, (t + 1) * n + i)
        else:
            union(t * n + (i - 1), t * n + i)
            union((t + 1) * n + (i - 1), (t + 1) * n + i)
        for k in range(n):
            if k not in (i - 1, i):
                union(t * n + k, (t + 1) * n + k)

    for k in range(n):          # close the braid up
        union(c * n + k, k)

    circle_of = {}
    point_to_circle = {}
    for p in range((c + 1) * n):
        root = find(p)
        if root not in circle_of:
            circle_of[root] = len(circle_of)
        point_to_circle[p] = circle_of[root]
    return len(circle_of), point_to_circle


def _edge_correspondence(word, n, bits, pos):
    """How circles change along the cube edge flipping ``pos`` from 0 to 1.

    Returns (kind, source_circles, target_circles, relabel) where ``kind`` is
    'merge' or 'split', the circle tuples are the factors the local map acts
    on, and ``relabel`` maps every *other* source circle to its target circle.
    """
    k_src, pt_src = _circles(word, n, bits)
    k_tgt, pt_tgt = _circles(word, n, bits | (1 << pos))

    i = abs(word[pos])
    touched = [
        pos * n + (i - 1), pos * n + i,
        (pos + 1) * n + (i - 1), (pos + 1) * n + i,
    ]
    src_hit = sorted({pt_src[p] for p in touched})
    tgt_hit = sorted({pt_tgt[p] for p in touched})

    # Circles containing none of the touched points have identical point sets
    # in both resolutions, so any of their points identifies the counterpart.
    relabel = {}
    seen = set()
    for p in range((len(word) + 1) * n):
        a = pt_src[p]
        if a in src_hit or a in seen:
            continue
        seen.add(a)
        relabel[a] = pt_tgt[p]

    if k_tgt == k_src - 1:
        assert len(src_hit) == 2 and len(tgt_hit) == 1, (src_hit, tgt_hit)
        return 'merge', tuple(src_hit), tuple(tgt_hit), relabel
    if k_tgt == k_src + 1:
        assert len(src_hit) == 1 and len(tgt_hit) == 2, (src_hit, tgt_hit)
        return 'split', tuple(src_hit), tuple(tgt_hit), relabel
    raise AssertionError(
        f'cube edge changed circle count by {k_tgt - k_src}, expected +-1'
    )


# ---------------------------------------------------------------------
# basis bookkeeping
# ---------------------------------------------------------------------
# A basis element of V^{otimes k} is a bitmask over the k circles: bit 0 means
# the label 1 (degree +1), bit 1 means the label x (degree -1).

def _qdeg(labels, k):
    return k - 2 * bin(labels).count('1')


def _label_of(labels, circle):
    return (labels >> circle) & 1


def _set_label(labels, circle, value):
    if value:
        return labels | (1 << circle)
    return labels & ~(1 << circle)


# ---------------------------------------------------------------------
# rank over F_p and over Q
# ---------------------------------------------------------------------

def _rank_mod_p(rows, ncols, p):
    """Gaussian elimination over F_p. ``rows`` is a list of dicts col -> val."""
    rows = [dict(r) for r in rows if r]
    pivots = {}
    rank = 0
    for row in rows:
        row = {c: v % p for c, v in row.items() if v % p}
        while row:
            col = min(row)
            if col not in pivots:
                inv = pow(row[col], p - 2, p)
                pivots[col] = {c: (v * inv) % p for c, v in row.items()}
                rank += 1
                break
            piv = pivots[col]
            factor = row[col]
            for c, v in piv.items():
                nv = (row.get(c, 0) - factor * v) % p
                if nv:
                    row[c] = nv
                else:
                    row.pop(c, None)
    return rank


def _rank_exact(rows, ncols):
    """Gaussian elimination over Q with exact Fractions."""
    rows = [{c: Fraction(v) for c, v in r.items() if v} for r in rows]
    rows = [r for r in rows if r]
    pivots = {}
    rank = 0
    for row in rows:
        while row:
            col = min(row)
            if col not in pivots:
                inv = Fraction(1) / row[col]
                pivots[col] = {c: v * inv for c, v in row.items()}
                rank += 1
                break
            piv = pivots[col]
            factor = row[col]
            for c, v in piv.items():
                nv = row.get(c, Fraction(0)) - factor * v
                if nv:
                    row[c] = nv
                else:
                    row.pop(c, None)
    return rank


# ---------------------------------------------------------------------
# the main entry point
# ---------------------------------------------------------------------

class TooLarge(Exception):
    """The naive cube exceeds the caller's budget.

    Raised rather than silently skipped so that no caller can mistake an
    unaffordable computation for an empty or trivial answer.
    """

    def __init__(self, dimension, budget):
        super().__init__(
            f'total chain dimension {dimension} exceeds budget {budget}'
        )
        self.dimension = dimension
        self.budget = budget


def chain_dimension(word):
    """Total dimension sum_r 2^{k(r)} of the chain complex.

    This is the honest cost model for the naive cube: it is what decides
    whether the reference oracle can afford a word, and it is far more
    accurate than any bound based on braid length alone (a long word in few
    strands can be much cheaper than a short word in many).
    """
    word = list(word)
    n = strand_count(word)
    return sum(1 << _circles(word, n, bits)[0] for bits in range(1 << len(word)))


def khovanov_homology(word, prime=DEFAULT_PRIME, max_dimension=None):
    """Bigraded Khovanov homology of the closure of a braid word.

    Returns a dict {(i, j): dimension} with zero entries omitted. ``i`` is the
    homological and ``j`` the quantum grading. If ``max_dimension`` is given
    and the chain complex is bigger than that, raises ``TooLarge``.
    """
    word = list(word)
    if not word:
        raise ValueError('empty braid word has no minimal-support strand count')
    n = strand_count(word)
    c = len(word)
    n_plus, n_minus = crossing_signs(word)

    if max_dimension is not None:
        # Cheap lower bound first. Every one of the 2^c vertices carries at
        # least one circle and so at least 2 dimensions, giving
        # dimension >= 2^(c+1). Without this, deciding that a length-18 word
        # is unaffordable costs 2^18 union-find passes -- about 15 seconds to
        # conclude "too big to attempt", which is far more than computing the
        # bound is worth.
        floor = 1 << (c + 1)
        if floor > max_dimension:
            raise TooLarge(floor, max_dimension)
        dimension = chain_dimension(word)
        if dimension > max_dimension:
            raise TooLarge(dimension, max_dimension)

    # Chain groups, indexed by (i, j) -> list of (bits, labels).
    generators = defaultdict(list)
    index_of = {}
    circles_at = {}
    for bits in range(1 << c):
        k, _ = _circles(word, n, bits)
        circles_at[bits] = k
        weight = bin(bits).count('1')
        i = weight - n_minus
        for labels in range(1 << k):
            j = _qdeg(labels, k) + weight + n_plus - 2 * n_minus
            index_of[(bits, labels)] = len(generators[(i, j)])
            generators[(i, j)].append((bits, labels))

    # Differential, assembled per (i, j) block: C^{i,j} -> C^{i+1,j}.
    blocks = defaultdict(list)          # (i, j) -> list of rows (dicts)
    edge_cache = {}
    for (i, j), gens in generators.items():
        target = generators.get((i + 1, j), [])
        if not target:
            blocks[(i, j)] = ([], 0)
            continue
        rows = []
        for bits, labels in gens:
            row = defaultdict(int)
            for pos in range(c):
                if (bits >> pos) & 1:
                    continue
                sign = -1 if (bin(bits & ((1 << pos) - 1)).count('1') % 2) else 1
                key = (bits, pos)
                if key not in edge_cache:
                    edge_cache[key] = _edge_correspondence(word, n, bits, pos)
                kind, src, tgt, relabel = edge_cache[key]
                new_bits = bits | (1 << pos)

                base = 0
                for a, b in relabel.items():
                    base = _set_label(base, b, _label_of(labels, a))

                if kind == 'merge':
                    la, lb = _label_of(labels, src[0]), _label_of(labels, src[1])
                    if la and lb:
                        continue                      # m(x (x) x) = 0
                    out = _set_label(base, tgt[0], la | lb)
                    row[index_of[(new_bits, out)]] += sign
                else:
                    la = _label_of(labels, src[0])
                    if la:                            # D(x) = x (x) x
                        out = _set_label(_set_label(base, tgt[0], 1), tgt[1], 1)
                        row[index_of[(new_bits, out)]] += sign
                    else:                             # D(1) = 1 (x) x + x (x) 1
                        out = _set_label(_set_label(base, tgt[0], 0), tgt[1], 1)
                        row[index_of[(new_bits, out)]] += sign
                        out = _set_label(_set_label(base, tgt[0], 1), tgt[1], 0)
                        row[index_of[(new_bits, out)]] += sign
            rows.append({c_: v for c_, v in row.items() if v})
        blocks[(i, j)] = (rows, len(target))

    ranks = {}
    for key, (rows, ncols) in blocks.items():
        if not rows or not ncols:
            ranks[key] = 0
        elif prime:
            ranks[key] = _rank_mod_p(rows, ncols, prime)
        else:
            ranks[key] = _rank_exact(rows, ncols)

    homology = {}
    for (i, j), gens in generators.items():
        dim = len(gens) - ranks.get((i, j), 0) - ranks.get((i - 1, j), 0)
        if dim:
            homology[(i, j)] = dim
    return homology


# ---------------------------------------------------------------------
# derived quantities
# ---------------------------------------------------------------------

def poincare_polynomial(homology):
    """Sorted ((i, j), dim) list -- the canonical serialisable form."""
    return sorted(homology.items())


def total_rank(homology):
    return sum(homology.values())


def graded_euler_characteristic(homology):
    """{quantum degree: coefficient} of sum (-1)^i q^j dim Kh^{i,j}.

    This must equal the unnormalised Jones polynomial of the closure. It is
    the constraint the Phase 3 consistency loss is built on, and the one that
    makes a prediction self-certifying.
    """
    out = defaultdict(int)
    for (i, j), dim in homology.items():
        # NOT (-1) ** i: Python returns a float for a negative exponent, so
        # any knot with negative homological gradings would get float
        # coefficients here. They compare equal to their integer counterparts,
        # so nothing would visibly break -- but jones_key() would render the
        # same polynomial as "-2:1.0" or "-2:1" depending on the sign of the
        # gradings, splitting one knot's braid words across two group keys
        # and quietly defeating the knot-aware split.
        sign = 1 if i % 2 == 0 else -1
        out[j] += sign * dim
    return {j: v for j, v in out.items() if v}


def homological_width(homology):
    """Number of distinct diagonals j - 2i carrying nonzero homology.

    Width 2 is "thin"; alternating knots are thin (Lee).
    """
    return len({j - 2 * i for (i, j) in homology})


def format_poincare(homology):
    """Human-readable q,t Poincare polynomial, for reports and audits."""
    if not homology:
        return '0'
    parts = []
    for (i, j), dim in sorted(homology.items()):
        coeff = '' if dim == 1 else str(dim)
        parts.append(f'{coeff}q^{{{j}}}t^{{{i}}}')
    return ' + '.join(parts)


if __name__ == '__main__':
    import sys
    word = [int(a) for a in sys.argv[1:]] or [1, 1, 1]
    kh = khovanov_homology(word)
    print('word         ', word)
    print('Kh           ', format_poincare(kh))
    print('total rank   ', total_rank(kh))
    print('width        ', homological_width(kh))
    print('euler char   ', dict(sorted(graded_euler_characteristic(kh).items())))
