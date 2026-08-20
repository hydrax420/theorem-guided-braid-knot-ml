#!/usr/bin/env python3
"""
embed/markov_moves.py -- link-type-preserving braid moves for contrastive
augmentation (the "positive pair" generator of the Summer_V2 proposal).

By Markov's theorem, two braids close to the same link iff they are
related by:
  (M1) conjugation        w -> v w v^{-1}      (includes cyclic rotation)
  (M2) stabilization      w in B_n  ->  w * sigma_n^{+-1} in B_{n+1}
       (and destabilization, the inverse move)
plus the braid relations / free reductions, which do not even change the
group element. Every move here therefore preserves the closure's link
type EXACTLY -- positives are guaranteed correct, not approximate.

Convention: a word over gens {+-1..+-(n-1)} is regarded as living in B_n
with n = max|g| + 1 (the closure uses every strand; matches the psi
pipeline). Stabilization appends +-(m+1) where m = max|g|.
"""

from __future__ import annotations

import random


def free_reduce(word):
    """Freely reduce in a fixed ambient braid group.

    The returned word alone does not retain an ambient strand count. Code
    using the repository's minimal-support convention should therefore not
    use this operation to silently remove the highest-index generator.
    """
    out = []
    for g in word:
        if out and out[-1] == -g:
            out.pop()
        else:
            out.append(g)
    return out


def writhe(word):
    return sum(1 if g > 0 else -1 for g in word)


def max_gen(word):
    return max((abs(g) for g in word), default=0)


# ---------------------------------------------------------------------
# Individual moves. Each returns a NEW word (list) or None if the move
# does not apply. All preserve the link type of the closure.
# ---------------------------------------------------------------------
def cyclic_rotate(word, rng):
    if len(word) < 2:
        return None
    s = rng.randrange(1, len(word))
    return word[s:] + word[:s]


def conjugate(word, rng, max_gen_allowed):
    if not word:
        return None
    m = max(max_gen(word), 1)
    i = rng.randint(1, min(m, max_gen_allowed))
    g = i if rng.random() < 0.5 else -i
    # Do not freely reduce here: retaining the original word also retains its
    # highest generator and hence the ambient strand count under our compact
    # word representation.
    return [g] + word + [-g]


def braid_relation(word, rng):
    """sigma_i sigma_{i+1} sigma_i <-> sigma_{i+1} sigma_i sigma_{i+1},
    both in the positive and the all-inverse form. Same group element."""
    hits = []
    for k in range(len(word) - 2):
        a, b, c = word[k:k + 3]
        if a == c and abs(abs(a) - abs(b)) == 1 and (a > 0) == (b > 0):
            hits.append(k)
    if not hits:
        return None
    k = rng.choice(hits)
    a, b, _ = word[k:k + 3]
    return word[:k] + [b, a, b] + word[k + 3:]


def far_commute(word, rng):
    """Swap adjacent letters with |i - j| >= 2. Same group element."""
    hits = [k for k in range(len(word) - 1)
            if abs(abs(word[k]) - abs(word[k + 1])) >= 2]
    if not hits:
        return None
    k = rng.choice(hits)
    w = list(word)
    w[k], w[k + 1] = w[k + 1], w[k]
    return w


def insert_pair(word, rng, max_gen_allowed):
    """Insert sigma_i sigma_i^{-1} somewhere. Same group element."""
    if not word:
        return None
    m = max(max_gen(word), 1)
    i = rng.randint(1, min(m, max_gen_allowed))
    g = i if rng.random() < 0.5 else -i
    k = rng.randrange(len(word) + 1)
    return word[:k] + [g, -g] + word[k:]


def stabilize(word, rng, max_gen_allowed):
    """(M2) w in B_{m+1} -> w * sigma_{m+1}^{+-1} in B_{m+2}."""
    m = max_gen(word)
    if m + 1 > max_gen_allowed:
        return None
    g = m + 1
    return word + [g if rng.random() < 0.5 else -g]


def destabilize(word, rng):
    """(M2 inverse): if the top generator appears exactly once, it can be
    cycled to the end and removed."""
    m = max_gen(word)
    if m == 0:
        return None
    pos = [k for k, g in enumerate(word) if abs(g) == m]
    if len(pos) != 1:
        return None
    k = pos[0]
    result = word[:k] + word[k + 1:]
    # With no explicit strand-count metadata, accepting a larger drop would
    # silently delete additional unused strands, which is not one Markov
    # destabilization.
    if max_gen(result) != m - 1:
        return None
    return result


MOVES = ("cyclic", "conjugate", "relation", "commute",
         "insert", "stabilize", "destabilize")


def random_markov_view(word, rng, n_moves=6, max_len=50, max_gen_allowed=8,
                       weights=(3, 3, 2, 2, 1, 2, 2)):
    """Apply a random chain of link-preserving moves; the result closes to
    the SAME link as `word`. Length and generator index stay within the
    encoder's budget."""
    w = list(word)
    names = list(MOVES)
    for _ in range(n_moves):
        for _try in range(6):
            mv = rng.choices(names, weights=weights, k=1)[0]
            if mv == "cyclic":
                nw = cyclic_rotate(w, rng)
            elif mv == "conjugate":
                nw = conjugate(w, rng, max_gen_allowed)
            elif mv == "relation":
                nw = braid_relation(w, rng)
            elif mv == "commute":
                nw = far_commute(w, rng)
            elif mv == "insert":
                nw = insert_pair(w, rng, max_gen_allowed)
            elif mv == "stabilize":
                nw = stabilize(w, rng, max_gen_allowed)
            else:
                nw = destabilize(w, rng)
            if nw and 1 <= len(nw) <= max_len:
                w = nw
                break
    return w
