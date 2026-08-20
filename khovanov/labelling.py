#!/usr/bin/env python3
"""
khovanov/labelling.py -- turn one braid word into one labelled record.

Shared by ``build_dataset.py`` (the B_4 census) and ``build_corpus.py`` (the
sampled corpus) so that both write the same schema and, more importantly,
apply the same checks. A record that fails any check carries an ``error`` key
instead of labels; callers must not silently drop it.
"""

from __future__ import annotations

from khovanov.invariants import (
    NotDivisible,
    determinant_from_euler,
    jones_key,
)
from khovanov.reference import (
    crossing_signs,
    graded_euler_characteristic,
    has_full_support,
    homological_width,
    strand_count,
    total_rank,
)


def closure_is_knot(word, strands=None):
    """True if the braid closure has one component.

    The closure's components are the cycles of the permutation the word
    induces, so this is a single n-cycle test -- exact and far cheaper than
    building a diagram.
    """
    n = strands if strands is not None else strand_count(word)
    perm = list(range(n))
    for g in word:
        i = abs(g)
        perm[i - 1], perm[i] = perm[i], perm[i - 1]
    seen, cur = set(), 0
    while cur not in seen:
        seen.add(cur)
        cur = perm[cur]
    return len(seen) == n


def knots_possible(strands, length):
    """Whether any word of this length in B_n closes to a knot.

    An n-cycle has parity n-1 and a length-L word has parity L, so knots
    exist only when L = n-1 (mod 2). At the wrong parity the knot rate is
    exactly zero, so a sampler that ignores this spins forever.
    """
    return length % 2 == (strands - 1) % 2


def cyclic_canonical(word):
    """Lexicographically least rotation, as a tuple.

    Cyclic rotations of a braid word are conjugate and so close to the same
    knot. Recorded per row so downstream code can collapse them without
    recomputing anything.
    """
    if not word:
        return ()
    rotations = [tuple(word[i:] + word[:i]) for i in range(len(word))]
    return min(rotations)


def label_word(word, extra=None):
    """Label one braid word, or return a record carrying an ``error``."""
    word = list(word)
    record = {'braid_word': str(word)}
    if extra:
        record.update(extra)

    if not has_full_support(word):
        return {**record, 'error': 'not full support'}

    from khovanov.oracle_khoca import khovanov_and_torsion
    try:
        kh, torsion = khovanov_and_torsion(word)
    except Exception as exc:
        return {**record, 'error': f'khoca: {type(exc).__name__}: {exc}'}
    if kh is None:
        return {**record, 'error': 'khoca: no result'}

    euler = graded_euler_characteristic(kh)
    try:
        key = jones_key(euler)
        determinant = determinant_from_euler(euler)
    except (NotDivisible, ValueError) as exc:
        return {**record, 'error': f'{type(exc).__name__}: {exc}'}

    n_plus, n_minus = crossing_signs(word)
    record.update({
        'length': len(word),
        'strands': strand_count(word),
        'n_plus': n_plus,
        'n_minus': n_minus,
        'writhe': n_plus - n_minus,
        'cyclic_canonical': list(cyclic_canonical(word)),
        'kh': sorted([[i, j, d] for (i, j), d in kh.items()]),
        'torsion': sorted([[i, j, order, count]
                           for (i, j), orders in (torsion or {}).items()
                           for order, count in orders.items()]),
        'total_rank': total_rank(kh),
        'width': homological_width(kh),
        'euler': sorted(euler.items()),
        'jones_key': key,
        'determinant': determinant,
    })
    return record
