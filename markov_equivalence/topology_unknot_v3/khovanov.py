"""Exact Khovanov chain complex for braid closures.

The cube of resolutions is built directly: each vertex of $\\{0,1\\}^c$ resolves
every crossing, circles are found by union--find on the closed diagram, and the
differential is assembled from the Frobenius algebra $V=\\mathbb{Q}[x]/(x^2)$
with multiplication and comultiplication on merging and splitting circles.

Nothing here is learned or approximate.  The point of the module is to be an
exact backend whose *cost* depends on choices a policy could make, while its
*answer* does not.

Verification is not assumed.  The graded Euler characteristic of the complex
must equal the Jones polynomial produced by
:mod:`markov_equivalence.topology_unknot_v3.jones`, which is an entirely
independent Kauffman-bracket/Temperley--Lieb code path.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product


# --------------------------------------------------------------------------
# Resolutions of a closed braid diagram
# --------------------------------------------------------------------------


def _find(parent, node):
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def _union(parent, left, right):
    left, right = _find(parent, left), _find(parent, right)
    if left != right:
        parent[right] = left


def resolve(word, strands, bits):
    """Circles of one resolution, as a tuple of frozensets of diagram nodes.

    Node ``(k, p)`` is strand position ``p`` at level ``k``, meaning after the
    first ``k`` crossings.  For a positive crossing the ``0`` bit is the
    identity smoothing and the ``1`` bit is the cup--cap; for a negative
    crossing the two are exchanged, which is the Kauffman convention.
    """
    count = len(word)
    node = {}
    for level in range(count + 1):
        for position in range(1, strands + 1):
            node[(level, position)] = len(node)
    parent = list(range(len(node)))

    for index, letter in enumerate(word):
        column = abs(letter)
        smoothing = bits[index] if letter > 0 else 1 - bits[index]
        for position in range(1, strands + 1):
            if position not in (column, column + 1):
                _union(parent, node[(index, position)],
                       node[(index + 1, position)])
        if smoothing == 0:                                   # identity
            _union(parent, node[(index, column)],
                   node[(index + 1, column)])
            _union(parent, node[(index, column + 1)],
                   node[(index + 1, column + 1)])
        else:                                                # cup and cap
            _union(parent, node[(index, column)],
                   node[(index, column + 1)])
            _union(parent, node[(index + 1, column)],
                   node[(index + 1, column + 1)])

    for position in range(1, strands + 1):                   # the closure
        _union(parent, node[(count, position)], node[(0, position)])

    groups = defaultdict(set)
    for key, identifier in node.items():
        groups[_find(parent, identifier)].add(key)
    return tuple(frozenset(members) for members in groups.values())


# --------------------------------------------------------------------------
# The chain complex
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Generator:
    """One cube vertex together with a labelling of its circles."""

    bits: tuple
    labels: tuple          # 1 means the unit, 0 means x

    @property
    def homological_weight(self):
        return sum(self.bits)

    @property
    def label_sum(self):
        return sum(self.labels)


def _writhe_counts(word):
    positive = sum(1 for letter in word if letter > 0)
    return positive, len(word) - positive


def build_complex(word, strands):
    """Every generator, graded, indexed by homological and quantum degree."""
    count = len(word)
    positive, negative = _writhe_counts(word)
    circles = {}
    generators = defaultdict(list)
    for bits in product((0, 1), repeat=count):
        loops = resolve(word, strands, bits)
        circles[bits] = loops
        weight = sum(bits)
        for labels in product((1, 0), repeat=len(loops)):
            generator = Generator(bits, labels)
            homological = weight - negative
            quantum = (sum(1 if value else -1 for value in labels)
                       + weight + positive - 2 * negative)
            generators[(homological, quantum)].append(generator)
    return {
        "word": tuple(word),
        "strands": strands,
        "crossings": count,
        "positive": positive,
        "negative": negative,
        "circles": circles,
        "generators": dict(generators),
    }


def graded_euler_characteristic(complex_data):
    """Sum over generators of (-1)^homological q^quantum."""
    polynomial = defaultdict(int)
    for (homological, quantum), members in complex_data["generators"].items():
        polynomial[quantum] += ((-1) ** homological) * len(members)
    return {power: value for power, value in polynomial.items() if value}


# --------------------------------------------------------------------------
# Differential
# --------------------------------------------------------------------------


def _circle_index(loops):
    return {loop: position for position, loop in enumerate(loops)}


def differential_entries(complex_data, generator):
    """Image of one generator under d, as a list of (coefficient, target)."""
    word = complex_data["word"]
    circles = complex_data["circles"]
    source_loops = circles[generator.bits]
    entries = []
    for position, bit in enumerate(generator.bits):
        if bit:
            continue
        target_bits = list(generator.bits)
        target_bits[position] = 1
        target_bits = tuple(target_bits)
        target_loops = circles[target_bits]
        sign = (-1) ** sum(generator.bits[:position])

        target_index = _circle_index(target_loops)
        # Where each source circle lands: a circle is identified by any of its
        # nodes, and the flip is local, so containment determines the map.
        landing = []
        for loop in source_loops:
            member = next(iter(loop))
            for candidate in target_loops:
                if member in candidate:
                    landing.append(target_index[candidate])
                    break

        if len(target_loops) < len(source_loops):            # merge, use m
            merged = defaultdict(list)
            for source_position, destination in enumerate(landing):
                merged[destination].append(source_position)
            labels = [None] * len(target_loops)
            zero = False
            for destination, sources in merged.items():
                values = [generator.labels[item] for item in sources]
                if len(values) == 1:
                    labels[destination] = values[0]
                else:                                        # 1*1=1, 1*x=x,
                    if values.count(0) >= 2:                 # x*x=0
                        zero = True
                        break
                    labels[destination] = 0 if 0 in values else 1
            if not zero:
                entries.append((sign, Generator(target_bits, tuple(labels))))
        else:                                                # split, use Delta
            appeared = defaultdict(list)
            for source_position, destination in enumerate(landing):
                appeared[destination].append(source_position)
            fresh = [position for position, loop in enumerate(target_loops)
                     if position not in appeared]
            [split_source] = [
                sources[0] for destination, sources in appeared.items()
                if len(sources) == 1
                and _splits(source_loops, target_loops, sources[0])]
            base = [None] * len(target_loops)
            for destination, sources in appeared.items():
                base[destination] = generator.labels[sources[0]]
            [new_position] = fresh
            old_position = landing[split_source]
            value = generator.labels[split_source]
            if value == 1:                       # 1 -> 1 (x) x + x (x) 1
                for first, second in ((1, 0), (0, 1)):
                    labels = list(base)
                    labels[old_position], labels[new_position] = first, second
                    entries.append(
                        (sign, Generator(target_bits, tuple(labels))))
            else:                                # x -> x (x) x
                labels = list(base)
                labels[old_position] = labels[new_position] = 0
                entries.append((sign, Generator(target_bits, tuple(labels))))
    return entries


def _splits(source_loops, target_loops, source_position):
    """True when this source circle became two target circles."""
    members = source_loops[source_position]
    hits = sum(1 for loop in target_loops if loop & members)
    return hits > 1


def differential_matrix(complex_data, homological, quantum):
    """The differential out of one bidegree, as a dense rational matrix."""
    source = complex_data["generators"].get((homological, quantum), [])
    target = complex_data["generators"].get((homological + 1, quantum), [])
    index = {generator: position for position, generator in enumerate(target)}
    matrix = [[0] * len(source) for _ in range(len(target))]
    for column, generator in enumerate(source):
        for coefficient, image in differential_entries(complex_data,
                                                       generator):
            row = index.get(image)
            if row is not None:
                matrix[row][column] += coefficient
    return matrix, len(target), len(source)
