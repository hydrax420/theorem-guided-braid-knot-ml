"""Exact Temperley--Lieb/Kauffman-bracket Jones evaluator.

The returned Laurent polynomial uses the Kauffman variable ``A`` and the
oriented normalization ``(-A^3)^(-w)``.  It is normalized to one on the
unknot.  A non-unit result is therefore a one-sided non-unknot certificate;
the unit result is always an abstention.
"""

from __future__ import annotations

import math
from functools import lru_cache

from core.permutation import num_components


Laurent = dict[int, int]
Diagram = tuple[int, ...]


def _identity_diagram(strands: int) -> Diagram:
    partner = [0] * (2 * strands)
    for index in range(strands):
        partner[index] = strands + index
        partner[strands + index] = index
    return tuple(partner)


@lru_cache(maxsize=None)
def _temperley_lieb_generator(strands: int, index: int) -> Diagram:
    if strands < 2 or index < 0 or index >= strands - 1:
        raise ValueError("invalid Temperley--Lieb generator")
    partner = list(_identity_diagram(strands))
    partner[index] = index + 1
    partner[index + 1] = index
    bottom = strands + index
    partner[bottom] = bottom + 1
    partner[bottom + 1] = bottom
    return tuple(partner)


def _validate_diagram(diagram: Diagram, strands: int):
    if len(diagram) != 2 * strands:
        raise ValueError("diagram has the wrong number of boundary points")
    for index, partner in enumerate(diagram):
        if partner == index or not 0 <= partner < 2 * strands:
            raise ValueError("invalid diagram pairing")
        if diagram[partner] != index:
            raise ValueError("diagram pairing is not symmetric")


@lru_cache(maxsize=65_536)
def _multiply_diagrams(
        upper: Diagram, lower: Diagram, strands: int) -> tuple[Diagram, int]:
    """Stack ``upper`` over ``lower`` and count removed middle loops."""
    _validate_diagram(upper, strands)
    _validate_diagram(lower, strands)
    parent = list(range(3 * strands))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for diagram, offset in ((upper, 0), (lower, strands)):
        for node, paired in enumerate(diagram):
            if node < paired:
                union(node + offset, paired + offset)

    components = {}
    for node in range(3 * strands):
        components.setdefault(find(node), []).append(node)
    output = [None] * (2 * strands)
    loops = 0
    for nodes in components.values():
        outer = [
            node for node in nodes
            if node < strands or node >= 2 * strands
        ]
        if not outer:
            loops += 1
            continue
        if len(outer) != 2:
            raise ArithmeticError("diagram product has malformed boundary")

        def local(node):
            return node if node < strands else node - strands

        left, right = map(local, outer)
        output[left] = right
        output[right] = left
    result = tuple(output)
    _validate_diagram(result, strands)
    return result, loops


@lru_cache(maxsize=65_536)
def _times_generator(
        diagram: Diagram, strands: int, index: int) -> tuple[Diagram, int]:
    return _multiply_diagrams(
        diagram, _temperley_lieb_generator(strands, index), strands)


@lru_cache(maxsize=None)
def _closure_loop_count(diagram: Diagram, strands: int) -> int:
    _validate_diagram(diagram, strands)
    parent = list(range(2 * strands))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for node, paired in enumerate(diagram):
        if node < paired:
            union(node, paired)
    for index in range(strands):
        union(index, strands + index)
    return len({find(node) for node in range(2 * strands)})


def _poly_add_into(destination: Laurent, source: Laurent):
    for exponent, coefficient in source.items():
        value = destination.get(exponent, 0) + coefficient
        if value:
            destination[exponent] = value
        else:
            destination.pop(exponent, None)


def _poly_shift(polynomial: Laurent, exponent: int, scalar: int = 1):
    return {
        power + exponent: scalar * coefficient
        for power, coefficient in polynomial.items()
        if scalar * coefficient
    }


def _poly_multiply(left: Laurent, right: Laurent):
    product: Laurent = {}
    for left_power, left_coefficient in left.items():
        for right_power, right_coefficient in right.items():
            power = left_power + right_power
            value = (
                product.get(power, 0)
                + left_coefficient * right_coefficient
            )
            if value:
                product[power] = value
            else:
                product.pop(power, None)
    return product


@lru_cache(maxsize=None)
def _delta_power(power: int) -> tuple[tuple[int, int], ...]:
    if power < 0:
        raise ValueError("delta power must be nonnegative")
    result: Laurent = {0: 1}
    delta: Laurent = {2: -1, -2: -1}
    for _ in range(power):
        result = _poly_multiply(result, delta)
    return tuple(sorted(result.items()))


def _validate_knot_word(word, strands=None):
    word = tuple(int(generator) for generator in word)
    if any(generator == 0 for generator in word):
        raise ValueError("braid word cannot contain zero")
    inferred = max((abs(generator) for generator in word), default=0) + 1
    strands = inferred if strands is None else int(strands)
    if strands < 1 or strands < inferred:
        raise ValueError("invalid braid index")
    if strands == 1:
        if word:
            raise ValueError("a one-strand braid has no generators")
        return word, strands
    if any(abs(generator) >= strands for generator in word):
        raise ValueError("generator is invalid for the braid index")
    if num_components(word, strands) != 1:
        raise ValueError("Jones unknot gate accepts knot closures only")
    return word, strands


@lru_cache(maxsize=65_536)
def _jones_polynomial_cached(
        word: tuple[int, ...], strands: int) -> tuple[tuple[int, int], ...]:
    if strands == 1:
        return ((0, 1),)
    state: dict[Diagram, Laurent] = {
        _identity_diagram(strands): {0: 1}}
    for generator in word:
        index = abs(generator) - 1
        identity_shift = 1 if generator > 0 else -1
        smoothing_shift = -1 if generator > 0 else 1
        updated: dict[Diagram, Laurent] = {}
        for diagram, coefficient in state.items():
            identity_term = _poly_shift(coefficient, identity_shift)
            _poly_add_into(
                updated.setdefault(diagram, {}), identity_term)
            smoothed_diagram, middle_loops = _times_generator(
                diagram, strands, index)
            smoothing_term = _poly_shift(
                coefficient, smoothing_shift)
            if middle_loops:
                smoothing_term = _poly_multiply(
                    smoothing_term, dict(_delta_power(middle_loops)))
            _poly_add_into(
                updated.setdefault(smoothed_diagram, {}), smoothing_term)
        state = {
            diagram: polynomial for diagram, polynomial in updated.items()
            if polynomial
        }

    bracket: Laurent = {}
    for diagram, coefficient in state.items():
        closure_loops = _closure_loop_count(diagram, strands)
        term = _poly_multiply(
            coefficient, dict(_delta_power(closure_loops - 1)))
        _poly_add_into(bracket, term)
    writhe = sum(1 if generator > 0 else -1 for generator in word)
    normalized = _poly_shift(
        bracket, -3 * writhe, scalar=(-1 if writhe % 2 else 1))
    if not normalized:
        raise ArithmeticError("Jones polynomial vanished")
    return tuple(sorted(normalized.items()))


def jones_polynomial(word, strands=None):
    """Return the exact normalized Laurent polynomial as exponent pairs."""
    word, strands = _validate_knot_word(word, strands)
    return _jones_polynomial_cached(word, strands)


def evaluate_laurent_polynomial(polynomial, value):
    value = float(value)
    if not math.isfinite(value) or value == 0:
        raise ValueError("evaluation value must be finite and nonzero")
    return sum(
        int(coefficient) * value ** int(exponent)
        for exponent, coefficient in polynomial
    )


def multi_point_jones_features(
        word, points=(0.65, 0.8, 1.25, 1.5), strands=None):
    """Return stable exact-polynomial evaluations at fixed nonzero A values."""
    polynomial = jones_polynomial(word, strands=strands)
    features = []
    for point in points:
        value = evaluate_laurent_polynomial(polynomial, point)
        features.append(math.copysign(math.log1p(abs(value)), value))
    return tuple(features)


def format_laurent_polynomial(polynomial):
    terms = []
    for exponent, coefficient in sorted(polynomial, reverse=True):
        if coefficient == 0:
            continue
        terms.append(f"{coefficient}*A^{exponent}")
    return " + ".join(terms).replace("+ -", "- ") or "0"


def jones_nontriviality_certificate(word, strands=None):
    """Certify non-unknottedness only when the exact polynomial is non-unit."""
    polynomial = jones_polynomial(word, strands=strands)
    if polynomial == ((0, 1),):
        return None
    return {
        "type": "nontrivial_jones_polynomial",
        "normalization": "Kauffman_A_with_unknot_equal_to_one",
        "polynomial": [
            {"exponent": exponent, "coefficient": coefficient}
            for exponent, coefficient in polynomial
        ],
        "formatted": format_laurent_polynomial(polynomial),
        "meaning": (
            "the closure cannot be the unknot because its normalized Jones "
            "polynomial is not one"
        ),
    }
