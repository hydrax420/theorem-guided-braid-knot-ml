"""Exact, one-sided invariant gates for ordinary-knot comparison.

Equality of these fingerprints never proves that two knots are equivalent.
Inequality of normalized Alexander polynomials does certify inequivalence.
"""

from __future__ import annotations

import math
from functools import lru_cache

import sympy as sym

from core.permutation import num_components


T = sym.Symbol("t")


def _validate_word(word):
    result = tuple(int(generator) for generator in word)
    if not result or any(generator == 0 for generator in result):
        raise ValueError("Alexander fingerprints require a nonempty braid word")
    strands = max(abs(generator) for generator in result) + 1
    if num_components(result, strands) != 1:
        raise ValueError("Alexander gate currently accepts knot closures only")
    return result, strands


@lru_cache(maxsize=None)
def reduced_burau_generator(strands, generator):
    """Return the exact reduced-Burau matrix for one signed generator."""
    strands = int(strands)
    generator = int(generator)
    if strands < 2 or generator == 0 or abs(generator) >= strands:
        raise ValueError("generator is invalid for the requested braid index")
    dimension = strands - 1
    column = abs(generator) - 1
    matrix = sym.eye(dimension)
    if generator > 0:
        matrix[column, column] = -T
        if column > 0:
            matrix[column - 1, column] = T
        if column + 1 < dimension:
            matrix[column + 1, column] = 1
    else:
        matrix[column, column] = -1 / T
        if column > 0:
            matrix[column - 1, column] = 1
        if column + 1 < dimension:
            matrix[column + 1, column] = 1 / T
    return matrix.as_immutable()


def reduced_burau_word(word, strands=None):
    word = tuple(int(generator) for generator in word)
    if not word:
        raise ValueError("Burau evaluation requires a nonempty braid word")
    inferred = max(abs(generator) for generator in word) + 1
    strands = inferred if strands is None else int(strands)
    if strands < inferred:
        raise ValueError("braid index is too small for the word")
    matrix = sym.eye(strands - 1)
    for generator in word:
        matrix = matrix * reduced_burau_generator(strands, generator)
    return matrix


def _normalized_laurent_coefficients(expression):
    """Remove the Alexander unit ambiguity ±t^k exactly."""
    numerator, denominator = map(
        sym.expand, sym.fraction(sym.cancel(expression)))
    denominator_poly = sym.Poly(denominator, T)
    if len(denominator_poly.terms()) != 1:
        raise ArithmeticError(
            f"Alexander denominator is not a monomial: {denominator}")
    denominator_coefficient = denominator_poly.LC()
    numerator_poly = sym.Poly(numerator, T)
    coefficients = []
    for coefficient in reversed(numerator_poly.all_coeffs()):
        quotient = sym.Rational(coefficient, denominator_coefficient)
        if quotient.q != 1:
            raise ArithmeticError(
                "Alexander normalization produced a nonintegral coefficient")
        coefficients.append(int(quotient))
    while coefficients and coefficients[0] == 0:
        coefficients.pop(0)
    while coefficients and coefficients[-1] == 0:
        coefficients.pop()
    if not coefficients:
        raise ArithmeticError("Alexander polynomial vanished for a knot")
    if coefficients[0] < 0:
        coefficients = [-coefficient for coefficient in coefficients]
    content = math.gcd(*map(abs, coefficients))
    if content != 1 or abs(sum(coefficients)) != 1:
        raise ArithmeticError(
            "Alexander polynomial failed knot normalization checks")
    return tuple(coefficients)


@lru_cache(maxsize=65_536)
def _alexander_fingerprint_cached(word):
    word, strands = _validate_word(word)
    burau = reduced_burau_word(word, strands)
    denominator = sum(T ** power for power in range(strands))
    expression = sym.cancel(
        (sym.eye(strands - 1) - burau).det(method="domain-ge")
        / denominator)
    return _normalized_laurent_coefficients(expression)


def alexander_fingerprint(word):
    """Return unit-normalized coefficients in increasing exponent order."""
    return _alexander_fingerprint_cached(tuple(int(g) for g in word))


def alexander_feature_from_fingerprint(fingerprint, width=31):
    """Turn an exact fingerprint into bounded fixed-width neural features."""
    fingerprint = tuple(int(coefficient) for coefficient in fingerprint)
    if len(fingerprint) > width:
        raise ValueError(
            f"Alexander fingerprint has {len(fingerprint)} coefficients; "
            f"feature width is {width}")
    signed_logs = [
        math.copysign(math.log1p(abs(coefficient)), coefficient)
        if coefficient else 0.0
        for coefficient in fingerprint
    ]
    determinant = abs(sum(
        coefficient * ((-1) ** exponent)
        for exponent, coefficient in enumerate(fingerprint)))
    return signed_logs + [0.0] * (width - len(signed_logs)) + [
        len(fingerprint) / width,
        math.log1p(determinant),
    ]


def alexander_feature_vector(word, width=31):
    """Return bounded numeric features while retaining the exact fingerprint."""
    return alexander_feature_from_fingerprint(
        alexander_fingerprint(word), width=width)


def alexander_inequality_gate(word_a, word_b):
    """One-sided decision: inequality certifies different; equality abstains."""
    fingerprint_a = alexander_fingerprint(word_a)
    fingerprint_b = alexander_fingerprint(word_b)
    unequal = fingerprint_a != fingerprint_b
    return {
        "decision": "different knots" if unequal else "unresolved",
        "certified_different": unequal,
        "reason": (
            "normalized Alexander polynomials differ"
            if unequal else
            "Alexander equality is necessary but not sufficient"
        ),
        "fingerprint_a": list(fingerprint_a),
        "fingerprint_b": list(fingerprint_b),
    }
