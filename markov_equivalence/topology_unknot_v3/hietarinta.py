"""Exact 4x4 Hietarinta representatives and YBE convention utilities.

The matrices below use the *braided* convention of Eq. (2.17) in
Maity--Singh--Padmanabhan--Korepin (JHEP 12 (2024) 067), which reproduces
Hietarinta's invertible two-dimensional classification.  Hietarinta's
original quantum/vertex convention is related by ``check_R = P @ R``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


CLASS_LABELS = (
    "H3,1", "H2,1", "H2,2", "H2,3", "H1,1", "H1,2",
    "H1,3", "H1,4", "H0,1", "H0,2", "permutation",
)

CLASS_PARAMETERS = {
    "H3,1": ("k", "p", "q", "s"),
    "H2,1": ("k", "p", "q"),
    "H2,2": ("k", "p", "q"),
    "H2,3": ("k", "p", "q", "s"),
    "H1,1": ("p", "q"),
    "H1,2": ("p", "q", "k"),
    "H1,3": ("k", "p", "q"),
    "H1,4": ("k", "p", "q"),
    "H0,1": (),
    "H0,2": (),
    "permutation": (),
}

DEFAULT_PARAMETERS = {
    "H3,1": {"k": 2.0, "p": 3.0, "q": 5.0, "s": 7.0},
    "H2,1": {"k": 2.0, "p": 3.0, "q": 5.0},
    "H2,2": {"k": 2.0, "p": 3.0, "q": 5.0},
    "H2,3": {"k": 2.0, "p": 3.0, "q": 5.0, "s": 7.0},
    "H1,1": {"p": 2.0, "q": 3.0},
    "H1,2": {"p": 2.0, "q": 3.0, "k": 5.0},
    "H1,3": {"k": 2.0, "p": 3.0, "q": 5.0},
    "H1,4": {"k": 2.0, "p": 3.0, "q": 5.0},
    "H0,1": {},
    "H0,2": {},
    "permutation": {},
}


def permutation_operator(dtype=np.complex128):
    """Return the flip ``P(x tensor y) = y tensor x`` on C^2 tensor C^2."""
    return np.asarray([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=dtype)


def to_braided(unbraided):
    """Convert Hietarinta's vertex convention using ``check_R = P R``."""
    matrix = np.asarray(unbraided, dtype=np.complex128)
    if matrix.shape != (4, 4):
        raise ValueError("R must be a 4x4 matrix")
    return permutation_operator() @ matrix


def to_unbraided(braided):
    """Invert ``check_R = P R``; ``P^-1 = P``."""
    matrix = np.asarray(braided, dtype=np.complex128)
    if matrix.shape != (4, 4):
        raise ValueError("check_R must be a 4x4 matrix")
    return permutation_operator() @ matrix


def braided_ybe_residual(matrix):
    """Return check_R12 check_R23 check_R12 - check_R23 check_R12 check_R23."""
    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.shape != (4, 4):
        raise ValueError("check_R must be a 4x4 matrix")
    identity = np.eye(2, dtype=np.complex128)
    r12 = np.kron(matrix, identity)
    r23 = np.kron(identity, matrix)
    return r12 @ r23 @ r12 - r23 @ r12 @ r23


def unbraided_ybe_residual(matrix):
    """Return R12 R13 R23 - R23 R13 R12 in the vertex convention."""
    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.shape != (4, 4):
        raise ValueError("R must be a 4x4 matrix")
    identity = np.eye(2, dtype=np.complex128)
    r12 = np.kron(matrix, identity)
    r23 = np.kron(identity, matrix)
    p23 = np.kron(identity, permutation_operator())
    r13 = p23 @ r12 @ p23
    return r12 @ r13 @ r23 - r23 @ r13 @ r12


def _parameters(label, values):
    if label not in CLASS_PARAMETERS:
        raise KeyError(f"unknown Hietarinta class {label!r}")
    expected = CLASS_PARAMETERS[label]
    supplied = DEFAULT_PARAMETERS[label] if values is None else values
    if not isinstance(supplied, Mapping):
        supplied = dict(zip(expected, supplied, strict=True))
    missing = set(expected).difference(supplied)
    extra = set(supplied).difference(expected)
    if missing or extra:
        raise ValueError(
            f"{label} parameters mismatch: missing={sorted(missing)}, "
            f"extra={sorted(extra)}")
    return {name: complex(supplied[name]) for name in expected}


def braided_representative(label, parameters=None):
    """Return one source-normalized braided representative of a class."""
    values = _parameters(label, parameters)
    if label == "permutation":
        return permutation_operator()
    if label == "H0,1":
        return np.asarray([
            [1, 0, 0, 1], [0, 0, -1, 0],
            [0, -1, 0, 0], [0, 0, 0, 1],
        ], dtype=np.complex128)
    if label == "H0,2":
        return np.asarray([
            [1, 0, 0, 1], [0, 1, 1, 0],
            [0, -1, 1, 0], [-1, 0, 0, 1],
        ], dtype=np.complex128)

    k = values.get("k")
    p = values.get("p")
    q = values.get("q")
    s = values.get("s")
    if label == "H3,1":
        rows = [[k, 0, 0, 0], [0, 0, p, 0],
                [0, q, 0, 0], [0, 0, 0, s]]
    elif label == "H2,1":
        rows = [[k * k, 0, 0, 0], [0, k * k - p * q, k * p, 0],
                [0, k * q, 0, 0], [0, 0, 0, k * k]]
    elif label == "H2,2":
        rows = [[k * k, 0, 0, 0], [0, k * k - p * q, k * p, 0],
                [0, k * q, 0, 0], [0, 0, 0, -p * q]]
    elif label == "H2,3":
        rows = [[k, p, q, s], [0, 0, k, p],
                [0, k, 0, q], [0, 0, 0, k]]
    elif label == "H1,1":
        rows = [
            [p * p + 2 * p * q - q * q, 0, 0, p * p - q * q],
            [0, p * p - q * q, p * p + q * q, 0],
            [0, p * p + q * q, p * p - q * q, 0],
            [p * p - q * q, 0, 0, p * p - 2 * p * q - q * q],
        ]
    elif label == "H1,2":
        rows = [[p, 0, 0, k], [0, p - q, p, 0],
                [0, q, 0, 0], [0, 0, 0, -q]]
    elif label == "H1,3":
        rows = [[k * k, -k * p, k * p, p * q],
                [0, 0, k * k, k * q],
                [0, k * k, 0, -k * q], [0, 0, 0, k * k]]
    elif label == "H1,4":
        rows = [[0, 0, 0, p], [0, k, 0, 0],
                [0, 0, k, 0], [q, 0, 0, 0]]
    else:  # guarded by _parameters
        raise AssertionError(label)
    return np.asarray(rows, dtype=np.complex128)


def discrete_variants(matrix):
    """Return the non-redundant I/III variants used in class assignment."""
    matrix = np.asarray(matrix, dtype=np.complex128)
    flip = permutation_operator()
    variants = {
        "identity": matrix,
        "I": matrix.T,
        "III": flip @ matrix @ flip,
        "I_x_III": flip @ matrix.T @ flip,
    }
    return variants


def convention_audit():
    """Run the mandatory nontrivial H2,3 conversion/round-trip audit."""
    canonical = braided_representative("H2,3")
    unbraided = to_unbraided(canonical)
    recovered = to_braided(unbraided)
    wrong_round_trip = to_braided(canonical @ permutation_operator())
    metrics = {
        "class": "H2,3",
        "source_equation": "check_R = P @ R",
        "unbraided_ybe_frobenius": float(np.linalg.norm(
            unbraided_ybe_residual(unbraided))),
        "braided_ybe_frobenius": float(np.linalg.norm(
            braided_ybe_residual(recovered))),
        "round_trip_max_absolute_error": float(np.max(np.abs(
            recovered - canonical))),
        "wrong_side_round_trip_error": float(np.linalg.norm(
            wrong_round_trip - canonical)),
    }
    metrics["passed"] = (
        metrics["unbraided_ybe_frobenius"] < 1e-12
        and metrics["braided_ybe_frobenius"] < 1e-12
        and metrics["round_trip_max_absolute_error"] < 1e-12
        and metrics["wrong_side_round_trip_error"] > 1e-3
    )
    return metrics
