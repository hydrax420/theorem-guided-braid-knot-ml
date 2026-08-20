"""Analytic enhanced Yang--Baxter representation used to verify Jones data."""

from __future__ import annotations

import math

import torch


def _validate_q(q):
    q = float(q)
    if not math.isfinite(q) or q <= 0:
        raise ValueError("q must be finite and positive")
    return q


def hecke_r_matrix(q, dtype=torch.float64, device=None):
    """Return the checked fundamental U_q(sl2) braid R-matrix."""
    q = _validate_q(q)
    return torch.tensor([
        [q, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, q - q ** -1, 0.0],
        [0.0, 0.0, 0.0, q],
    ], dtype=dtype, device=device)


def turaev_enhancement(q, dtype=torch.float64, device=None):
    q = _validate_q(q)
    return {
        "mu": torch.diag(torch.tensor(
            [q, q ** -1], dtype=dtype, device=device)),
        "alpha": q ** 2,
        "beta": 1.0,
    }


def _partial_trace_second(operator):
    if operator.shape != (4, 4):
        raise ValueError("operator must act on a two-dimensional tensor square")
    tensor = operator.reshape(2, 2, 2, 2)
    return torch.einsum("abcb->ac", tensor)


def enhancement_residuals(q):
    """Audit YBE, Hecke, inverse, far and both enhancement identities."""
    q = _validate_q(q)
    identity_2 = torch.eye(2, dtype=torch.float64)
    identity_4 = torch.eye(4, dtype=torch.float64)
    r_matrix = hecke_r_matrix(q)
    inverse = torch.linalg.inv(r_matrix)
    r12 = torch.kron(r_matrix, identity_2)
    r23 = torch.kron(identity_2, r_matrix)
    enhancement = turaev_enhancement(q)
    mu = enhancement["mu"]
    mu_square = torch.kron(mu, mu)
    identity_mu = torch.kron(identity_2, mu)
    positive_partial = _partial_trace_second(r_matrix @ identity_mu)
    negative_partial = _partial_trace_second(inverse @ identity_mu)
    r1 = torch.kron(torch.kron(r_matrix, identity_2), identity_2)
    r3 = torch.kron(torch.kron(identity_2, identity_2), r_matrix)

    def residual(value):
        return float(torch.linalg.matrix_norm(value, ord="fro").item())

    return {
        "yang_baxter": residual(r12 @ r23 @ r12 - r23 @ r12 @ r23),
        "hecke": residual(
            (r_matrix - q * identity_4)
            @ (r_matrix + q ** -1 * identity_4)),
        "inverse": residual(r_matrix @ inverse - identity_4),
        "enhancement_commutator": residual(
            r_matrix @ mu_square - mu_square @ r_matrix),
        "positive_partial_trace": residual(
            positive_partial
            - enhancement["alpha"] * enhancement["beta"] * identity_2),
        "negative_partial_trace": residual(
            negative_partial
            - enhancement["alpha"] ** -1
            * enhancement["beta"] * identity_2),
        "far_commutation": residual(r1 @ r3 - r3 @ r1),
    }


def _kronecker_all(operators):
    result = torch.ones((1, 1), dtype=torch.float64)
    for operator in operators:
        result = torch.kron(result, operator)
    return result


def local_r_operator(strands, generator, q):
    strands = int(strands)
    generator = int(generator)
    if strands < 2 or generator == 0 or abs(generator) >= strands:
        raise ValueError("invalid local R generator")
    identity = torch.eye(2, dtype=torch.float64)
    positive = hecke_r_matrix(q)
    local = positive if generator > 0 else torch.linalg.inv(positive)
    index = abs(generator)
    return _kronecker_all([
        *([identity] * (index - 1)),
        local,
        *([identity] * (strands - index - 1)),
    ])


def enhanced_markov_invariant(
        word, strands, q, maximum_dense_dimension=1024):
    """Evaluate the normalized enhanced trace for independent cross-checks."""
    word = tuple(int(generator) for generator in word)
    strands = int(strands)
    q = _validate_q(q)
    if strands < 1:
        raise ValueError("strands must be positive")
    if any(generator == 0 or abs(generator) >= strands for generator in word):
        raise ValueError("word is invalid for its braid index")
    dimension = 2 ** strands
    if dimension > maximum_dense_dimension:
        raise ValueError("dense enhanced-R audit dimension exceeds limit")
    representation = torch.eye(dimension, dtype=torch.float64)
    for generator in word:
        representation = representation @ local_r_operator(
            strands, generator, q)
    mu = turaev_enhancement(q)["mu"]
    weighted = representation @ _kronecker_all([mu] * strands)
    writhe = sum(1 if generator > 0 else -1 for generator in word)
    raw = q ** (-2 * writhe) * torch.trace(weighted)
    return float((raw / (q + q ** -1)).item())
