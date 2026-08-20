"""Data-free complex search on the 4x4 constant YBE/Hecke landscape.

Every learned operator is ``matrix_exp(A)`` and is therefore invertible during
optimization.  The only optimized residuals are the braided Yang--Baxter and
Hecke equations.  SciPy's Levenberg--Marquardt implementation polishes every
SGD endpoint using the same residual vector.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
import torch

from .hietarinta import (
    CLASS_LABELS,
    CLASS_PARAMETERS,
    DEFAULT_PARAMETERS,
    braided_representative,
    convention_audit,
    discrete_variants,
    permutation_operator,
)


SCHEMA_VERSION = "hietarinta-ybe-landscape-v1"
EXACT_RESIDUAL_TOLERANCE = 1e-9
INVERTIBILITY_TOLERANCE = 1e-9


@dataclass(frozen=True)
class SearchConfig:
    restarts: int = 1024
    seed: int = 271828
    adam_steps: int = 800
    learning_rate: float = 0.025
    initialization_scale: float = 0.55
    log_q_scale: float = 0.35
    polish_max_nfev: int = 240
    polish_workers: int = 8
    class_match_starts: int = 4
    class_match_max_nfev: int = 500
    exact_tolerance: float = EXACT_RESIDUAL_TOLERANCE
    intertwiner_tolerance: float = 2e-7
    spectrum_prefilter_tolerance: float = 2e-3

    def __post_init__(self):
        if self.restarts < 1:
            raise ValueError("restarts must be positive")
        if self.adam_steps < 1 or self.polish_max_nfev < 1:
            raise ValueError("optimization budgets must be positive")
        if self.learning_rate <= 0 or self.initialization_scale <= 0:
            raise ValueError("optimizer scales must be positive")
        if self.polish_workers < 1 or self.class_match_starts < 1:
            raise ValueError("worker/start counts must be positive")


def _complex_from_parts(real, imaginary):
    return torch.complex(real, imaginary).to(torch.complex128)


def _torch_decode(parameters):
    """Map 34 real parameters to an invertible complex R and nonzero q."""
    if parameters.ndim != 2 or parameters.shape[1] != 34:
        raise ValueError("parameters must have shape (batch, 34)")
    real = parameters[:, :16].reshape(-1, 4, 4)
    imaginary = parameters[:, 16:32].reshape(-1, 4, 4)
    logarithm = _complex_from_parts(real, imaginary)
    matrix = torch.matrix_exp(logarithm)
    log_q = torch.complex(parameters[:, 32], parameters[:, 33])
    q = torch.exp(log_q).to(torch.complex128)
    return matrix, q


def _batched_kron_left(matrices, identity):
    return torch.einsum(
        "bij,kl->bikjl", matrices, identity).reshape(-1, 8, 8)


def _batched_kron_right(identity, matrices):
    return torch.einsum(
        "ij,bkl->bikjl", identity, matrices).reshape(-1, 8, 8)


def _torch_residuals(matrix, q):
    identity_2 = torch.eye(
        2, dtype=torch.complex128, device=matrix.device)
    identity_4 = torch.eye(
        4, dtype=torch.complex128, device=matrix.device).expand(
            matrix.shape[0], -1, -1)
    r12 = _batched_kron_left(matrix, identity_2)
    r23 = _batched_kron_right(identity_2, matrix)
    ybe = r12 @ r23 @ r12 - r23 @ r12 @ r23
    hecke = ((matrix - q[:, None, None] * identity_4)
             @ (matrix + q.reciprocal()[:, None, None] * identity_4))
    return ybe, hecke


def _torch_losses(matrix, q):
    ybe, hecke = _torch_residuals(matrix, q)
    ybe_loss = ybe.abs().square().mean(dim=(-2, -1))
    hecke_loss = hecke.abs().square().mean(dim=(-2, -1))
    return ybe_loss + hecke_loss, ybe_loss, hecke_loss


def _numpy_decode(parameters):
    parameters = np.asarray(parameters, dtype=np.float64)
    logarithm = (parameters[:16] + 1j * parameters[16:32]).reshape(4, 4)
    matrix = expm(logarithm).astype(np.complex128)
    q = np.exp(parameters[32] + 1j * parameters[33])
    return matrix, complex(q)


def _numpy_equation_matrices(matrix, q):
    identity_2 = np.eye(2, dtype=np.complex128)
    identity_4 = np.eye(4, dtype=np.complex128)
    r12 = np.kron(matrix, identity_2)
    r23 = np.kron(identity_2, matrix)
    ybe = r12 @ r23 @ r12 - r23 @ r12 @ r23
    hecke = ((matrix - q * identity_4)
             @ (matrix + (1.0 / q) * identity_4))
    return ybe, hecke


def _real_vector(*arrays):
    values = []
    for array in arrays:
        flat = np.asarray(array, dtype=np.complex128).reshape(-1)
        values.extend((flat.real, flat.imag))
    return np.concatenate(values).astype(np.float64)


def equation_residual_vector(parameters):
    matrix, q = _numpy_decode(parameters)
    return _real_vector(*_numpy_equation_matrices(matrix, q))


def equation_metrics(matrix, q):
    ybe, hecke = _numpy_equation_matrices(matrix, q)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    return {
        "ybe_frobenius": float(np.linalg.norm(ybe)),
        "ybe_max_absolute": float(np.max(np.abs(ybe))),
        "hecke_frobenius": float(np.linalg.norm(hecke)),
        "hecke_max_absolute": float(np.max(np.abs(hecke))),
        "minimum_singular_value": float(np.min(singular_values)),
        "condition_number": float(np.max(singular_values) /
                                  np.min(singular_values)),
        "absolute_determinant": float(abs(np.linalg.det(matrix))),
    }


def _serialize_complex(value):
    value = np.asarray(value)
    if value.ndim == 0:
        scalar = complex(value)
        return [float(scalar.real), float(scalar.imag)]
    return np.stack((value.real, value.imag), axis=-1).tolist()


def _deserialize_complex(value):
    value = np.asarray(value, dtype=np.float64)
    return value[..., 0] + 1j * value[..., 1]


def optimize_restarts(config, progress=True):
    """Run all independent Adam restarts in one complex128 batch."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)
    parameters = torch.empty(
        config.restarts, 34, dtype=torch.float64)
    parameters[:, :32].normal_(
        mean=0.0, std=config.initialization_scale, generator=generator)
    parameters[:, 32].normal_(
        mean=0.0, std=config.log_q_scale, generator=generator)
    parameters[:, 33].uniform_(
        -math.pi, math.pi, generator=generator)
    parameters.requires_grad_(True)
    optimizer = torch.optim.Adam([parameters], lr=config.learning_rate)
    started = time.monotonic()
    for step in range(config.adam_steps):
        optimizer.zero_grad(set_to_none=True)
        matrix, q = _torch_decode(parameters)
        losses, _, _ = _torch_losses(matrix, q)
        losses.sum().backward()
        optimizer.step()
        with torch.no_grad():
            # These are numerical trust-region projections on the invertible
            # parametrization, not extra objective terms.
            parameters[:, :32].clamp_(-4.0, 4.0)
            parameters[:, 32].clamp_(-3.0, 3.0)
            parameters[:, 33].remainder_(2.0 * math.pi)
        if progress and (step == 0 or (step + 1) % 100 == 0):
            exact = int((losses.detach() < config.exact_tolerance ** 2).sum())
            print(json.dumps({
                "stage": "adam", "step": step + 1,
                "median_loss": float(losses.detach().median()),
                "best_loss": float(losses.detach().min()),
                "below_squared_tolerance": exact,
                "elapsed_seconds": time.monotonic() - started,
            }), flush=True)
    with torch.no_grad():
        matrix, q = _torch_decode(parameters)
        losses, ybe_losses, hecke_losses = _torch_losses(matrix, q)
    return {
        "parameters": parameters.detach().cpu().numpy(),
        "matrices": matrix.detach().cpu().numpy(),
        "q": q.detach().cpu().numpy(),
        "loss": losses.detach().cpu().numpy(),
        "ybe_loss": ybe_losses.detach().cpu().numpy(),
        "hecke_loss": hecke_losses.detach().cpu().numpy(),
        "elapsed_seconds": time.monotonic() - started,
    }


def _jacobian_summary(jacobian):
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    scale = singular_values[0] if singular_values.size else 0.0
    default_tolerance = (max(jacobian.shape) * np.finfo(float).eps * scale)
    rank = int(np.sum(singular_values > default_tolerance))
    stable_rank = int(np.sum(singular_values > max(1e-8 * scale, 1e-12)))
    return {
        "rows": int(jacobian.shape[0]),
        "columns": int(jacobian.shape[1]),
        "rank": rank,
        "nullity": int(jacobian.shape[1] - rank),
        "rank_relative_1e-8": stable_rank,
        "nullity_relative_1e-8": int(jacobian.shape[1] - stable_rank),
        "largest_singular_value": float(singular_values[0]),
        "smallest_singular_value": float(singular_values[-1]),
        "default_tolerance": float(default_tolerance),
        "singular_values": singular_values.tolist(),
    }


def polish_candidate(index, parameters, config):
    """Polish one endpoint with LM and retain its equation Jacobian."""
    initial_matrix, initial_q = _numpy_decode(parameters)
    initial_metrics = equation_metrics(initial_matrix, initial_q)
    result = least_squares(
        equation_residual_vector,
        np.asarray(parameters, dtype=np.float64),
        method="lm",
        max_nfev=config.polish_max_nfev,
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-13,
    )
    matrix, q = _numpy_decode(result.x)
    metrics = equation_metrics(matrix, q)
    maximum_residual = max(
        metrics["ybe_max_absolute"], metrics["hecke_max_absolute"])
    exact = (
        maximum_residual < config.exact_tolerance
        and metrics["minimum_singular_value"] > INVERTIBILITY_TOLERANCE)
    return {
        "restart": int(index),
        "raw_endpoint": {
            "parameters": np.asarray(parameters, dtype=np.float64).tolist(),
            "q": _serialize_complex(initial_q),
            "matrix": _serialize_complex(initial_matrix),
            "metrics": initial_metrics,
        },
        "polish": {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "evaluations": int(result.nfev),
            "cost": float(result.cost),
            "optimality": float(result.optimality),
            "metrics": metrics,
            "maximum_equation_residual": float(maximum_residual),
            "exact_invertible_zero": bool(exact),
        },
        "jacobian": _jacobian_summary(result.jac),
        "parameters": result.x.tolist(),
        "q": _serialize_complex(q),
        "matrix": _serialize_complex(matrix),
    }


def polish_all(raw, config, progress=True):
    """Apply LM to every endpoint, including obvious trivial basins."""
    started = time.monotonic()
    arguments = [
        (index, raw["parameters"][index], config)
        for index in range(config.restarts)
    ]

    def invoke(argument):
        return polish_candidate(*argument)

    if config.polish_workers == 1:
        records = [invoke(argument) for argument in arguments]
    else:
        with ThreadPoolExecutor(max_workers=config.polish_workers) as executor:
            records = list(executor.map(invoke, arguments))
    if progress:
        exact = sum(record["polish"]["exact_invertible_zero"]
                    for record in records)
        print(json.dumps({
            "stage": "lm_complete", "candidates": len(records),
            "exact_invertible_zeros": exact,
            "elapsed_seconds": time.monotonic() - started,
        }), flush=True)
    return records, time.monotonic() - started


def projective_matrix_distance(first, second):
    """Distance after the optimal unrestricted complex scalar rescaling."""
    first = np.asarray(first, dtype=np.complex128).reshape(-1)
    second = np.asarray(second, dtype=np.complex128).reshape(-1)
    denominator = np.vdot(first, first).real
    if denominator <= 0 or np.linalg.norm(second) == 0:
        return math.inf, 0j
    scalar = np.vdot(first, second) / denominator
    distance = np.linalg.norm(scalar * first - second) / np.linalg.norm(second)
    return float(distance), complex(scalar)


def projective_spectrum_distance(first, second):
    """Permutation-invariant projective eigenvalue distance (pre-filter only)."""
    first_values = np.linalg.eigvals(np.asarray(first, dtype=np.complex128))
    second_values = np.linalg.eigvals(np.asarray(second, dtype=np.complex128))
    best = (math.inf, 0j, None)
    for permutation in itertools.permutations(range(4)):
        permuted = first_values[list(permutation)]
        distance, scalar = projective_matrix_distance(
            permuted, second_values)
        if distance < best[0]:
            best = (distance, scalar, permutation)
    return {
        "distance": float(best[0]),
        "scalar": _serialize_complex(best[1]),
        "permutation": list(best[2]),
        "first_eigenvalues": _serialize_complex(first_values),
        "second_eigenvalues": _serialize_complex(second_values),
    }


def _decode_intertwiner(parameters):
    parameters = np.asarray(parameters, dtype=np.float64)
    logarithm = (parameters[:4] + 1j * parameters[4:8]).reshape(2, 2)
    # Scalar Q cancels from Q tensor Q conjugation.  Removing that redundant
    # direction fixes det(Q)=1; the bounded chart prevents LM from exploring
    # numerically singular exp/log representatives of the same projective Q.
    logarithm = 3.0 * np.tanh(logarithm / 3.0)
    logarithm -= 0.5 * np.trace(logarithm) * np.eye(2)
    q_matrix = expm(logarithm).astype(np.complex128)
    log_modulus = 3.0 * np.tanh(parameters[8] / 3.0)
    kappa = complex(np.exp(log_modulus + 1j * parameters[9]))
    return q_matrix, kappa


def _intertwiner_residual(parameters, source, target):
    q_matrix, kappa = _decode_intertwiner(parameters)
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            local = np.kron(q_matrix, q_matrix)
            transformed = kappa * local @ source @ np.linalg.inv(local)
    except np.linalg.LinAlgError:
        return np.full(32, 1e6, dtype=np.float64)
    if not np.isfinite(transformed).all():
        return np.full(32, 1e6, dtype=np.float64)
    return _real_vector((transformed - target) / np.linalg.norm(target))


def solve_local_intertwiner(
        source, target, starts=4, seed=0, maximum_evaluations=500,
        include_discrete=True):
    """Prove local-gauge membership numerically after a spectrum pre-filter."""
    source = np.asarray(source, dtype=np.complex128)
    target = np.asarray(target, dtype=np.complex128)
    spectrum = projective_spectrum_distance(source, target)
    source_norm = float(np.linalg.norm(source))
    target_norm = float(np.linalg.norm(target))
    if source_norm == 0 or target_norm == 0:
        raise ValueError("intertwiner inputs must be nonzero")
    normalized_target = target / target_norm
    variants = (discrete_variants(source) if include_discrete
                else {"identity": source})
    variants = {
        name: value / source_norm for name, value in variants.items()}
    unique_variants = {}
    for variant_name, variant in variants.items():
        if not any(np.allclose(variant, existing, rtol=0.0, atol=1e-13)
                   for existing in unique_variants.values()):
            unique_variants[variant_name] = variant
    random = np.random.default_rng(seed)
    best = None
    for variant_name, variant in unique_variants.items():
        for start in range(starts):
            initial = np.zeros(10, dtype=np.float64)
            if start:
                initial[:8] = random.normal(0.0, 0.45, size=8)
            scalar_distance, scalar = projective_matrix_distance(
                variant, normalized_target)
            del scalar_distance
            if scalar != 0:
                requested_log_modulus = math.log(max(abs(scalar), 1e-12))
                requested_log_modulus = float(np.clip(
                    requested_log_modulus, -2.95, 2.95))
                initial[8] = 3.0 * np.arctanh(requested_log_modulus / 3.0)
                initial[9] = np.angle(scalar)
            result = least_squares(
                _intertwiner_residual, initial,
                args=(variant, normalized_target), method="lm",
                max_nfev=maximum_evaluations,
                ftol=1e-13, xtol=1e-13, gtol=1e-13)
            residual = _intertwiner_residual(
                result.x, variant, normalized_target)
            maximum = float(np.max(np.abs(residual)))
            q_matrix, kappa = _decode_intertwiner(result.x)
            record = {
                "variant": variant_name,
                "start": start,
                "success": bool(result.success),
                "evaluations": int(result.nfev),
                "maximum_normalized_residual": maximum,
                "frobenius_normalized_residual": float(np.linalg.norm(residual)),
                "Q": _serialize_complex(q_matrix),
                "absolute_det_Q": float(abs(np.linalg.det(q_matrix))),
                "kappa_normalized": _serialize_complex(kappa),
                "kappa": _serialize_complex(
                    kappa * target_norm / source_norm),
            }
            if best is None or maximum < best["maximum_normalized_residual"]:
                best = record
    return {"spectrum_prefilter": spectrum, "best": best}


def _normalized_distance_to_fixed(matrix, fixed):
    return projective_matrix_distance(fixed, matrix)[0]


def basin_label(matrix, tolerance=2e-7):
    identity_distance = _normalized_distance_to_fixed(matrix, np.eye(4))
    permutation_distance = _normalized_distance_to_fixed(
        matrix, permutation_operator())
    if identity_distance < tolerance:
        label = "scalar_identity"
    elif permutation_distance < tolerance:
        label = "permutation"
    else:
        label = "nontrivial"
    return {
        "label": label,
        "identity_projective_distance": identity_distance,
        "permutation_projective_distance": permutation_distance,
    }


_ANCHOR_PARAMETER = {
    "H3,1": "k", "H2,1": "k", "H2,2": "k", "H2,3": "k",
    "H1,1": "p", "H1,2": "p", "H1,3": "k", "H1,4": "k",
}


def _hecke_spectrum_signature(matrix, q):
    """Use the known Hecke roots to avoid unstable eigenvalue clustering."""
    values = np.linalg.eigvals(np.asarray(matrix, dtype=np.complex128))
    roots = np.asarray([complex(q), -1.0 / complex(q)])
    assignments = np.argmin(abs(values[:, None] - roots[None, :]), axis=1)
    counts = [int(np.sum(assignments == index)) for index in range(2)]
    errors = [float(abs(values[index] - roots[assignments[index]]))
              for index in range(4)]
    root_scale = max(float(np.max(abs(roots))), 1e-12)
    opposite_distance = float(abs(roots[0] + roots[1]) / root_scale)
    return {
        "roots": _serialize_complex(roots),
        "multiplicities": counts,
        "sorted_multiplicities": sorted(counts),
        "maximum_root_assignment_error": max(errors),
        "opposite_root_distance": opposite_distance,
        "eigenvalues": _serialize_complex(values),
    }


def spectral_family_prefilter(matrix, q, tolerance=2e-3):
    """Return only classes whose published spectra can meet the Hecke roots."""
    signature = _hecke_spectrum_signature(matrix, q)
    multiplicities = signature["sorted_multiplicities"]
    opposite = signature["opposite_root_distance"] < tolerance
    eligible = []
    reasons = {}
    if multiplicities == [1, 3]:
        eligible.append("H2,1")
        reasons["H2,1"] = "published multiplicities 3+1 with free root ratio"
        if opposite:
            for label in ("H3,1", "H2,3", "H1,3", "H1,4",
                          "H0,1", "permutation"):
                eligible.append(label)
                reasons[label] = "published 3+1 specialization requires opposite roots"
    elif multiplicities == [2, 2]:
        for label in ("H2,2", "H1,1", "H1,2"):
            eligible.append(label)
            reasons[label] = "published multiplicities 2+2 with free root ratio"
        h02_spectrum = projective_spectrum_distance(
            braided_representative("H0,2"), matrix)
        if h02_spectrum["distance"] < tolerance:
            eligible.append("H0,2")
            reasons["H0,2"] = "fixed published spectrum passed projective prefilter"
        if opposite:
            for label in ("H3,1", "H1,4"):
                eligible.append(label)
                reasons[label] = "published 2+2 specialization requires opposite roots"
    elif multiplicities in ([0, 4], [4, 0]):
        reasons["scalar_identity"] = "all four eigenvalues use one Hecke root"
    else:
        reasons["unresolved"] = "numerical multiplicities do not match an exact Hecke split"
    return {
        "signature": signature,
        "tolerance": tolerance,
        "eligible_labels": eligible,
        "reasons": reasons,
    }


def _family_free_parameter_names(label):
    anchor = _ANCHOR_PARAMETER[label]
    return tuple(name for name in CLASS_PARAMETERS[label] if name != anchor)


def _family_initial_values(label, matrix, q):
    del q
    anchor = _ANCHOR_PARAMETER[label]
    free = _family_free_parameter_names(label)
    anchor_value = complex(DEFAULT_PARAMETERS[label][anchor])
    values = {
        name: complex(DEFAULT_PARAMETERS[label][name]) / anchor_value
        for name in free
    }
    eigenvalues = np.linalg.eigvals(matrix)
    # Use the majority/minority spectral ratio when the family exposes it.
    rounded = []
    for value in eigenvalues:
        for group in rounded:
            if abs(value - group[0]) < 1e-5 * max(1.0, abs(value)):
                group.append(value)
                break
        else:
            rounded.append([value])
    rounded.sort(key=len, reverse=True)
    if len(rounded) >= 2:
        majority = sum(rounded[0]) / len(rounded[0])
        minority = sum(rounded[1]) / len(rounded[1])
        ratio = minority / majority if majority != 0 else -1.0
        if label in ("H2,1", "H2,2"):
            values["p"] = 1.0 + 0j
            values["q"] = -ratio
        elif label == "H1,1":
            values["q"] = np.sqrt(-ratio)
        elif label == "H1,2":
            values["q"] = -ratio
    return values


def _decode_family_variables(label, variables):
    free_names = _family_free_parameter_names(label)
    count = len(free_names)
    values = {_ANCHOR_PARAMETER[label]: 1.0 + 0j}
    values.update({
        name: complex(variables[index], variables[count + index])
        for index, name in enumerate(free_names)
    })
    q_matrix, kappa = _decode_intertwiner(variables[2 * count:])
    return values, q_matrix, kappa


def _family_residual(variables, label, variant_name, target):
    try:
        values, q_matrix, kappa = _decode_family_variables(label, variables)
        canonical = braided_representative(label, values)
        source = discrete_variants(canonical)[variant_name]
        source_norm = np.linalg.norm(source)
        if source_norm == 0:
            return np.full(32, 1e6, dtype=np.float64)
        source = source / source_norm
        with np.errstate(over="ignore", invalid="ignore"):
            local = np.kron(q_matrix, q_matrix)
            transformed = kappa * local @ source @ np.linalg.inv(local)
    except (FloatingPointError, OverflowError, ValueError, np.linalg.LinAlgError):
        return np.full(32, 1e6, dtype=np.float64)
    if not np.isfinite(transformed).all():
        return np.full(32, 1e6, dtype=np.float64)
    return _real_vector((transformed - target) / np.linalg.norm(target))


def solve_family_intertwiner(
        label, target, starts=4, seed=0, maximum_evaluations=500):
    """Fit family parameters and prove membership with a local intertwiner."""
    if label not in _ANCHOR_PARAMETER:
        source = braided_representative(label)
        return solve_local_intertwiner(
            source, target, starts=starts, seed=seed,
            maximum_evaluations=maximum_evaluations)
    target = np.asarray(target, dtype=np.complex128)
    original_target = target
    target_norm = float(np.linalg.norm(target))
    if target_norm == 0:
        raise ValueError("family target must be nonzero")
    target = target / target_norm
    free_names = _family_free_parameter_names(label)
    count = len(free_names)
    initial_values = _family_initial_values(label, target, None)
    random = np.random.default_rng(seed)
    best = None
    for variant_name in discrete_variants(
            braided_representative(label)).keys():
        for start in range(starts):
            initial = np.zeros(2 * count + 10, dtype=np.float64)
            for index, name in enumerate(free_names):
                value = initial_values[name]
                initial[index] = value.real
                initial[count + index] = value.imag
            if start:
                initial[:2 * count] += random.normal(
                    0.0, 0.65, size=2 * count)
                initial[2 * count:2 * count + 8] = random.normal(
                    0.0, 0.35, size=8)
            initial_canonical = braided_representative(
                label, _decode_family_variables(label, initial)[0])
            initial_canonical = discrete_variants(
                initial_canonical)[variant_name]
            _, scalar = projective_matrix_distance(
                initial_canonical, target)
            if scalar != 0:
                requested_log_modulus = float(np.clip(
                    math.log(max(abs(scalar), 1e-12)), -2.95, 2.95))
                initial[2 * count + 8] = (
                    3.0 * np.arctanh(requested_log_modulus / 3.0))
                initial[2 * count + 9] = np.angle(scalar)
            result = least_squares(
                _family_residual, initial,
                args=(label, variant_name, target), method="lm",
                max_nfev=maximum_evaluations,
                ftol=1e-13, xtol=1e-13, gtol=1e-13)
            residual = _family_residual(
                result.x, label, variant_name, target)
            maximum = float(np.max(np.abs(residual)))
            values, q_matrix, kappa = _decode_family_variables(
                label, result.x)
            fitted = discrete_variants(
                braided_representative(label, values))[variant_name]
            fitted_norm = float(np.linalg.norm(fitted))
            record = {
                "label": label,
                "variant": variant_name,
                "start": start,
                "success": bool(result.success),
                "evaluations": int(result.nfev),
                "maximum_normalized_residual": maximum,
                "frobenius_normalized_residual": float(np.linalg.norm(residual)),
                "parameters": {key: _serialize_complex(value)
                               for key, value in values.items()},
                "Q": _serialize_complex(q_matrix),
                "absolute_det_Q": float(abs(np.linalg.det(q_matrix))),
                "kappa_normalized": _serialize_complex(kappa),
                "kappa": _serialize_complex(
                    kappa * target_norm / fitted_norm),
                "fitted_spectrum": projective_spectrum_distance(
                    fitted, original_target),
            }
            if best is None or maximum < best["maximum_normalized_residual"]:
                best = record
    return {"best": best}


def assign_hietarinta_class(matrix, q, config, seed=0):
    """Spectrum pre-filter, then local-Q confirmation for every eligible family."""
    prefilter = spectral_family_prefilter(
        matrix, q, tolerance=config.spectrum_prefilter_tolerance)
    attempts = {}
    confirmed = []
    for offset, label in enumerate(prefilter["eligible_labels"]):
        solved = solve_family_intertwiner(
            label, matrix, starts=config.class_match_starts,
            seed=seed + 1009 * (offset + 1),
            maximum_evaluations=config.class_match_max_nfev)
        attempts[label] = solved["best"]
        if (solved["best"] is not None
                and solved["best"]["maximum_normalized_residual"]
                < config.intertwiner_tolerance
                and solved["best"]["absolute_det_Q"]
                > INVERTIBILITY_TOLERANCE):
            confirmed.append(label)
    if len(confirmed) == 1:
        verdict = "unique_family"
    elif len(confirmed) > 1:
        verdict = "boundary_intersection"
    else:
        verdict = "unassigned"
    return {
        "prefilter": prefilter,
        "attempts": attempts,
        "confirmed_labels": confirmed,
        "verdict": verdict,
    }


def cluster_exact_candidates(records, config):
    """Cluster only after spectrum filtering and a successful local-Q solve."""
    clusters = []
    for record in records:
        if not record["polish"]["exact_invertible_zero"]:
            record["cluster"] = {"cluster_id": None, "reason": "not_exact"}
            continue
        matrix = _deserialize_complex(record["matrix"])
        joined = False
        for cluster in clusters:
            representative = _deserialize_complex(cluster["representative_matrix"])
            spectrum = projective_spectrum_distance(representative, matrix)
            if spectrum["distance"] >= config.spectrum_prefilter_tolerance:
                continue
            direct_distance, direct_scalar = projective_matrix_distance(
                representative, matrix)
            if direct_distance < config.intertwiner_tolerance:
                best = {
                    "variant": "identity",
                    "method": "analytic local solution Q=I after spectrum prefilter",
                    "start": None,
                    "success": True,
                    "evaluations": 0,
                    "maximum_normalized_residual": direct_distance,
                    "frobenius_normalized_residual": direct_distance,
                    "Q": _serialize_complex(np.eye(2, dtype=np.complex128)),
                    "absolute_det_Q": 1.0,
                    "kappa": _serialize_complex(direct_scalar),
                }
            else:
                proof = solve_local_intertwiner(
                    representative, matrix,
                    starts=config.class_match_starts,
                    seed=config.seed + record["restart"] * 7919,
                    maximum_evaluations=config.class_match_max_nfev)
                best = proof["best"]
            if (best["maximum_normalized_residual"]
                    < config.intertwiner_tolerance
                    and best["absolute_det_Q"] > INVERTIBILITY_TOLERANCE):
                cluster["members"].append(record["restart"])
                record["cluster"] = {
                    "cluster_id": cluster["cluster_id"],
                    "spectrum_prefilter": spectrum,
                    "local_intertwiner_confirmation": best,
                }
                joined = True
                break
        if not joined:
            cluster_id = len(clusters)
            clusters.append({
                "cluster_id": cluster_id,
                "representative_restart": record["restart"],
                "representative_matrix": record["matrix"],
                "members": [record["restart"]],
            })
            record["cluster"] = {
                "cluster_id": cluster_id,
                "spectrum_prefilter": None,
                "local_intertwiner_confirmation": (
                    "representative; no membership comparison required"),
            }
    return clusters


def reanalyze_saved_report(report):
    """Recompute summaries/clusters without changing any learned endpoint."""
    config = SearchConfig(**report["config"])
    records = report["restarts"]
    report["summary"] = _summary(records)
    clusters = cluster_exact_candidates(records, config)
    report["clustering"] = {
        "cluster_count": len(clusters),
        "singleton_count": sum(len(cluster["members"]) == 1
                               for cluster in clusters),
        "clusters": clusters,
        "reanalyzed_without_rerunning_optimization": True,
    }
    return report


def _summary(records):
    exact = [record for record in records
             if record["polish"]["exact_invertible_zero"]]
    basins = {}
    ranks = {}
    for record in records:
        matrix = _deserialize_complex(record["matrix"])
        basin = basin_label(matrix)
        record["basin"] = basin
        basins[basin["label"]] = basins.get(basin["label"], 0) + 1
        if record["polish"]["exact_invertible_zero"]:
            rank = str(record["jacobian"]["rank_relative_1e-8"])
            ranks[rank] = ranks.get(rank, 0) + 1
    total = len(records)
    trivial = basins.get("scalar_identity", 0) + basins.get("permutation", 0)
    return {
        "restart_count": total,
        "lm_polished_count": total,
        "exact_invertible_zero_count": len(exact),
        "exact_invertible_zero_fraction": len(exact) / total,
        "basin_counts_unfiltered": basins,
        "trivial_basin_count_unfiltered": trivial,
        "trivial_basin_fraction_unfiltered": trivial / total,
        "exact_jacobian_rank_relative_1e-8_histogram": ranks,
    }


def run_search(config, classify=True, progress=True):
    audit = convention_audit()
    if not audit["passed"]:
        raise RuntimeError("convention gate failed; refusing to run restarts")
    raw = optimize_restarts(config, progress=progress)
    records, polish_seconds = polish_all(raw, config, progress=progress)
    summary = _summary(records)
    clusters = cluster_exact_candidates(records, config)
    class_histogram = {}
    assignment_verdicts = {}
    if classify:
        for record in records:
            if not record["polish"]["exact_invertible_zero"]:
                continue
            matrix = _deserialize_complex(record["matrix"])
            q = complex(*record["q"])
            basin = record["basin"]["label"]
            if basin == "scalar_identity":
                assignment = {
                    "prefilter": _hecke_spectrum_signature(matrix, q),
                    "attempts": {},
                    "confirmed_labels": ["scalar_identity"],
                    "verdict": "trivial_scalar",
                }
            elif basin == "permutation":
                proof = solve_local_intertwiner(
                    permutation_operator(), matrix,
                    starts=config.class_match_starts,
                    seed=config.seed + record["restart"],
                    maximum_evaluations=config.class_match_max_nfev)
                confirmed = (proof["best"]["maximum_normalized_residual"]
                             < config.intertwiner_tolerance)
                assignment = {
                    "prefilter": proof["spectrum_prefilter"],
                    "attempts": {"permutation": proof["best"]},
                    "confirmed_labels": ["permutation"] if confirmed else [],
                    "verdict": "unique_family" if confirmed else "unassigned",
                }
            else:
                assignment = assign_hietarinta_class(
                    matrix, q, config,
                    seed=config.seed + record["restart"] * 1543)
            record["class_assignment"] = assignment
            assignment_verdicts[assignment["verdict"]] = (
                assignment_verdicts.get(assignment["verdict"], 0) + 1)
            labels = assignment["confirmed_labels"] or ["unassigned"]
            histogram_key = " & ".join(labels)
            class_histogram[histogram_key] = class_histogram.get(
                histogram_key, 0) + 1
    exact_nontrivial = [
        record for record in records
        if record["polish"]["exact_invertible_zero"]
        and record["basin"]["label"] == "nontrivial"]
    unassigned_nontrivial = sum(
        not record.get("class_assignment", {}).get("confirmed_labels")
        for record in exact_nontrivial)
    if config.restarts < 1000:
        verdict = "smoke_only"
    elif unassigned_nontrivial:
        verdict = "class_assignment_incomplete"
    else:
        verdict = "hietarinta_recovery_audit_complete"
    report = {
        "schema_version": SCHEMA_VERSION,
        "verdict": verdict,
        "scientific_question": (
            "Among exact, invertible, complex 4x4 constant braid-form "
            "solutions, does data-free SGD recover a Hietarinta class?"),
        "classification_scope": {
            "field": "complex",
            "matrix_shape": [4, 4],
            "equations": ["braided_YBE", "Hecke"],
            "loss_uses_data": False,
            "equivalence": (
                "complex scalar, (Q tensor Q) local gauge, and Hietarinta "
                "discrete I/II/III symmetries"),
            "spectrum_is_only_a_prefilter": True,
            "singular_solutions_excluded": True,
            "only_polished_exact_zeros_classified": True,
        },
        "config": asdict(config),
        "convention_audit": audit,
        "optimization": {
            "parameterization": "R=matrix_exp(A), q=exp(log_q)",
            "dtype": "complex128",
            "objective_terms_only": ["braided_YBE", "Hecke"],
            "data_examples": 0,
            "adam_elapsed_seconds": raw["elapsed_seconds"],
            "lm_elapsed_seconds": polish_seconds,
            "lm_applied_to_every_candidate": len(records) == config.restarts,
        },
        "summary": summary,
        "class_assignment": {
            "executed": bool(classify),
            "method": (
                "projective spectrum prefilter followed by nonlinear local "
                "Q tensor Q intertwiner solve"),
            "histogram": class_histogram,
            "verdict_counts": assignment_verdicts,
            "confirmed_threshold": config.intertwiner_tolerance,
            "exact_nontrivial_count": len(exact_nontrivial),
            "unassigned_exact_nontrivial_count": unassigned_nontrivial,
        },
        "clustering": {
            "cluster_count": len(clusters),
            "singleton_count": sum(len(cluster["members"]) == 1
                                   for cluster in clusters),
            "clusters": clusters,
        },
        "restarts": records,
    }
    return report


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--restarts", type=int)
    parser.add_argument("--adam-steps", type=int)
    parser.add_argument("--polish-max-nfev", type=int)
    parser.add_argument("--polish-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument(
        "--output", type=Path,
        default=root / "runs" / "topology_v3_hietarinta_ybe_1024.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    defaults = ({"restarts": 16, "adam_steps": 120,
                 "polish_max_nfev": 100, "polish_workers": 1}
                if args.profile == "smoke" else
                {"restarts": 1024, "adam_steps": 800,
                 "polish_max_nfev": 240,
                 "polish_workers": args.polish_workers})
    config = SearchConfig(
        restarts=args.restarts or defaults["restarts"],
        seed=args.seed,
        adam_steps=args.adam_steps or defaults["adam_steps"],
        polish_max_nfev=args.polish_max_nfev or defaults["polish_max_nfev"],
        polish_workers=(defaults["polish_workers"] if args.profile == "smoke"
                        else args.polish_workers),
    )
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    report = run_search(config, progress=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    digest = _sha256(args.output)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "sha256": digest,
        "summary": report["summary"],
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
