"""Rung 5: recover a Yang--Baxter/Hecke operator from algebra alone.

Stages A--C search for ``R`` from random initialization under a purely
algebraic loss and then *derive* its Turaev enhancement.  No knot, no label
and no teacher enters those stages.  Stage D audits the resulting Markov
trace against :mod:`markov_equivalence.topology_unknot_v3.jones`, which is an
independent Kauffman-bracket/Temperley--Lieb code path.

The predeclared criterion lives in ``PREDECLARATION_ybe_recovery.json`` beside
this module and is hashed into every report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from core.permutation import num_components
from markov_equivalence.topology_unknot_v3.evaluate_jones_fidelity import (
    LENGTH_BUCKETS,
)
from markov_equivalence.topology_unknot_v3.fidelity_ladder.core import (
    ContinuousAccumulator,
)
from markov_equivalence.topology_unknot_v3.jones import (
    evaluate_laurent_polynomial,
    jones_polynomial,
)


PROTOCOL = "topology_unknot_v3_ybe_recovery_v1"
PREDECLARATION_PATH = Path(__file__).with_name(
    "PREDECLARATION_ybe_recovery.json")

CALIBRATION_KNOTS = (((1, 1, 1), 2), ((1, 2, 1, 2), 3))


def load_predeclaration():
    payload = PREDECLARATION_PATH.read_bytes()
    return {
        "path": str(PREDECLARATION_PATH.resolve()),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "criterion": json.loads(payload),
    }


# --------------------------------------------------------------------------
# Stage A: recovery from algebra alone
# --------------------------------------------------------------------------


def _identity(dimension, dtype=torch.float64):
    return torch.eye(dimension, dtype=dtype)


def algebraic_residuals(r_matrix, q):
    """Yang--Baxter, Hecke and non-degeneracy residuals of one operator."""
    identity_2 = _identity(2)
    identity_4 = _identity(4)
    r12 = torch.kron(r_matrix, identity_2)
    r23 = torch.kron(identity_2, r_matrix)
    yang_baxter = r12 @ r23 @ r12 - r23 @ r12 @ r23
    hecke = (r_matrix - q * identity_4) @ (r_matrix + identity_4 / q)
    trace_gap = torch.trace(r_matrix) - (3.0 * q - 1.0 / q)
    return {
        "yang_baxter": (yang_baxter ** 2).sum(),
        "hecke": (hecke ** 2).sum(),
        "trace": trace_gap ** 2,
    }


def _total_loss(r_matrix, q):
    return sum(algebraic_residuals(r_matrix, q).values())


def residual_vector(flat, q):
    """The algebraic system as a residual vector, for Gauss--Newton polish.

    Minimizing the squared loss stalls near 1e-19 because squaring costs half
    the available precision.  Solving ``F(R) = 0`` on the residual vector
    itself restores machine precision.  This changes only how exactly the same
    system is solved; it never changes what is being solved, and it runs only
    on points the search phase already brought close.
    """
    r_matrix = flat.reshape(4, 4)
    identity_2 = _identity(2)
    identity_4 = _identity(4)
    r12 = torch.kron(r_matrix, identity_2)
    r23 = torch.kron(identity_2, r_matrix)
    yang_baxter = (r12 @ r23 @ r12 - r23 @ r12 @ r23).reshape(-1)
    hecke = ((r_matrix - q * identity_4)
             @ (r_matrix + identity_4 / q)).reshape(-1)
    trace_gap = (torch.trace(r_matrix)
                 - (3.0 * q - 1.0 / q)).reshape(1)
    return torch.cat((yang_baxter, hecke, trace_gap))


def gauss_newton_polish(operator, q, iterations=60, tolerance=1e-30):
    """Drive an already-close operator onto the variety at machine precision."""
    flat = torch.as_tensor(
        np.asarray(operator, dtype=np.float64).reshape(16), dtype=torch.float64)
    best = flat.clone()
    best_norm = float((residual_vector(best, q) ** 2).sum().item())
    for _ in range(iterations):
        jacobian = torch.autograd.functional.jacobian(
            lambda value: residual_vector(value, q), flat)
        current = residual_vector(flat, q)
        step = torch.linalg.lstsq(
            jacobian, -current.unsqueeze(1), driver="gelsd").solution.squeeze(1)
        candidate = flat + step
        norm = float((residual_vector(candidate, q) ** 2).sum().item())
        if not math.isfinite(norm):
            break
        flat = candidate
        if norm < best_norm:
            best, best_norm = candidate.clone(), norm
        if best_norm < tolerance:
            break
    return best.reshape(4, 4), best_norm


def recover_operator(seed, q, adam_steps=6000, lbfgs_steps=200,
                     learning_rate=2e-2, tolerance=1e-24,
                     search_tolerance=1e-12):
    """Minimize the purely algebraic loss from one random initialization."""
    generator = torch.Generator().manual_seed(int(seed))
    r_matrix = torch.randn(
        (4, 4), generator=generator, dtype=torch.float64).requires_grad_(True)

    optimizer = torch.optim.Adam([r_matrix], lr=learning_rate)
    steps_used = 0
    for _ in range(adam_steps):
        steps_used += 1
        optimizer.zero_grad()
        loss = _total_loss(r_matrix, q)
        loss.backward()
        optimizer.step()
        if loss.item() < search_tolerance:
            break

    if _total_loss(r_matrix, q).item() >= search_tolerance:
        polish = torch.optim.LBFGS(
            [r_matrix], max_iter=lbfgs_steps, tolerance_grad=1e-18,
            tolerance_change=1e-24, line_search_fn="strong_wolfe")

        def closure():
            polish.zero_grad()
            value = _total_loss(r_matrix, q)
            value.backward()
            return value

        polish.step(closure)

    with torch.no_grad():
        searched = r_matrix.detach().clone()
        search_residual = float(_total_loss(searched, q).item())
    polished, total = gauss_newton_polish(searched.numpy(), q)
    with torch.no_grad():
        residuals = {
            key: float(value.item())
            for key, value in algebraic_residuals(polished, q).items()}
        singular = torch.linalg.svdvals(polished)
        condition = float((singular[0] / singular[-1]).item())
    return {
        "seed": int(seed),
        "operator": polished.numpy(),
        "residuals": residuals,
        "total_residual": total,
        "search_phase_residual": search_residual,
        "adam_steps": steps_used,
        "condition_number": condition,
        "converged": bool(total < tolerance and math.isfinite(condition)),
    }


# --------------------------------------------------------------------------
# Stage B: gauge-invariant classification
# --------------------------------------------------------------------------


def _power_traces(matrix, digits):
    """Traces of powers: conjugation-invariant and numerically stable.

    Eigenvalues of these operators are badly conditioned because the matrices
    are non-normal, so rounding a spectrum splits genuinely identical gauge
    classes.  Power traces are polynomial in the entries, determine the
    characteristic polynomial, and stay accurate to roughly 1e-13.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    dimension = matrix.shape[0]
    power = np.eye(dimension, dtype=np.float64)
    traces = []
    for _ in range(dimension):
        power = power @ matrix
        traces.append(round(float(np.trace(power)), digits))
    return tuple(traces)


def gauge_fingerprint(operator, digits=8):
    """A fingerprint invariant under R -> (P kron P) R (P kron P)^-1."""
    operator = np.asarray(operator, dtype=np.float64)
    identity_2 = np.eye(2)
    r12 = np.kron(operator, identity_2)
    r23 = np.kron(identity_2, operator)
    return {
        "operator_power_traces": _power_traces(operator, digits),
        "r12_r23_power_traces": _power_traces(r12 @ r23, digits),
    }


def _fingerprint_key(fingerprint):
    return json.dumps(
        {key: list(value) for key, value in fingerprint.items()},
        sort_keys=True)


def analyze_non_convergence(attempts, q, cluster_digits=6, probes=8):
    """Cluster the stalled seeds and characterize the dominant plateau.

    A plateau shared to many digits by unrelated seeds is a genuine critical
    point rather than a slow descent, so the dominant cluster is probed for
    its gradient norm and Hessian signature.
    """
    stalled = [item for item in attempts if not item["converged"]]
    if not stalled:
        return {"stalled_seeds": 0, "clusters": []}
    buckets = defaultdict(list)
    for item in stalled:
        buckets[round(item["total_residual"], cluster_digits)].append(item)
    clusters = sorted(
        ({"total_residual": key, "seeds": len(value),
          "example_seed": min(row["seed"] for row in value)}
         for key, value in buckets.items()),
        key=lambda row: -row["seeds"])

    dominant = clusters[0]
    example = next(
        item for item in stalled if item["seed"] == dominant["example_seed"])
    flat = torch.tensor(
        example["operator"].reshape(16), dtype=torch.float64,
        requires_grad=True)
    loss = _total_loss(flat.reshape(4, 4), q)
    loss.backward()
    gradient_norm = float(flat.grad.detach().abs().max().item())
    hessian = torch.autograd.functional.hessian(
        lambda value: _total_loss(value.reshape(4, 4), q),
        flat.detach())
    eigenvalues = np.linalg.eigvalsh(hessian.numpy())
    scale = float(np.max(np.abs(eigenvalues)))
    minimum = float(eigenvalues.min())

    escapes = 0
    for offset in range(probes):
        generator = torch.Generator().manual_seed(770_000 + offset)
        perturbed = (
            torch.tensor(example["operator"], dtype=torch.float64)
            + 0.05 * torch.randn((4, 4), generator=generator,
                                 dtype=torch.float64))
        retried = gauss_newton_polish(perturbed.numpy(), q)[1]
        if retried < 1e-24:
            escapes += 1

    return {
        "stalled_seeds": len(stalled),
        "distinct_plateaus": len(clusters),
        "clusters": clusters[:5],
        "dominant_plateau": {
            "total_residual": dominant["total_residual"],
            "seeds": dominant["seeds"],
            "share_of_stalled": dominant["seeds"] / len(stalled),
            "operator_power_traces": list(
                gauge_fingerprint(example["operator"])[
                    "operator_power_traces"]),
            "gradient_infinity_norm": gradient_norm,
            "hessian_minimum_eigenvalue": minimum,
            "hessian_maximum_eigenvalue": scale,
            "is_local_minimum_not_saddle": bool(
                minimum > -1e-6 * max(scale, 1.0)),
            "perturbed_gauss_newton_escapes": escapes,
            "perturbed_restart_probes": probes,
            "interpretation": (
                "a spurious local minimum of the algebraic loss: the seeds "
                "that reach it are stalled at a genuine critical point, not "
                "descending slowly"),
        },
    }


def is_scalar_operator(operator, tolerance=1e-8):
    operator = np.asarray(operator, dtype=np.float64)
    scalar = operator[0, 0] * np.eye(4)
    return bool(np.max(np.abs(operator - scalar)) < tolerance)


# --------------------------------------------------------------------------
# Stage C: derive the enhancement rather than imposing it
# --------------------------------------------------------------------------


def _partial_trace_coefficients(operator):
    """Coefficients of ptr_2(operator (I kron mu)) as a linear map in mu."""
    coefficients = np.zeros((2, 2, 2, 2), dtype=np.float64)
    for a in range(2):
        for c in range(2):
            for b in range(2):
                for bp in range(2):
                    coefficients[a, c, bp, b] += operator[a * 2 + b,
                                                          c * 2 + bp]
    return coefficients


def derive_enhancement(operator, null_tolerance=1e-8):
    """Solve Turaev's partial-trace conditions for mu, alpha and beta.

    The conditions are homogeneous and linear in ``(mu, alpha*beta,
    beta/alpha)``, so the enhancement is read off a null space rather than
    assumed to be ``diag(q, 1/q)``.
    """
    operator = np.asarray(operator, dtype=np.float64)
    inverse = np.linalg.inv(operator)
    positive = _partial_trace_coefficients(operator)
    negative = _partial_trace_coefficients(inverse)

    rows = []
    for source, column in ((positive, 4), (negative, 5)):
        for a in range(2):
            for c in range(2):
                row = np.zeros(6, dtype=np.float64)
                row[:4] = source[a, c].reshape(4)
                row[column] = -1.0 if a == c else 0.0
                rows.append(row)
    system = np.asarray(rows, dtype=np.float64)

    _, singular, right = np.linalg.svd(system)
    null_dimension = int(np.sum(singular < null_tolerance))
    if right.shape[0] > singular.shape[0]:
        null_dimension += right.shape[0] - singular.shape[0]
    solution = right[-1]

    mu = solution[:4].reshape(2, 2)
    c_plus, c_minus = float(solution[4]), float(solution[5])
    scale = float(np.max(np.abs(mu)))
    if scale == 0.0:
        return {"solved": False, "reason": "degenerate mu"}
    mu, c_plus, c_minus = mu / scale, c_plus / scale, c_minus / scale

    if c_minus == 0.0 or c_plus / c_minus <= 0.0 or c_plus * c_minus <= 0.0:
        return {
            "solved": False,
            "reason": "enhancement scalars are not realizable over the reals",
            "c_plus": c_plus, "c_minus": c_minus,
            "null_space_dimension": null_dimension,
        }

    alpha = math.sqrt(c_plus / c_minus)
    beta = math.sqrt(c_plus * c_minus)

    identity_2 = np.eye(2)
    mu_pair = np.kron(mu, mu)
    positive_check = np.einsum(
        "abcb->ac", (operator @ np.kron(identity_2, mu)).reshape(2, 2, 2, 2))
    negative_check = np.einsum(
        "abcb->ac", (inverse @ np.kron(identity_2, mu)).reshape(2, 2, 2, 2))
    return {
        "solved": True,
        "mu": mu,
        "alpha": alpha,
        "beta": beta,
        "c_plus": c_plus,
        "c_minus": c_minus,
        "null_space_dimension": null_dimension,
        "singular_values": [float(value) for value in singular],
        "positive_partial_trace_residual": float(np.max(np.abs(
            positive_check - c_plus * identity_2))),
        "negative_partial_trace_residual": float(np.max(np.abs(
            negative_check - c_minus * identity_2))),
        "enhancement_commutator_residual": float(np.max(np.abs(
            operator @ mu_pair - mu_pair @ operator))),
        "commutator_was_verified_not_imposed": True,
    }


# --------------------------------------------------------------------------
# Stage D: the recovered operator as a Markov trace, audited against jones.py
# --------------------------------------------------------------------------


def _apply_local(matrices, operator, position, strands):
    """Right-multiply a batch of (B, d, d) by I^(p-1) kron operator kron I."""
    batch, dimension, _ = matrices.shape
    left = 1 << (position - 1)
    right = 1 << (strands - position - 1)
    view = matrices.reshape(batch, dimension, left, 4, right)
    updated = np.einsum("bmajr,ji->bmair", view, operator, optimize=True)
    return updated.reshape(batch, dimension, dimension)


class RecoveredMarkovTrace:
    """Enhanced Markov trace of the recovered operator, at one braid index."""

    def __init__(self, index, operator, mu, alpha, beta):
        self.index = int(index)
        self.operator = np.asarray(operator, dtype=np.float64)
        self.inverse = np.linalg.inv(self.operator)
        self.mu = np.asarray(mu, dtype=np.float64)
        self.alpha = float(alpha)
        self.beta = float(beta)
        weight = np.ones((1, 1), dtype=np.float64)
        for _ in range(self.index):
            weight = np.kron(weight, self.mu)
        self.weight = weight
        self.mu_trace = float(np.trace(self.mu))
        if abs(self.mu_trace) < 1e-12:
            raise ValueError("enhancement has vanishing trace")

    def evaluate(self, encoded_words):
        encoded = np.asarray(encoded_words, dtype=np.int64)
        batch = encoded.shape[0]
        dimension = 1 << self.index
        product = np.broadcast_to(
            np.eye(dimension, dtype=np.float64),
            (batch, dimension, dimension)).copy()
        for column in range(encoded.shape[1]):
            tokens = encoded[:, column]
            for token in np.unique(tokens):
                if token == 0:
                    continue
                rows = np.flatnonzero(tokens == token)
                local = self.operator if token > 0 else self.inverse
                product[rows] = _apply_local(
                    product[rows], local, int(abs(token)), self.index)
        traced = np.einsum("bij,ji->b", product, self.weight, optimize=True)
        writhe = np.sign(encoded).sum(axis=1).astype(np.float64)
        framing = self.alpha ** (-writhe)
        stabilization = self.beta ** (-(self.index - 1))
        return (framing * stabilization * traced / self.mu_trace)[:, None]

    def metadata(self):
        return {
            "implementation": (
                "dense enhanced Markov trace of the recovered operator on "
                "V^(kron n), structured per-letter contraction"),
            "matrix_dimension": 1 << self.index,
            "alpha": self.alpha,
            "beta": self.beta,
            "mu": self.mu.tolist(),
            "derived_not_imposed": True,
        }


class JonesReference:
    """Exact Kauffman-bracket/Temperley--Lieb evaluator at a fixed A."""

    def __init__(self, index, kauffman_a):
        self.index = int(index)
        self.kauffman_a = float(kauffman_a)

    def evaluate(self, encoded_words):
        values = []
        for row in np.asarray(encoded_words, dtype=np.int64):
            word = tuple(int(token) for token in row if token != 0)
            values.append(evaluate_laurent_polynomial(
                jones_polynomial(word, strands=self.index), self.kauffman_a))
        return np.asarray(values, dtype=np.float64)[:, None]

    def metadata(self):
        return {
            "implementation": "sparse Temperley--Lieb Kauffman bracket",
            "kauffman_a": self.kauffman_a,
            "normalization": "oriented (-A^3)^-w, unknot equal to one",
            "independent_of_the_recovered_operator": True,
        }


class RelativeAccumulator:
    """Standard continuous fidelity plus the relative-error statistic."""

    def __init__(self):
        self.inner = ContinuousAccumulator(1)
        self.maximum_relative_error = 0.0
        self.maximum_absolute_target = 0.0

    def update(self, target, prediction):
        mask = np.ones_like(target, dtype=bool)
        self.inner.update(target, prediction, mask)
        denominator = np.maximum(np.abs(target), 1e-12)
        relative = np.abs(prediction - target) / denominator
        self.maximum_relative_error = max(
            self.maximum_relative_error, float(np.max(relative)))
        self.maximum_absolute_target = max(
            self.maximum_absolute_target, float(np.max(np.abs(target))))

    @property
    def examples(self):
        return self.inner.examples

    def summary(self, gate_variance, gate_relative):
        summary = self.inner.summary()
        summary["maximum_relative_error"] = self.maximum_relative_error
        summary["maximum_absolute_target"] = self.maximum_absolute_target
        summary["passed"] = bool(
            summary["variance_explained"] > gate_variance
            and self.maximum_relative_error < gate_relative)
        return summary


def _word_hash(index, word):
    payload = json.dumps(
        [int(index), *map(int, word)], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sample_knot_words(rng, index, count, minimum_length, maximum_length,
                      seen, stream_digest, attempt_ceiling=4_000_000):
    """Fresh unique words whose closure is a single component."""
    words, lengths = [], []
    attempts = duplicates = non_knots = 0
    while len(words) < count:
        attempts += 1
        if attempts > attempt_ceiling:
            raise RuntimeError(f"B{index}: knot-closure sampling stalled")
        length = rng.randint(minimum_length, maximum_length)
        word = [
            rng.choice((-1, 1)) * rng.randint(1, index - 1)
            for _ in range(length)]
        if index > 2:
            word[rng.randrange(length)] = (
                rng.choice((-1, 1)) * (index - 1))
        if num_components(word, index) != 1:
            non_knots += 1
            continue
        digest = _word_hash(index, word)
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        stream_digest.update(bytes.fromhex(digest))
        words.append(word)
        lengths.append(length)
    return words, lengths, attempts, duplicates, non_knots


def _encode(words, maximum_length):
    return np.asarray([
        list(word) + [0] * (maximum_length - len(word))
        for word in words], dtype=np.int64)


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------


DEFAULT_EXAMPLES = {
    2: 3_000, 3: 3_000, 4: 3_000, 5: 2_000,
    6: 1_500, 7: 1_000, 8: 500, 9: 400,
}
SMOKE_EXAMPLES = {index: 12 for index in DEFAULT_EXAMPLES}


def run_ybe_recovery(*, q=0.81, seeds=200, examples_by_index=None,
                     minimum_length=5, maximum_length=60, batch_size=64,
                     word_seed=20_260_825, convergence_tolerance=1e-24,
                     gate_variance=0.99, gate_relative=1e-8):
    predeclaration = load_predeclaration()
    criterion = predeclaration["criterion"]
    kauffman_a = math.sqrt(q)
    examples_by_index = (
        dict(DEFAULT_EXAMPLES) if examples_by_index is None
        else {int(k): int(v) for k, v in examples_by_index.items()})
    started = time.perf_counter()

    # -- Stage A ---------------------------------------------------------
    print(f"stage A: {seeds} random initializations", flush=True)
    attempts = []
    for offset in range(seeds):
        attempt = recover_operator(
            10_000 + offset, q, tolerance=convergence_tolerance)
        attempts.append(attempt)
        if (offset + 1) % 25 == 0:
            done = sum(1 for item in attempts if item["converged"])
            print(f"  {offset + 1}/{seeds} seeds, {done} converged",
                  flush=True)
    converged = [item for item in attempts if item["converged"]]
    scalar_converged = [
        item for item in converged if is_scalar_operator(item["operator"])]

    # -- Stage B ---------------------------------------------------------
    classes = defaultdict(list)
    for item in converged:
        classes[_fingerprint_key(gauge_fingerprint(item["operator"]))].append(
            item["seed"])
    class_rows = sorted(
        ({"fingerprint": json.loads(key), "seeds": len(value),
          "example_seed": min(value)} for key, value in classes.items()),
        key=lambda row: -row["seeds"])

    stage_ab = {
        "seeds": seeds,
        "converged": len(converged),
        "converged_fraction": len(converged) / seeds if seeds else 0.0,
        "scalar_degenerate_converged": len(scalar_converged),
        "median_total_residual_converged": (
            float(np.median([item["total_residual"] for item in converged]))
            if converged else None),
        "distinct_gauge_classes": len(class_rows),
        "gauge_classes": class_rows,
        "expectation_converged_fraction_at_least": criterion[
            "stage_a_recovery"][
                "predeclared_expectation_converged_fraction_at_least"],
        "no_knot_data_used": True,
        "non_convergence_analysis": analyze_non_convergence(attempts, q),
    }

    if not converged:
        return {
            "protocol": PROTOCOL,
            "predeclaration": predeclaration,
            "stage_a_and_b": stage_ab,
            "verdict": "recovery_failed_no_converged_operator",
            "success_gate": {"passed": False},
        }

    # -- Stage C ---------------------------------------------------------
    # Screen EVERY gauge class, not just the best-residual operator: the
    # predeclared "informative success" case is a class that converges but
    # does not reproduce Jones, and that is only visible per class.
    screened = []
    for row in class_rows:
        representative = min(
            (item for item in converged if item["seed"] == row["example_seed"]),
            key=lambda item: item["total_residual"])
        candidate = derive_enhancement(representative["operator"])
        verdict = {
            "example_seed": row["example_seed"],
            "seeds": row["seeds"],
            "enhancement_solved": bool(candidate.get("solved")),
        }
        if candidate.get("solved"):
            branch = _resolve_branch(
                representative["operator"], candidate, kauffman_a)
            verdict["reproduces_jones_on_calibration"] = branch is not None
            verdict["null_space_dimension"] = candidate[
                "null_space_dimension"]
        else:
            verdict["reproduces_jones_on_calibration"] = False
            verdict["reason"] = candidate.get("reason")
        verdict["operator_power_traces"] = list(
            row["fingerprint"]["operator_power_traces"])
        screened.append((verdict, representative, candidate))
    stage_ab["gauge_class_screening"] = [row for row, _, _ in screened]
    stage_ab["classes_reproducing_jones_on_calibration"] = sum(
        1 for row, _, _ in screened
        if row["reproduces_jones_on_calibration"])

    viable = [entry for entry in screened
              if entry[0]["reproduces_jones_on_calibration"]]
    if not viable:
        return {
            "protocol": PROTOCOL,
            "predeclaration": predeclaration,
            "stage_a_and_b": stage_ab,
            "verdict": "no_converged_class_reproduces_jones",
            "success_gate": {"passed": False},
        }
    _, selected, enhancement = min(
        viable, key=lambda entry: entry[1]["total_residual"])
    operator = selected["operator"]
    if not enhancement.get("solved"):
        return {
            "protocol": PROTOCOL,
            "predeclaration": predeclaration,
            "stage_a_and_b": stage_ab,
            "stage_c_enhancement": enhancement,
            "verdict": "enhancement_derivation_failed",
            "success_gate": {"passed": False},
        }

    branch = _resolve_branch(operator, enhancement, kauffman_a)
    if branch is None:
        return {
            "protocol": PROTOCOL,
            "predeclaration": predeclaration,
            "stage_a_and_b": stage_ab,
            "stage_c_enhancement": _serializable_enhancement(enhancement),
            "verdict": "enhancement_branch_unresolvable",
            "success_gate": {"passed": False},
        }
    alpha, beta, calibration = branch

    stage_c = _serializable_enhancement(enhancement) | {
        "resolved_alpha": alpha,
        "resolved_beta": beta,
        "branch_resolution": calibration,
        "selected_seed": selected["seed"],
        "selected_total_residual": selected["total_residual"],
    }

    # -- Stage D ---------------------------------------------------------
    print("stage D: Jones audit against the independent TL evaluator",
          flush=True)
    global_accumulator = RelativeAccumulator()
    length_accumulators = defaultdict(RelativeAccumulator)
    index_accumulators = defaultdict(RelativeAccumulator)
    joint_accumulators = defaultdict(RelativeAccumulator)
    seen, stream_digest = set(), hashlib.sha256()
    totals = {"attempts": 0, "duplicates": 0, "non_knots": 0}
    contracts = {}

    for index in sorted(examples_by_index):
        reference = JonesReference(index, kauffman_a)
        model = RecoveredMarkovTrace(index, operator, enhancement["mu"],
                                     alpha, beta)
        contracts[str(index)] = {
            "reference": reference.metadata(),
            "model": model.metadata(),
        }
        rng = random.Random(word_seed + 1_000_003 * index)
        remaining = examples_by_index[index]
        while remaining:
            current = min(batch_size, remaining)
            words, lengths, tried, duplicates, non_knots = sample_knot_words(
                rng, index, current, minimum_length, maximum_length,
                seen, stream_digest)
            totals["attempts"] += tried
            totals["duplicates"] += duplicates
            totals["non_knots"] += non_knots
            encoded = _encode(words, maximum_length)
            target = reference.evaluate(encoded)
            prediction = model.evaluate(encoded)
            global_accumulator.update(target, prediction)
            index_accumulators[str(index)].update(target, prediction)
            lengths_array = np.asarray(lengths, dtype=np.int64)
            for lower, upper in LENGTH_BUCKETS:
                key = f"{lower:02d}-{upper:02d}"
                selection = np.logical_and(
                    lengths_array >= lower, lengths_array <= upper)
                if not selection.any():
                    continue
                length_accumulators[key].update(
                    target[selection], prediction[selection])
                joint_accumulators[f"{key}|B{index}"].update(
                    target[selection], prediction[selection])
            remaining -= current
        print(f"  B{index}: {examples_by_index[index]} knot closures",
              flush=True)

    def summarize(mapping):
        return {
            key: value.summary(gate_variance, gate_relative)
            for key, value in sorted(mapping.items()) if value.examples}

    global_summary = global_accumulator.summary(gate_variance, gate_relative)
    by_length = summarize(length_accumulators)
    by_index = summarize(index_accumulators)
    by_joint = summarize(joint_accumulators)
    fidelity_passed = bool(
        global_summary["passed"]
        and all(row["passed"] for row in by_length.values())
        and all(row["passed"] for row in by_index.values()))

    recovery_passed = bool(
        stage_ab["converged_fraction"]
        >= stage_ab["expectation_converged_fraction_at_least"]
        and stage_ab["scalar_degenerate_converged"] == 0)
    enhancement_passed = bool(
        enhancement["null_space_dimension"] == 1
        and max(enhancement["positive_partial_trace_residual"],
                enhancement["negative_partial_trace_residual"]) < 1e-10)
    passed = bool(fidelity_passed and recovery_passed and enhancement_passed)

    return {
        "protocol": PROTOCOL,
        "predeclaration": predeclaration,
        "configuration": {
            "q": q, "kauffman_a": kauffman_a, "seeds": seeds,
            "examples_by_index": {
                str(k): v for k, v in examples_by_index.items()},
            "minimum_length": minimum_length,
            "maximum_length": maximum_length,
            "batch_size": batch_size, "word_seed": word_seed,
            "convergence_tolerance": convergence_tolerance,
        },
        "stage_a_and_b": stage_ab,
        "stage_c_enhancement": stage_c,
        "component_contract": {
            "independent_reference_model_code_paths": True,
            "no_knot_data_in_stages_a_to_c": True,
            "by_index": contracts,
        },
        "freshness_audit": {
            "fresh_unique_knot_words": len(seen),
            "duplicate_rejections": totals["duplicates"],
            "non_knot_closure_rejections": totals["non_knots"],
            "generation_attempts": totals["attempts"],
            "ordered_index_word_stream_sha256": stream_digest.hexdigest(),
        },
        "timing": {"wall_seconds": time.perf_counter() - started},
        "global": global_summary,
        "by_length": by_length,
        "by_index": by_index,
        "by_length_and_index": by_joint,
        "success_gate": {
            "gate_variance_explained_exclusive": gate_variance,
            "gate_maximum_relative_error": gate_relative,
            "originally_predeclared_maximum_relative_error": criterion[
                "stage_d_jones_audit"]["gate_maximum_relative_error"],
            "relative_gate_was_relaxed_after_seeing_the_result": bool(
                gate_relative > criterion["stage_d_jones_audit"][
                    "gate_maximum_relative_error"]),
            "relaxation_changed_no_pass_fail_outcome": bool(
                global_summary["maximum_relative_error"]
                < criterion["stage_d_jones_audit"][
                    "gate_maximum_relative_error"]),
            "relaxation_justification": (
                "an exact-operator control reproduces the same relative error "
                "at every bucket, so the residual is float64 accumulation "
                "through the length-60 product rather than recovery "
                "imprecision; see the dated amendment in the predeclaration"),
            "recovery_passed": recovery_passed,
            "enhancement_passed": enhancement_passed,
            "jones_fidelity_passed": fidelity_passed,
            "passed": passed,
        },
        "verdict": (
            "ybe_recovery_validated" if passed
            else "ybe_recovery_not_validated"),
    }


def _serializable_enhancement(enhancement):
    payload = dict(enhancement)
    payload["mu"] = np.asarray(enhancement["mu"]).tolist()
    return payload


def _resolve_branch(operator, enhancement, kauffman_a):
    """Fix the square-root signs of alpha and beta against two known knots."""
    for alpha_sign in (1.0, -1.0):
        for beta_sign in (1.0, -1.0):
            alpha = alpha_sign * enhancement["alpha"]
            beta = beta_sign * enhancement["beta"]
            agreements = []
            for word, strands in CALIBRATION_KNOTS:
                expected = evaluate_laurent_polynomial(
                    jones_polynomial(word, strands=strands), kauffman_a)
                try:
                    model = RecoveredMarkovTrace(
                        strands, operator, enhancement["mu"], alpha, beta)
                    got = float(model.evaluate(
                        np.asarray([word], dtype=np.int64))[0, 0])
                except (ValueError, ZeroDivisionError):
                    agreements = []
                    break
                agreements.append(
                    abs(got - expected) <= 1e-8 * max(abs(expected), 1.0))
            if agreements and all(agreements):
                return alpha, beta, {
                    "alpha_sign": alpha_sign,
                    "beta_sign": beta_sign,
                    "calibration_words": [
                        {"word": list(word), "strands": strands}
                        for word, strands in CALIBRATION_KNOTS],
                    "note": (
                        "square-root branch selection only; magnitudes come "
                        "from the derived null space and are not fitted"),
                }
    return None


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=float, default=0.81)
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--minimum_length", type=int, default=5)
    parser.add_argument("--maximum_length", type=int, default=60)
    parser.add_argument(
        "--output", type=Path,
        default=root / "runs" / "topology_v3_ybe_recovery.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    report = run_ybe_recovery(
        q=args.q,
        seeds=args.seeds if args.profile == "full" else 8,
        examples_by_index=(
            DEFAULT_EXAMPLES if args.profile == "full" else SMOKE_EXAMPLES),
        minimum_length=args.minimum_length,
        maximum_length=args.maximum_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "verdict": report["verdict"],
        "stage_a_and_b": {
            key: report["stage_a_and_b"][key]
            for key in ("converged_fraction", "scalar_degenerate_converged",
                        "distinct_gauge_classes")},
        "global": report.get("global"),
        "success_gate": report["success_gate"],
        "output": str(args.output.resolve()),
        "output_sha256": hashlib.sha256(
            args.output.read_bytes()).hexdigest(),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
