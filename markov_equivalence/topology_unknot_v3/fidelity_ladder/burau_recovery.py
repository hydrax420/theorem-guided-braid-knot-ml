"""Recover the reduced-Burau parameter from real invariant data.

The exact-representation ladder never trains: reference and model receive the
same parameter and the runner evaluates under ``no_grad``.  This module closes
that gap.  The braid relations remain identities in the parametrization at
every ``theta``, so nothing algebraic is being learned; the single real scalar
is initialised away from the truth and fitted against Alexander polynomials
computed symbolically by an independent code path.

Readout is ``|det(I - rho_theta(beta))|``.  The factor ``1 + t + ... +
t^(n-1)`` depends only on the braid index and theta, never on the word, so it
is folded into the target and the model performs no division at all.  The
search therefore cannot fall into the root-of-unity singularity.

The predeclared criterion lives in ``PREDECLARATION_burau_recovery.json``
beside this module and is hashed into every report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from core.permutation import num_components
from markov_equivalence.comparison.invariants import alexander_fingerprint


PROTOCOL = "topology_unknot_v3_burau_parameter_recovery_v1"
PREDECLARATION_PATH = Path(__file__).with_name(
    "PREDECLARATION_burau_recovery.json")

THETA_STAR = 1.9


def load_predeclaration():
    payload = PREDECLARATION_PATH.read_bytes()
    return {
        "path": str(PREDECLARATION_PATH.resolve()),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "criterion": json.loads(payload),
    }


# --------------------------------------------------------------------------
# Model: reduced Burau with one learnable scalar
# --------------------------------------------------------------------------


def burau_generators(index, theta):
    """Reduced-Burau generators at q = exp(i theta), differentiable in theta.

    The braid relation and far commutation hold identically in theta; they are
    properties of these blocks, not of any fitted value.
    """
    dimension = index - 1
    q = torch.exp(torch.complex(torch.zeros_like(theta), theta))
    if index == 2:
        return (-q).reshape(1, 1, 1)
    generators = []
    for column in range(dimension):
        matrix = torch.eye(dimension, dtype=torch.complex128)
        matrix = matrix.clone()
        if column == 0:
            matrix[0, 0] = -q
            matrix[0, 1] = 1.0
        elif column == dimension - 1:
            matrix[-1, -2] = q
            matrix[-1, -1] = -q
        else:
            matrix[column, column - 1] = q
            matrix[column, column] = -q
            matrix[column, column + 1] = 1.0
        generators.append(matrix)
    return torch.stack(generators)


def burau_readout(word, index, theta):
    """|det(I - rho_theta(word))| for one braid word."""
    generators = burau_generators(index, theta)
    dimension = index - 1
    inverses = torch.stack([
        torch.linalg.inv(generators[position])
        for position in range(generators.shape[0])])
    product = torch.eye(dimension, dtype=torch.complex128)
    for letter in word:
        matrix = (generators[abs(letter) - 1] if letter > 0
                  else inverses[abs(letter) - 1])
        product = product @ matrix
    identity = torch.eye(dimension, dtype=torch.complex128)
    return torch.abs(torch.linalg.det(identity - product))


def batch_readout(words, indices, theta):
    return torch.stack([
        burau_readout(word, index, theta)
        for word, index in zip(words, indices)])


# --------------------------------------------------------------------------
# Target: symbolic Alexander, an independent code path
# --------------------------------------------------------------------------


def alexander_target(word, index, theta_star=THETA_STAR):
    """|Delta_K(t)| * |1 + t + ... + t^(n-1)| at t = exp(i theta_star)."""
    coefficients = alexander_fingerprint(list(word))
    t = complex(math.cos(theta_star), math.sin(theta_star))
    value = sum(
        coefficient * t ** power
        for power, coefficient in enumerate(coefficients))
    denominator = sum(t ** power for power in range(index))
    return abs(value) * abs(denominator)


def sample_knots(rng, count, minimum_index=3, maximum_index=7,
                 minimum_length=6, maximum_length=16, seen=None):
    """Fresh knot closures whose Alexander polynomial is computable."""
    seen = set() if seen is None else seen
    words, indices = [], []
    attempts = 0
    while len(words) < count:
        attempts += 1
        if attempts > 200_000:
            raise RuntimeError("knot sampling stalled")
        index = rng.randint(minimum_index, maximum_index)
        length = rng.randint(minimum_length, maximum_length)
        word = [
            rng.choice((-1, 1)) * rng.randint(1, index - 1)
            for _ in range(length)]
        word[rng.randrange(length)] = rng.choice((-1, 1)) * (index - 1)
        if num_components(word, index) != 1:
            continue
        key = (index, tuple(word))
        if key in seen:
            continue
        try:
            alexander_fingerprint(word)
        except Exception:
            continue
        seen.add(key)
        words.append(tuple(word))
        indices.append(index)
    return words, indices, attempts


# --------------------------------------------------------------------------
# Stage A: recovery from a random initialisation
# --------------------------------------------------------------------------


def fit_theta(words, indices, targets, initial_theta, steps=600,
              learning_rate=5e-2, refine_steps=300, refine_rate=2e-3):
    theta = torch.tensor(
        float(initial_theta), dtype=torch.float64, requires_grad=True)
    target = torch.tensor(targets, dtype=torch.float64)
    for rate, count in ((learning_rate, steps), (refine_rate, refine_steps)):
        optimizer = torch.optim.Adam([theta], lr=rate)
        for _ in range(count):
            optimizer.zero_grad()
            prediction = batch_readout(words, indices, theta)
            loss = torch.mean((prediction - target) ** 2)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        final = float(theta.item())
        residual = float(torch.mean(
            (batch_readout(words, indices, theta) - target) ** 2).item())
    return final, residual


def run_recovery(*, initializations=40, fit_knots=60, evaluation_knots=120,
                 seed=20_260_806, theta_star=THETA_STAR, tolerance=1e-6):
    predeclaration = load_predeclaration()
    criterion = predeclaration["criterion"]
    started = time.perf_counter()

    rng = random.Random(seed)
    seen = set()
    print(f"sampling {fit_knots} fitting knots", flush=True)
    fit_words, fit_indices, _ = sample_knots(rng, fit_knots, seen=seen)
    fit_targets = [
        alexander_target(word, index, theta_star)
        for word, index in zip(fit_words, fit_indices)]

    print(f"sampling {evaluation_knots} FRESH evaluation knots", flush=True)
    evaluation_words, evaluation_indices, _ = sample_knots(
        rng, evaluation_knots, seen=seen)
    evaluation_targets = [
        alexander_target(word, index, theta_star)
        for word, index in zip(evaluation_words, evaluation_indices)]

    print(f"stage A: {initializations} random initialisations", flush=True)
    init_rng = random.Random(seed + 1)
    runs = []
    for trial in range(initializations):
        while True:
            start = init_rng.uniform(0.15, 3.0)
            if abs(start - theta_star) >= 0.30:
                break
        recovered, residual = fit_theta(
            fit_words, fit_indices, fit_targets, start)
        error = abs(abs(recovered) - theta_star)
        runs.append({
            "initial_theta": start,
            "recovered_theta": recovered,
            "absolute_theta_error": error,
            "fit_residual": residual,
            "recovered": bool(error < tolerance),
        })
        if (trial + 1) % 10 == 0:
            done = sum(1 for row in runs if row["recovered"])
            print(f"  {trial + 1}/{initializations}, {done} recovered",
                  flush=True)

    recovered_runs = [row for row in runs if row["recovered"]]
    fraction = len(recovered_runs) / initializations

    # Stage B: fidelity of a recovered parameter on FRESH knots.
    fidelity = None
    if recovered_runs:
        best = min(recovered_runs, key=lambda row: row["fit_residual"])
        theta = torch.tensor(best["recovered_theta"], dtype=torch.float64)
        with torch.no_grad():
            prediction = batch_readout(
                evaluation_words, evaluation_indices, theta).numpy()
        target = np.asarray(evaluation_targets, dtype=np.float64)
        error = prediction - target
        centered = target - target.mean()
        fidelity = {
            "evaluation_knots": len(target),
            "variance_explained": float(
                1.0 - (error ** 2).sum() / (centered ** 2).sum()),
            "maximum_absolute_error": float(np.max(np.abs(error))),
            "maximum_relative_error": float(np.max(
                np.abs(error) / np.maximum(np.abs(target), 1e-12))),
            "theta_used": best["recovered_theta"],
        }

    expectation = criterion["stage_a_recovery"][
        "predeclared_expectation_recovery_fraction_at_least"]
    stage_b = criterion["stage_b_fidelity_after_recovery"]
    recovery_passed = bool(fraction >= expectation)
    fidelity_passed = bool(
        fidelity is not None
        and fidelity["variance_explained"] > stage_b[
            "predeclared_variance_explained_exclusive"]
        and fidelity["maximum_relative_error"] < stage_b[
            "predeclared_maximum_relative_error"])

    # Distinct basins among the failures, rounded to a readable resolution.
    basins = {}
    for row in runs:
        if row["recovered"]:
            continue
        key = round(abs(row["recovered_theta"]), 4)
        basins[key] = basins.get(key, 0) + 1

    return {
        "protocol": PROTOCOL,
        "predeclaration": predeclaration,
        "configuration": {
            "theta_star": theta_star, "initializations": initializations,
            "fit_knots": fit_knots, "evaluation_knots": evaluation_knots,
            "seed": seed, "tolerance": tolerance,
            "braid_indices": "B3-B7",
        },
        "algebra_note": (
            "the braid relation and far commutation are identities in theta; "
            "no algebraic property is being fitted, only the scalar"),
        "stage_a_recovery": {
            "initializations": initializations,
            "recovered": len(recovered_runs),
            "recovery_fraction": fraction,
            "predeclared_minimum": expectation,
            "median_absolute_theta_error_when_recovered": (
                float(np.median([
                    row["absolute_theta_error"] for row in recovered_runs]))
                if recovered_runs else None),
            "distinct_failure_basins": len(basins),
            "failure_basins": dict(sorted(
                basins.items(), key=lambda item: -item[1])[:8]),
            "runs": runs,
        },
        "stage_b_fidelity": fidelity,
        "timing": {"wall_seconds": time.perf_counter() - started},
        "success_gate": {
            "recovery_passed": recovery_passed,
            "fidelity_passed": fidelity_passed,
            "passed": bool(recovery_passed and fidelity_passed),
        },
        "verdict": (
            "burau_recovery_validated"
            if recovery_passed and fidelity_passed
            else "burau_recovery_not_validated"),
    }


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initializations", type=int, default=40)
    parser.add_argument("--fit-knots", type=int, default=60)
    parser.add_argument("--evaluation-knots", type=int, default=120)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument(
        "--output", type=Path,
        default=root / "runs" / "topology_v3_burau_recovery.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    smoke = args.profile == "smoke"
    report = run_recovery(
        initializations=4 if smoke else args.initializations,
        fit_knots=12 if smoke else args.fit_knots,
        evaluation_knots=12 if smoke else args.evaluation_knots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "verdict": report["verdict"],
        "stage_a": {
            key: report["stage_a_recovery"][key]
            for key in ("recovered", "initializations", "recovery_fraction",
                        "distinct_failure_basins", "failure_basins")},
        "stage_b_fidelity": report["stage_b_fidelity"],
        "success_gate": report["success_gate"],
        "output": str(args.output.resolve()),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
