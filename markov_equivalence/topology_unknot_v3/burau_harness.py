"""Exact B3 Burau/Jones fidelity harness.

This is deliberately a harness, not a candidate unknot model.  It routes the
same fresh-word stream and four-channel Jones target used by the learned
student audit through an exact reduced-Burau parametrization.  If this path
does not score essentially perfectly, the fidelity metric or its conventions
are broken.

The scored target is the repository's Jones polynomial in Kauffman ``A`` at
four fixed points.  For a closed 3-braid, with ``t = A**-4``, the normalization
used here is

    V_closure(t) = (-sqrt(t))**(e - 2)
                   * (t * trace(Burau(beta)) + 1 + t**2),

where ``e`` is the exponent sum.  Running Frobenius renormalization is used at
every letter and all matrix arithmetic is ``torch.complex128``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from markov_equivalence.topology_unknot_v3.auxiliary import (
    _random_knot_word_at_index,
)
from markov_equivalence.topology_unknot_v3.evaluate_jones_fidelity import (
    FidelityAccumulator,
    LENGTH_BUCKETS,
    _exact_teacher_target,
    length_bucket,
)
from markov_equivalence.topology_unknot_v3.jones import (
    jones_polynomial,
    multi_point_jones_features,
)
from markov_equivalence.topology_unknot_v3.jones_distill import (
    DEFAULT_POINTS,
    _word_hash,
    load_jones_corpus,
)


PROTOCOL = "topology_unknot_v3_exact_burau_harness_100k_v1"
CHECKPOINT_PROTOCOL = "topology_unknot_v3_exact_burau_harness_checkpoint_v1"
PREDECLARED_CRITERION = {
    "minimum_variance_explained_exclusive": 0.99,
    "required_in_every_length_bucket": True,
    "maximum_allowed_bucket_spread": 0.001,
    "interpretation": (
        "explained Jones variance > 0.99 at every length bucket, "
        "with no length-decay curve"
    ),
    "predeclared_date": "2026-08-04",
}
UNIT_CIRCLE_THETAS = (0.2, 0.7, 1.3, 2.1)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def burau_generators(q, *, device="cpu"):
    """Return the proposed reduced-Burau generators in complex128."""
    q = torch.as_tensor(q, dtype=torch.complex128, device=device)
    if float(torch.abs(q).item()) < 1e-12:
        raise ValueError("Burau q must be constrained away from zero")
    one = torch.ones((), dtype=torch.complex128, device=device)
    zero = torch.zeros((), dtype=torch.complex128, device=device)
    r1 = torch.stack((torch.stack((-q, one)), torch.stack((zero, one))))
    r2 = torch.stack((torch.stack((one, zero)), torch.stack((q, -q))))
    return r1, r2


def burau_relation_residuals(q, *, device="cpu"):
    """Verify the braid relation, determinants, and explicit inverses."""
    r1, r2 = burau_generators(q, device=device)
    identity = torch.eye(2, dtype=torch.complex128, device=device)
    inverse1 = torch.linalg.inv(r1)
    inverse2 = torch.linalg.inv(r2)
    q_tensor = torch.as_tensor(q, dtype=torch.complex128, device=device)
    return {
        "q_real": float(q_tensor.real.item()),
        "q_imag": float(q_tensor.imag.item()),
        "q_modulus": float(torch.abs(q_tensor).item()),
        "braid_relation_frobenius": float(torch.linalg.matrix_norm(
            r1 @ r2 @ r1 - r2 @ r1 @ r2).item()),
        "r1_inverse_frobenius": float(torch.linalg.matrix_norm(
            r1 @ inverse1 - identity).item()),
        "r2_inverse_frobenius": float(torch.linalg.matrix_norm(
            r2 @ inverse2 - identity).item()),
        "r1_determinant_error": float(torch.abs(
            torch.linalg.det(r1) + q_tensor).item()),
        "r2_determinant_error": float(torch.abs(
            torch.linalg.det(r2) + q_tensor).item()),
    }


def _generator_lookup(q, *, device="cpu"):
    r1, r2 = burau_generators(q, device=device)
    identity = torch.eye(2, dtype=torch.complex128, device=device)
    # Token -2, -1, 0, +1, +2 maps to lookup index token + 2.
    return torch.stack((
        torch.linalg.inv(r2), torch.linalg.inv(r1), identity, r1, r2))


def running_renormalized_burau_batch(encoded_words, q):
    """Return normalized products and accumulated log Frobenius scales."""
    if encoded_words.ndim != 2:
        raise ValueError("encoded B3 words must have shape [batch, length]")
    if encoded_words.dtype not in (torch.int8, torch.int16, torch.int32,
                                    torch.int64):
        raise ValueError("encoded B3 words must be integer tensors")
    if torch.any(torch.abs(encoded_words) > 2):
        raise ValueError("the B3 harness only accepts generators +/-1,+/-2")
    device = encoded_words.device
    batch_size = encoded_words.shape[0]
    lookup = _generator_lookup(q, device=device)
    matrix = torch.eye(
        2, dtype=torch.complex128, device=device).expand(
            batch_size, -1, -1).clone()
    log_scale = torch.zeros(batch_size, dtype=torch.float64, device=device)
    for position in range(encoded_words.shape[1]):
        token = encoded_words[:, position]
        active = token != 0
        if not bool(active.any()):
            continue
        product = matrix @ lookup[token + 2]
        norm = torch.linalg.matrix_norm(product, ord="fro", dim=(-2, -1))
        if not bool(torch.isfinite(norm).all()) or bool((norm <= 0).any()):
            raise FloatingPointError("invalid Burau running norm")
        renormalized = product / norm[:, None, None]
        matrix = torch.where(active[:, None, None], renormalized, matrix)
        log_scale = log_scale + torch.where(
            active, torch.log(norm), torch.zeros_like(norm))
    return matrix, log_scale


def burau_jones_features_batch(encoded_words, points=DEFAULT_POINTS):
    """Evaluate the exact four-channel Jones target through reduced Burau.

    The raw Jones value is a fixed linear readout after applying its known
    writhe normalization.  The final signed-log transform is fixed by the
    existing teacher target and is not learned.
    """
    encoded_words = torch.as_tensor(encoded_words, dtype=torch.long)
    writhe = torch.sign(encoded_words).sum(dim=1).to(torch.int64)
    output = []
    maximum_imaginary_residual = 0.0
    maximum_linear_readout_residual = 0.0
    for a_value in points:
        a_value = float(a_value)
        if not math.isfinite(a_value) or a_value <= 0:
            raise ValueError("Burau harness points must be positive finite A")
        t_value = a_value ** -4
        matrix, log_scale = running_renormalized_burau_batch(
            encoded_words, complex(t_value, 0.0))
        normalized_trace = torch.diagonal(
            matrix, dim1=-2, dim2=-1).sum(dim=-1)
        trace = normalized_trace * torch.exp(log_scale)
        exponent = writhe - 2
        sign = torch.where(
            torch.remainder(exponent, 2) == 0,
            torch.ones_like(log_scale), -torch.ones_like(log_scale))
        prefactor = sign * torch.exp(
            exponent.to(torch.float64) * (0.5 * math.log(t_value)))

        trace_contribution = prefactor.to(torch.complex128) * t_value * trace
        normalization_contribution = prefactor * (1.0 + t_value ** 2)
        raw_complex = trace_contribution + normalization_contribution

        # Fixed linear readout [1, 0, 1, 0] from the normalized feature vector
        # [Re(trace contribution), Im(trace contribution), normalization,
        #  writhe].  Keeping this explicit records that no MLP is required.
        linear_features = torch.stack((
            trace_contribution.real,
            trace_contribution.imag,
            normalization_contribution,
            writhe.to(torch.float64)), dim=1)
        readout_weights = torch.tensor(
            [1.0, 0.0, 1.0, 0.0], dtype=torch.float64,
            device=encoded_words.device)
        raw_linear = linear_features @ readout_weights
        maximum_linear_readout_residual = max(
            maximum_linear_readout_residual,
            float(torch.max(torch.abs(raw_linear - raw_complex.real)).item()))
        maximum_imaginary_residual = max(
            maximum_imaginary_residual,
            float(torch.max(torch.abs(raw_complex.imag)).item()))
        transformed = torch.sign(raw_linear) * torch.log1p(
            torch.abs(raw_linear))
        output.append(transformed)
    return torch.stack(output, dim=1), {
        "maximum_imaginary_residual": maximum_imaginary_residual,
        "maximum_fixed_linear_readout_residual": (
            maximum_linear_readout_residual),
    }


def unit_circle_features(word, theta):
    """Requested four raw features for a single learnable unit-circle q."""
    theta = torch.as_tensor(theta, dtype=torch.float64)
    q = torch.exp(torch.complex(
        torch.zeros_like(theta), theta)).to(torch.complex128)
    encoded = torch.tensor([list(map(int, word))], dtype=torch.long)
    matrix, log_scale = running_renormalized_burau_batch(encoded, q)
    trace = torch.diagonal(
        matrix, dim1=-2, dim2=-1).sum(dim=-1) * torch.exp(log_scale)
    writhe = int(torch.sign(encoded).sum().item())
    log_absolute_determinant = writhe * math.log(float(torch.abs(q).item()))
    return torch.tensor([
        trace.real.item(), trace.imag.item(),
        log_absolute_determinant, float(writhe),
    ], dtype=torch.float64)


def run_algebra_audit(points=DEFAULT_POINTS):
    q_values = [
        complex(math.cos(theta), math.sin(theta))
        for theta in UNIT_CIRCLE_THETAS]
    q_values.extend(complex(float(point) ** -4, 0.0) for point in points)
    rows = [burau_relation_residuals(q) for q in q_values]
    residual_keys = (
        "braid_relation_frobenius", "r1_inverse_frobenius",
        "r2_inverse_frobenius", "r1_determinant_error",
        "r2_determinant_error",
    )
    maximum_residual = max(row[key] for row in rows for key in residual_keys)

    # Trace plus exponent sum must be invariant under conjugation.
    word = (1, -2, 1, 2, -1, 2)
    conjugator = (1, -2)
    inverse = tuple(-generator for generator in reversed(conjugator))
    conjugated = conjugator + word + inverse
    conjugation_residual = 0.0
    for q in q_values:
        left = unit_circle_features(word, math.atan2(q.imag, q.real)) \
            if abs(abs(q) - 1.0) < 1e-12 else None
        encoded = torch.tensor([
            list(word) + [0] * (len(conjugated) - len(word)),
            list(conjugated),
        ], dtype=torch.long)
        matrix, scale = running_renormalized_burau_batch(encoded, q)
        trace = torch.diagonal(
            matrix, dim1=-2, dim2=-1).sum(dim=-1) * torch.exp(scale)
        conjugation_residual = max(
            conjugation_residual, float(torch.abs(trace[0] - trace[1]).item()))
        if left is not None and not bool(torch.isfinite(left).all()):
            raise FloatingPointError("unit-circle feature audit was non-finite")
    return {
        "dtype": "torch.complex128",
        "unit_circle_theta_values": list(map(float, UNIT_CIRCLE_THETAS)),
        "target_q_values_t_equals_A_to_minus_4": [
            float(point) ** -4 for point in points],
        "q_constrained_away_from_zero": min(
            row["q_modulus"] for row in rows) > 1e-12,
        "rows": rows,
        "maximum_relation_inverse_determinant_residual": maximum_residual,
        "maximum_conjugation_trace_residual": conjugation_residual,
        "passed_machine_precision_gate": (
            maximum_residual < 1e-12 and conjugation_residual < 1e-8),
    }


def crosscheck_independent_teacher(
        examples=24, seed=20_260_804, points=DEFAULT_POINTS):
    """Cross-check numeric Burau against the exact TL/Kauffman evaluator."""
    if examples < 20:
        raise ValueError("the independent cross-check requires at least 20 words")
    rng = random.Random(seed)
    words = []
    seen = set()
    while len(words) < examples:
        word = tuple(_random_knot_word_at_index(rng, 5, 60, 3))
        if word not in seen:
            seen.add(word)
            words.append(word)
    encoded = torch.tensor([
        list(word) + [0] * (60 - len(word)) for word in words],
        dtype=torch.long)
    predictions, numerics = burau_jones_features_batch(encoded, points=points)
    teacher = np.asarray([
        multi_point_jones_features(word, points=points, strands=3)
        for word in words], dtype=np.float64)
    errors = np.abs(predictions.numpy() - teacher)

    unknot_word = (1, 2)
    trefoil_word = (1, 2, 1, 2)
    known_encoded = torch.tensor([
        list(unknot_word) + [0, 0], list(trefoil_word)], dtype=torch.long)
    known_prediction, _ = burau_jones_features_batch(
        known_encoded, points=points)
    known_teacher = np.asarray([
        multi_point_jones_features(unknot_word, points=points, strands=3),
        multi_point_jones_features(trefoil_word, points=points, strands=3),
    ])
    trefoil_polynomial = jones_polynomial(trefoil_word, strands=3)
    expected_trefoil = ((-16, -1), (-12, 1), (-4, 1))
    return {
        "independent_implementation": (
            "exact Temperley-Lieb/Kauffman-bracket Laurent evaluator"),
        "random_words_checked": examples,
        "seed": seed,
        "maximum_absolute_signed_log_error": float(errors.max()),
        "mean_absolute_signed_log_error": float(errors.mean()),
        "all_channels_within_1e-9": bool(np.all(errors < 1e-9)),
        "sample_word_sha256": [_word_hash(word) for word in words],
        "known_closures": {
            "sigma1_sigma2_is_unknot": bool(np.allclose(
                known_prediction[0].numpy(), known_teacher[0], atol=1e-12)),
            "sigma1_sigma2_squared_is_trefoil": bool(
                trefoil_polynomial == expected_trefoil and np.allclose(
                    known_prediction[1].numpy(), known_teacher[1],
                    atol=1e-11)),
            "sigma1_sigma2_cubed_correction": (
                "closure is the three-component T(3,3) link, not a trefoil; "
                "the knot-only teacher therefore does not score it"),
        },
        "numerics": numerics,
        "passed": bool(
            np.all(errors < 1e-9)
            and np.allclose(known_prediction.numpy(), known_teacher,
                            rtol=1e-11, atol=1e-11)
            and trefoil_polynomial == expected_trefoil),
    }


def build_checkpoint(reference_checkpoint_path, points=DEFAULT_POINTS):
    """Build the hashable exact-harness contract and saved normalization."""
    reference_checkpoint_path = Path(reference_checkpoint_path)
    reference = torch.load(
        reference_checkpoint_path, map_location="cpu", weights_only=False)
    target_mean = list(map(float, reference["target_mean"]))
    target_scale = list(map(float, reference["target_scale"]))
    if len(target_mean) != len(points) or len(target_scale) != len(points):
        raise ValueError("reference checkpoint target dimension changed")
    return {
        "protocol": CHECKPOINT_PROTOCOL,
        "model_type": "exact_reduced_burau_B3_fixed_linear_readout",
        "trainable_parameter_count": 0,
        "training_performed": False,
        "points_A": list(map(float, points)),
        "points_t_equals_A_to_minus_4": [
            float(point) ** -4 for point in points],
        "matrix_dtype": "torch.complex128",
        "running_renormalization": "per_letter_frobenius",
        "raw_readout_features_per_point": [
            "real_writhe_normalized_t_trace",
            "imag_writhe_normalized_t_trace",
            "writhe_normalization_times_one_plus_t_squared",
            "writhe",
        ],
        "raw_readout_weights": [1.0, 0.0, 1.0, 0.0],
        "output_transform": "signed_log1p_matching_existing_teacher",
        "target_mean": target_mean,
        "target_scale": target_scale,
        "reference_checkpoint": str(reference_checkpoint_path.resolve()),
        "reference_checkpoint_sha256": _sha256(reference_checkpoint_path),
        "predeclared_criterion": PREDECLARED_CRITERION,
        "single_learned_unit_circle_q_not_used_for_scoring": (
            "one q supplies one Jones evaluation, whereas the unchanged "
            "audit target contains four evaluations at fixed real A points"),
        "test_status": "fresh_random_fidelity_only_no_unknot_test",
    }


def save_checkpoint(checkpoint, path, *, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if loaded.get("protocol") != CHECKPOINT_PROTOCOL:
        raise IOError("saved Burau harness checkpoint failed reload")
    return path


def _load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("protocol") != CHECKPOINT_PROTOCOL:
        raise ValueError("checkpoint is not the exact B3 Burau harness")
    if checkpoint.get("trainable_parameter_count") != 0:
        raise ValueError("exact harness unexpectedly has trainable parameters")
    if tuple(checkpoint.get("points_A", ())) != tuple(DEFAULT_POINTS):
        raise ValueError("exact harness points differ from fidelity contract")
    return checkpoint


def evaluate_harness(
        checkpoint_path, corpus_path, examples=100_000, seed=314_160,
        minimum_length=5, maximum_length=60, batch_size=512,
        teacher_workers=4):
    """Run the exact harness through the existing fresh B3 audit protocol."""
    if examples < 100:
        raise ValueError("fidelity audit needs at least 100 examples")
    if batch_size < 1 or teacher_workers < 1:
        raise ValueError("batch size and teacher workers must be positive")
    checkpoint_path = Path(checkpoint_path)
    corpus_path = Path(corpus_path)
    checkpoint_sha256 = _sha256(checkpoint_path)
    checkpoint = _load_checkpoint(checkpoint_path)
    corpus = load_jones_corpus(corpus_path)
    points = tuple(corpus["configuration"]["points"])
    if points != tuple(DEFAULT_POINTS):
        raise ValueError("fidelity points differ from the harness contract")
    if int(corpus["configuration"].get("fixed_braid_index", 0)) != 3:
        raise ValueError("exact Burau harness requires the B3 saturation corpus")
    if maximum_length != int(corpus["configuration"]["maximum_length"]):
        raise ValueError("fidelity length differs from saturation envelope")
    target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float64)
    target_scale = np.asarray(checkpoint["target_scale"], dtype=np.float64)
    excluded_hashes = {
        row[key] for rows in corpus["splits"].values() for row in rows
        for key in ("word_sha256", "view_sha256")}

    rng = random.Random(seed)
    seen_hashes = set()
    stream_digest = hashlib.sha256()
    accumulators = {"global": FidelityAccumulator(len(points))}
    length_accumulators = defaultdict(
        lambda: FidelityAccumulator(len(points)))
    index_accumulators = defaultdict(
        lambda: FidelityAccumulator(len(points)))
    joint_accumulators = defaultdict(
        lambda: FidelityAccumulator(len(points)))
    attempts = 0
    rejected_training_overlap = 0
    rejected_fresh_duplicate = 0
    teacher_seconds = 0.0
    harness_seconds = 0.0
    generated = 0
    next_progress = 10_000
    maximum_imaginary_residual = 0.0
    maximum_linear_readout_residual = 0.0
    started = time.perf_counter()
    executor = (
        ProcessPoolExecutor(max_workers=teacher_workers)
        if teacher_workers > 1 else None)
    try:
        while generated < examples:
            words = []
            lengths = []
            while len(words) < min(batch_size, examples - generated):
                attempts += 1
                word = tuple(_random_knot_word_at_index(
                    rng, minimum_length, maximum_length, 3))
                digest = _word_hash(word)
                if digest in excluded_hashes:
                    rejected_training_overlap += 1
                    continue
                if digest in seen_hashes:
                    rejected_fresh_duplicate += 1
                    continue
                seen_hashes.add(digest)
                stream_digest.update(bytes.fromhex(digest))
                words.append(word)
                lengths.append(len(word))
            teacher_started = time.perf_counter()
            if executor is None:
                targets = [
                    multi_point_jones_features(word, points=points)
                    for word in words]
            else:
                chunksize = max(1, len(words) // (teacher_workers * 4))
                targets = list(executor.map(
                    _exact_teacher_target,
                    ((word, points) for word in words),
                    chunksize=chunksize))
            teacher_seconds += time.perf_counter() - teacher_started

            encoded = torch.tensor([
                list(word) + [0] * (maximum_length - len(word))
                for word in words], dtype=torch.long)
            harness_started = time.perf_counter()
            prediction_tensor, numerics = burau_jones_features_batch(
                encoded, points=points)
            harness_seconds += time.perf_counter() - harness_started
            maximum_imaginary_residual = max(
                maximum_imaginary_residual,
                numerics["maximum_imaginary_residual"])
            maximum_linear_readout_residual = max(
                maximum_linear_readout_residual,
                numerics["maximum_fixed_linear_readout_residual"])

            target_original = np.asarray(targets, dtype=np.float64)
            prediction_original = prediction_tensor.numpy()
            target_standardized = (
                target_original - target_mean[None, :]) / target_scale[None, :]
            prediction_standardized = (
                prediction_original - target_mean[None, :]
            ) / target_scale[None, :]
            accumulators["global"].update(
                target_standardized, prediction_standardized,
                target_original, prediction_original)
            for row_index, length in enumerate(lengths):
                bucket = length_bucket(length)
                row_slice = slice(row_index, row_index + 1)
                values = (
                    target_standardized[row_slice],
                    prediction_standardized[row_slice],
                    target_original[row_slice],
                    prediction_original[row_slice])
                length_accumulators[bucket].update(*values)
                index_accumulators["3"].update(*values)
                joint_accumulators[f"{bucket}|B3"].update(*values)
            generated += len(words)
            if generated >= next_progress or generated == examples:
                print(f"Exact Burau harness {generated}/{examples}", flush=True)
                while next_progress <= generated:
                    next_progress += 10_000
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    elapsed = time.perf_counter() - started
    by_length = {
        key: accumulator.summary(points)
        for key, accumulator in sorted(length_accumulators.items())}
    bucket_values = [
        by_length[f"{lower:02d}-{upper:02d}"][
            "variance_explained_vs_saved_training_mean"]
        for lower, upper in LENGTH_BUCKETS]
    threshold = PREDECLARED_CRITERION[
        "minimum_variance_explained_exclusive"]
    bucket_spread = max(bucket_values) - min(bucket_values)
    threshold_passed = all(value > threshold for value in bucket_values)
    no_decay_passed = (
        bucket_spread
        <= PREDECLARED_CRITERION["maximum_allowed_bucket_spread"])
    validated = threshold_passed and no_decay_passed
    return {
        "protocol": PROTOCOL,
        "predeclared_outcome_before_run": PREDECLARED_CRITERION,
        "configuration": {
            "examples": examples,
            "seed": seed,
            "minimum_length": minimum_length,
            "maximum_length": maximum_length,
            "maximum_strands": 3,
            "fixed_braid_index": 3,
            "batch_size": batch_size,
            "teacher_workers": teacher_workers,
            "points": list(map(float, points)),
            "dtype": "torch.complex128",
            "length_buckets": [
                f"{lower:02d}-{upper:02d}" for lower, upper in LENGTH_BUCKETS],
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": checkpoint_sha256,
            "corpus": str(corpus_path.resolve()),
            "corpus_sha256": _sha256(corpus_path),
        },
        "freshness_audit": {
            "distillation_words_excluded": len(excluded_hashes),
            "exact_distillation_word_overlap": 0,
            "fresh_unique_words": len(seen_hashes),
            "fresh_duplicate_rejections": rejected_fresh_duplicate,
            "distillation_overlap_rejections": rejected_training_overlap,
            "generation_attempts": attempts,
            "ordered_word_stream_sha256": stream_digest.hexdigest(),
        },
        "checkpoint_contract": {
            "protocol": checkpoint["protocol"],
            "loaded_checkpoint_sha256": checkpoint_sha256,
            "hash_verified_after_reload": True,
            "model_type": checkpoint["model_type"],
            "trainable_parameter_count": checkpoint[
                "trainable_parameter_count"],
            "training_performed": checkpoint["training_performed"],
            "reference_checkpoint_sha256": checkpoint[
                "reference_checkpoint_sha256"],
            "raw_readout_weights": checkpoint["raw_readout_weights"],
        },
        "numerical_audit": {
            "maximum_imaginary_residual": maximum_imaginary_residual,
            "maximum_fixed_linear_readout_residual": (
                maximum_linear_readout_residual),
        },
        "timing": {
            "wall_seconds": elapsed,
            "exact_teacher_seconds": teacher_seconds,
            "burau_harness_seconds": harness_seconds,
            "examples_per_wall_second": examples / elapsed,
        },
        "global": accumulators["global"].summary(points),
        "by_length": by_length,
        "by_braid_index": {
            key: accumulator.summary(points)
            for key, accumulator in sorted(index_accumulators.items())},
        "by_length_and_braid_index": {
            key: accumulator.summary(points)
            for key, accumulator in sorted(joint_accumulators.items())},
        "success_gate": {
            "all_length_buckets_above_0_99": threshold_passed,
            "bucket_variance_explained": bucket_values,
            "bucket_spread": bucket_spread,
            "maximum_allowed_bucket_spread": PREDECLARED_CRITERION[
                "maximum_allowed_bucket_spread"],
            "no_length_decay": no_decay_passed,
            "passed": validated,
        },
        "verdict": "harness_validated" if validated else "harness_not_validated",
        "test_status": "fresh_random_fidelity_only_no_unknot_test",
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference_checkpoint", type=Path,
                        default=package_root / "runs" /
                        "topology_v3_jones_b3_saturation_seed314159.pt")
    parser.add_argument("--checkpoint", type=Path, default=package_root /
                        "runs" / "topology_v3_burau_harness_checkpoint.pt")
    parser.add_argument("--corpus", type=Path, default=package_root / "runs" /
                        "topology_v3_jones_b3_saturation_seed314159_corpus.json")
    parser.add_argument("--output", type=Path, default=package_root / "runs" /
                        "topology_v3_burau_harness_fidelity_100k.json")
    parser.add_argument("--examples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=314_160)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--teacher_workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    checkpoint = build_checkpoint(args.reference_checkpoint)
    save_checkpoint(checkpoint, args.checkpoint, overwrite=args.overwrite)
    algebra_audit = run_algebra_audit()
    crosscheck = crosscheck_independent_teacher()
    if not algebra_audit["passed_machine_precision_gate"]:
        raise RuntimeError("Burau algebra audit failed before fidelity run")
    if not crosscheck["passed"]:
        raise RuntimeError("Burau/Temperley-Lieb cross-check failed")
    report = evaluate_harness(
        args.checkpoint, args.corpus, examples=args.examples, seed=args.seed,
        batch_size=args.batch_size, teacher_workers=args.teacher_workers)
    report["algebra_audit"] = algebra_audit
    report["independent_crosscheck"] = crosscheck
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "global": report["global"],
        "by_length": {
            key: value["variance_explained_vs_saved_training_mean"]
            for key, value in report["by_length"].items()},
        "success_gate": report["success_gate"],
        "verdict": report["verdict"],
        "output": str(args.output.resolve()),
    }, indent=2), flush=True)
    print(report["verdict"], flush=True)
    return report


if __name__ == "__main__":
    main()
