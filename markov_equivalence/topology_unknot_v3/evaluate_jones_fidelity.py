"""Audit Jones student fidelity on fresh random knot braids.

The evaluator streams exact teacher targets and student predictions, refuses
every word seen as a base or Markov view during distillation, and reports
metrics globally, by length, by braid index, and by their joint bucket.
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
    _random_knot_word,
    _random_knot_word_at_index,
)
from markov_equivalence.topology_unknot_v3.jones import (
    multi_point_jones_features,
)
from markov_equivalence.topology_unknot_v3.jones_distill import (
    DEFAULT_POINTS,
    TRAINING_PROTOCOL,
    JonesAuxiliaryHead,
    _word_hash,
    load_jones_corpus,
)
from markov_equivalence.topology_unknot_v3.model import (
    StableUnimodularUnknotClassifier,
)
from markov_equivalence.unknot.algebra_train import select_device


PROTOCOL = "topology_unknot_v3_jones_student_fidelity_100k_v2"
LENGTH_BUCKETS = (
    (5, 14), (15, 24), (25, 34),
    (35, 44), (45, 52), (53, 60),
)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def length_bucket(length):
    length = int(length)
    for lower, upper in LENGTH_BUCKETS:
        if lower <= length <= upper:
            return f"{lower:02d}-{upper:02d}"
    raise ValueError("word length is outside the fidelity envelope")


class FidelityAccumulator:
    def __init__(self, dimensions):
        self.dimensions = int(dimensions)
        self.count = 0
        self.squared_error = np.zeros(self.dimensions, dtype=np.float64)
        self.absolute_error = np.zeros(self.dimensions, dtype=np.float64)
        self.training_mean_baseline = np.zeros(
            self.dimensions, dtype=np.float64)
        self.target_sum = np.zeros(self.dimensions, dtype=np.float64)
        self.target_square_sum = np.zeros(self.dimensions, dtype=np.float64)
        self.prediction_sum = np.zeros(self.dimensions, dtype=np.float64)
        self.prediction_square_sum = np.zeros(
            self.dimensions, dtype=np.float64)
        self.cross_sum = np.zeros(self.dimensions, dtype=np.float64)
        self.sign_matches = 0
        self.maximum_absolute_standardized_error = 0.0

    def update(
            self, target_standardized, prediction_standardized,
            target_original, prediction_original):
        target_standardized = np.asarray(target_standardized, dtype=np.float64)
        prediction_standardized = np.asarray(
            prediction_standardized, dtype=np.float64)
        if target_standardized.ndim != 2 or target_standardized.shape != (
                prediction_standardized.shape):
            raise ValueError("fidelity arrays have incompatible shapes")
        if target_standardized.shape[1] != self.dimensions:
            raise ValueError("fidelity target dimension changed")
        error = prediction_standardized - target_standardized
        self.count += len(target_standardized)
        self.squared_error += np.square(error).sum(axis=0)
        self.absolute_error += np.abs(error).sum(axis=0)
        self.training_mean_baseline += np.square(
            target_standardized).sum(axis=0)
        self.target_sum += target_standardized.sum(axis=0)
        self.target_square_sum += np.square(
            target_standardized).sum(axis=0)
        self.prediction_sum += prediction_standardized.sum(axis=0)
        self.prediction_square_sum += np.square(
            prediction_standardized).sum(axis=0)
        self.cross_sum += (
            target_standardized * prediction_standardized).sum(axis=0)
        target_sign = np.sign(np.asarray(target_original))
        prediction_sign = np.sign(np.asarray(prediction_original))
        self.sign_matches += int(np.equal(target_sign, prediction_sign).sum())
        self.maximum_absolute_standardized_error = max(
            self.maximum_absolute_standardized_error,
            float(np.abs(error).max()))

    def summary(self, points=DEFAULT_POINTS):
        if self.count <= 0:
            raise ValueError("cannot summarize an empty fidelity bucket")
        n = float(self.count)
        centered_target_ss = (
            self.target_square_sum - np.square(self.target_sum) / n)
        covariance = self.cross_sum - (
            self.target_sum * self.prediction_sum / n)
        target_variance_ss = centered_target_ss
        prediction_variance_ss = (
            self.prediction_square_sum
            - np.square(self.prediction_sum) / n)
        denominator = np.sqrt(np.maximum(
            target_variance_ss * prediction_variance_ss, 0.0))
        pearson = np.divide(
            covariance, denominator,
            out=np.full(self.dimensions, np.nan), where=denominator > 0)
        local_r2 = np.divide(
            self.squared_error, centered_target_ss,
            out=np.full(self.dimensions, np.inf),
            where=centered_target_ss > 0)
        local_r2 = 1.0 - local_r2
        total_squared_error = float(self.squared_error.sum())
        total_training_baseline = float(self.training_mean_baseline.sum())
        relative = total_squared_error / max(total_training_baseline, 1e-12)
        channel_metrics = []
        for index, point in enumerate(points):
            channel_metrics.append({
                "point": float(point),
                "standardized_mse": float(
                    self.squared_error[index] / n),
                "standardized_rmse": float(math.sqrt(
                    self.squared_error[index] / n)),
                "standardized_mae": float(
                    self.absolute_error[index] / n),
                "pearson_correlation": float(pearson[index]),
                "local_r_squared": float(local_r2[index]),
                "teacher_standard_deviation": float(math.sqrt(max(
                    centered_target_ss[index] / n, 0.0))),
            })
        finite_pearson = pearson[np.isfinite(pearson)]
        finite_r2 = local_r2[np.isfinite(local_r2)]
        return {
            "examples": self.count,
            "standardized_mse": total_squared_error / (
                n * self.dimensions),
            "standardized_rmse": math.sqrt(
                total_squared_error / (n * self.dimensions)),
            "standardized_mae": float(
                self.absolute_error.sum() / (n * self.dimensions)),
            "relative_to_saved_training_mean_baseline": relative,
            "variance_explained_vs_saved_training_mean": 1.0 - relative,
            "mean_channel_pearson_correlation": (
                float(finite_pearson.mean()) if len(finite_pearson) else None),
            "mean_channel_local_r_squared": (
                float(finite_r2.mean()) if len(finite_r2) else None),
            "sign_agreement": self.sign_matches / (n * self.dimensions),
            "maximum_absolute_standardized_error": (
                self.maximum_absolute_standardized_error),
            "channels": channel_metrics,
        }


def _load_student(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("protocol") != TRAINING_PROTOCOL:
        raise ValueError("checkpoint is not Jones distillation")
    if not checkpoint.get("validation_gate_passed", False):
        raise RuntimeError("Jones student failed its validation gate")
    if checkpoint.get("unknot_test_evaluated", True):
        raise RuntimeError("Jones student exposed an unknot test")
    if checkpoint.get("jones_used_at_deployment_inference", True):
        raise RuntimeError("Jones student checkpoint violates deployment boundary")
    model = StableUnimodularUnknotClassifier(
        matrix_size=8, scale_mode="preserve").to(device)
    model.encoder.load_state_dict(
        checkpoint["encoder_state_dict"], strict=True)
    head = JonesAuxiliaryHead(
        output_dimension=len(checkpoint["target_mean"])).to(device)
    head.load_state_dict(checkpoint["auxiliary_head_state_dict"], strict=True)
    model.eval()
    head.eval()
    mean = np.asarray(checkpoint["target_mean"], dtype=np.float64)
    scale = np.asarray(checkpoint["target_scale"], dtype=np.float64)
    return model, head, mean, scale, checkpoint


def _exact_teacher_target(arguments):
    """Pickle-safe ordered worker for exact Jones evaluation."""
    word, points = arguments
    return multi_point_jones_features(word, points=points)


def evaluate_fidelity(
        checkpoint_path, corpus_path, examples=100_000,
        seed=20_260_804, minimum_length=5, maximum_length=60,
        maximum_strands=9, batch_size=256, teacher_workers=4,
        fixed_braid_index=None, device="auto"):
    if examples < 100:
        raise ValueError("fidelity audit needs at least 100 examples")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if teacher_workers < 1:
        raise ValueError("teacher workers must be positive")
    corpus = load_jones_corpus(corpus_path)
    excluded_hashes = {
        row[key] for rows in corpus["splits"].values() for row in rows
        for key in ("word_sha256", "view_sha256")}
    resolved_device = select_device(device)
    model, head, target_mean, target_scale, checkpoint = _load_student(
        checkpoint_path, resolved_device)
    points = tuple(corpus["configuration"]["points"])
    if points != tuple(DEFAULT_POINTS):
        raise ValueError("fidelity points differ from the student contract")
    if maximum_length != int(corpus["configuration"]["maximum_length"]):
        raise ValueError("fidelity length differs from distillation envelope")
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
    student_seconds = 0.0
    generated = 0
    next_progress = 10_000
    started = time.perf_counter()
    executor = (
        ProcessPoolExecutor(max_workers=teacher_workers)
        if teacher_workers > 1 else None)

    try:
        while generated < examples:
            words = []
            targets = []
            lengths = []
            indices = []
            while len(words) < min(batch_size, examples - generated):
                attempts += 1
                if fixed_braid_index is None:
                    word = tuple(_random_knot_word(
                        rng, minimum_length, maximum_length,
                        maximum_strands))
                else:
                    word = tuple(_random_knot_word_at_index(
                        rng, minimum_length, maximum_length,
                        fixed_braid_index))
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
                indices.append(max(map(abs, word)) + 1)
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
                for word in words], dtype=torch.long, device=resolved_device)
            student_started = time.perf_counter()
            with torch.no_grad():
                prediction_standardized = head(
                    model.embed(encoded)).cpu().numpy()
            student_seconds += time.perf_counter() - student_started
            target_original = np.asarray(targets, dtype=np.float64)
            target_standardized = (
                target_original - target_mean[None, :]) / target_scale[None, :]
            prediction_original = (
                prediction_standardized * target_scale[None, :]
                + target_mean[None, :])
            accumulators["global"].update(
                target_standardized, prediction_standardized,
                target_original, prediction_original)
            for row_index, (length, braid_index) in enumerate(
                    zip(lengths, indices)):
                bucket = length_bucket(length)
                slices = slice(row_index, row_index + 1)
                values = (
                    target_standardized[slices],
                    prediction_standardized[slices],
                    target_original[slices], prediction_original[slices])
                length_accumulators[bucket].update(*values)
                index_accumulators[str(braid_index)].update(*values)
                joint_accumulators[f"{bucket}|B{braid_index}"].update(*values)
            generated += len(words)
            if generated >= next_progress or generated == examples:
                print(f"Jones fidelity {generated}/{examples}", flush=True)
                while next_progress <= generated:
                    next_progress += 10_000
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    elapsed = time.perf_counter() - started
    return {
        "protocol": PROTOCOL,
        "configuration": {
            "examples": examples,
            "seed": seed,
            "minimum_length": minimum_length,
            "maximum_length": maximum_length,
            "maximum_strands": maximum_strands,
            "fixed_braid_index": fixed_braid_index,
            "batch_size": batch_size,
            "teacher_workers": teacher_workers,
            "points": list(map(float, points)),
            "device": str(resolved_device),
            "length_buckets": [
                f"{lower:02d}-{upper:02d}" for lower, upper in LENGTH_BUCKETS],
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
            "validation_gate_passed": checkpoint["validation_gate_passed"],
            "unknot_test_evaluated": checkpoint["unknot_test_evaluated"],
            "jones_used_at_deployment_inference": checkpoint[
                "jones_used_at_deployment_inference"],
            "selected_training_examples": checkpoint[
                "selected_training_examples"],
        },
        "timing": {
            "wall_seconds": elapsed,
            "exact_teacher_seconds": teacher_seconds,
            "student_forward_seconds": student_seconds,
            "examples_per_wall_second": examples / elapsed,
        },
        "global": accumulators["global"].summary(points),
        "by_length": {
            key: accumulator.summary(points)
            for key, accumulator in sorted(length_accumulators.items())},
        "by_braid_index": {
            key: accumulator.summary(points)
            for key, accumulator in sorted(
                index_accumulators.items(), key=lambda item: int(item[0]))},
        "by_length_and_braid_index": {
            key: accumulator.summary(points)
            for key, accumulator in sorted(joint_accumulators.items())},
        "test_status": "fresh_random_fidelity_only_no_unknot_test",
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=package_root /
                        "runs" / "topology_v3_jones_distill_seed42.pt")
    parser.add_argument("--corpus", type=Path, default=package_root / "runs" /
                        "topology_v3_jones_distill_seed42_corpus.json")
    parser.add_argument("--examples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20_260_804)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument(
        "--maximum_strands", type=int, default=9,
        help=("largest sampled braid index (default: 9, the "
              "family-held-out task maximum)"))
    parser.add_argument("--fixed_braid_index", type=int)
    parser.add_argument("--teacher_workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument("--output", type=Path, default=package_root / "runs" /
                        "topology_v3_jones_student_fidelity_100k.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    report = evaluate_fidelity(
        args.checkpoint, args.corpus, examples=args.examples,
        seed=args.seed, maximum_strands=args.maximum_strands,
        batch_size=args.batch_size, teacher_workers=args.teacher_workers,
        fixed_braid_index=args.fixed_braid_index, device=args.device)
    report["configuration"].update({
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "corpus": str(args.corpus.resolve()),
        "corpus_sha256": _sha256(args.corpus),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "global": report["global"],
        "freshness_audit": report["freshness_audit"],
        "timing": report["timing"],
        "output": str(args.output.resolve()),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
