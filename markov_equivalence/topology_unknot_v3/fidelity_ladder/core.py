"""Generic contracts, samplers, reporters, and runner for fidelity rungs."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Callable, Mapping

import numpy as np
import torch
import torch.nn as nn

from markov_equivalence.topology_unknot_v3.evaluate_jones_fidelity import (
    LENGTH_BUCKETS,
    length_bucket,
)


PROTOCOL = "topology_unknot_v3_exact_representation_ladder_v1"
CONTINUOUS_THRESHOLD = 0.99
MAXIMUM_EXACT_ERROR = 1e-9
PREDECLARED_CRITERION = {
    "continuous_variance_explained_exclusive": CONTINUOUS_THRESHOLD,
    "continuous_maximum_absolute_error": MAXIMUM_EXACT_ERROR,
    "discrete_exact_match_accuracy": 1.0,
    "required_globally_and_in_every_populated_length_index_bucket": True,
    "predeclared_date": "2026-08-04",
}


@dataclass(frozen=True)
class TargetSpec:
    """Serializable contract for a rung's output."""

    key: str
    kind: str
    description: str
    normalization: str
    maximum_dimension: int

    def __post_init__(self):
        if self.kind not in {"continuous", "discrete"}:
            raise ValueError("target kind must be continuous or discrete")
        if self.maximum_dimension < 1:
            raise ValueError("target dimension must be positive")


@dataclass(frozen=True)
class RungConfig:
    """One complete experiment rung, excluding executable factories."""

    key: str
    order: int
    label: str
    indices: tuple[int, ...]
    full_examples_by_index: tuple[tuple[int, int], ...]
    smoke_examples_by_index: tuple[tuple[int, int], ...]
    minimum_length: int
    maximum_length: int
    batch_size: int
    seed: int
    target: TargetSpec
    exact_reference: str
    parametrized_model: str
    parameter_values: tuple[tuple[str, float], ...]
    source_urls: tuple[str, ...]
    execution_scope: str

    def __post_init__(self):
        if self.order < 1 or not self.indices:
            raise ValueError("rung order and indices must be positive")
        if tuple(sorted(set(self.indices))) != self.indices:
            raise ValueError("rung indices must be unique and sorted")
        if self.minimum_length < 1 or self.maximum_length < self.minimum_length:
            raise ValueError("invalid rung length envelope")
        if self.batch_size < 1:
            raise ValueError("rung batch size must be positive")
        for profile in (self.full_examples_by_index,
                        self.smoke_examples_by_index):
            mapping = dict(profile)
            if set(mapping) != set(self.indices):
                raise ValueError("every rung profile must cover every index")
            if any(value < 1 for value in mapping.values()):
                raise ValueError("rung example counts must be positive")

    def examples(self, profile):
        if profile == "full":
            return dict(self.full_examples_by_index)
        if profile == "smoke":
            return dict(self.smoke_examples_by_index)
        raise ValueError("profile must be full or smoke")

    def serializable(self, profile, examples_by_index=None):
        payload = asdict(self)
        payload["profile"] = profile
        payload["examples_by_index"] = {
            str(key): int(value) for key, value in (
                self.examples(profile) if examples_by_index is None
                else examples_by_index).items()}
        payload["parameter_values"] = dict(self.parameter_values)
        payload.pop("full_examples_by_index")
        payload.pop("smoke_examples_by_index")
        return payload


class ExactReference(ABC):
    """Independent reference implementation for one fixed braid index."""

    @abstractmethod
    def evaluate(self, encoded_words: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def metadata(self) -> dict:
        raise NotImplementedError


class ParametrizedModel(nn.Module, ABC):
    """Parametrized model implementation for one fixed braid index."""

    @abstractmethod
    def metadata(self) -> dict:
        raise NotImplementedError


@dataclass(frozen=True)
class RungDefinition:
    config: RungConfig
    reference_factory: Callable[[int, RungConfig], ExactReference]
    model_factory: Callable[[int, RungConfig], ParametrizedModel]
    algebra_audit: Callable[[RungConfig], dict]


def _pad_values(values, maximum_dimension, kind):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[1] > maximum_dimension:
        raise ValueError("rung output violates its target dimension")
    dtype = np.float64 if kind == "continuous" else np.int64
    padded = np.zeros(
        (values.shape[0], maximum_dimension), dtype=dtype)
    mask = np.zeros_like(padded, dtype=bool)
    width = values.shape[1]
    padded[:, :width] = values.astype(dtype, copy=False)
    mask[:, :width] = True
    return padded, mask


class ContinuousAccumulator:
    def __init__(self, dimensions):
        self.dimensions = int(dimensions)
        self.examples = 0
        self.dimension_count = np.zeros(self.dimensions, dtype=np.float64)
        self.target_sum = np.zeros(self.dimensions, dtype=np.float64)
        self.target_square_sum = np.zeros(self.dimensions, dtype=np.float64)
        self.squared_error = np.zeros(self.dimensions, dtype=np.float64)
        self.absolute_error = np.zeros(self.dimensions, dtype=np.float64)
        self.maximum_absolute_error = 0.0

    def update(self, target, prediction, mask):
        target = np.asarray(target, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)
        mask = np.asarray(mask, dtype=bool)
        if target.shape != prediction.shape or target.shape != mask.shape:
            raise ValueError("continuous fidelity shapes differ")
        if target.shape[1] != self.dimensions:
            raise ValueError("continuous target dimension changed")
        error = np.where(mask, prediction - target, 0.0)
        self.examples += target.shape[0]
        self.dimension_count += mask.sum(axis=0)
        self.target_sum += np.where(mask, target, 0.0).sum(axis=0)
        self.target_square_sum += np.where(
            mask, np.square(target), 0.0).sum(axis=0)
        self.squared_error += np.square(error).sum(axis=0)
        self.absolute_error += np.abs(error).sum(axis=0)
        if mask.any():
            self.maximum_absolute_error = max(
                self.maximum_absolute_error,
                float(np.max(np.abs(error[mask]))))

    def summary(self):
        if self.examples < 1:
            raise ValueError("cannot summarize an empty continuous bucket")
        valid = self.dimension_count > 0
        centered = np.zeros(self.dimensions, dtype=np.float64)
        centered[valid] = self.target_square_sum[valid] - np.square(
            self.target_sum[valid]) / self.dimension_count[valid]
        total_centered = float(centered.sum())
        total_error = float(self.squared_error.sum())
        active_values = float(self.dimension_count.sum())
        variance_explained = (
            1.0 - total_error / total_centered
            if total_centered > 0 else (1.0 if total_error == 0 else -math.inf))
        return {
            "examples": self.examples,
            "active_target_values": int(active_values),
            "standardized_mse": total_error / max(active_values, 1.0),
            "standardized_rmse": math.sqrt(
                total_error / max(active_values, 1.0)),
            "standardized_mae": float(
                self.absolute_error.sum() / max(active_values, 1.0)),
            "variance_explained": variance_explained,
            "maximum_absolute_error": self.maximum_absolute_error,
            "passed": bool(
                variance_explained > CONTINUOUS_THRESHOLD
                and self.maximum_absolute_error < MAXIMUM_EXACT_ERROR),
        }


class DiscreteAccumulator:
    def __init__(self, dimensions):
        self.dimensions = int(dimensions)
        self.examples = 0
        self.exact_matches = 0
        self.active_values = 0
        self.element_matches = 0
        self.maximum_hamming_distance = 0

    def update(self, target, prediction, mask):
        target = np.asarray(target, dtype=np.int64)
        prediction = np.asarray(prediction, dtype=np.int64)
        mask = np.asarray(mask, dtype=bool)
        if target.shape != prediction.shape or target.shape != mask.shape:
            raise ValueError("discrete fidelity shapes differ")
        matches = np.logical_or(~mask, target == prediction)
        hamming = np.logical_and(mask, target != prediction).sum(axis=1)
        self.examples += target.shape[0]
        self.exact_matches += int((hamming == 0).sum())
        self.active_values += int(mask.sum())
        self.element_matches += int(np.logical_and(mask, matches).sum())
        self.maximum_hamming_distance = max(
            self.maximum_hamming_distance, int(hamming.max(initial=0)))

    def summary(self):
        if self.examples < 1:
            raise ValueError("cannot summarize an empty discrete bucket")
        exact_accuracy = self.exact_matches / self.examples
        return {
            "examples": self.examples,
            "active_target_values": self.active_values,
            "exact_match_accuracy": exact_accuracy,
            "element_accuracy": (
                self.element_matches / max(self.active_values, 1)),
            "maximum_hamming_distance": self.maximum_hamming_distance,
            "passed": bool(exact_accuracy == 1.0),
        }


def _new_accumulator(target):
    if target.kind == "continuous":
        return ContinuousAccumulator(target.maximum_dimension)
    return DiscreteAccumulator(target.maximum_dimension)


def _word_hash(index, word):
    payload = json.dumps(
        [int(index), *map(int, word)], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sample_unique_words(
        rng, index, count, minimum_length, maximum_length, seen,
        stream_digest, excluded_hashes=None):
    excluded_hashes = set() if excluded_hashes is None else excluded_hashes
    words = []
    lengths = []
    attempts = 0
    duplicates = 0
    excluded_rejections = 0
    while len(words) < count:
        attempts += 1
        length = rng.randint(minimum_length, maximum_length)
        word = [
            rng.choice((-1, 1)) * rng.randint(1, index - 1)
            for _ in range(length)]
        if index > 2:
            position = rng.randrange(length)
            word[position] = rng.choice((-1, 1)) * (index - 1)
        digest = _word_hash(index, word)
        if digest in seen:
            duplicates += 1
            continue
        if digest in excluded_hashes:
            excluded_rejections += 1
            continue
        seen.add(digest)
        stream_digest.update(bytes.fromhex(digest))
        words.append(word)
        lengths.append(length)
    return words, lengths, attempts, duplicates, excluded_rejections


def _encode_words(words, maximum_length):
    return np.asarray([
        list(word) + [0] * (maximum_length - len(word))
        for word in words], dtype=np.int64)


def _update_group(accumulator, target, prediction, mask, selection):
    selection = np.asarray(selection, dtype=bool)
    if selection.any():
        accumulator.update(
            target[selection], prediction[selection], mask[selection])


def run_rung(
        definition, *, profile="full", examples_by_index=None,
        minimum_length=None, maximum_length=None, batch_size=None,
        excluded_hashes=None, batch_observer=None):
    """Run any registered rung without target-specific evaluator code."""
    config = definition.config
    examples_by_index = (
        config.examples(profile) if examples_by_index is None
        else {int(key): int(value) for key, value in examples_by_index.items()})
    if set(examples_by_index) != set(config.indices):
        raise ValueError("run override must cover exactly the configured indices")
    minimum_length = (
        config.minimum_length if minimum_length is None else int(minimum_length))
    maximum_length = (
        config.maximum_length if maximum_length is None else int(maximum_length))
    batch_size = config.batch_size if batch_size is None else int(batch_size)
    if minimum_length < 1 or maximum_length < minimum_length or batch_size < 1:
        raise ValueError("invalid run override")

    algebra_audit = definition.algebra_audit(config)
    if not algebra_audit.get("passed", False):
        raise RuntimeError(f"{config.key} algebra audit failed")
    global_accumulator = _new_accumulator(config.target)
    length_accumulators = defaultdict(lambda: _new_accumulator(config.target))
    index_accumulators = defaultdict(lambda: _new_accumulator(config.target))
    joint_accumulators = defaultdict(lambda: _new_accumulator(config.target))
    seen = set()
    stream_digest = hashlib.sha256()
    generation_attempts = 0
    duplicate_rejections = 0
    excluded_rejections = 0
    excluded_hashes = (
        frozenset() if excluded_hashes is None else frozenset(excluded_hashes))
    reference_seconds = 0.0
    model_seconds = 0.0
    index_contracts = {}
    started = time.perf_counter()

    for index in config.indices:
        reference = definition.reference_factory(index, config)
        model = definition.model_factory(index, config).eval()
        trainable = sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad)
        index_contracts[str(index)] = {
            "reference": reference.metadata(),
            "model": model.metadata(),
            "trainable_parameters": trainable,
        }
        rng = random.Random(config.seed + 1_000_003 * index)
        remaining = examples_by_index[index]
        while remaining:
            current = min(batch_size, remaining)
            words, lengths, attempts, duplicates, excluded = (
                _sample_unique_words(
                rng, index, current, minimum_length, maximum_length,
                seen, stream_digest, excluded_hashes))
            generation_attempts += attempts
            duplicate_rejections += duplicates
            excluded_rejections += excluded
            if batch_observer is not None:
                batch_observer(index, words)
            encoded = _encode_words(words, maximum_length)

            reference_started = time.perf_counter()
            target_values = reference.evaluate(encoded)
            reference_seconds += time.perf_counter() - reference_started
            model_started = time.perf_counter()
            with torch.no_grad():
                prediction_values = model(
                    torch.from_numpy(encoded)).detach().cpu().numpy()
            model_seconds += time.perf_counter() - model_started
            target, target_mask = _pad_values(
                target_values, config.target.maximum_dimension,
                config.target.kind)
            prediction, prediction_mask = _pad_values(
                prediction_values, config.target.maximum_dimension,
                config.target.kind)
            if not np.array_equal(target_mask, prediction_mask):
                raise ValueError("reference/model output widths differ")
            global_accumulator.update(target, prediction, target_mask)
            lengths_array = np.asarray(lengths, dtype=np.int64)
            for lower, upper in LENGTH_BUCKETS:
                key = f"{lower:02d}-{upper:02d}"
                selection = np.logical_and(
                    lengths_array >= lower, lengths_array <= upper)
                _update_group(
                    length_accumulators[key], target, prediction,
                    target_mask, selection)
                _update_group(
                    joint_accumulators[f"{key}|B{index}"],
                    target, prediction, target_mask, selection)
            index_accumulators[str(index)].update(
                target, prediction, target_mask)
            remaining -= current
            generated = examples_by_index[index] - remaining
            if generated == examples_by_index[index] or (
                    generated // 10_000
                    != (generated - current) // 10_000):
                print(
                    f"{config.key} B{index}: {generated}/"
                    f"{examples_by_index[index]}", flush=True)

    global_summary = global_accumulator.summary()
    by_length = {
        key: accumulator.summary()
        for key, accumulator in sorted(length_accumulators.items())
        if accumulator.examples}
    by_index = {
        key: accumulator.summary()
        for key, accumulator in sorted(
            index_accumulators.items(), key=lambda item: int(item[0]))}
    by_joint = {
        key: accumulator.summary()
        for key, accumulator in sorted(joint_accumulators.items())
        if accumulator.examples}
    all_groups = [global_summary, *by_length.values(), *by_index.values()]
    passed = bool(algebra_audit["passed"] and all(
        summary["passed"] for summary in all_groups))
    elapsed = time.perf_counter() - started
    return {
        "key": config.key,
        "order": config.order,
        "label": config.label,
        "configuration": config.serializable(
            profile, examples_by_index=examples_by_index) | {
                "minimum_length": minimum_length,
                "maximum_length": maximum_length,
                "batch_size": batch_size,
            },
        "component_contract": {
            "target_invariant": asdict(config.target),
            "exact_reference": config.exact_reference,
            "parametrized_model": config.parametrized_model,
            "fidelity_reporter": (
                "masked_continuous_variance" if config.target.kind ==
                "continuous" else "masked_discrete_exact_match"),
            "independent_reference_model_code_paths": True,
            "by_index": index_contracts,
        },
        "algebra_audit": algebra_audit,
        "freshness_audit": {
            "fresh_unique_words": len(seen),
            "fresh_duplicate_rejections": duplicate_rejections,
            "previous_stream_hashes_excluded": len(excluded_hashes),
            "previous_stream_overlap_rejections": excluded_rejections,
            "accepted_previous_stream_overlap": 0,
            "generation_attempts": generation_attempts,
            "ordered_index_word_stream_sha256": stream_digest.hexdigest(),
        },
        "timing": {
            "wall_seconds": elapsed,
            "exact_reference_seconds": reference_seconds,
            "parametrized_model_seconds": model_seconds,
            "examples_per_wall_second": len(seen) / elapsed,
        },
        "global": global_summary,
        "by_length": by_length,
        "by_index": by_index,
        "by_length_and_index": by_joint,
        "success_gate": {
            "criterion": PREDECLARED_CRITERION,
            "all_populated_global_length_index_groups_passed": passed,
            "passed": passed,
        },
        "verdict": "rung_validated" if passed else "rung_not_validated",
    }


def run_ladder(registry, *, keys=None, profile="full", overrides=None):
    keys = list(registry) if keys is None else list(keys)
    unknown = set(keys) - set(registry)
    if unknown:
        raise KeyError(f"unknown ladder rungs: {sorted(unknown)}")
    definitions = sorted(
        (registry[key] for key in keys), key=lambda item: item.config.order)
    rung_reports = []
    started = time.perf_counter()
    for definition in definitions:
        options = {} if overrides is None else dict(
            overrides.get(definition.config.key, {}))
        rung_reports.append(run_rung(
            definition, profile=profile, **options))
    passed = all(report["success_gate"]["passed"] for report in rung_reports)
    return {
        "protocol": PROTOCOL,
        "predeclared_criterion": PREDECLARED_CRITERION,
        "profile": profile,
        "rung_order": [report["key"] for report in rung_reports],
        "rungs": rung_reports,
        "timing": {"wall_seconds": time.perf_counter() - started},
        "success_gate": {
            "all_executed_rungs_passed": passed,
            "passed": passed,
        },
        "verdict": "ladder_validated" if passed else "ladder_not_validated",
    }
