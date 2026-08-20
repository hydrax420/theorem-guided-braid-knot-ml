"""Deterministic, cacheable topology features for v3 research ablations.

These features are values of known invariants, not certificates by themselves.
The inference cascade must use the exact polynomial objects before a learned
model and must treat a unit polynomial as an abstention.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from markov_equivalence.comparison.invariants import (
    alexander_feature_from_fingerprint,
    alexander_fingerprint,
)
from markov_equivalence.topology_unknot_v3.jones import (
    jones_polynomial,
    multi_point_jones_features,
)


FEATURE_MODES = frozenset({"none", "alexander", "jones", "all"})
DEFAULT_JONES_POINTS = (0.65, 0.8, 1.25, 1.5)


def word_key(word):
    normalized = [int(generator) for generator in word]
    payload = json.dumps(normalized, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def feature_dimension(
        mode, alexander_width=31, jones_points=DEFAULT_JONES_POINTS):
    if mode not in FEATURE_MODES:
        raise ValueError(f"unsupported feature mode {mode!r}")
    dimension = 0
    if mode in {"alexander", "all"}:
        dimension += int(alexander_width) + 2
    if mode in {"jones", "all"}:
        dimension += len(tuple(jones_points))
    return dimension


def _alexander_fingerprint_with_empty_unknot(word):
    word = tuple(int(generator) for generator in word)
    return (1,) if not word else alexander_fingerprint(word)


def topology_feature_record(
        word, mode="all", alexander_width=31,
        jones_points=DEFAULT_JONES_POINTS):
    """Compute one exact record and its bounded numeric readout."""
    if mode not in FEATURE_MODES:
        raise ValueError(f"unsupported feature mode {mode!r}")
    normalized = tuple(int(generator) for generator in word)
    vector = []
    record = {
        "word": list(normalized),
        "feature_mode": mode,
    }
    if mode in {"alexander", "all"}:
        fingerprint = _alexander_fingerprint_with_empty_unknot(normalized)
        record["alexander_fingerprint"] = list(fingerprint)
        vector.extend(alexander_feature_from_fingerprint(
            fingerprint, width=alexander_width))
    if mode in {"jones", "all"}:
        polynomial = jones_polynomial(normalized)
        record["jones_polynomial"] = [list(term) for term in polynomial]
        vector.extend(multi_point_jones_features(
            normalized, points=tuple(jones_points)))
    record["features"] = list(map(float, vector))
    expected = feature_dimension(mode, alexander_width, jones_points)
    if len(record["features"]) != expected:
        raise AssertionError("topology feature dimension mismatch")
    return record


def build_topology_feature_cache(
        split_rows, mode="all", alexander_width=31,
        jones_points=DEFAULT_JONES_POINTS):
    """Build one content-addressed cache without consulting class labels."""
    if mode == "none":
        records = {}
    else:
        records = {}
        for split_name in sorted(split_rows):
            for row in split_rows[split_name]:
                key = word_key(row["word"])
                if key not in records:
                    records[key] = topology_feature_record(
                        row["word"], mode=mode,
                        alexander_width=alexander_width,
                        jones_points=jones_points)
                elif records[key]["word"] != list(map(int, row["word"])):
                    raise AssertionError("SHA-256 word-key collision")
    return {
        "protocol": "exact_topology_feature_cache_v1",
        "configuration": {
            "mode": mode,
            "alexander_width": int(alexander_width),
            "jones_points": list(map(float, jones_points)),
            "feature_dimension": feature_dimension(
                mode, alexander_width, jones_points),
        },
        "metadata": {
            "unique_words": len(records),
            "labels_used_to_compute_features": False,
            "unit_polynomial_is_a_certificate": False,
        },
        "records": records,
    }


def save_topology_feature_cache(cache, path, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2) + "\n")
    return path


def load_topology_feature_cache(path):
    artifact = json.loads(Path(path).read_text())
    if artifact.get("protocol") != "exact_topology_feature_cache_v1":
        raise ValueError("unsupported topology feature-cache protocol")
    configuration = artifact["configuration"]
    expected = feature_dimension(
        configuration["mode"], configuration["alexander_width"],
        tuple(configuration["jones_points"]))
    if configuration["feature_dimension"] != expected:
        raise ValueError("feature-cache dimension metadata is inconsistent")
    for key, record in artifact["records"].items():
        if key != word_key(record["word"]):
            raise ValueError("feature-cache word hash is invalid")
        if len(record["features"]) != expected:
            raise ValueError("feature-cache record has the wrong dimension")
    return artifact


def feature_lookup(cache, word):
    key = word_key(word)
    try:
        record = cache["records"][key]
    except KeyError as error:
        raise KeyError(f"topology features are not cached for word {key}") \
            from error
    if record["word"] != list(map(int, word)):
        raise ValueError("feature-cache word does not match its key")
    return record["features"]
