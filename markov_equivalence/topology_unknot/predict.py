"""Certificate-safe topology-informed inference for one braid closure."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from core.permutation import num_components
from markov_equivalence.topology_unknot.certificates import (
    topology_certificate_cascade,
)
from markov_equivalence.topology_unknot.search_policy import (
    SimplificationPolicy,
    guided_path_search,
)
from markov_equivalence.unknot.algebra_model import AlgebraAwareUnknotClassifier
from markov_equivalence.unknot.algebra_train import (
    predict_probabilities,
    select_device,
)
from markov_equivalence.unknot.data import MAX_GENERATOR, MAX_LENGTH
from markov_equivalence.unknot.path_search import (
    BraidState,
    bounded_shortest_path,
    verify_certificate,
)


RESEARCH_WARNING = (
    "An unresolved learned probability is not a mathematical certificate. "
    "Only the attached exact witness or replayed simplification path is one.")
RELEASE_THRESHOLD = 0.6443360690970852
REFERENCE_WEIGHT = 0.35
GRID_WEIGHT = 0.65


def parse_braid_word(value):
    if isinstance(value, (list, tuple)):
        parsed = list(value)
    else:
        try:
            parsed = ast.literal_eval(str(value))
        except (SyntaxError, ValueError) as error:
            raise ValueError("braid word must be a Python-style integer list") \
                from error
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("braid word must be a list")
    word = [int(generator) for generator in parsed]
    if len(word) > MAX_LENGTH:
        raise ValueError(f"braid word exceeds maximum length {MAX_LENGTH}")
    if any(
            generator == 0 or abs(generator) > MAX_GENERATOR
            for generator in word):
        raise ValueError(
            f"generators must lie in ±1, ..., ±{MAX_GENERATOR}")
    strands = max((abs(generator) for generator in word), default=0) + 1
    components = 1 if not word else num_components(word, strands)
    if components != 1:
        raise ValueError(
            f"unknot detection requires one component, found {components}")
    return word


def load_policy(checkpoint_path, device="auto", allow_ungated=False):
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    resolved_device = select_device(device)
    checkpoint = torch.load(
        checkpoint_path, map_location=resolved_device, weights_only=True)
    if checkpoint.get("protocol") != "verified_markov_search_policy_v1":
        raise ValueError("checkpoint is not a verified Markov search policy")
    gate = checkpoint.get("validation_gate", {})
    if not gate.get("passed", False) and not allow_ungated:
        raise RuntimeError(
            "search-policy checkpoint failed its validation gate; use the "
            "debug override only for wiring tests")
    configuration = checkpoint["model_configuration"]
    model = SimplificationPolicy(**configuration).to(resolved_device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint, checkpoint_path, resolved_device


def _logit(probability):
    probability = min(max(float(probability), 1e-6), 1.0 - 1e-6)
    return math.log(probability / (1.0 - probability))


def _stable_view_seed(word, family, checkpoint_index):
    payload = repr((tuple(word), family, checkpoint_index)).encode("utf-8")
    return int.from_bytes(
        hashlib.blake2b(payload, digest_size=4).digest(), "big")


def _checkpoint_centered_logit(
        checkpoint_path, word, device, family, checkpoint_index,
        eval_views=4, view_moves=6):
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True)
    required = {"state_dict", "threshold_selection"}
    if not required <= checkpoint.keys():
        raise ValueError(f"incomplete unknot checkpoint: {checkpoint_path}")
    model = AlgebraAwareUnknotClassifier().to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    row = {"word": list(word), "label": 0.0, "pair_id": "inference"}
    probability = float(predict_probabilities(
        model, [row], device, batch_size=1, eval_views=eval_views,
        view_moves=view_moves,
        view_seed=_stable_view_seed(word, family, checkpoint_index))[0])
    threshold = float(checkpoint["threshold_selection"]["threshold"])
    return {
        "path": str(checkpoint_path),
        "probability": probability,
        "validation_threshold": threshold,
        "centered_logit": _logit(probability) - _logit(threshold),
    }


def released_residual_probability(
        word, package_root=None, device="auto", eval_views=4, view_moves=6):
    package_root = (
        Path(__file__).resolve().parents[1]
        if package_root is None else Path(package_root).resolve())
    resolved_device = select_device(device)
    families = {
        "balanced_v2": [
            package_root / "runs" /
            f"unknot_algebra_v2_balanced_seed{seed}.pt"
            for seed in (42, 43, 44)],
        "grid_v3": [
            package_root / "runs" /
            f"unknot_algebra_grid_v3_seed{seed}.pt"
            for seed in (42, 43, 44)],
    }
    details = {}
    means = {}
    for family, paths in families.items():
        details[family] = [
            _checkpoint_centered_logit(
                path, word, resolved_device, family, index,
                eval_views=eval_views, view_moves=view_moves)
            for index, path in enumerate(paths)
        ]
        means[family] = float(np.mean([
            item["centered_logit"] for item in details[family]]))
    blended_logit = (
        REFERENCE_WEIGHT * means["balanced_v2"]
        + GRID_WEIGHT * means["grid_v3"])
    probability = 1.0 / (1.0 + math.exp(-blended_logit))
    return {
        "same_as_frozen_release": True,
        "probability": probability,
        "threshold": RELEASE_THRESHOLD,
        "centered_family_logits": means,
        "family_weights": {
            "balanced_v2": REFERENCE_WEIGHT,
            "grid_v3": GRID_WEIGHT,
        },
        "checkpoints": details,
        "eval_views": eval_views,
        "view_moves": view_moves,
    }


def topology_informed_predict(
        word, policy_checkpoint=None, device="auto",
        finite_groups=("S3", "A4"), assignment_budget=100_000,
        search_max_depth=8, search_max_word_length=10,
        search_max_strands=5, search_max_states=50_000,
        exact_search_without_policy=False, use_release_residual=True,
        allow_ungated_policy=False, eval_views=4, view_moves=6):
    word = parse_braid_word(word)
    cascade = topology_certificate_cascade(
        word, finite_groups=finite_groups,
        assignment_budget=assignment_budget)
    if cascade["certified"]:
        return {
            "decision": "certified_nonunknot",
            "certified": True,
            "certificate_direction": "nonunknot",
            "word": word,
            "exact_cascade": cascade,
            "search": {"status": "not_run_exact_negative_certificate"},
            "residual_model": {"status": "not_run_certified"},
            "warning": None,
        }

    start = BraidState.from_word(word)
    certificate = None
    search = {"status": "not_requested"}
    if policy_checkpoint is not None:
        model, policy, resolved_path, resolved_device = load_policy(
            policy_checkpoint, device=device,
            allow_ungated=allow_ungated_policy)
        supported_strands = min(
            model.max_strands, model.max_generator + 1)
        effective_max_strands = min(
            search_max_strands, supported_strands)
        if start.strands <= effective_max_strands:
            certificate = guided_path_search(
                model, start, max_depth=search_max_depth,
                max_word_length=search_max_word_length,
                max_strands=effective_max_strands,
                max_states=search_max_states, device=resolved_device)
        search = {
            "status": (
                "policy_out_of_domain" if
                start.strands > effective_max_strands else
                "verified_path_found" if certificate else
                "budget_exhausted_or_no_path"),
            "method": "learned_guided_exact_neighbor_search",
            "policy_checkpoint": str(resolved_path),
            "policy_validation_gate": policy.get("validation_gate"),
            "requested_max_strands": search_max_strands,
            "effective_max_strands": effective_max_strands,
        }
    elif exact_search_without_policy:
        certificate = bounded_shortest_path(
            start, max_depth=search_max_depth,
            max_word_length=search_max_word_length,
            max_strands=search_max_strands,
            max_states=search_max_states)
        search = {
            "status": "verified_path_found" if certificate else
                      "budget_exhausted_or_no_path",
            "method": "unguided_bounded_shortest_path",
        }
    if certificate is not None:
        if not verify_certificate(certificate, start):
            raise AssertionError("inference received an invalid path")
        search["certificate"] = certificate.to_dict()
        return {
            "decision": "certified_unknot",
            "certified": True,
            "certificate_direction": "unknot",
            "word": word,
            "exact_cascade": cascade,
            "search": search,
            "residual_model": {"status": "not_run_certified"},
            "warning": None,
        }

    if not use_release_residual:
        return {
            "decision": "unresolved",
            "certified": False,
            "certificate_direction": None,
            "word": word,
            "exact_cascade": cascade,
            "search": search,
            "residual_model": {"status": "disabled"},
            "warning": RESEARCH_WARNING,
        }
    residual = released_residual_probability(
        word, device=device, eval_views=eval_views, view_moves=view_moves)
    probability = residual["probability"]
    return {
        "decision": (
            "unknot_candidate" if probability >= residual["threshold"]
            else "nonunknot_candidate"),
        "certified": False,
        "certificate_direction": None,
        "word": word,
        "exact_cascade": cascade,
        "search": search,
        "residual_model": {"status": "evaluated", **residual},
        "warning": RESEARCH_WARNING,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("word")
    parser.add_argument("--policy_checkpoint", type=Path)
    parser.add_argument("--finite_groups", nargs="*", default=["S3", "A4"])
    parser.add_argument("--assignment_budget", type=int, default=100_000)
    parser.add_argument("--search_max_depth", type=int, default=8)
    parser.add_argument("--search_max_word_length", type=int, default=10)
    parser.add_argument("--search_max_strands", type=int, default=5)
    parser.add_argument("--search_max_states", type=int, default=50_000)
    parser.add_argument("--exact_search_without_policy", action="store_true")
    parser.add_argument("--no_release_residual", action="store_true")
    parser.add_argument("--allow_ungated_policy", action="store_true")
    parser.add_argument("--eval_views", type=int, default=4)
    parser.add_argument("--view_moves", type=int, default=6)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = topology_informed_predict(
        args.word, policy_checkpoint=args.policy_checkpoint,
        device=args.device, finite_groups=tuple(args.finite_groups),
        assignment_budget=args.assignment_budget,
        search_max_depth=args.search_max_depth,
        search_max_word_length=args.search_max_word_length,
        search_max_strands=args.search_max_strands,
        search_max_states=args.search_max_states,
        exact_search_without_policy=args.exact_search_without_policy,
        use_release_residual=not args.no_release_residual,
        allow_ungated_policy=args.allow_ungated_policy,
        eval_views=args.eval_views, view_moves=args.view_moves)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
