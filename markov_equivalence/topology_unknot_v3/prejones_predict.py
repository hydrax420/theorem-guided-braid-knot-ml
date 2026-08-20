"""Inference with a neural pre-Jones estimate and exact Jones safety gate."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import torch

from core.permutation import num_components

from markov_equivalence.topology_unknot.certificates import (
    topology_certificate_cascade,
)
from markov_equivalence.topology_unknot.predict import (
    RESEARCH_WARNING,
    topology_informed_predict,
)
from markov_equivalence.topology_unknot_v3.jones import (
    jones_nontriviality_certificate,
)
from markov_equivalence.topology_unknot_v3.model import (
    TopologyFusedUnknotClassifier,
)
from markov_equivalence.topology_unknot_v3.train_prejones import (
    TRAINING_PROTOCOL as LEGACY_TRAINING_PROTOCOL,
)
from markov_equivalence.topology_unknot_v3.train_prejones_family import (
    TRAINING_PROTOCOL as FAMILY_TRAINING_PROTOCOL,
)
from markov_equivalence.unknot.algebra_train import select_device
from markov_equivalence.unknot.data import MAX_GENERATOR, MAX_LENGTH


PREJONES_MAXIMUM_LENGTH = 60


def parse_prejones_word(value, maximum_length=PREJONES_MAXIMUM_LENGTH):
    """Parse the v3 length-60 envelope without changing frozen parsers."""
    if isinstance(value, (list, tuple)):
        parsed = list(value)
    else:
        try:
            parsed = ast.literal_eval(str(value))
        except (SyntaxError, ValueError) as error:
            raise ValueError(
                "braid word must be a Python-style integer list") from error
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("braid word must be a list")
    word = [int(generator) for generator in parsed]
    if len(word) > maximum_length:
        raise ValueError(
            f"braid word exceeds pre-Jones maximum length {maximum_length}")
    if any(generator == 0 or abs(generator) > MAX_GENERATOR
           for generator in word):
        raise ValueError(
            f"generators must lie in ±1, ..., ±{MAX_GENERATOR}")
    strands = max((abs(generator) for generator in word), default=0) + 1
    components = 1 if not word else num_components(word, strands)
    if components != 1:
        raise ValueError(
            f"unknot detection requires one component, found {components}")
    return word


def load_prejones_residual(checkpoint_path, device="auto", allow_ungated=False):
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    resolved_device = select_device(device)
    checkpoint = torch.load(
        path, map_location=resolved_device, weights_only=False)
    protocol = checkpoint.get("protocol")
    if protocol not in {LEGACY_TRAINING_PROTOCOL, FAMILY_TRAINING_PROTOCOL}:
        raise ValueError("checkpoint is not a pre-Jones residual")
    if (protocol == LEGACY_TRAINING_PROTOCOL
            and checkpoint.get("feature_mode") != "none") or checkpoint.get(
                "jones_used_by_deployment_model") is not False:
        raise ValueError("pre-Jones checkpoint illegally contains Jones input")
    if checkpoint["model_configuration"].get(
            "topology_feature_dimension", 0) != 0:
        raise ValueError("pre-Jones checkpoint has topology inference inputs")
    if protocol == FAMILY_TRAINING_PROTOCOL and checkpoint.get(
            "confirmation_evaluated", True):
        raise ValueError("family pre-Jones checkpoint exposed confirmation")
    gate = checkpoint.get("validation_gate", {})
    if not gate.get("passed", False) and not allow_ungated:
        raise RuntimeError("pre-Jones checkpoint failed its validation gate")
    model = TopologyFusedUnknotClassifier(
        **checkpoint["model_configuration"]).to(resolved_device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint, path, resolved_device


def prejones_probability(
        word, checkpoint_path, device="auto", allow_ungated=False):
    model, checkpoint, path, resolved_device = load_prejones_residual(
        checkpoint_path, device=device, allow_ungated=allow_ungated)
    word = list(map(int, word))
    validated_length = checkpoint.get("padding_length")
    if (validated_length is not None
            and len(word) > int(validated_length)):
        raise ValueError("word exceeds the checkpoint's validated length")
    words = torch.tensor(
        [word or [0]], dtype=torch.long, device=resolved_device)
    with torch.no_grad():
        probability = float(torch.sigmoid(model(words)).item())
    return {
        "probability": probability,
        "threshold": float(
            checkpoint["threshold_selection"]["threshold"]),
        "checkpoint": str(path),
        "validation_gate": checkpoint["validation_gate"],
        "certificate": False,
        "stage": "before_exact_jones",
    }


def prejones_topology_predict(
        word, residual_checkpoint, policy_checkpoint=None, device="auto",
        finite_groups=("S3", "A4"), assignment_budget=100_000,
        search_max_depth=8, search_max_word_length=10,
        search_max_strands=5, search_max_states=50_000,
        exact_search_without_policy=False, allow_ungated_residual=False,
        allow_ungated_policy=False):
    """Return certificates when available and label every estimate as such."""
    word = parse_prejones_word(word)
    stage_order = [
        "prejones_exact_gates", "verified_path_search",
        "neural_prejones_estimate", "exact_jones_safety"]
    base = topology_certificate_cascade(
        word, finite_groups=finite_groups,
        assignment_budget=assignment_budget)
    if base["certified"]:
        return {
            "decision": "certified_nonunknot",
            "certified": True,
            "certificate_direction": "nonunknot",
            "word": word,
            "stage_order": stage_order,
            "prejones_exact_gates": base,
            "search": {"status": "not_run_exact_negative_certificate"},
            "neural_prejones_estimate": {
                "status": "not_run_exact_negative_certificate"},
            "jones_safety": {"status": "not_run_prior_certificate"},
            "warning": None,
        }

    if len(word) <= MAX_LENGTH:
        searched = topology_informed_predict(
            word, policy_checkpoint=policy_checkpoint, device=device,
            finite_groups=finite_groups, assignment_budget=assignment_budget,
            search_max_depth=search_max_depth,
            search_max_word_length=search_max_word_length,
            search_max_strands=search_max_strands,
            search_max_states=search_max_states,
            exact_search_without_policy=exact_search_without_policy,
            use_release_residual=False,
            allow_ungated_policy=allow_ungated_policy)
    else:
        searched = {
            "certified": False,
            "search": {
                "status": "not_run_outside_frozen_length_30_envelope",
                "input_length": len(word),
                "maximum_verified_length": MAX_LENGTH,
            },
        }
    if searched["certified"]:
        return {
            **searched,
            "stage_order": stage_order,
            "prejones_exact_gates": base,
            "neural_prejones_estimate": {
                "status": "not_run_verified_unknot_path"},
            "jones_safety": {"status": "not_run_prior_certificate"},
        }

    estimate = prejones_probability(
        word, residual_checkpoint, device=device,
        allow_ungated=allow_ungated_residual)
    jones = jones_nontriviality_certificate(word)
    if jones is not None:
        return {
            "decision": "certified_nonunknot",
            "certified": True,
            "certificate_direction": "nonunknot",
            "word": word,
            "stage_order": stage_order,
            "prejones_exact_gates": base,
            "search": searched["search"],
            "neural_prejones_estimate": {
                "status": "evaluated_before_jones", **estimate},
            "jones_safety": {
                "status": "certified_nontrivial",
                "certificate": jones,
                "overrode_neural_candidate": bool(
                    estimate["probability"] >= estimate["threshold"]),
            },
            "warning": None,
        }
    return {
        "decision": (
            "unknot_candidate"
            if estimate["probability"] >= estimate["threshold"]
            else "nonunknot_candidate"),
        "certified": False,
        "certificate_direction": None,
        "word": word,
        "stage_order": stage_order,
        "prejones_exact_gates": base,
        "search": searched["search"],
        "neural_prejones_estimate": {"status": "evaluated", **estimate},
        "jones_safety": {
            "status": "unit_polynomial_abstention",
            "reason": "Jones polynomial equal to one does not prove unknot"},
        "warning": RESEARCH_WARNING,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("word")
    parser.add_argument("--residual_checkpoint", type=Path, required=True)
    parser.add_argument("--policy_checkpoint", type=Path)
    parser.add_argument("--exact_search_without_policy", action="store_true")
    parser.add_argument("--allow_ungated_residual", action="store_true")
    parser.add_argument("--allow_ungated_policy", action="store_true")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = prejones_topology_predict(
        args.word, residual_checkpoint=args.residual_checkpoint,
        policy_checkpoint=args.policy_checkpoint, device=args.device,
        exact_search_without_policy=args.exact_search_without_policy,
        allow_ungated_residual=args.allow_ungated_residual,
        allow_ungated_policy=args.allow_ungated_policy)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
