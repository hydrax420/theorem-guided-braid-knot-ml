"""V3 inference: exact negative gates, verified search, learned estimate last."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from markov_equivalence.topology_unknot.predict import (
    RESEARCH_WARNING,
    parse_braid_word,
    released_residual_probability,
    topology_informed_predict,
)
from markov_equivalence.topology_unknot_v3.cascade import (
    topology_v3_certificate_cascade,
)
from markov_equivalence.topology_unknot_v3.features import (
    feature_dimension,
    topology_feature_record,
)
from markov_equivalence.topology_unknot_v3.model import (
    TopologyFusedUnknotClassifier,
)
from markov_equivalence.unknot.algebra_train import select_device


def load_v3_residual(checkpoint_path, device="auto", allow_ungated=False):
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    resolved_device = select_device(device)
    checkpoint = torch.load(
        path, map_location=resolved_device, weights_only=False)
    if checkpoint.get("protocol") != "topology_unknot_v3_residual_ablation":
        raise ValueError("checkpoint is not a v3 residual ablation")
    gate = checkpoint.get("validation_gate", {})
    if not gate.get("passed", False) and not allow_ungated:
        raise RuntimeError(
            "v3 residual checkpoint failed its validation gate")
    model = TopologyFusedUnknotClassifier(
        **checkpoint["model_configuration"]).to(resolved_device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint, path, resolved_device


def v3_residual_probability(
        word, checkpoint_path, device="auto", allow_ungated=False):
    model, checkpoint, path, resolved_device = load_v3_residual(
        checkpoint_path, device=device, allow_ungated=allow_ungated)
    mode = checkpoint["feature_mode"]
    dimension = feature_dimension(mode)
    if dimension != model.topology_feature_dimension:
        raise ValueError("checkpoint feature mode and model disagree")
    topology = None
    feature_record = None
    if dimension:
        feature_record = topology_feature_record(word, mode=mode)
        topology = torch.tensor(
            [feature_record["features"]], dtype=torch.float32,
            device=resolved_device)
    words = torch.tensor(
        [list(word) or [0]], dtype=torch.long, device=resolved_device)
    with torch.no_grad():
        probability = float(torch.sigmoid(
            model(words, topology)).item())
    return {
        "probability": probability,
        "threshold": float(
            checkpoint["threshold_selection"]["threshold"]),
        "checkpoint": str(path),
        "selected_ablation": checkpoint["selected_ablation"],
        "feature_mode": mode,
        "topology_feature_record": feature_record,
        "validation_gate": checkpoint["validation_gate"],
        "certificate": False,
    }


def topology_v3_predict(
        word, residual_checkpoint=None, policy_checkpoint=None,
        device="auto", finite_groups=("S3", "A4"),
        assignment_budget=100_000, search_max_depth=8,
        search_max_word_length=10, search_max_strands=5,
        search_max_states=50_000, exact_search_without_policy=False,
        use_release_residual=True, allow_ungated_residual=False,
        allow_ungated_policy=False, eval_views=4, view_moves=6):
    word = parse_braid_word(word)
    exact = topology_v3_certificate_cascade(
        word, finite_groups=finite_groups,
        assignment_budget=assignment_budget)
    if exact["certified"]:
        return {
            "decision": "certified_nonunknot",
            "certified": True,
            "certificate_direction": "nonunknot",
            "word": word,
            "exact_cascade": exact,
            "search": {"status": "not_run_exact_negative_certificate"},
            "residual_model": {"status": "not_run_certified"},
            "warning": None,
        }

    # Reuse only the already verified path-search implementation.  Its neural
    # residual is disabled here so Jones always precedes every approximation.
    searched = topology_informed_predict(
        word, policy_checkpoint=policy_checkpoint, device=device,
        finite_groups=finite_groups, assignment_budget=assignment_budget,
        search_max_depth=search_max_depth,
        search_max_word_length=search_max_word_length,
        search_max_strands=search_max_strands,
        search_max_states=search_max_states,
        exact_search_without_policy=exact_search_without_policy,
        use_release_residual=False,
        allow_ungated_policy=allow_ungated_policy,
        eval_views=eval_views, view_moves=view_moves)
    if searched["certified"]:
        return {
            **searched,
            "exact_cascade": exact,
        }

    if residual_checkpoint is not None:
        residual = v3_residual_probability(
            word, residual_checkpoint, device=device,
            allow_ungated=allow_ungated_residual)
        probability = residual["probability"]
    elif use_release_residual:
        residual = released_residual_probability(
            word, device=device, eval_views=eval_views,
            view_moves=view_moves)
        probability = residual["probability"]
    else:
        return {
            "decision": "unresolved",
            "certified": False,
            "certificate_direction": None,
            "word": word,
            "exact_cascade": exact,
            "search": searched["search"],
            "residual_model": {"status": "disabled"},
            "warning": RESEARCH_WARNING,
        }
    return {
        "decision": (
            "unknot_candidate" if probability >= residual["threshold"]
            else "nonunknot_candidate"),
        "certified": False,
        "certificate_direction": None,
        "word": word,
        "exact_cascade": exact,
        "search": searched["search"],
        "residual_model": {"status": "evaluated", **residual},
        "warning": RESEARCH_WARNING,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("word")
    parser.add_argument("--residual_checkpoint", type=Path)
    parser.add_argument("--policy_checkpoint", type=Path)
    parser.add_argument("--exact_search_without_policy", action="store_true")
    parser.add_argument("--no_release_residual", action="store_true")
    parser.add_argument("--allow_ungated_residual", action="store_true")
    parser.add_argument("--allow_ungated_policy", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = topology_v3_predict(
        args.word, residual_checkpoint=args.residual_checkpoint,
        policy_checkpoint=args.policy_checkpoint, device=args.device,
        exact_search_without_policy=args.exact_search_without_policy,
        use_release_residual=not args.no_release_residual,
        allow_ungated_residual=args.allow_ungated_residual,
        allow_ungated_policy=args.allow_ungated_policy)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
