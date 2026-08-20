"""Prove whether a Jones fidelity report used a pre-fine-tuning checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from markov_equivalence.topology_unknot_v3.jones_distill import (
    TRAINING_PROTOCOL as JONES_TRAINING_PROTOCOL,
)
from markov_equivalence.topology_unknot_v3.train_prejones_family import (
    TRAINING_PROTOCOL as FAMILY_TRAINING_PROTOCOL,
)


PROTOCOL = "topology_unknot_v3_jones_checkpoint_provenance_v1"


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _state_sha256(state_dict):
    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def audit_provenance(distillation_path, fidelity_report_path,
                     downstream_paths):
    distillation_path = Path(distillation_path)
    fidelity_report_path = Path(fidelity_report_path)
    distillation = torch.load(
        distillation_path, map_location="cpu", weights_only=False)
    fidelity = json.loads(fidelity_report_path.read_text())
    if distillation.get("protocol") != JONES_TRAINING_PROTOCOL:
        raise ValueError("audited checkpoint is not Jones distillation")
    if "auxiliary_head_state_dict" not in distillation:
        raise ValueError("pretraining checkpoint lacks its Jones head")
    file_sha = _file_sha256(distillation_path)
    configured_sha = fidelity["configuration"]["checkpoint_sha256"]
    if file_sha != configured_sha:
        raise ValueError("fidelity report did not use the audited checkpoint")

    downstream = []
    for path in map(Path, downstream_paths):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("protocol") != FAMILY_TRAINING_PROTOCOL:
            raise ValueError("downstream checkpoint has the wrong protocol")
        state = checkpoint["state_dict"]
        encoder = {
            name.removeprefix("encoder."): tensor
            for name, tensor in state.items() if name.startswith("encoder.")
        }
        if not encoder:
            raise ValueError("downstream checkpoint lacks an encoder")
        downstream.append({
            "path": str(path.resolve()),
            "file_sha256": _file_sha256(path),
            "protocol": checkpoint["protocol"],
            "encoder_state_sha256": _state_sha256(encoder),
            "has_auxiliary_jones_head": (
                "auxiliary_head_state_dict" in checkpoint),
            "different_from_evaluated_pretraining_encoder": (
                _state_sha256(encoder)
                != _state_sha256(distillation["encoder_state_dict"])),
            "confirmation_evaluated": bool(
                checkpoint.get("confirmation_evaluated", True)),
            "test_evaluated": bool(checkpoint.get("test_evaluated", True)),
        })
    checks = {
        "fidelity_file_hash_matches_pretraining_checkpoint": True,
        "evaluated_checkpoint_has_pretraining_protocol": True,
        "evaluated_checkpoint_contains_jones_head": True,
        "all_downstream_checkpoints_have_different_encoder_state": all(
            row["different_from_evaluated_pretraining_encoder"]
            for row in downstream),
        "no_downstream_checkpoint_contains_jones_head": all(
            not row["has_auxiliary_jones_head"] for row in downstream),
        "no_downstream_confirmation_or_test_evaluated": all(
            not row["confirmation_evaluated"] and not row["test_evaluated"]
            for row in downstream),
    }
    return {
        "protocol": PROTOCOL,
        "evaluated_pretraining_checkpoint": {
            "path": str(distillation_path.resolve()),
            "file_sha256": file_sha,
            "protocol": distillation["protocol"],
            "encoder_state_sha256": _state_sha256(
                distillation["encoder_state_dict"]),
            "auxiliary_head_state_sha256": _state_sha256(
                distillation["auxiliary_head_state_dict"]),
            "selected_training_examples": int(
                distillation["selected_training_examples"]),
            "validation_gate_passed": bool(
                distillation["validation_gate_passed"]),
        },
        "fidelity_report": {
            "path": str(fidelity_report_path.resolve()),
            "file_sha256": _file_sha256(fidelity_report_path),
            "configured_checkpoint_sha256": configured_sha,
            "examples": int(fidelity["configuration"]["examples"]),
        },
        "downstream_discriminative_checkpoints": downstream,
        "checks": checks,
        "passed": all(checks.values()),
        "diagnosis": (
            "fidelity_was_measured_before_discriminative_fine_tuning; "
            "catastrophic_forgetting_cannot_explain_the_reported_failure"),
        "confirmation_status": "not_materialized_not_loaded_not_evaluated",
    }


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distillation", type=Path, default=root / "runs" /
        "topology_v3_jones_distill_seed42.pt")
    parser.add_argument(
        "--fidelity_report", type=Path, default=root / "runs" /
        "topology_v3_jones_student_fidelity_b2_b9_100k.json")
    parser.add_argument(
        "--downstream", type=Path, nargs="+", default=[
            root / "runs" /
            f"topology_v3_prejones_family_distilled_tuned_seed{seed}.pt"
            for seed in (42, 43, 44)])
    parser.add_argument(
        "--output", type=Path, default=root / "runs" /
        "topology_v3_jones_checkpoint_provenance.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    report = audit_provenance(
        args.distillation, args.fidelity_report, args.downstream)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "passed": report["passed"],
        "diagnosis": report["diagnosis"],
        "checks": report["checks"],
        "output": str(args.output.resolve()),
    }, indent=2))
    return report


if __name__ == "__main__":
    main()
