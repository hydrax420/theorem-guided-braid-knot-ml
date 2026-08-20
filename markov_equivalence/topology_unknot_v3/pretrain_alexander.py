"""Validation-only Alexander auxiliary pretraining and learning curve."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from markov_equivalence.topology_unknot_v3.auxiliary import (
    AlexanderAuxiliaryDataset,
    AlexanderAuxiliaryHead,
    build_alexander_corpus,
    load_alexander_corpus,
    masked_alexander_loss,
    save_alexander_corpus,
)
from markov_equivalence.topology_unknot_v3.model import (
    StableUnimodularUnknotClassifier,
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=1_000)
    parser.add_argument("--minimum_length", type=int, default=5)
    parser.add_argument("--maximum_length", type=int, default=30)
    parser.add_argument("--maximum_strands", type=int, default=6)
    parser.add_argument("--coefficient_width", type=int, default=31)
    parser.add_argument("--training_limits", type=int, nargs="+",
                        default=[128, 512])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--matrix_size", type=int, choices=(6, 8, 12),
                        default=6)
    parser.add_argument("--scale_mode", choices=("preserve", "blind"),
                        default="preserve")
    parser.add_argument("--warm_start", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--run_name", default="topology_v3_alexander_seed42")
    parser.add_argument("--output_dir", type=Path,
                        default=package_root / "runs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if min(args.examples, args.epochs, args.batch_size) <= 0:
        parser.error("examples, epochs, and batch size must be positive")
    if args.learning_rate <= 0:
        parser.error("learning rate must be positive")
    if args.warm_start is None and args.matrix_size == 6:
        args.warm_start = (
            package_root / "runs" / "unknot_algebra_grid_v3_seed42.pt")
    return args


def _evaluate(
        model, head, rows, batch_size, device, maximum_length,
        train_mean=None):
    loader = DataLoader(
        AlexanderAuxiliaryDataset(
            rows, maximum_length=maximum_length), batch_size=batch_size,
        shuffle=False)
    totals = {"total": 0.0, "coefficients": 0.0, "metadata": 0.0}
    baseline_total = 0.0
    examples = 0
    model.eval()
    head.eval()
    with torch.no_grad():
        for batch in loader:
            words = batch["word"].to(device)
            target = batch["target"].to(device)
            mask = batch["coefficient_mask"].to(device)
            prediction = head(model.embed(words))
            losses = masked_alexander_loss(prediction, target, mask)
            count = len(words)
            for name in totals:
                totals[name] += float(getattr(losses, name).item()) * count
            if train_mean is not None:
                baseline = train_mean.to(device).expand_as(target)
                baseline_total += float(masked_alexander_loss(
                    baseline, target, mask).total.item()) * count
            examples += count
    result = {name: value / examples for name, value in totals.items()}
    if train_mean is not None:
        result["constant_mean_baseline"] = baseline_total / examples
        result["relative_to_baseline"] = (
            result["total"] / result["constant_mean_baseline"])
    return result


def _train_one(corpus, limit, args, device):
    rows = corpus["splits"]["train"][:limit]
    if len(rows) < 2:
        raise ValueError("training limit supplies fewer than two examples")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model = StableUnimodularUnknotClassifier(
        matrix_size=args.matrix_size, scale_mode=args.scale_mode).to(device)
    transfer = None
    if args.warm_start is not None:
        transfer = model.load_legacy_checkpoint(
            args.warm_start, map_location=device)
    head = AlexanderAuxiliaryHead(
        coefficient_width=args.coefficient_width).to(device)
    parameters = list(model.encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    loader = DataLoader(
        AlexanderAuxiliaryDataset(
            rows, maximum_length=args.maximum_length),
        batch_size=args.batch_size,
        shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    train_targets = torch.tensor(
        [row["target"] for row in rows], dtype=torch.float32)
    train_mean = train_targets.mean(dim=0)
    best_loss = float("inf")
    best_epoch = 0
    best_model = deepcopy(model.encoder.state_dict())
    best_head = deepcopy(head.state_dict())
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        head.train()
        running = 0.0
        count = 0
        for batch in loader:
            words = batch["word"].to(device)
            target = batch["target"].to(device)
            mask = batch["coefficient_mask"].to(device)
            optimizer.zero_grad()
            prediction = head(model.embed(words))
            loss = masked_alexander_loss(
                prediction, target, mask).total
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            running += float(loss.item()) * len(words)
            count += len(words)
        scheduler.step()
        validation = _evaluate(
            model, head, corpus["splits"]["validation"],
            args.batch_size, device, args.maximum_length,
            train_mean=train_mean)
        history.append({
            "epoch": epoch,
            "training_loss": running / count,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "validation": validation,
        })
        if validation["total"] < best_loss:
            best_loss = validation["total"]
            best_epoch = epoch
            best_model = deepcopy(model.encoder.state_dict())
            best_head = deepcopy(head.state_dict())
    model.encoder.load_state_dict(best_model)
    head.load_state_dict(best_head)
    validation = _evaluate(
        model, head, corpus["splits"]["validation"],
        args.batch_size, device, args.maximum_length,
        train_mean=train_mean)
    return {
        "training_examples": len(rows),
        "best_epoch": best_epoch,
        "validation": validation,
        "history": history,
        "transfer": transfer,
        "encoder_state_dict": best_model,
        "head_state_dict": best_head,
    }


def main(argv=None):
    args = parse_args(argv)
    corpus_path = args.corpus or (
        args.output_dir / f"{args.run_name}_corpus.json")
    report_path = args.output_dir / f"{args.run_name}.json"
    checkpoint_path = args.output_dir / f"{args.run_name}.pt"
    collisions = [
        path for path in (report_path, checkpoint_path)
        if path.exists()
    ]
    if args.corpus is None and corpus_path.exists():
        collisions.append(corpus_path)
    if collisions and not args.overwrite:
        raise FileExistsError(
            "refusing to overwrite " + ", ".join(map(str, collisions)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.corpus is None:
        corpus = build_alexander_corpus(
            args.examples, seed=args.seed,
            minimum_length=args.minimum_length,
            maximum_length=args.maximum_length,
            maximum_strands=args.maximum_strands,
            coefficient_width=args.coefficient_width)
        save_alexander_corpus(corpus, corpus_path, overwrite=args.overwrite)
    else:
        corpus = load_alexander_corpus(corpus_path)
        args.maximum_length = int(
            corpus["configuration"]["maximum_length"])
        args.coefficient_width = int(
            corpus["configuration"]["coefficient_width"])
    train_size = len(corpus["splits"]["train"])
    limits = sorted({min(int(limit), train_size)
                     for limit in args.training_limits})
    if not limits or limits[0] < 2:
        raise ValueError("training limits must supply at least two examples")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = []
    selected = None
    for limit in limits:
        result = _train_one(corpus, limit, args, device)
        runs.append({key: value for key, value in result.items()
                     if not key.endswith("state_dict")})
        selected = result
        print(
            f"Alexander auxiliary n={limit}: "
            f"val={result['validation']['total']:.6f}, "
            f"relative={result['validation']['relative_to_baseline']:.4f}",
            flush=True)
    validation_gate = bool(
        selected["validation"]["relative_to_baseline"] < 0.95)
    configuration = {
        **vars(args),
        "corpus": str(Path(corpus_path).resolve()),
        "corpus_sha256": _sha256(corpus_path),
        "output_dir": str(args.output_dir.resolve()),
        "warm_start": (
            str(args.warm_start.resolve()) if args.warm_start else None),
        "device": str(device),
    }
    checkpoint = {
        "protocol": "topology_unknot_v3_alexander_pretraining",
        "configuration": configuration,
        "encoder_state_dict": selected["encoder_state_dict"],
        "auxiliary_head_state_dict": selected["head_state_dict"],
        "selected_training_examples": selected["training_examples"],
        "validation": selected["validation"],
        "validation_gate_passed": validation_gate,
        "unknot_test_evaluated": False,
    }
    torch.save(checkpoint, checkpoint_path)
    report = {
        "protocol": checkpoint["protocol"],
        "configuration": configuration,
        "corpus_metadata": corpus["metadata"],
        "learning_curve": runs,
        "selected_training_examples": selected["training_examples"],
        "validation_gate": {
            "criterion": "validation loss < 0.95 * train-mean baseline",
            "passed": validation_gate,
        },
        "unknot_test_evaluated": False,
        "checkpoint": str(checkpoint_path.resolve()),
    }
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"Saved -> {report_path}", flush=True)
    return report


if __name__ == "__main__":
    main()
