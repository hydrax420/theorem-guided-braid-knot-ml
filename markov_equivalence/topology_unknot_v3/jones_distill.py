"""Training-only Jones distillation for the topology-free pre-Jones encoder.

Exact Jones values supervise an auxiliary regression head during pretraining.
The head is discarded afterward; no Jones value is an input to the deployed
unknot residual.  Base braid words are split before deterministic Markov views
are generated and no test split exists in this protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset

from markov_equivalence.embed.markov_moves import random_markov_view
from markov_equivalence.topology_unknot_v3.auxiliary import (
    _random_knot_word,
    _random_knot_word_at_index,
)
from markov_equivalence.topology_unknot_v3.jones import (
    jones_polynomial,
    multi_point_jones_features,
)
from markov_equivalence.topology_unknot_v3.model import (
    StableUnimodularUnknotClassifier,
)
from markov_equivalence.unknot.algebra_train import select_device
from markov_equivalence.unknot.data import MAX_GENERATOR


CORPUS_PROTOCOL = "random_knot_jones_distillation_corpus_v1"
TRAINING_PROTOCOL = "topology_unknot_v3_jones_distillation_v1"
DEFAULT_POINTS = (0.65, 0.8, 1.25, 1.5)


def _word_hash(word):
    payload = json.dumps(list(map(int, word)), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(seed, *parts):
    payload = json.dumps([int(seed), *map(str, parts)], separators=(",", ":"))
    return int.from_bytes(hashlib.blake2b(
        payload.encode("utf-8"), digest_size=8).digest(), "big")


def _strict_encode(word, maximum_length):
    word = list(map(int, word))
    if len(word) > maximum_length:
        raise ValueError("Jones distillation refuses to truncate braid words")
    if any(value == 0 or abs(value) > MAX_GENERATOR for value in word):
        raise ValueError("Jones corpus contains an invalid generator")
    return torch.tensor(
        word + [0] * (maximum_length - len(word)), dtype=torch.long)


def build_jones_distillation_corpus(
        examples=10_000, seed=20_260_803, minimum_length=5,
        maximum_length=60, maximum_strands=6,
        validation_fraction=0.2, view_moves=10,
        points=DEFAULT_POINTS, fixed_braid_index=None):
    """Generate unique base/view orbit pairs with exact cached Jones targets."""
    if examples < 100:
        raise ValueError("Jones distillation needs at least 100 examples")
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must lie in [0.05, 0.5]")
    if minimum_length <= 0 or maximum_length < minimum_length:
        raise ValueError("invalid Jones corpus length bounds")
    if fixed_braid_index is not None:
        fixed_braid_index = int(fixed_braid_index)
        if not 2 <= fixed_braid_index <= MAX_GENERATOR + 1:
            raise ValueError("fixed braid index is outside model support")
        if fixed_braid_index > int(maximum_strands):
            raise ValueError("fixed braid index exceeds maximum strands")
    rng = random.Random(seed)
    rows = []
    seen_words = set()
    attempts = 0
    identical_views = 0
    maximum_attempts = examples * 50
    while len(rows) < examples and attempts < maximum_attempts:
        attempts += 1
        if fixed_braid_index is None:
            base = tuple(_random_knot_word(
                rng, minimum_length, maximum_length, maximum_strands))
            view_max_generator = MAX_GENERATOR
            view_weights = (3, 3, 2, 2, 1, 1, 0)
        else:
            base = tuple(_random_knot_word_at_index(
                rng, minimum_length, maximum_length, fixed_braid_index))
            view_max_generator = fixed_braid_index - 1
            view_weights = (3, 3, 2, 0, 1, 0, 0)
        if base in seen_words:
            continue
        try:
            polynomial = jones_polynomial(base)
        except (ArithmeticError, ValueError):
            continue
        example_id = _word_hash(base)
        view_rng = random.Random(_stable_seed(seed, example_id, "view"))
        view = None
        for _ in range(20):
            candidate = tuple(random_markov_view(
                base, view_rng, n_moves=view_moves,
                max_len=maximum_length,
                max_gen_allowed=view_max_generator,
                weights=view_weights))
            if fixed_braid_index is not None and (
                    max(map(abs, candidate)) + 1 != fixed_braid_index):
                continue
            if candidate not in seen_words and candidate != base:
                view = candidate
                break
        if view is None:
            view = base
            identical_views += 1
        try:
            view_polynomial = jones_polynomial(view)
        except (ArithmeticError, ValueError):
            continue
        if view_polynomial != polynomial:
            raise AssertionError("generated Markov view changed exact Jones")
        if view != base and view in seen_words:
            continue
        target = multi_point_jones_features(base, points=points)
        seen_words.add(base)
        seen_words.add(view)
        rows.append({
            "example_id": example_id,
            "word": list(base),
            "view_word": list(view),
            "word_sha256": _word_hash(base),
            "view_sha256": _word_hash(view),
            "length": len(base),
            "view_length": len(view),
            "strands": max(map(abs, base)) + 1,
            "target": list(map(float, target)),
            "jones_term_count": len(polynomial),
            "jones_minimum_exponent": int(polynomial[0][0]),
            "jones_maximum_exponent": int(polynomial[-1][0]),
        })
    if len(rows) != examples:
        raise RuntimeError(
            f"generated only {len(rows)}/{examples} Jones examples")
    rng.shuffle(rows)
    validation_count = max(1, round(examples * validation_fraction))
    validation_count = min(validation_count, examples - 1)
    validation = rows[:validation_count]
    train = rows[validation_count:]
    train_words = {
        tuple(row[key]) for row in train for key in ("word", "view_word")}
    validation_words = {
        tuple(row[key]) for row in validation
        for key in ("word", "view_word")}
    overlap = train_words & validation_words
    if overlap:
        raise AssertionError("Jones orbit words overlap across splits")
    return {
        "protocol": CORPUS_PROTOCOL,
        "changes": [
            "Split unique base braid words before using their Markov views.",
            "Cache exact signed-log Jones evaluations at four fixed points.",
            "Verify every generated view has the identical exact polynomial.",
            "Create development train/validation splits only; no test split exists.",
        ],
        "configuration": {
            "examples": int(examples),
            "seed": int(seed),
            "minimum_length": int(minimum_length),
            "maximum_length": int(maximum_length),
            "maximum_strands": int(maximum_strands),
            "fixed_braid_index": fixed_braid_index,
            "validation_fraction": float(validation_fraction),
            "view_moves": int(view_moves),
            "points": list(map(float, points)),
        },
        "metadata": {
            "generation_attempts": attempts,
            "train_base_words": len(train),
            "validation_base_words": len(validation),
            "exact_word_or_view_overlap": 0,
            "identical_view_count": identical_views,
            "labels_used_for_split": False,
            "all_views_exactly_verified": True,
            "test_status": "not_created_not_loaded_not_evaluated",
        },
        "splits": {"train": train, "validation": validation},
    }


def save_jones_corpus(corpus, path, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(corpus, indent=2) + "\n")
    return path


def load_jones_corpus(path):
    artifact = json.loads(Path(path).read_text())
    if artifact.get("protocol") != CORPUS_PROTOCOL:
        raise ValueError("unsupported Jones distillation corpus")
    if set(artifact.get("splits", {})) != {"train", "validation"}:
        raise ValueError("Jones corpus must contain development splits only")
    if artifact["metadata"].get("test_status") != (
            "not_created_not_loaded_not_evaluated"):
        raise ValueError("Jones distillation corpus exposed test data")
    train_words = {
        tuple(row[key]) for row in artifact["splits"]["train"]
        for key in ("word", "view_word")}
    validation_words = {
        tuple(row[key]) for row in artifact["splits"]["validation"]
        for key in ("word", "view_word")}
    if train_words & validation_words:
        raise ValueError("Jones corpus has cross-split orbit overlap")
    return artifact


class JonesOrbitDataset(Dataset):
    def __init__(self, rows, maximum_length):
        self.rows = list(rows)
        self.maximum_length = int(maximum_length)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {
            "word": _strict_encode(row["word"], self.maximum_length),
            "view_word": _strict_encode(
                row["view_word"], self.maximum_length),
            "target": torch.tensor(row["target"], dtype=torch.float32),
        }


class JonesAuxiliaryHead(nn.Module):
    def __init__(self, embedding_dimension=32, hidden_dimension=64,
                 output_dimension=len(DEFAULT_POINTS)):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, output_dimension),
        )

    def forward(self, embedding):
        return self.network(embedding)


def _target_normalization(rows):
    matrix = torch.tensor(
        [row["target"] for row in rows], dtype=torch.float32)
    mean = matrix.mean(dim=0)
    scale = matrix.std(dim=0, unbiased=False).clamp_min(1e-4)
    return mean, scale


def _evaluate(
        model, head, rows, maximum_length, batch_size, device,
        target_mean, target_scale):
    loader = DataLoader(
        JonesOrbitDataset(rows, maximum_length),
        batch_size=batch_size, shuffle=False)
    squared = 0.0
    baseline_squared = 0.0
    prediction_gap = 0.0
    cosine_sum = 0.0
    examples = 0
    model.eval()
    head.eval()
    with torch.no_grad():
        for batch in loader:
            words = batch["word"].to(device)
            views = batch["view_word"].to(device)
            target = (
                batch["target"].to(device) - target_mean) / target_scale
            original_embedding = model.embed(words)
            view_embedding = model.embed(views)
            original = head(original_embedding)
            view = head(view_embedding)
            prediction = 0.5 * (original + view)
            count = len(words)
            squared += float(functional.mse_loss(
                prediction, target, reduction="sum").item())
            baseline_squared += float(target.square().sum().item())
            prediction_gap += float(
                (original - view).abs().mean(dim=1).sum().item())
            cosine_sum += float(functional.cosine_similarity(
                original_embedding, view_embedding).sum().item())
            examples += count
    dimensions = len(target_mean)
    mse = squared / (examples * dimensions)
    baseline = baseline_squared / (examples * dimensions)
    relative = mse / max(baseline, 1e-12)
    return {
        "standardized_mse": mse,
        "constant_train_mean_mse": baseline,
        "relative_to_constant_baseline": relative,
        "variance_explained": 1.0 - relative,
        "mean_view_prediction_absolute_gap": prediction_gap / examples,
        "mean_view_embedding_cosine": cosine_sum / examples,
        "examples": examples,
    }


def _train_one(corpus, training_limit, args, device):
    train_rows = corpus["splits"]["train"][:training_limit]
    validation_rows = corpus["splits"]["validation"]
    target_mean, target_scale = _target_normalization(train_rows)
    target_mean = target_mean.to(device)
    target_scale = target_scale.to(device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model = StableUnimodularUnknotClassifier(
        matrix_size=8, scale_mode="preserve").to(device)
    head = JonesAuxiliaryHead(
        output_dimension=len(corpus["configuration"]["points"])).to(device)
    parameters = list(model.encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    loader = DataLoader(
        JonesOrbitDataset(train_rows, args.maximum_length),
        batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed))
    best_loss = float("inf")
    best_epoch = 0
    best_encoder = deepcopy(model.encoder.state_dict())
    best_head = deepcopy(head.state_dict())
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        head.train()
        totals = {
            "total": 0.0, "regression": 0.0,
            "prediction_consistency": 0.0,
            "embedding_consistency": 0.0,
            "relation": 0.0, "diversity": 0.0,
        }
        examples = 0
        for batch in loader:
            words = batch["word"].to(device)
            views = batch["view_word"].to(device)
            target = (
                batch["target"].to(device) - target_mean) / target_scale
            optimizer.zero_grad()
            original_embedding = model.embed(words)
            view_embedding = model.embed(views)
            original = head(original_embedding)
            view = head(view_embedding)
            regression = 0.5 * (
                functional.mse_loss(original, target)
                + functional.mse_loss(view, target))
            prediction_consistency = functional.smooth_l1_loss(
                original, view)
            embedding_consistency = (
                1.0 - functional.cosine_similarity(
                    original_embedding, view_embedding)).mean()
            relation = model.relation_loss()
            diversity = model.generator_diversity_loss()
            loss = (
                regression
                + args.prediction_consistency_weight
                * prediction_consistency
                + args.embedding_consistency_weight
                * embedding_consistency
                + args.relation_weight * relation
                + args.diversity_weight * diversity)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            count = len(words)
            values = {
                "total": loss,
                "regression": regression,
                "prediction_consistency": prediction_consistency,
                "embedding_consistency": embedding_consistency,
                "relation": relation,
                "diversity": diversity,
            }
            for name, value in values.items():
                totals[name] += float(value.item()) * count
            examples += count
        scheduler.step()
        validation = _evaluate(
            model, head, validation_rows, args.maximum_length,
            args.batch_size, device, target_mean, target_scale)
        history.append({
            "epoch": epoch,
            "training_losses": {
                name: value / examples for name, value in totals.items()},
            "learning_rate": optimizer.param_groups[0]["lr"],
            "validation": validation,
        })
        if validation["standardized_mse"] < best_loss:
            best_loss = validation["standardized_mse"]
            best_epoch = epoch
            best_encoder = deepcopy(model.encoder.state_dict())
            best_head = deepcopy(head.state_dict())
    model.encoder.load_state_dict(best_encoder, strict=True)
    head.load_state_dict(best_head, strict=True)
    training = _evaluate(
        model, head, train_rows, args.maximum_length,
        args.batch_size, device, target_mean, target_scale)
    validation = _evaluate(
        model, head, validation_rows, args.maximum_length,
        args.batch_size, device, target_mean, target_scale)
    return {
        "training_examples": len(train_rows),
        "best_epoch": best_epoch,
        "training": training,
        "validation": validation,
        "history": history,
        "target_mean": target_mean.detach().cpu().tolist(),
        "target_scale": target_scale.detach().cpu().tolist(),
        "encoder_state_dict": best_encoder,
        "head_state_dict": best_head,
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--minimum_length", type=int, default=5)
    parser.add_argument("--maximum_length", type=int, default=60)
    parser.add_argument("--maximum_strands", type=int, default=6)
    parser.add_argument("--fixed_braid_index", type=int)
    parser.add_argument("--view_moves", type=int, default=10)
    parser.add_argument(
        "--training_limits", type=int, nargs="+", default=[2_000, 8_000])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument(
        "--prediction_consistency_weight", type=float, default=0.25)
    parser.add_argument(
        "--embedding_consistency_weight", type=float, default=0.25)
    parser.add_argument("--relation_weight", type=float, default=0.05)
    parser.add_argument("--diversity_weight", type=float, default=0.05)
    parser.add_argument("--maximum_relative_loss", type=float, default=0.95)
    parser.add_argument("--minimum_view_cosine", type=float, default=0.90)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--run_name", default="topology_v3_jones_distill_seed42")
    parser.add_argument(
        "--output_dir", type=Path, default=package_root / "runs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("run_name contains invalid characters")
    if min(args.examples, args.epochs, args.batch_size) <= 0:
        parser.error("training parameters must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    corpus_path = args.corpus or (
        args.output_dir / f"{args.run_name}_corpus.json")
    report_path = args.output_dir / f"{args.run_name}.json"
    checkpoint_path = args.output_dir / f"{args.run_name}.pt"
    prospective = [report_path, checkpoint_path]
    if args.corpus is None:
        prospective.append(corpus_path)
    collisions = [path for path in prospective if path.exists()]
    if collisions and not args.overwrite:
        raise FileExistsError(
            "refusing to overwrite " + ", ".join(map(str, collisions)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.corpus is None:
        corpus = build_jones_distillation_corpus(
            examples=args.examples, seed=args.seed,
            minimum_length=args.minimum_length,
            maximum_length=args.maximum_length,
            maximum_strands=args.maximum_strands,
            view_moves=args.view_moves,
            fixed_braid_index=args.fixed_braid_index)
        save_jones_corpus(corpus, corpus_path, overwrite=args.overwrite)
    else:
        corpus = load_jones_corpus(corpus_path)
        args.maximum_length = int(
            corpus["configuration"]["maximum_length"])
    train_size = len(corpus["splits"]["train"])
    limits = sorted({
        min(int(limit), train_size) for limit in args.training_limits})
    if not limits or limits[0] < 2:
        raise ValueError("training limits must contain at least two examples")
    device = select_device(args.device)
    runs = []
    selected = None
    for limit in limits:
        print(f"Jones distillation n={limit}...", flush=True)
        result = _train_one(corpus, limit, args, device)
        runs.append({
            key: value for key, value in result.items()
            if not key.endswith("state_dict")})
        selected = result
        print(
            f"n={limit}: relative="
            f"{result['validation']['relative_to_constant_baseline']:.4f}, "
            f"view_cosine="
            f"{result['validation']['mean_view_embedding_cosine']:.4f}",
            flush=True)
    checks = {
        "beats_constant_target_baseline": bool(
            selected["validation"]["relative_to_constant_baseline"]
            <= args.maximum_relative_loss),
        "minimum_markov_view_cosine": bool(
            selected["validation"]["mean_view_embedding_cosine"]
            >= args.minimum_view_cosine),
        "corpus_has_no_test_split": set(corpus["splits"])
        == {"train", "validation"},
        "deployment_uses_no_jones_input": True,
    }
    gate_passed = all(checks.values())
    configuration = {
        **vars(args),
        "corpus": str(Path(corpus_path).resolve()),
        "corpus_sha256": _sha256(corpus_path),
        "output_dir": str(args.output_dir.resolve()),
        "device": str(device),
    }
    checkpoint = {
        "protocol": TRAINING_PROTOCOL,
        "configuration": configuration,
        "model_configuration": {
            "matrix_size": 8, "scale_mode": "preserve"},
        "encoder_state_dict": selected["encoder_state_dict"],
        "auxiliary_head_state_dict": selected["head_state_dict"],
        "target_mean": selected["target_mean"],
        "target_scale": selected["target_scale"],
        "selected_training_examples": selected["training_examples"],
        "validation": selected["validation"],
        "validation_gate_passed": gate_passed,
        "unknot_test_evaluated": False,
        "jones_used_at_deployment_inference": False,
    }
    torch.save(checkpoint, checkpoint_path)
    report = {
        "protocol": TRAINING_PROTOCOL,
        "changes": [
            "Pretrain the topology-free d=8 encoder on exact Jones targets.",
            "Enforce target and embedding consistency across verified Markov views.",
            "Discard the auxiliary head for downstream unknot training.",
            "Keep every unknot test and Jones inference input unavailable.",
        ],
        "configuration": configuration,
        "corpus_metadata": corpus["metadata"],
        "learning_curve": runs,
        "selected_training_examples": selected["training_examples"],
        "validation_gate": {
            "passed": gate_passed,
            "checks": checks,
            "thresholds": {
                "maximum_relative_loss": args.maximum_relative_loss,
                "minimum_view_cosine": args.minimum_view_cosine,
            },
        },
        "unknot_test_evaluated": False,
        "jones_used_at_deployment_inference": False,
        "checkpoint": str(checkpoint_path.resolve()),
    }
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({
        "validation_gate": report["validation_gate"],
        "selected_validation": selected["validation"],
        "report": str(report_path.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
