"""Train the relation-regularized, Markov-consistent unknot model."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from markov_equivalence.embed.markov_moves import (
    max_gen, random_markov_view, stabilize,
)
from markov_equivalence.unknot.algebra_model import AlgebraAwareUnknotClassifier
from markov_equivalence.unknot.baselines import evaluate_baselines
from markov_equivalence.unknot.data import (
    MAX_GENERATOR, MAX_LENGTH, PairedUnknotDataset, UnknotDataset,
)
from markov_equivalence.unknot.hard_data import build_controlled_unknot_benchmark


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_pairs", type=int, default=5_000)
    parser.add_argument("--validation_pairs", type=int, default=1_000)
    parser.add_argument("--test_pairs", type=int, default=1_000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--relation_weight", type=float, default=0.1)
    parser.add_argument("--consistency_weight", type=float, default=1.0)
    parser.add_argument("--diversity_weight", type=float, default=0.1)
    parser.add_argument("--diversity_margin", type=float, default=0.3)
    parser.add_argument("--ranking_weight", type=float, default=0.5)
    parser.add_argument("--ranking_margin", type=float, default=0.5)
    parser.add_argument("--train_views", type=int, default=1)
    parser.add_argument("--eval_views", type=int, default=4)
    parser.add_argument("--view_moves", type=int, default=6)
    parser.add_argument(
        "--threshold_metric", choices=("accuracy", "f1"),
        default="accuracy")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help="auto uses CUDA when available and CPU otherwise")
    parser.add_argument("--run_name")
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if min(args.train_pairs, args.validation_pairs, args.test_pairs) <= 0:
        parser.error("all pair counts must be positive")
    if args.epochs <= 0 or args.batch_size < 2 or args.view_moves <= 0:
        parser.error("epochs, batch size, and view moves must be positive")
    if (args.relation_weight < 0 or args.consistency_weight < 0
            or args.diversity_weight < 0 or args.diversity_margin <= 0
            or args.ranking_weight < 0 or args.ranking_margin < 0
            or args.train_views < 0 or args.eval_views < 0):
        parser.error("loss weights must be nonnegative")
    if args.run_name is not None and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("run_name may contain letters, digits, '.', '_' and '-'")
    return args


def _pad_words(words, device):
    padded = []
    for word in words:
        word = list(word)[:MAX_LENGTH]
        padded.append(word + [0] * (MAX_LENGTH - len(word)))
    return torch.tensor(padded, dtype=torch.long, device=device)


def make_markov_views(words, masks, rng, view_moves, device):
    """Create valid views, preferring an explicit stabilization when legal."""
    views = []
    for padded, mask in zip(words.cpu(), masks.cpu()):
        length = int(mask.sum().item())
        word = padded[:length].tolist()
        view = list(word)
        if max_gen(view) < MAX_GENERATOR and len(view) < MAX_LENGTH:
            stabilized = stabilize(view, rng, MAX_GENERATOR)
            if stabilized is not None:
                view = stabilized
        view = random_markov_view(
            view, rng, n_moves=view_moves,
            max_len=MAX_LENGTH, max_gen_allowed=MAX_GENERATOR,
            weights=(3, 3, 2, 2, 1, 1, 0),
        )
        views.append(view)
    return _pad_words(views, device)


def make_markov_view_batches(
        words, masks, rng, view_moves, device, view_count):
    """Generate independent valid Markov views of one padded batch."""
    return [
        make_markov_views(words, masks, rng, view_moves, device)
        for _ in range(view_count)
    ]


def paired_ranking_loss(logits, pair_count, margin):
    """Hinge loss for `[positives, negatives]` ordered batch logits."""
    if logits.shape[0] != 2 * pair_count:
        raise ValueError("logits must contain positives followed by negatives")
    positive = logits[:pair_count]
    negative = logits[pair_count:]
    targets = torch.ones_like(positive)
    return functional.margin_ranking_loss(
        positive, negative, targets, margin=margin)


def predict_probabilities(
        model, rows, device, batch_size=128, eval_views=0,
        view_moves=6, view_seed=0):
    loader = DataLoader(
        UnknotDataset(rows), batch_size=batch_size, shuffle=False)
    probabilities = []
    rng = random.Random(view_seed)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            words = batch["word"].to(device)
            masks = batch["mask"]
            views = make_markov_view_batches(
                words, masks, rng, view_moves, device, eval_views)
            logits = torch.stack(
                [model(words), *(model(view) for view in views)],
                dim=0,
            ).mean(dim=0)
            probabilities.extend(
                torch.sigmoid(logits).cpu().numpy().reshape(-1))
    return np.asarray(probabilities)


def select_decision_threshold(labels, probabilities, metric="accuracy"):
    """Select a threshold using validation predictions only."""
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if labels.shape != probabilities.shape or labels.ndim != 1:
        raise ValueError("labels and probabilities must be equal-length vectors")
    if metric not in {"accuracy", "f1"}:
        raise ValueError("metric must be 'accuracy' or 'f1'")
    unique = np.unique(probabilities)
    if len(unique) > 1:
        midpoints = (unique[:-1] + unique[1:]) / 2.0
    else:
        midpoints = np.asarray([], dtype=float)
    candidates = np.unique(np.concatenate([
        np.asarray([0.0, 0.5, 1.0]),
        midpoints,
    ]))
    score_function = accuracy_score if metric == "accuracy" else (
        lambda truth, predictions: f1_score(
            truth, predictions, zero_division=0))
    scored = []
    for threshold in candidates:
        predictions = probabilities >= threshold
        scored.append((
            float(score_function(labels, predictions)),
            -abs(float(threshold) - 0.5),
            -float(threshold),
            float(threshold),
        ))
    score, _, _, threshold = max(scored)
    return {
        "threshold": threshold,
        "metric": metric,
        "validation_score": score,
    }


def metrics_from_probabilities(rows, probabilities, threshold=0.5):
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    probabilities = np.asarray(probabilities)
    predictions = probabilities >= threshold
    paired = defaultdict(dict)
    for row, probability in zip(rows, probabilities):
        paired[row["pair_id"]][int(row["label"])] = probability
    paired_accuracy = np.mean([
        float(scores[1] > scores[0]) + 0.5 * float(scores[1] == scores[0])
        for scores in paired.values() if scores.keys() == {0, 1}
    ])
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "auc": float(roc_auc_score(labels, probabilities)),
        "paired_ranking_accuracy": float(paired_accuracy),
        "threshold": float(threshold),
        "n": len(rows),
    }


def evaluate(
        model, rows, device, batch_size=128, threshold=0.5,
        eval_views=0, view_moves=6, view_seed=0):
    probabilities = predict_probabilities(
        model, rows, device, batch_size=batch_size,
        eval_views=eval_views, view_moves=view_moves,
        view_seed=view_seed)
    return metrics_from_probabilities(rows, probabilities, threshold)


def invariance_diagnostics(model, rows, device, seed, view_moves,
                           max_examples=512):
    selected = rows[:max_examples]
    loader = DataLoader(
        UnknotDataset(selected), batch_size=len(selected), shuffle=False)
    batch = next(iter(loader))
    words = batch["word"].to(device)
    views = make_markov_views(
        words, batch["mask"], random.Random(seed), view_moves, device)
    model.eval()
    with torch.no_grad():
        original_embedding = model.embed(words)
        view_embedding = model.embed(views)
        original_logits = model.classify_embedding(original_embedding)
        view_logits = model.classify_embedding(view_embedding)
        generator_matrices = model.generator_matrices(1).reshape(
            MAX_GENERATOR, -1)
        generator_distances = (torch.pdist(generator_matrices)
                               / model.encoder.matrix_size ** 0.5)
    return {
        "mean_cosine_similarity": float(functional.cosine_similarity(
            original_embedding, view_embedding).mean().item()),
        "mean_embedding_l2": float(
            (original_embedding - view_embedding).norm(dim=1).mean().item()),
        "mean_logit_absolute_difference": float(
            (original_logits - view_logits).abs().mean().item()),
        "relation_residual": float(model.relation_loss().item()),
        "inverse_residual": float(model.inverse_residual().item()),
        "minimum_generator_distance": float(
            generator_distances.min().item()),
        "mean_generator_distance": float(
            generator_distances.mean().item()),
        "n": len(selected),
    }


def resolve_output_paths(args):
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[1] / "runs"
    run_name = args.run_name or f"v2_seed{args.seed}"
    checkpoint_path = output_dir / f"unknot_algebra_{run_name}.pt"
    results_path = output_dir / f"unknot_algebra_{run_name}.json"
    return output_dir, checkpoint_path, results_path


def select_device(requested):
    """Select only devices that support the required matrix exponential."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def main(argv=None):
    args = parse_args(argv)
    output_dir, checkpoint_path, results_path = resolve_output_paths(args)
    collisions = [
        path for path in (checkpoint_path, results_path) if path.exists()
    ]
    if collisions and not args.overwrite:
        raise FileExistsError(
            "refusing to overwrite existing run artifacts: "
            + ", ".join(str(path) for path in collisions)
            + "; choose --run_name or pass --overwrite")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    print(f"Using device: {device}")
    benchmark = build_controlled_unknot_benchmark(
        train_pairs=args.train_pairs,
        validation_pairs=args.validation_pairs,
        test_pairs=args.test_pairs,
        seed=args.seed)
    splits = benchmark["splits"]
    baselines = evaluate_baselines(splits["train"], splits["test"])
    print("Rows train/validation/test:",
          *(len(splits[name]) for name in ("train", "validation", "test")))
    print(f"Spelling baseline AUC: "
          f"{baselines['spelling_logistic']['auc']:.4f}")

    pair_batch_size = max(1, args.batch_size // 2)
    loader = DataLoader(
        PairedUnknotDataset(splits["train"]),
        batch_size=pair_batch_size,
        shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    model = AlgebraAwareUnknotClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    view_rng = random.Random(args.seed + 91_337)
    best_auc = float("-inf")
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = defaultdict(float)
        for batch in loader:
            positive_words = batch["positive_word"].to(device)
            negative_words = batch["negative_word"].to(device)
            positive_masks = batch["positive_mask"]
            negative_masks = batch["negative_mask"]
            pair_count = positive_words.shape[0]
            words = torch.cat([positive_words, negative_words], dim=0)
            masks = torch.cat([positive_masks, negative_masks], dim=0)
            labels = torch.cat([
                torch.ones(pair_count, 1, device=device),
                torch.zeros(pair_count, 1, device=device),
            ], dim=0)
            views = make_markov_view_batches(
                words, masks, view_rng, args.view_moves, device,
                args.train_views)
            all_word_batches = [words, *views]
            combined = torch.cat(all_word_batches, dim=0)
            combined_labels = labels.repeat(len(all_word_batches), 1)

            optimizer.zero_grad()
            embeddings = model.embed(combined)
            logits = model.classify_embedding(embeddings)
            classification = criterion(logits, combined_labels)
            embedding_batches = embeddings.chunk(len(all_word_batches))
            logit_batches = logits.chunk(len(all_word_batches))
            original_embedding = embedding_batches[0]
            original_logits = logit_batches[0]
            if views:
                consistency_terms = []
                for view_embedding, view_logits in zip(
                        embedding_batches[1:], logit_batches[1:]):
                    embedding_consistency = (
                        1.0 - functional.cosine_similarity(
                            original_embedding, view_embedding)).mean()
                    logit_consistency = functional.smooth_l1_loss(
                        original_logits, view_logits)
                    consistency_terms.append(
                        embedding_consistency + 0.1 * logit_consistency)
                consistency = torch.stack(consistency_terms).mean()
            else:
                consistency = embeddings.sum() * 0.0
            ranking = torch.stack([
                paired_ranking_loss(
                    batch_logits, pair_count, args.ranking_margin)
                for batch_logits in logit_batches
            ]).mean()
            relation = model.relation_loss()
            diversity = model.generator_diversity_loss(
                args.diversity_margin)
            loss = (classification
                    + args.consistency_weight * consistency
                    + args.relation_weight * relation
                    + args.diversity_weight * diversity
                    + args.ranking_weight * ranking)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for name, value in (
                    ("total", loss), ("classification", classification),
                    ("consistency", consistency), ("relation", relation),
                    ("diversity", diversity), ("ranking", ranking)):
                totals[name] += value.item()

        validation = evaluate(
            model, splits["validation"], device, args.batch_size)
        epoch_result = {
            "epoch": epoch,
            "losses": {
                name: value / len(loader) for name, value in totals.items()},
            "validation": validation,
        }
        history.append(epoch_result)
        print(f"Epoch {epoch}/{args.epochs} | "
              f"cls={epoch_result['losses']['classification']:.4f} | "
              f"cons={epoch_result['losses']['consistency']:.4f} | "
              f"rel={epoch_result['losses']['relation']:.4f} | "
              f"div={epoch_result['losses']['diversity']:.4f} | "
              f"rank={epoch_result['losses']['ranking']:.4f} | "
              f"val_auc={validation['auc']:.4f}")
        if validation["auc"] > best_auc:
            best_auc = validation["auc"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    validation_probabilities = predict_probabilities(
        model, splits["validation"], device,
        batch_size=args.batch_size, eval_views=args.eval_views,
        view_moves=args.view_moves, view_seed=args.seed + 31_337)
    validation_labels = np.asarray([
        row["label"] for row in splits["validation"]
    ], dtype=int)
    threshold_selection = select_decision_threshold(
        validation_labels, validation_probabilities,
        metric=args.threshold_metric)
    test_single_view = evaluate(
        model, splits["test"], device, args.batch_size,
        threshold=0.5)
    test_view_averaged_at_default_threshold = evaluate(
        model, splits["test"], device, args.batch_size,
        threshold=0.5, eval_views=args.eval_views,
        view_moves=args.view_moves, view_seed=args.seed + 47_771)
    test_metrics = evaluate(
        model, splits["test"], device, args.batch_size,
        threshold=threshold_selection["threshold"],
        eval_views=args.eval_views, view_moves=args.view_moves,
        view_seed=args.seed + 47_771)
    diagnostics = invariance_diagnostics(
        model, splits["test"], device, args.seed + 17,
        args.view_moves)
    print("Validation threshold:", json.dumps(
        threshold_selection, indent=2))
    print("Test single view @ 0.5:", json.dumps(
        test_single_view, indent=2))
    print("Test view-averaged @ 0.5:", json.dumps(
        test_view_averaged_at_default_threshold, indent=2))
    print("Test:", json.dumps(test_metrics, indent=2))
    print("Algebra diagnostics:", json.dumps(diagnostics, indent=2))

    output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {**vars(args), "output_dir": str(output_dir),
                     "device": str(device)}
    torch.save({
        "state_dict": best_state, "configuration": configuration,
        "best_epoch": best_epoch, "test": test_metrics,
        "threshold_selection": threshold_selection,
        "diagnostics": diagnostics,
    }, checkpoint_path)
    results = {
        "configuration": configuration,
        "benchmark": benchmark["metadata"],
        "baselines": baselines,
        "best_epoch": best_epoch,
        "history": history,
        "threshold_selection": threshold_selection,
        "test_single_view_at_0_5": test_single_view,
        "test_view_averaged_at_0_5":
            test_view_averaged_at_default_threshold,
        "test": test_metrics,
        "diagnostics": diagnostics,
        "checkpoint": str(checkpoint_path),
    }
    with open(results_path, "w") as handle:
        json.dump(results, handle, indent=2, default=str)
    print(f"Saved checkpoint -> {checkpoint_path}")
    print(f"Saved results -> {results_path}")
    return results


if __name__ == "__main__":
    main()
