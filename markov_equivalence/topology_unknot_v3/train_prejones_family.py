"""Train the family-held-out pre-Jones residual with orbit bags.

Rows belonging to one negative presentation and its certified unknot control
are trained as a source orbit.  Mining is based on the source-level positive
minus negative margin, not on isolated negative rows.  The same frozen
development split supports a random-vs-Jones-distilled initialization
ablation; no confirmation family is materialized or scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from markov_equivalence.topology_unknot_v3.model import (
    TopologyFusedUnknotClassifier,
)
from markov_equivalence.topology_unknot_v3.prejones_family_data import (
    PROTOCOL as DATA_PROTOCOL,
    load_family_development,
)
from markov_equivalence.topology_unknot_v3.train_residual import (
    ExponentialMovingAverage,
    _model_diagnostics,
    _strict_encode,
    predict_probabilities,
)
from markov_equivalence.unknot.algebra_train import (
    metrics_from_probabilities,
    select_decision_threshold,
    select_device,
)


TRAINING_PROTOCOL = "topology_unknot_v3_prejones_family_orbit_v1"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _source_orbits(rows):
    grouped = defaultdict(lambda: defaultdict(dict))
    metadata = {}
    for row in rows:
        source_id = str(row["source_pair_id"])
        pair_id = str(row["pair_id"])
        label = int(row["label"])
        if label in grouped[source_id][pair_id]:
            raise ValueError("duplicate orbit label")
        grouped[source_id][pair_id][label] = row
        metadata[source_id] = row
    result = {}
    for source_id, pairs in grouped.items():
        incomplete = [pair_id for pair_id, pair in pairs.items()
                      if set(pair) != {0, 1}]
        if incomplete:
            raise ValueError("source orbit contains incomplete matched views")
        result[source_id] = {
            "family": str(metadata[source_id]["family"]),
            "pairs": [(pair[1], pair[0])
                      for _, pair in sorted(pairs.items())],
        }
    return result


class SourceOrbitDataset(Dataset):
    def __init__(self, rows, length_limit, padding_length, orbit_size,
                 seed):
        self.padding_length = int(padding_length)
        self.orbit_size = int(orbit_size)
        if self.orbit_size < 2:
            raise ValueError("orbit consistency needs at least two views")
        rng = random.Random(seed)
        self.sources = []
        for source_id, orbit in sorted(_source_orbits(rows).items()):
            eligible = [pair for pair in orbit["pairs"] if max(
                len(pair[0]["word"]), len(pair[1]["word"])) <= length_limit]
            if not eligible:
                continue
            indices = list(range(len(eligible)))
            rng.shuffle(indices)
            selected = [eligible[index] for index in indices[:self.orbit_size]]
            while len(selected) < self.orbit_size:
                selected.append(eligible[len(selected) % len(eligible)])
            self.sources.append((source_id, orbit["family"], selected))
        if not self.sources:
            raise ValueError("curriculum has no eligible source orbits")

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, index):
        source_id, family, pairs = self.sources[index]
        positive = torch.stack([
            _strict_encode(row["word"], self.padding_length)[0]
            for row, _ in pairs])
        negative = torch.stack([
            _strict_encode(row["word"], self.padding_length)[0]
            for _, row in pairs])
        return {
            "source_pair_id": source_id,
            "family": family,
            "positive_words": positive,
            "negative_words": negative,
        }


def _aggregate(rows, probabilities, key_name):
    grouped = defaultdict(lambda: defaultdict(list))
    exemplar = {}
    for row, probability in zip(rows, probabilities):
        key = str(row[key_name])
        label = int(row["label"])
        grouped[key][label].append(float(probability))
        exemplar[(key, label)] = row
    aggregate_rows = []
    aggregate_probability = []
    for key, labels in sorted(grouped.items()):
        if set(labels) != {0, 1}:
            raise ValueError(f"{key_name} aggregate lacks a class")
        for label in (0, 1):
            row = exemplar[(key, label)]
            aggregate_rows.append({
                "pair_id": key,
                "label": float(label),
                "word": row["word"],
                key_name: key,
            })
            aggregate_probability.append(float(np.mean(labels[label])))
    return aggregate_rows, np.asarray(aggregate_probability, dtype=float)


def _aggregate_independent_sources(rows, probabilities):
    grouped = defaultdict(list)
    exemplar = {}
    for row, probability in zip(rows, probabilities):
        label = int(row["label"])
        source_id = str(row[
            "control_source_id" if label == 1 else "negative_source_id"])
        key = (source_id, label)
        grouped[key].append(float(probability))
        exemplar[key] = row
    aggregate_rows = []
    aggregate_probability = []
    for (source_id, label), values in sorted(grouped.items()):
        row = exemplar[(source_id, label)]
        aggregate_rows.append({
            "pair_id": f"independent:{source_id}",
            "source_id": source_id,
            "label": float(label),
            "word": row["word"],
        })
        aggregate_probability.append(float(np.mean(values)))
    by_label = defaultdict(list)
    for index, row in enumerate(aggregate_rows):
        by_label[int(row["label"])].append(index)
    for label in (0, 1):
        for rank, index in enumerate(by_label[label]):
            aggregate_rows[index]["pair_id"] = f"independent-rank:{rank}"
    return aggregate_rows, np.asarray(aggregate_probability, dtype=float)


def evaluate_model(model, rows, device, padding_length, batch_size,
                   threshold=None):
    probability = predict_probabilities(
        model, rows, device, padding_length, batch_size=batch_size)
    source_pair_rows, source_pair_probability = _aggregate(
        rows, probability, "source_pair_id")
    source_rows, source_probability = _aggregate_independent_sources(
        rows, probability)
    family_rows, family_probability = _aggregate(rows, probability, "family")
    if threshold is None:
        threshold = select_decision_threshold(
            np.asarray([int(row["label"]) for row in source_rows]),
            source_probability)["threshold"]
    source_metrics = metrics_from_probabilities(
        source_rows, source_probability, threshold=threshold)
    source_metrics.pop("paired_ranking_accuracy", None)
    return {
        "threshold": float(threshold),
        "row_level": metrics_from_probabilities(
            rows, probability, threshold=threshold),
        "source_pair_aggregated": metrics_from_probabilities(
            source_pair_rows, source_pair_probability, threshold=threshold),
        "source_aggregated": source_metrics,
        "family_aggregated": metrics_from_probabilities(
            family_rows, family_probability, threshold=threshold),
        "source_rows": source_rows,
        "source_probabilities": source_probability.tolist(),
    }


def _source_margins(model, rows, device, padding_length, batch_size):
    probability = predict_probabilities(
        model, rows, device, padding_length, batch_size=batch_size)
    grouped = defaultdict(lambda: defaultdict(list))
    for row, value in zip(rows, probability):
        grouped[str(row["source_pair_id"])][int(row["label"])].append(
            float(value))
    return {
        source_id: float(np.mean(labels[1]) - np.mean(labels[0]))
        for source_id, labels in grouped.items()}


def _curriculum_limit(epoch, epochs, curriculum):
    schedule = sorted(set(map(int, curriculum)))
    if not schedule or schedule[0] <= 0:
        raise ValueError("invalid source-orbit curriculum")
    index = min(len(schedule) - 1, (epoch - 1) * len(schedule) // epochs)
    return schedule[index]


def train_one(
        train_rows, validation_rows, device, seed=42, epochs=24,
        batch_size=8, learning_rate=3e-4, curriculum=(40, 50, 60),
        orbit_size=4, relation_weight=0.05,
        orbit_consistency_weight=0.5, ranking_weight=0.75,
        diversity_weight=0.05, ema_decay=0.995,
        hard_source_fraction=0.25, hard_source_weight=3.0,
        jones_distillation=None, freeze_distilled_encoder_epochs=4,
        distilled_encoder_learning_rate_multiplier=0.1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    padding_length = max(len(row["word"])
                         for row in train_rows + validation_rows)
    model_configuration = {
        "matrix_size": 8,
        "scale_mode": "preserve",
        "topology_feature_dimension": 0,
    }
    model = TopologyFusedUnknotClassifier(**model_configuration).to(device)
    transfer = None
    if jones_distillation is not None:
        transfer = model.load_jones_distilled_encoder(
            jones_distillation, map_location=device)
    if jones_distillation is not None:
        optimizer = torch.optim.AdamW([
            {"params": model.encoder.parameters(),
             "lr": learning_rate *
             distilled_encoder_learning_rate_multiplier},
            {"params": model.classifier.parameters(),
             "lr": learning_rate},
        ], weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs)
    ema = ExponentialMovingAverage(model, decay=ema_decay)
    criterion = nn.BCEWithLogitsLoss()
    hard_source_ids = set()
    best_source_auc = float("-inf")
    best_epoch = 0
    best_state = deepcopy(ema.shadow)
    history = []

    for epoch in range(1, epochs + 1):
        encoder_frozen = bool(
            jones_distillation is not None
            and epoch <= freeze_distilled_encoder_epochs)
        model.encoder.requires_grad_(not encoder_frozen)
        length_limit = _curriculum_limit(epoch, epochs, curriculum)
        dataset = SourceOrbitDataset(
            train_rows, length_limit, padding_length, orbit_size,
            seed=seed * 10_000 + epoch)
        weights = [hard_source_weight if source_id in hard_source_ids else 1.0
                   for source_id, _, _ in dataset.sources]
        if hard_source_ids:
            loader = DataLoader(
                dataset, batch_size=batch_size,
                sampler=WeightedRandomSampler(
                    weights, num_samples=len(dataset), replacement=True,
                    generator=torch.Generator().manual_seed(seed + epoch)))
        else:
            loader = DataLoader(
                dataset, batch_size=batch_size, shuffle=True,
                generator=torch.Generator().manual_seed(seed + epoch))
        model.train()
        totals = defaultdict(float)
        steps = 0
        for batch in loader:
            positive = batch["positive_words"].to(device)
            negative = batch["negative_words"].to(device)
            source_count, views, length = positive.shape
            words = torch.cat([positive, negative], dim=1).reshape(
                source_count * 2 * views, length)
            labels = torch.cat([
                torch.ones(source_count, views, 1, device=device),
                torch.zeros(source_count, views, 1, device=device),
            ], dim=1).reshape(source_count * 2 * views, 1)
            optimizer.zero_grad()
            embedding = model.embed(words).reshape(
                source_count, 2, views, -1)
            logits = model.classify_embedding(
                embedding.reshape(source_count * 2 * views, -1)).reshape(
                    source_count, 2, views, 1)
            row_classification = criterion(
                logits.reshape(-1, 1), labels)
            source_logits = logits.mean(dim=2)
            source_labels = torch.tensor(
                [[[1.0], [0.0]]], device=device).expand(
                    source_count, -1, -1)
            source_classification = criterion(source_logits, source_labels)
            mean_embedding = functional.normalize(
                embedding.mean(dim=2), dim=-1)
            orbit_cosine = 1.0 - functional.cosine_similarity(
                embedding, mean_embedding.unsqueeze(2), dim=-1).mean()
            orbit_logit = (logits - source_logits.unsqueeze(2)).square().mean()
            orbit_consistency = orbit_cosine + 0.1 * orbit_logit
            ranking = functional.margin_ranking_loss(
                source_logits[:, 0], source_logits[:, 1],
                torch.ones_like(source_logits[:, 0]), margin=0.5)
            relation = model.relation_loss()
            diversity = model.generator_diversity_loss()
            classification = 0.5 * (
                row_classification + source_classification)
            loss = (classification
                    + orbit_consistency_weight * orbit_consistency
                    + ranking_weight * ranking
                    + relation_weight * relation
                    + diversity_weight * diversity)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)
            for name, value in (
                    ("total", loss), ("classification", classification),
                    ("orbit_consistency", orbit_consistency),
                    ("ranking", ranking), ("relation", relation),
                    ("diversity", diversity)):
                totals[name] += float(value.item())
            steps += 1
        scheduler.step()
        ema_model = deepcopy(model)
        ema.copy_to(ema_model)
        evaluation = evaluate_model(
            ema_model, validation_rows, device, padding_length, batch_size)
        margins = _source_margins(
            ema_model, train_rows, device, padding_length, batch_size * 4)
        hard_count = max(1, math.ceil(len(margins) * hard_source_fraction))
        ordered = sorted(margins.items(), key=lambda item: (item[1], item[0]))
        hard_source_ids = {source_id for source_id, _ in ordered[:hard_count]}
        history.append({
            "epoch": epoch,
            "curriculum_length_limit": length_limit,
            "eligible_source_orbits": len(dataset),
            "losses": {name: value / max(steps, 1)
                       for name, value in totals.items()},
            "learning_rate": optimizer.param_groups[0]["lr"],
            "classifier_learning_rate": optimizer.param_groups[-1]["lr"],
            "encoder_frozen": encoder_frozen,
            "validation": {
                key: value for key, value in evaluation.items()
                if key not in {"source_rows", "source_probabilities"}},
            "source_margin_mining": {
                "selected": hard_count,
                "minimum_margin": float(ordered[0][1]),
                "maximum_selected_margin": float(ordered[hard_count - 1][1]),
                "median_margin": float(np.median(list(margins.values()))),
            },
        })
        source_auc = evaluation["source_aggregated"]["auc"]
        if source_auc > best_source_auc:
            best_source_auc = source_auc
            best_epoch = epoch
            best_state = deepcopy(ema.shadow)
        print(
            f"seed={seed} epoch={epoch}/{epochs} sources={len(dataset)} "
            f"source_auc={source_auc:.4f} family_auc="
            f"{evaluation['family_aggregated']['auc']:.4f}", flush=True)

    model.load_state_dict(best_state, strict=True)
    final = evaluate_model(
        model, validation_rows, device, padding_length, batch_size)
    threshold = select_decision_threshold(
        np.asarray([int(row["label"]) for row in final["source_rows"]]),
        np.asarray(final["source_probabilities"]))
    final = evaluate_model(
        model, validation_rows, device, padding_length, batch_size,
        threshold=threshold["threshold"])
    return {
        "model_configuration": model_configuration,
        "seed": seed,
        "best_epoch": best_epoch,
        "padding_length": padding_length,
        "transfer": transfer,
        "history": history,
        "threshold_selection": threshold,
        "validation": {key: value for key, value in final.items()
                       if key not in {"source_rows", "source_probabilities"}},
        "diagnostics": _model_diagnostics(model),
        "state_dict": deepcopy(model.state_dict()),
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=package_root / "runs" /
                        "topology_v3_prejones_family_development.json")
    parser.add_argument("--jones_distillation", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--curriculum", type=int, nargs="+",
                        default=[40, 50, 60])
    parser.add_argument("--orbit_size", type=int, default=4)
    parser.add_argument("--freeze_distilled_encoder_epochs", type=int,
                        default=4)
    parser.add_argument(
        "--distilled_encoder_learning_rate_multiplier", type=float,
        default=0.1)
    parser.add_argument("--run_name", default=
                        "topology_v3_prejones_family_seed42")
    parser.add_argument("--output_dir", type=Path,
                        default=package_root / "runs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("run_name contains invalid characters")
    if min(args.epochs, args.batch_size, args.orbit_size) <= 0:
        parser.error("training parameters must be positive")
    if args.freeze_distilled_encoder_epochs < 0:
        parser.error("freeze epochs cannot be negative")
    if args.distilled_encoder_learning_rate_multiplier <= 0:
        parser.error("encoder learning-rate multiplier must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    report_path = args.output_dir / f"{args.run_name}.json"
    checkpoint_path = args.output_dir / f"{args.run_name}.pt"
    collisions = [path for path in (report_path, checkpoint_path)
                  if path.exists()]
    if collisions and not args.overwrite:
        raise FileExistsError("refusing to overwrite " +
                              ", ".join(map(str, collisions)))
    artifact = load_family_development(args.data)
    if artifact.get("protocol") != DATA_PROTOCOL:
        raise ValueError("wrong family-development protocol")
    device = select_device(args.device)
    result = train_one(
        artifact["splits"]["train"], artifact["splits"]["validation"],
        device, seed=args.seed, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        curriculum=args.curriculum, orbit_size=args.orbit_size,
        jones_distillation=args.jones_distillation,
        freeze_distilled_encoder_epochs=args.freeze_distilled_encoder_epochs,
        distilled_encoder_learning_rate_multiplier=
        args.distilled_encoder_learning_rate_multiplier)
    source_auc = float(result["validation"]["source_aggregated"]["auc"])
    family_auc = float(result["validation"]["family_aggregated"]["auc"])
    shortcut_max = max(artifact["metadata"][
        "shortcut_orientation_free_auc"].values())
    checks = {
        "data_gate_passed": True,
        "finite_model_diagnostics": bool(result["diagnostics"]["finite"]),
        "minimum_source_auc_0_65": source_auc >= 0.65,
        "minimum_advantage_over_maximum_shortcut_0_05": (
            source_auc - shortcut_max >= 0.05),
        "confirmation_not_materialized_or_evaluated": True,
        "deployment_has_no_jones_input": True,
        "distillation_checkpoint_gate_respected": (
            args.jones_distillation is None or result["transfer"] is not None),
    }
    gate_passed = all(checks.values())
    configuration = {
        **vars(args),
        "data": str(args.data.resolve()),
        "data_sha256": _sha256(args.data),
        "jones_distillation": (None if args.jones_distillation is None else
                               str(args.jones_distillation.resolve())),
        "device": str(device),
    }
    checkpoint = {
        "protocol": TRAINING_PROTOCOL,
        "stage": "after_prejones_exact_gates_before_exact_jones",
        "configuration": configuration,
        "model_configuration": result["model_configuration"],
        "state_dict": result["state_dict"],
        "padding_length": result["padding_length"],
        "threshold_selection": result["threshold_selection"],
        "validation": result["validation"],
        "validation_gate": {"passed": gate_passed, "checks": checks},
        "confirmation_evaluated": False,
        "test_evaluated": False,
        "jones_used_by_deployment_model": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    report = {
        "protocol": TRAINING_PROTOCOL,
        "changes": [
            "Train multiple matched Markov views as one source-orbit bag.",
            "Select checkpoints on independently aggregated validation-source AUC; reused training controls never inflate held-out source counts.",
            "Mine the lowest source-level positive-minus-negative margins.",
            "Compare random and gated Jones-distilled initialization without Jones inference input.",
            "Keep all three confirmation families unmaterialized and unscored.",
        ],
        "configuration": configuration,
        "data": {
            "protocol": artifact["protocol"],
            "negative_source_counts": artifact["metadata"][
                "negative_source_counts"],
            "family_split": artifact["metadata"]["family_split"],
            "shortcut_orientation_free_auc": artifact["metadata"][
                "shortcut_orientation_free_auc"],
            "overlap_audit": artifact["metadata"]["overlap_audit"],
            "confirmation_status": artifact["metadata"][
                "confirmation_status"],
        },
        "training": {key: value for key, value in result.items()
                     if key != "state_dict"},
        "validation_gate": {"passed": gate_passed, "checks": checks},
        "checkpoint": str(checkpoint_path.resolve()),
        "confirmation_status": "not_materialized_not_loaded_not_evaluated",
        "test_status": "no_test_split_created",
        "scientific_scope": (
            "Development validation on three held-out knot families; the "
            "separately reserved confirmation families remain untouched."),
    }
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({
        "validation_gate": report["validation_gate"],
        "source_auc": source_auc,
        "family_auc": family_auc,
        "confirmation_status": report["confirmation_status"],
        "report": str(report_path.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
