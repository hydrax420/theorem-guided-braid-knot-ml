"""Validation-gated v3 residual training and ordered architecture ablations.

The controlled test split is not loaded into a dataset, featurized, or scored
unless every declared validation gate passes and ``--open_test`` is explicit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from markov_equivalence.embed.markov_moves import (
    max_gen,
    random_markov_view,
    stabilize,
)
from markov_equivalence.topology_unknot_v3.features import (
    DEFAULT_JONES_POINTS,
    build_topology_feature_cache,
    feature_dimension,
    feature_lookup,
    load_topology_feature_cache,
    save_topology_feature_cache,
)
from markov_equivalence.topology_unknot_v3.model import (
    TopologyFusedUnknotClassifier,
)
from markov_equivalence.unknot.algebra_train import (
    metrics_from_probabilities,
    select_decision_threshold,
    select_device,
)
from markov_equivalence.unknot.baselines import evaluate_baselines
from markov_equivalence.unknot.data import MAX_GENERATOR


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_encode(word, maximum_length):
    word = list(map(int, word))
    if len(word) > maximum_length:
        raise ValueError(
            "refusing to truncate a braid word for the length curriculum")
    if any(
            generator == 0 or abs(generator) > MAX_GENERATOR
            for generator in word):
        raise ValueError("word contains an invalid generator")
    padded = word + [0] * (maximum_length - len(word))
    mask = [1.0] * len(word) + [0.0] * (maximum_length - len(word))
    return (
        torch.tensor(padded, dtype=torch.long),
        torch.tensor(mask, dtype=torch.float32),
    )


def _paired_rows(rows):
    grouped = defaultdict(dict)
    for row in rows:
        pair_id = str(row["pair_id"])
        label = int(row["label"])
        if label in grouped[pair_id]:
            raise ValueError(f"duplicate label {label} in pair {pair_id}")
        grouped[pair_id][label] = row
    incomplete = [
        pair_id for pair_id, values in grouped.items()
        if set(values) != {0, 1}
    ]
    if incomplete:
        raise ValueError("every residual-training pair needs both labels")
    return {
        pair_id: (values[1], values[0])
        for pair_id, values in grouped.items()
    }


def limit_paired_rows(rows, pair_limit, seed):
    """Select complete pairs only, deterministically and without replacement."""
    pairs = _paired_rows(rows)
    pair_ids = sorted(pairs)
    random.Random(seed).shuffle(pair_ids)
    if pair_limit is not None:
        pair_ids = pair_ids[:int(pair_limit)]
    selected = []
    for pair_id in pair_ids:
        selected.extend(pairs[pair_id])
    return selected


class CurriculumPairedDataset(Dataset):
    """Filter whole matched pairs by length; never truncate a presentation."""

    def __init__(
            self, rows, length_limit, padding_length,
            topology_cache=None):
        pairs = _paired_rows(rows)
        self.pairs = [
            (pair_id, positive, negative)
            for pair_id, (positive, negative) in sorted(pairs.items())
            if max(len(positive["word"]), len(negative["word"]))
            <= length_limit
        ]
        self.length_limit = int(length_limit)
        self.padding_length = int(padding_length)
        self.topology_cache = topology_cache
        self.topology_dimension = (
            int(topology_cache["configuration"]["feature_dimension"])
            if topology_cache is not None else 0)

    def __len__(self):
        return len(self.pairs)

    def _features(self, word):
        if self.topology_cache is None:
            return torch.empty(0, dtype=torch.float32)
        return torch.tensor(
            feature_lookup(self.topology_cache, word),
            dtype=torch.float32)

    def __getitem__(self, index):
        pair_id, positive, negative = self.pairs[index]
        positive_word, positive_mask = _strict_encode(
            positive["word"], self.padding_length)
        negative_word, negative_mask = _strict_encode(
            negative["word"], self.padding_length)
        return {
            "pair_id": pair_id,
            "positive_word": positive_word,
            "positive_mask": positive_mask,
            "positive_topology": self._features(positive["word"]),
            "negative_word": negative_word,
            "negative_mask": negative_mask,
            "negative_topology": self._features(negative["word"]),
        }


class ResidualRowDataset(Dataset):
    def __init__(self, rows, padding_length, topology_cache=None):
        self.rows = list(rows)
        self.padding_length = int(padding_length)
        self.topology_cache = topology_cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        word, mask = _strict_encode(row["word"], self.padding_length)
        topology = (
            torch.tensor(
                feature_lookup(self.topology_cache, row["word"]),
                dtype=torch.float32)
            if self.topology_cache is not None else
            torch.empty(0, dtype=torch.float32)
        )
        return {"word": word, "mask": mask, "topology": topology}


class ExponentialMovingAverage:
    """EMA over parameters and floating buffers, with exact integer buffers."""

    def __init__(self, model, decay=0.995):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must lie in [0, 1)")
        self.decay = float(decay)
        self.shadow = deepcopy(model.state_dict())

    @torch.no_grad()
    def update(self, model):
        current = model.state_dict()
        if current.keys() != self.shadow.keys():
            raise ValueError("model schema changed during EMA training")
        for key, value in current.items():
            if torch.is_floating_point(value):
                self.shadow[key].mul_(self.decay).add_(
                    value.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[key].copy_(value)

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)


def _make_markov_views(
        words, masks, rng, view_moves, maximum_length, device):
    views = []
    for padded, mask in zip(words.detach().cpu(), masks.detach().cpu()):
        length = int(mask.sum().item())
        original = padded[:length].tolist()
        view = list(original)
        if max_gen(view) < MAX_GENERATOR and len(view) < maximum_length:
            candidate = stabilize(view, rng, MAX_GENERATOR)
            if candidate is not None:
                view = candidate
        view = random_markov_view(
            view, rng, n_moves=view_moves,
            max_len=maximum_length, max_gen_allowed=MAX_GENERATOR,
            weights=(3, 3, 2, 2, 1, 1, 0),
        )
        encoded, _ = _strict_encode(view, maximum_length)
        views.append(encoded)
    return torch.stack(views).to(device)


def predict_probabilities(
        model, rows, device, padding_length, topology_cache=None,
        batch_size=128):
    loader = DataLoader(
        ResidualRowDataset(rows, padding_length, topology_cache),
        batch_size=batch_size, shuffle=False)
    values = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            words = batch["word"].to(device)
            topology = batch["topology"].to(device)
            logits = model(
                words, topology if topology.shape[-1] else None)
            values.extend(torch.sigmoid(logits).cpu().reshape(-1).tolist())
    return np.asarray(values, dtype=float)


def _eligible_length(schedule, rows, requested):
    pairs = _paired_rows(rows)
    available = [
        max(len(positive["word"]), len(negative["word"]))
        for positive, negative in pairs.values()
    ]
    if not available:
        raise ValueError("training split has no complete pairs")
    for limit in schedule:
        if limit >= requested and any(length <= limit for length in available):
            return limit
    for limit in schedule:
        if any(length <= limit for length in available):
            return limit
    raise ValueError("curriculum contains no eligible training pair")


def curriculum_limit(epoch, epochs, schedule, rows):
    schedule = tuple(sorted(set(map(int, schedule))))
    if not schedule or schedule[0] <= 0:
        raise ValueError("curriculum lengths must be positive")
    index = min(len(schedule) - 1, (epoch - 1) * len(schedule) // epochs)
    return _eligible_length(schedule, rows, schedule[index])


def mine_hard_negative_pairs(
        model, dataset, device, fraction=0.2, batch_size=128):
    """Retain the train negatives assigned the highest unknot probability."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("hard-negative fraction must lie in (0, 1]")
    negative_rows = [negative for _, _, negative in dataset.pairs]
    probabilities = predict_probabilities(
        model, negative_rows, device, dataset.padding_length,
        dataset.topology_cache, batch_size=batch_size)
    count = max(1, math.ceil(len(dataset) * fraction))
    hardest = np.argsort(probabilities)[-count:]
    return {
        dataset.pairs[index][0] for index in hardest
    }, {
        "selected": count,
        "minimum_selected_probability": float(
            probabilities[hardest].min()),
        "maximum_probability": float(probabilities.max()),
    }


def _known_negative_certificate(row, topology_cache=None):
    if int(row["label"]) != 0:
        return False
    certificate = row.get("certificate")
    if isinstance(certificate, dict):
        certificate_type = str(certificate.get("type", ""))
        if (certificate_type.startswith("nontrivial_")
                or certificate_type == "bennequin_inequality"):
            return True
    if topology_cache is not None:
        record = topology_cache["records"].get(
            hashlib.sha256(json.dumps(
                list(map(int, row["word"])), separators=(",", ":")
            ).encode("utf-8")).hexdigest())
        if record is not None and "jones_polynomial" in record:
            polynomial = tuple(map(tuple, record["jones_polynomial"]))
            return polynomial != ((0, 1),)
    return False


def residual_gate_audit(train_rows, validation_rows, topology_cache=None):
    """Measure shortcut leakage only on unresolved validation examples."""
    residual_train = [
        row for row in train_rows
        if not _known_negative_certificate(row, topology_cache)]
    residual_validation = [
        row for row in validation_rows
        if not _known_negative_certificate(row, topology_cache)]
    train_counts = Counter(int(row["label"]) for row in residual_train)
    validation_counts = Counter(
        int(row["label"]) for row in residual_validation)
    both_classes = all(
        train_counts[label] and validation_counts[label]
        for label in (0, 1))
    baseline = (
        evaluate_baselines(residual_train, residual_validation)
        if both_classes else None)
    return {
        "train_label_counts": dict(sorted(train_counts.items())),
        "validation_label_counts": dict(sorted(validation_counts.items())),
        "both_classes_present": both_classes,
        "spelling_baseline": (
            baseline["spelling_logistic"] if baseline else None),
        "meaning": (
            "negative certificates are removed; exact-positive path search "
            "is not assumed available"
        ),
    }


def _model_diagnostics(model):
    model.eval()
    with torch.no_grad():
        result = {
            "relation_residual": float(model.relation_loss().item()),
            "inverse_residual": float(model.inverse_residual().item()),
            "determinant_residual": float(
                model.determinant_residual().item()),
        }
    result["finite"] = all(math.isfinite(value) for value in result.values())
    return result


def train_one_configuration(
        train_rows, validation_rows, topology_cache, configuration,
        device, seed=42, epochs=12, batch_size=64,
        learning_rate=3e-4, curriculum=(10, 20, 30, 50, 75, 100),
        relation_weight=0.05, consistency_weight=0.5,
        ranking_weight=0.5, diversity_weight=0.05,
        view_moves=6, ema_decay=0.995,
        hard_negative_fraction=0.2, hard_negative_weight=3.0,
        alexander_pretraining=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    padding_length = max(
        len(row["word"]) for row in train_rows + validation_rows)
    model = TopologyFusedUnknotClassifier(**configuration).to(device)
    transfer = None
    if alexander_pretraining is not None:
        transfer = model.load_alexander_pretrained_encoder(
            alexander_pretraining, map_location=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs)
    ema = ExponentialMovingAverage(model, decay=ema_decay)
    criterion = nn.BCEWithLogitsLoss()
    rng = random.Random(seed + 91_337)
    mined_pair_ids = set()
    best_auc = float("-inf")
    best_epoch = 0
    best_state = deepcopy(ema.shadow)
    history = []

    for epoch in range(1, epochs + 1):
        length_limit = curriculum_limit(
            epoch, epochs, curriculum, train_rows)
        dataset = CurriculumPairedDataset(
            train_rows, length_limit, padding_length, topology_cache)
        weights = [
            hard_negative_weight if pair_id in mined_pair_ids else 1.0
            for pair_id, _, _ in dataset.pairs
        ]
        if mined_pair_ids:
            sampler = WeightedRandomSampler(
                weights, num_samples=len(dataset), replacement=True,
                generator=torch.Generator().manual_seed(seed + epoch))
            loader = DataLoader(
                dataset, batch_size=max(1, batch_size // 2),
                sampler=sampler)
        else:
            loader = DataLoader(
                dataset, batch_size=max(1, batch_size // 2), shuffle=True,
                generator=torch.Generator().manual_seed(seed + epoch))
        model.train()
        totals = defaultdict(float)
        steps = 0
        for batch in loader:
            positive_words = batch["positive_word"].to(device)
            negative_words = batch["negative_word"].to(device)
            masks = torch.cat([
                batch["positive_mask"], batch["negative_mask"]], dim=0)
            words = torch.cat([positive_words, negative_words], dim=0)
            topology = torch.cat([
                batch["positive_topology"],
                batch["negative_topology"],
            ], dim=0).to(device)
            pair_count = len(positive_words)
            labels = torch.cat([
                torch.ones(pair_count, 1, device=device),
                torch.zeros(pair_count, 1, device=device),
            ], dim=0)
            views = _make_markov_views(
                words, masks, rng, view_moves, padding_length, device)

            optimizer.zero_grad()
            original_embedding = model.embed(
                words, topology if topology.shape[-1] else None)
            view_embedding = model.embed(
                views, topology if topology.shape[-1] else None)
            logits = model.classify_embedding(original_embedding)
            view_logits = model.classify_embedding(view_embedding)
            classification = 0.5 * (
                criterion(logits, labels) + criterion(view_logits, labels))
            consistency = (
                1.0 - functional.cosine_similarity(
                    original_embedding, view_embedding)).mean()
            consistency = consistency + 0.1 * functional.smooth_l1_loss(
                logits, view_logits)
            ranking = 0.5 * (
                functional.margin_ranking_loss(
                    logits[:pair_count], logits[pair_count:],
                    torch.ones_like(logits[:pair_count]), margin=0.5)
                + functional.margin_ranking_loss(
                    view_logits[:pair_count], view_logits[pair_count:],
                    torch.ones_like(view_logits[:pair_count]), margin=0.5)
            )
            relation = model.relation_loss()
            diversity = model.generator_diversity_loss()
            loss = (
                classification
                + consistency_weight * consistency
                + ranking_weight * ranking
                + relation_weight * relation
                + diversity_weight * diversity
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)
            for name, value in (
                    ("total", loss), ("classification", classification),
                    ("consistency", consistency), ("ranking", ranking),
                    ("relation", relation), ("diversity", diversity)):
                totals[name] += float(value.item())
            steps += 1
        scheduler.step()

        ema_model = deepcopy(model)
        ema.copy_to(ema_model)
        validation_probabilities = predict_probabilities(
            ema_model, validation_rows, device, padding_length,
            topology_cache, batch_size=batch_size)
        validation = metrics_from_probabilities(
            validation_rows, validation_probabilities)
        new_hard, mining = mine_hard_negative_pairs(
            ema_model, dataset, device,
            fraction=hard_negative_fraction, batch_size=batch_size)
        mined_pair_ids.update(new_hard)
        history.append({
            "epoch": epoch,
            "curriculum_length_limit": length_limit,
            "eligible_training_pairs": len(dataset),
            "losses": {
                name: value / max(steps, 1)
                for name, value in totals.items()
            },
            "learning_rate": optimizer.param_groups[0]["lr"],
            "validation": validation,
            "hard_negative_mining": {
                **mining, "retained_pair_count": len(mined_pair_ids)},
        })
        if validation["auc"] > best_auc:
            best_auc = validation["auc"]
            best_epoch = epoch
            best_state = deepcopy(ema.shadow)

    model.load_state_dict(best_state, strict=True)
    validation_probabilities = predict_probabilities(
        model, validation_rows, device, padding_length,
        topology_cache, batch_size=batch_size)
    labels = np.asarray([
        int(row["label"]) for row in validation_rows])
    threshold = select_decision_threshold(labels, validation_probabilities)
    validation = metrics_from_probabilities(
        validation_rows, validation_probabilities,
        threshold=threshold["threshold"])
    return {
        "configuration": configuration,
        "best_epoch": best_epoch,
        "validation": validation,
        "threshold_selection": threshold,
        "diagnostics": _model_diagnostics(model),
        "history": history,
        "transfer": transfer,
        "padding_length": padding_length,
        "state_dict": deepcopy(model.state_dict()),
    }


def ordered_ablation_configurations(feature_modes=("none", "jones")):
    """Return the declared order: stable d sweep, scale, then topology."""
    configurations = [
        {
            "name": f"stable_d{dimension}_preserve",
            "matrix_size": dimension,
            "scale_mode": "preserve",
            "feature_mode": "none",
        }
        for dimension in (6, 8, 12)
    ]
    configurations.append({
        "name": "stable_d8_blind",
        "matrix_size": 8,
        "scale_mode": "blind",
        "feature_mode": "none",
    })
    for mode in feature_modes:
        if mode != "none":
            configurations.append({
                "name": f"stable_d8_preserve_{mode}",
                "matrix_size": 8,
                "scale_mode": "preserve",
                "feature_mode": mode,
            })
    return configurations


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=package_root / "runs" /
        "unknot_grid_generalization_data.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument(
        "--curriculum", type=int, nargs="+",
        default=[10, 20, 30, 50, 75, 100])
    parser.add_argument(
        "--feature_modes", nargs="+", choices=("none", "jones", "all"),
        default=["none", "jones"])
    parser.add_argument("--max_train_pairs", type=int)
    parser.add_argument("--max_validation_pairs", type=int)
    parser.add_argument("--min_validation_auc", type=float, default=0.90)
    parser.add_argument("--max_residual_spelling_auc", type=float,
                        default=0.60)
    parser.add_argument("--open_test", action="store_true")
    parser.add_argument("--alexander_pretraining", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument("--run_name", default="topology_v3_residual_seed42")
    parser.add_argument("--output_dir", type=Path,
                        default=package_root / "runs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("run_name contains invalid characters")
    if min(args.epochs, args.batch_size) <= 0 or args.learning_rate <= 0:
        parser.error("training hyperparameters must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    report_path = args.output_dir / f"{args.run_name}.json"
    checkpoint_path = args.output_dir / f"{args.run_name}.pt"
    cache_paths = {
        mode: args.output_dir / f"{args.run_name}_features_{mode}.json"
        for mode in args.feature_modes if mode != "none"
    }
    collisions = [
        path for path in (report_path, checkpoint_path, *cache_paths.values())
        if path.exists()
    ]
    if collisions and not args.overwrite:
        raise FileExistsError(
            "refusing to overwrite " + ", ".join(map(str, collisions)))
    artifact = json.loads(args.data.read_text())
    # Deliberately bind only development splits before the validation gate.
    train_rows = limit_paired_rows(
        artifact["splits"]["train"], args.max_train_pairs, args.seed)
    validation_rows = limit_paired_rows(
        artifact["splits"]["validation"],
        args.max_validation_pairs, args.seed + 1)
    development_splits = {
        "train": train_rows, "validation": validation_rows}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    caches = {"none": None}
    for mode, path in cache_paths.items():
        cache = build_topology_feature_cache(
            development_splits, mode=mode,
            jones_points=DEFAULT_JONES_POINTS)
        save_topology_feature_cache(cache, path, overwrite=args.overwrite)
        caches[mode] = load_topology_feature_cache(path)

    full_baseline = evaluate_baselines(train_rows, validation_rows)
    device = select_device(args.device)
    runs = []
    selected = None
    configurations = ordered_ablation_configurations(args.feature_modes)
    for index, ablation in enumerate(configurations):
        mode = ablation["feature_mode"]
        cache = caches[mode]
        model_configuration = {
            "matrix_size": ablation["matrix_size"],
            "scale_mode": ablation["scale_mode"],
            "topology_feature_dimension": feature_dimension(mode),
        }
        print(f"Running {ablation['name']}...", flush=True)
        result = train_one_configuration(
            train_rows, validation_rows, cache, model_configuration,
            device, seed=args.seed + index, epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            curriculum=args.curriculum,
            alexander_pretraining=(
                args.alexander_pretraining
                if mode == "none" and ablation["matrix_size"] == 8
                and ablation["scale_mode"] == "preserve" else None),
        )
        public = {
            key: value for key, value in result.items()
            if key != "state_dict"
        }
        public["name"] = ablation["name"]
        public["feature_mode"] = mode
        runs.append(public)
        if selected is None or result["validation"]["auc"] > (
                selected["validation"]["auc"]):
            selected = {**result, "name": ablation["name"],
                        "feature_mode": mode}
        print(
            f"{ablation['name']}: val_auc="
            f"{result['validation']['auc']:.4f}", flush=True)

    selected_cache = caches[selected["feature_mode"]]
    residual_audit = residual_gate_audit(
        train_rows, validation_rows, selected_cache)
    residual_spelling_auc = (
        residual_audit["spelling_baseline"]["auc"]
        if residual_audit["spelling_baseline"] else None)
    gate_checks = {
        "finite_diagnostics": bool(selected["diagnostics"]["finite"]),
        "minimum_validation_auc": bool(
            selected["validation"]["auc"] >= args.min_validation_auc),
        "residual_contains_both_classes": bool(
            residual_audit["both_classes_present"]),
        "residual_spelling_auc": bool(
            residual_spelling_auc is not None
            and residual_spelling_auc <= args.max_residual_spelling_auc),
    }
    gate_passed = all(gate_checks.values())
    controlled_test = None
    test_evaluated = False
    if args.open_test and gate_passed:
        test_rows = artifact["splits"]["test"]
        test_cache = None
        if selected["feature_mode"] != "none":
            test_cache = build_topology_feature_cache(
                {"test": test_rows}, mode=selected["feature_mode"])
        selected_model = TopologyFusedUnknotClassifier(
            **selected["configuration"]).to(device)
        selected_model.load_state_dict(selected["state_dict"], strict=True)
        probabilities = predict_probabilities(
            selected_model, test_rows, device,
            max(selected["padding_length"], max(
                len(row["word"]) for row in test_rows)),
            test_cache, batch_size=args.batch_size)
        controlled_test = metrics_from_probabilities(
            test_rows, probabilities,
            threshold=selected["threshold_selection"]["threshold"])
        test_evaluated = True

    configuration = {
        **vars(args),
        "data": str(args.data.resolve()),
        "data_sha256": _sha256(args.data),
        "device": str(device),
        "test_open_requested": bool(args.open_test),
    }
    checkpoint = {
        "protocol": "topology_unknot_v3_residual_ablation",
        "configuration": configuration,
        "model_configuration": selected["configuration"],
        "state_dict": selected["state_dict"],
        "selected_ablation": selected["name"],
        "feature_mode": selected["feature_mode"],
        "validation": selected["validation"],
        "threshold_selection": selected["threshold_selection"],
        "validation_gate": {"passed": gate_passed, "checks": gate_checks},
        "controlled_test": controlled_test,
        "test_evaluated": test_evaluated,
    }
    torch.save(checkpoint, checkpoint_path)
    report = {
        "protocol": checkpoint["protocol"],
        "configuration": configuration,
        "development_rows": {
            "train": len(train_rows), "validation": len(validation_rows)},
        "full_development_spelling_baseline": full_baseline[
            "spelling_logistic"],
        "ordered_ablations": runs,
        "selected_ablation": selected["name"],
        "residual_gate_audit": residual_audit,
        "validation_gate": {
            "passed": gate_passed,
            "checks": gate_checks,
            "thresholds": {
                "minimum_validation_auc": args.min_validation_auc,
                "maximum_residual_spelling_auc": (
                    args.max_residual_spelling_auc),
            },
        },
        "controlled_test": controlled_test,
        "test_evaluated": test_evaluated,
        "checkpoint": str(checkpoint_path.resolve()),
    }
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(
        f"Validation gate: {'PASS' if gate_passed else 'FAIL'}; "
        f"test evaluated: {test_evaluated}", flush=True)
    print(f"Saved -> {report_path}", flush=True)
    return report


if __name__ == "__main__":
    main()
