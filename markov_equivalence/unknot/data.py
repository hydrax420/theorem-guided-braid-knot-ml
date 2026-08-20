"""Certified-positive, grouped-split data for unknot detection."""

from __future__ import annotations

import ast
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import pandas as pd
import torch
from torch.utils.data import Dataset

from core.permutation import num_components
from markov_equivalence.embed.markov_moves import (
    max_gen, random_markov_view, writhe,
)


MAX_GENERATOR = 8
MAX_LENGTH = 30


def spelling_profile(word):
    """Cheap non-topological features used for exact class matching."""
    return len(word), writhe(word), max_gen(word)


def bennequin_certifies_nonunknot(word):
    """Whether the transverse Bennequin bound rules out the unknot.

    For a compact word using generator ``m``, the inferred braid index is
    n=m+1. An unknot must satisfy sl=writhe-n <= -1, hence writhe <= m.
    """
    return bool(word) and writhe(word) > max_gen(word)


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _parse_word(value):
    try:
        word = [int(generator) for generator in ast.literal_eval(str(value))]
    except (TypeError, ValueError, SyntaxError):
        return None
    if (not word or len(word) > MAX_LENGTH
            or any(generator == 0 or abs(generator) > MAX_GENERATOR
                   for generator in word)):
        return None
    return word


def load_negative_source_groups(csv_path):
    """Load named non-unknots and merge aliases sharing an exact spelling."""
    frame = pd.read_csv(csv_path, low_memory=False)
    required = {"Knot", "braid_word"}
    if not required.issubset(frame.columns):
        raise ValueError(f"CSV must contain columns {sorted(required)}")

    words_by_name = defaultdict(set)
    names_by_word = defaultdict(set)
    for raw_name, raw_word in zip(frame["Knot"], frame["braid_word"]):
        name = str(raw_name).strip()
        if name.lower() in {"unknot", "m(unknot)"}:
            continue
        word = _parse_word(raw_word)
        if word is None:
            continue
        strand_count = max_gen(word) + 1
        if num_components(word, strand_count) != 1:
            continue
        word_tuple = tuple(word)
        words_by_name[name].add(word_tuple)
        names_by_word[word_tuple].add(name)

    aliases = _UnionFind()
    for names in names_by_word.values():
        names = sorted(names)
        for name in names:
            aliases.find(name)
        for name in names[1:]:
            aliases.union(names[0], name)

    grouped_names = defaultdict(set)
    for name in words_by_name:
        grouped_names[aliases.find(name)].add(name)

    source_groups = {}
    for names in grouped_names.values():
        group_id = "|".join(sorted(names))
        words = sorted({word for name in names for word in words_by_name[name]})
        source_groups[group_id] = [list(word) for word in words]
    return source_groups


def split_source_groups(source_groups, seed=42, val_fraction=0.15,
                        test_fraction=0.15, max_source_groups=None):
    """Split before sampling spellings, keeping aliases in one partition."""
    group_ids = sorted(source_groups)
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    if max_source_groups is not None:
        group_ids = group_ids[:max_source_groups]
    if len(group_ids) < 20:
        raise ValueError("at least 20 non-unknot source groups are required")

    n_test = round(len(group_ids) * test_fraction)
    n_val = round(len(group_ids) * val_fraction)
    return {
        "test": group_ids[:n_test],
        "validation": group_ids[n_test:n_test + n_val],
        "train": group_ids[n_test + n_val:],
    }


@dataclass
class _SplitBuild:
    data: list
    metadata: dict


def _build_split(split_name, group_ids, source_groups, rng,
                 positive_candidate_budget, representatives_per_group,
                 min_moves, max_moves, used_positive_words,
                 used_negative_words):
    negative_candidates = []
    for group_id in group_ids:
        representatives = source_groups[group_id]
        sampled = rng.sample(
            representatives,
            min(representatives_per_group, len(representatives)),
        )
        for representative in sampled:
            view = random_markov_view(
                representative, rng, n_moves=rng.randint(min_moves, max_moves),
                max_len=MAX_LENGTH, max_gen_allowed=MAX_GENERATOR,
            )
            view_tuple = tuple(view)
            if view_tuple in used_negative_words:
                continue
            if num_components(view, max_gen(view) + 1) != 1:
                raise AssertionError("a Markov augmentation changed component count")
            used_negative_words.add(view_tuple)
            negative_candidates.append({
                "word": view,
                "source_group": group_id,
                "profile": spelling_profile(view),
            })

    needed = Counter(item["profile"] for item in negative_candidates)
    needed_total = sum(needed.values())
    collected = 0
    positive_by_profile = defaultdict(list)
    generated = 0
    for _ in range(positive_candidate_budget):
        base = [1] if rng.random() < 0.5 else [-1]
        word = random_markov_view(
            base, rng, n_moves=rng.randint(min_moves, max_moves),
            max_len=MAX_LENGTH, max_gen_allowed=MAX_GENERATOR,
        )
        generated += 1
        word_tuple = tuple(word)
        profile = spelling_profile(word)
        if (profile not in needed
                or len(positive_by_profile[profile]) >= needed[profile]
                or word_tuple in used_positive_words):
            continue
        if num_components(word, max_gen(word) + 1) != 1:
            raise AssertionError("a generated unknot is not one component")
        used_positive_words.add(word_tuple)
        positive_by_profile[profile].append(word)
        collected += 1
        if collected >= needed_total:
            break

    rng.shuffle(negative_candidates)
    rows = []
    matched_profiles = Counter()
    for negative in negative_candidates:
        profile = negative["profile"]
        if not positive_by_profile[profile]:
            continue
        positive_word = positive_by_profile[profile].pop()
        pair_id = f"{split_name}:{len(rows) // 2}:{profile}"
        common = {
            "pair_id": pair_id,
            "length": profile[0],
            "writhe": profile[1],
            "max_generator": profile[2],
        }
        rows.append({
            **common, "word": positive_word, "label": 1.0,
            "source_group": "unknot",
            "certificate": "markov_path_from_trivial_braid",
        })
        rows.append({
            **common, "word": negative["word"], "label": 0.0,
            "source_group": negative["source_group"],
            "certificate": "trusted_named_nonunknot",
        })
        matched_profiles[profile] += 1

    rng.shuffle(rows)
    return _SplitBuild(rows, {
        "source_groups": len(group_ids),
        "negative_candidates": len(negative_candidates),
        "positive_candidates_generated": generated,
        "matched_pairs": len(rows) // 2,
        "matched_profiles": len(matched_profiles),
    })


def build_unknot_benchmark(csv_path, seed=42, max_source_groups=None,
                            representatives_per_group=2,
                            positive_candidates_per_split=20_000,
                            min_moves=4, max_moves=40):
    """Build balanced train/validation/test splits with certified positives."""
    source_groups = load_negative_source_groups(csv_path)
    group_splits = split_source_groups(
        source_groups, seed=seed, max_source_groups=max_source_groups)

    used_positive_words, used_negative_words = set(), set()
    splits, split_metadata = {}, {}
    for offset, split_name in enumerate(("train", "validation", "test")):
        result = _build_split(
            split_name, group_splits[split_name], source_groups,
            random.Random(seed + 10_007 * (offset + 1)),
            positive_candidates_per_split, representatives_per_group,
            min_moves, max_moves, used_positive_words, used_negative_words,
        )
        if not result.data:
            raise ValueError(
                f"{split_name} has no matched examples; increase the positive "
                "candidate budget or source-group count")
        splits[split_name] = result.data
        split_metadata[split_name] = result.metadata

    negative_groups = {
        name: {row["source_group"] for row in rows if row["label"] == 0.0}
        for name, rows in splits.items()
    }
    assert negative_groups["train"].isdisjoint(negative_groups["validation"])
    assert negative_groups["train"].isdisjoint(negative_groups["test"])
    assert negative_groups["validation"].isdisjoint(negative_groups["test"])

    return {
        "splits": splits,
        "metadata": {
            "seed": seed,
            "source_groups_total": len(source_groups),
            "group_split_sizes": {
                name: len(groups) for name, groups in group_splits.items()},
            "split_build": split_metadata,
        },
    }


class UnknotDataset(Dataset):
    def __init__(self, rows, max_length=MAX_LENGTH):
        self.rows = rows
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        word, mask = _encode_word(row["word"], self.max_length)
        return {
            "word": word,
            "mask": mask,
            "label": torch.tensor([row["label"]], dtype=torch.float32),
        }


def _encode_word(raw_word, max_length):
    word = list(raw_word)
    if any(generator == 0 or abs(generator) > MAX_GENERATOR
           for generator in word):
        raise ValueError("word contains an invalid generator")
    word = word[:max_length]
    mask = [1.0] * len(word) + [0.0] * (max_length - len(word))
    padded = word + [0] * (max_length - len(word))
    return (
        torch.tensor(padded, dtype=torch.long),
        torch.tensor(mask, dtype=torch.float32),
    )


class PairedUnknotDataset(Dataset):
    """Return the matched positive and negative for each controlled pair."""

    def __init__(self, rows, max_length=MAX_LENGTH):
        self.max_length = max_length
        by_pair = {}
        order = []
        for row in rows:
            pair_id = row.get("pair_id")
            label = int(row["label"])
            if pair_id is None:
                raise ValueError("paired rows must include pair_id")
            if label not in (0, 1):
                raise ValueError("paired labels must be 0 or 1")
            if pair_id not in by_pair:
                by_pair[pair_id] = {}
                order.append(pair_id)
            if label in by_pair[pair_id]:
                raise ValueError(
                    f"pair {pair_id!r} has duplicate label {label}")
            by_pair[pair_id][label] = row
        incomplete = [
            pair_id for pair_id in order
            if set(by_pair[pair_id]) != {0, 1}
        ]
        if incomplete:
            raise ValueError(
                f"{len(incomplete)} pairs do not contain both labels")
        self.pairs = [
            (by_pair[pair_id][1], by_pair[pair_id][0])
            for pair_id in order
        ]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        positive, negative = self.pairs[index]
        positive_word, positive_mask = _encode_word(
            positive["word"], self.max_length)
        negative_word, negative_mask = _encode_word(
            negative["word"], self.max_length)
        return {
            "positive_word": positive_word,
            "positive_mask": positive_mask,
            "negative_word": negative_word,
            "negative_mask": negative_mask,
        }
