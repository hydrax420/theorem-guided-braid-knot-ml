"""Controlled hard pairs with exact unknot/non-unknot certificates."""

from __future__ import annotations

import random

from core.permutation import num_components
from markov_equivalence.embed.markov_moves import max_gen, random_markov_view
from markov_equivalence.siamese.data import paired_markov_views, signed_histogram
from markov_equivalence.unknot.certificates import fox_nontriviality_certificate
from markov_equivalence.unknot.data import MAX_GENERATOR, MAX_LENGTH


def locally_perturb_to_certified_nonunknot(
        unknot_word, rng, attempts=100, primes=(3, 5, 7)):
    """Swap two letters until Fox coloring certifies a nontrivial knot."""
    if len(unknot_word) < 4:
        return None
    for _ in range(attempts):
        candidate = list(unknot_word)
        left, right = rng.sample(range(len(candidate)), 2)
        if candidate[left] == candidate[right]:
            continue
        candidate[left], candidate[right] = candidate[right], candidate[left]
        if candidate == list(unknot_word):
            continue
        strand_count = max_gen(candidate) + 1
        if num_components(candidate, strand_count) != 1:
            continue
        certificate = fox_nontriviality_certificate(candidate, primes)
        if certificate is not None:
            return candidate, certificate
    return None


def _build_controlled_split(split_name, target_pairs, rng, used_words,
                            min_moves, max_moves, synchronized_moves,
                            perturbation_attempts):
    rows = []
    attempted_unknots = 0
    certificate_counts = {}
    maximum_attempts = max(100, target_pairs * 30)
    while len(rows) // 2 < target_pairs and attempted_unknots < maximum_attempts:
        attempted_unknots += 1
        base = [1] if rng.random() < 0.5 else [-1]
        positive = random_markov_view(
            base, rng, n_moves=rng.randint(min_moves, max_moves),
            max_len=MAX_LENGTH, max_gen_allowed=MAX_GENERATOR,
        )
        perturbation = locally_perturb_to_certified_nonunknot(
            positive, rng, attempts=perturbation_attempts)
        if perturbation is None:
            continue
        negative, certificate = perturbation

        positive, negative = paired_markov_views(
            positive, negative, rng, n_moves=synchronized_moves,
            max_len=MAX_LENGTH, max_gen_allowed=MAX_GENERATOR,
        )
        positive_tuple, negative_tuple = tuple(positive), tuple(negative)
        if (positive_tuple in used_words or negative_tuple in used_words
                or positive_tuple == negative_tuple):
            continue
        if signed_histogram(positive) != signed_histogram(negative):
            raise AssertionError("paired augmentation broke histogram matching")
        if num_components(positive, max_gen(positive) + 1) != 1:
            raise AssertionError("positive stopped being a knot")
        if num_components(negative, max_gen(negative) + 1) != 1:
            raise AssertionError("negative stopped being a knot")
        final_certificate = fox_nontriviality_certificate(negative)
        if final_certificate is None:
            raise AssertionError("Markov augmentation lost a Fox certificate")

        used_words.update((positive_tuple, negative_tuple))
        pair_number = len(rows) // 2
        pair_id = f"{split_name}:{pair_number}"
        common = {
            "pair_id": pair_id,
            "signed_histogram": signed_histogram(positive),
        }
        rows.extend([
            {
                **common, "word": positive, "label": 1.0,
                "source_group": "unknot",
                "certificate": "markov_path_from_trivial_braid",
            },
            {
                **common, "word": negative, "label": 0.0,
                "source_group": f"fox-{final_certificate['prime']}",
                "certificate": {
                    "type": "nontrivial_fox_coloring",
                    **final_certificate,
                },
            },
        ])
        prime = str(final_certificate["prime"])
        certificate_counts[prime] = certificate_counts.get(prime, 0) + 1

    if len(rows) // 2 < target_pairs:
        raise RuntimeError(
            f"generated only {len(rows) // 2}/{target_pairs} hard pairs")
    rng.shuffle(rows)
    return rows, {
        "pairs": target_pairs,
        "attempted_unknots": attempted_unknots,
        "acceptance_rate": target_pairs / attempted_unknots,
        "certificate_primes": certificate_counts,
    }


def build_controlled_unknot_benchmark(
        train_pairs=5_000, validation_pairs=1_000, test_pairs=1_000,
        seed=42, min_moves=15, max_moves=60, synchronized_moves=4,
        perturbation_attempts=100):
    """Generate histogram-identical certified pairs with disjoint words."""
    requested = {
        "train": train_pairs,
        "validation": validation_pairs,
        "test": test_pairs,
    }
    used_words = set()
    splits, metadata = {}, {}
    for offset, (split_name, pair_count) in enumerate(requested.items()):
        rows, split_metadata = _build_controlled_split(
            split_name, pair_count,
            random.Random(seed + 10_007 * (offset + 1)), used_words,
            min_moves, max_moves, synchronized_moves,
            perturbation_attempts,
        )
        splits[split_name] = rows
        metadata[split_name] = split_metadata
    return {
        "splits": splits,
        "metadata": {
            "protocol": "fox_certified_local_perturbation",
            "seed": seed,
            "requested_pairs": requested,
            "split_build": metadata,
            "exact_word_overlap": 0,
        },
    }
