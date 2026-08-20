"""Scaled LKB fidelity, branch-coverage, freshness, and collision audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .core import _sample_unique_words, run_rung
from .rungs import LKBReference, _lkb_basis, build_registry


PROTOCOL = "topology_unknot_v3_lkb_scale_fidelity_v1"
BRANCH_MINIMUM_SHARE = 1e-4
COLLISION_TOLERANCE = 1e-10
DEFAULT_FAITHFULNESS_PAIRS = 3_000
FAITHFULNESS_SEED = 20_260_825

LKB_CASE_LABELS = (
    "case_1_far_identity",
    "case_2_generator_before_left_endpoint",
    "case_3_generator_at_left_endpoint",
    "case_4_adjacent_endpoints",
    "case_5_generator_strictly_between_endpoints",
    "case_6_generator_before_right_endpoint",
    "case_7_generator_at_right_endpoint",
)


def _lkb_case(generator, left, right):
    """Return Krammer Section-3's one-based case number."""
    if generator < left - 1 or right < generator:
        return 1
    if generator == left - 1:
        return 2
    if generator == left and left < right - 1:
        return 3
    if generator == left == right - 1:
        return 4
    if left < generator < right - 1:
        return 5
    if generator == right - 1:
        return 6
    if generator == right:
        return 7
    raise AssertionError("Krammer's seven cases must be exhaustive")


def _case_multiplicities(index):
    """Counts of basis columns taking each case for every positive generator."""
    counts = np.zeros((index - 1, len(LKB_CASE_LABELS)), dtype=np.int64)
    for generator in range(1, index):
        for left, right in _lkb_basis(index):
            counts[generator - 1, _lkb_case(
                generator, left, right) - 1] += 1
    if not np.all(counts.sum(axis=1) == index * (index - 1) // 2):
        raise AssertionError("LKB case partition lost a basis column")
    return counts


class LKBBranchObserver:
    """Accumulate action-branch counts over a sampled word stream."""

    def __init__(self):
        self.by_index = defaultdict(
            lambda: np.zeros(len(LKB_CASE_LABELS), dtype=np.int64))
        self.letter_counts = Counter()

    def __call__(self, index, words):
        multiplicities = _case_multiplicities(index)
        token_counts = np.zeros(index - 1, dtype=np.int64)
        for word in words:
            token_counts += np.bincount(
                np.abs(np.asarray(word, dtype=np.int64)),
                minlength=index)[1:index]
        self.by_index[index] += token_counts @ multiplicities
        self.letter_counts[index] += int(token_counts.sum())

    @staticmethod
    def _summary(counts):
        total = int(counts.sum())
        rows = {
            label: {
                "count": int(count),
                "share": float(count / total) if total else 0.0,
            }
            for label, count in zip(LKB_CASE_LABELS, counts)
        }
        minimum_share = min(row["share"] for row in rows.values())
        return {
            "total_case_applications": total,
            "cases": rows,
            "minimum_case_share": minimum_share,
            "all_seven_cases_nonzero": all(
                row["count"] > 0 for row in rows.values()),
            "passed": bool(
                all(row["count"] > 0 for row in rows.values())
                and minimum_share > BRANCH_MINIMUM_SHARE),
        }

    def report(self):
        global_counts = sum(
            self.by_index.values(),
            start=np.zeros(len(LKB_CASE_LABELS), dtype=np.int64))
        by_index = {
            str(index): self._summary(counts) | {
                "word_letters": self.letter_counts[index]}
            for index, counts in sorted(self.by_index.items())}
        global_summary = self._summary(global_counts)
        passed = global_summary["passed"] and all(
            row["passed"] for row in by_index.values())
        return {
            "interpretation": (
                "each word letter applies one positive-generator action or "
                "its matrix inverse; counts are weighted by the basis columns "
                "that instantiate each of Krammer's seven cases"),
            "minimum_predeclared_case_share_exclusive": BRANCH_MINIMUM_SHARE,
            "global": global_summary,
            "by_index": by_index,
            "targeted_words_required": not passed,
            "passed": bool(passed),
        }


def previous_ladder_word_hashes(report_path):
    """Deterministically replay every stream recorded in a ladder report."""
    report_path = Path(report_path)
    payload = json.loads(report_path.read_text())
    excluded = set()
    replay = []
    for rung in payload["rungs"]:
        config = rung["configuration"]
        local_seen = set()
        local_digest = hashlib.sha256()
        attempts = 0
        duplicates = 0
        for index_text, count in config["examples_by_index"].items():
            index = int(index_text)
            rng = random.Random(int(config["seed"]) + 1_000_003 * index)
            _, _, made, repeated, rejected = _sample_unique_words(
                rng, index, int(count), int(config["minimum_length"]),
                int(config["maximum_length"]), local_seen, local_digest)
            if rejected:
                raise AssertionError("replay unexpectedly used exclusions")
            attempts += made
            duplicates += repeated
        expected = rung["freshness_audit"][
            "ordered_index_word_stream_sha256"]
        if local_digest.hexdigest() != expected:
            raise RuntimeError(
                f"prior stream replay hash mismatch for {rung['key']}")
        excluded.update(local_seen)
        replay.append({
            "rung": rung["key"],
            "replayed_words": len(local_seen),
            "generation_attempts": attempts,
            "duplicate_rejections": duplicates,
            "ordered_index_word_stream_sha256": local_digest.hexdigest(),
        })
    return excluded, {
        "scope": "all streams in the previous exact-representation ladder",
        "source_report": str(report_path.resolve()),
        "source_report_sha256": hashlib.sha256(
            report_path.read_bytes()).hexdigest(),
        "replayed_rungs": replay,
        "unique_excluded_index_word_hashes": len(excluded),
        "replay_verified": True,
    }


def _free_reduce(word):
    reduced = []
    for token in word:
        token = int(token)
        if reduced and reduced[-1] == -token:
            reduced.pop()
        else:
            reduced.append(token)
    return tuple(reduced)


def _substitute_free_word(word, images):
    output = ()
    for token in word:
        image = images[abs(token) - 1]
        if token < 0:
            image = tuple(-entry for entry in reversed(image))
        output = _free_reduce((*output, *image))
    return output


def _artin_generator_images(index, token):
    """Faithful Artin action B_n -> Aut(F_n) for one signed generator."""
    generator = abs(int(token))
    if not 1 <= generator < index:
        raise ValueError("Artin generator is outside the braid index")
    images = [tuple([position]) for position in range(1, index + 1)]
    if token > 0:
        images[generator - 1] = (generator, generator + 1, -generator)
        images[generator] = (generator,)
    else:
        images[generator - 1] = (generator + 1,)
        images[generator] = (
            -(generator + 1), generator, generator + 1)
    return tuple(images)


def artin_action(index, word):
    """Return the freely reduced images of free generators under a braid."""
    current = tuple((position,) for position in range(1, index + 1))
    for token in word:
        following = _artin_generator_images(index, token)
        current = tuple(
            _substitute_free_word(image, current) for image in following)
    return current


def _permutation(index, word):
    values = list(range(index))
    for token in word:
        left = abs(int(token)) - 1
        values[left], values[left + 1] = values[left + 1], values[left]
    return tuple(values)


def _random_word(rng, index, length):
    word = [
        rng.choice((-1, 1)) * rng.randint(1, index - 1)
        for _ in range(length)]
    position = rng.randrange(length)
    word[position] = rng.choice((-1, 1)) * (index - 1)
    return word


def _random_trivial_permutation_block(rng, index):
    """A zero-writhe, permutation-trivial braid word, drawn from a mixed family.

    Using one algebraic family for every pair would make the collision test a
    statement about that family rather than about generic braids, so blocks are
    sampled from three shapes at random lengths and then optionally conjugated.
    """
    left = rng.randint(1, index - 1)
    right = rng.choice(
        [value for value in range(1, index) if value != left])
    shape = rng.randrange(3)
    if shape == 0:                                    # commutator of a square
        block = [left, left, right, -left, -left, -right]
    elif shape == 1:                                  # balanced even powers
        power = 2 * rng.randint(1, 2)
        block = [left] * power + [-right] * power
    else:                                             # squared inner letter
        block = [left, right, right, -left, -right, -right]
    for _ in range(rng.randrange(3)):                 # random conjugation
        letter = rng.choice((-1, 1)) * rng.randint(1, index - 1)
        block = [letter, *block, -letter]
    # A plain commutator of two generators is permutation-nontrivial when they
    # are adjacent and braid-trivial when they are not, so every shape is
    # checked rather than argued for.
    identity = tuple(range(index))
    if _permutation(index, block) != identity:
        raise AssertionError("insertion block changes the permutation")
    if sum(int(np.sign(token)) for token in block) != 0:
        raise AssertionError("insertion block changes the writhe")
    return block


def _generic_distinct_pair(rng, index):
    """A pair of distinct braids matched on writhe and permutation.

    Distinctness is certified by comparing the FULL Artin images of both
    words, which is a complete solution to the word problem because Artin's
    action on the free group is faithful.  That is the same standard as
    differing Garside normal form, reached with machinery already derived
    independently of the LKB implementation under test.
    """
    base = _random_word(rng, index, rng.randint(5, 56))
    for _ in range(64):
        block = _random_trivial_permutation_block(rng, index)
        position = rng.randrange(len(base) + 1)
        other = [*base[:position], *block, *base[position:]]
        if artin_action(index, base) != artin_action(index, other):
            return base, other
    raise RuntimeError(f"B{index}: could not build a certified distinct pair")


def lkb_faithfulness_spotcheck(
        pairs=DEFAULT_FAITHFULNESS_PAIRS, seed=FAITHFULNESS_SEED,
        q=0.55, t=1.3, collision_tolerance=COLLISION_TOLERANCE):
    """Check numeric LKB collisions on independently certified generic pairs.

    Each pair inserts a randomly shaped, randomly conjugated, zero-writhe and
    permutation-trivial block at a random position of a random base word, so
    the pairs do not come from a single algebraic family.  Distinctness is
    certified by comparing the full Artin images of both words rather than by
    a cancellation argument about a fixed suffix.
    """
    if pairs < 6:
        raise ValueError("faithfulness audit needs at least one pair per index")
    counts = {index: pairs // 6 for index in range(4, 10)}
    for index in range(4, 4 + pairs % 6):
        counts[index] += 1
    rows = []
    collisions = 0
    minimum_distance = float("inf")
    maximum_distance = 0.0
    stream_digest = hashlib.sha256()
    rng = random.Random(seed)
    for index, count in counts.items():
        reference = LKBReference(index, q=q, t=t)
        first_words = []
        second_words = []
        for _ in range(count):
            base, second = _generic_distinct_pair(rng, index)
            if sum(map(np.sign, base)) != sum(map(np.sign, second)):
                raise AssertionError("faithfulness pair writhe changed")
            if _permutation(index, base) != _permutation(index, second):
                raise AssertionError("faithfulness pair permutation changed")
            first_words.append(base)
            second_words.append(second)
            for word in (base, second):
                stream_digest.update(json.dumps(
                    [index, *word], separators=(",", ":")).encode("utf-8"))
        maximum_length = max(map(len, (*first_words, *second_words)))
        encoded = np.asarray([
            word + [0] * (maximum_length - len(word))
            for word in (*first_words, *second_words)], dtype=np.int64)
        features = reference.evaluate(encoded)
        distances = np.max(np.abs(
            features[:count] - features[count:]), axis=1)
        local_collisions = int((distances <= collision_tolerance).sum())
        collisions += local_collisions
        minimum_distance = min(minimum_distance, float(distances.min()))
        maximum_distance = max(maximum_distance, float(distances.max()))
        rows.append({
            "braid_index": index,
            "certified_distinct_pairs": count,
            "equal_writhe_pairs": count,
            "equal_permutation_pairs": count,
            "collisions": local_collisions,
            "minimum_feature_linf_distance": float(distances.min()),
            "maximum_feature_linf_distance": float(distances.max()),
        })
    return {
        "pairs": pairs,
        "construction": (
            "generic pairs: a randomly shaped, randomly conjugated, "
            "zero-writhe permutation-trivial block inserted at a random "
            "position of a random base word; same writhe and permutation"),
        "independent_distinctness_certificate": (
            "full Artin images of BOTH words compared directly; Artin's "
            "action on F_n is faithful, so this is a complete solution to "
            "the word problem, the same standard as differing Garside "
            "normal form"),
        "supersedes": (
            "the earlier single-family construction w versus "
            "w sigma_i^2 sigma_j^-2, which certified distinctness by "
            "cancellation and tested only one algebraic shape"),
        "numeric_representation": (
            "Bigelow-standard-fork reference aligned to Krammer coordinates"),
        "collision_tolerance_linf": collision_tolerance,
        "collisions": collisions,
        "minimum_feature_linf_distance": minimum_distance,
        "maximum_feature_linf_distance": maximum_distance,
        "ordered_pair_stream_sha256": stream_digest.hexdigest(),
        "by_index": rows,
        "passed": collisions == 0,
    }


def run_lkb_scale(
        *, profile="full", previous_report_path=None,
        examples_by_index=None, faithfulness_pairs=DEFAULT_FAITHFULNESS_PAIRS,
        batch_size=None):
    root = Path(__file__).resolve().parents[2]
    previous_report_path = (
        root / "runs" / "topology_v3_exact_representation_ladder.json"
        if previous_report_path is None else Path(previous_report_path))
    exclusions, replay = previous_ladder_word_hashes(previous_report_path)
    definition = build_registry()["lkb"]
    observer = LKBBranchObserver()
    rung = run_rung(
        definition, profile=profile, examples_by_index=examples_by_index,
        batch_size=batch_size, excluded_hashes=exclusions,
        batch_observer=observer)
    branch = observer.report()
    faithfulness = lkb_faithfulness_spotcheck(pairs=faithfulness_pairs)
    freshness_passed = (
        rung["freshness_audit"]["accepted_previous_stream_overlap"] == 0
        and replay["replay_verified"])
    passed = bool(
        rung["success_gate"]["passed"] and branch["passed"]
        and faithfulness["passed"] and freshness_passed)
    return {
        "protocol": PROTOCOL,
        "predeclared_gate": {
            "continuous_variance_explained_exclusive": 0.99,
            "continuous_maximum_absolute_error": 1e-9,
            "required_by_length_and_index": True,
            "all_seven_case_shares_exclusive": BRANCH_MINIMUM_SHARE,
            "certified_distinct_pairs": faithfulness_pairs,
            "maximum_collisions": 0,
            "collision_tolerance_linf": COLLISION_TOLERANCE,
            "maximum_previous_stream_overlap": 0,
        },
        "rung": rung,
        "prior_stream_replay": replay,
        "branch_coverage": branch,
        "faithfulness_spotcheck": faithfulness,
        "success_gate": {
            "fidelity_passed": rung["success_gate"]["passed"],
            "freshness_passed": freshness_passed,
            "branch_coverage_passed": branch["passed"],
            "faithfulness_spotcheck_passed": faithfulness["passed"],
            "passed": passed,
        },
        "verdict": "lkb_scale_validated" if passed else "lkb_scale_not_validated",
    }


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument(
        "--output", type=Path, default=root / "runs" /
        "topology_v3_lkb_scale_fidelity_100k.json")
    parser.add_argument(
        "--previous-report", type=Path, default=root / "runs" /
        "topology_v3_exact_representation_ladder.json")
    parser.add_argument("--faithfulness-pairs", type=int, default=3_000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    report = run_lkb_scale(
        profile=args.profile, previous_report_path=args.previous_report,
        faithfulness_pairs=args.faithfulness_pairs,
        batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(json.dumps({
        "verdict": report["verdict"],
        "global": report["rung"]["global"],
        "by_length": report["rung"]["by_length"],
        "by_index": report["rung"]["by_index"],
        "branch_coverage": report["branch_coverage"]["global"],
        "faithfulness_spotcheck": report["faithfulness_spotcheck"],
        "output": str(args.output.resolve()),
        "output_sha256": digest,
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
