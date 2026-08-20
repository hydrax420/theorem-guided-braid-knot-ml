"""Does handle-selection strategy matter enough for learning to be worth it?

This is a headroom measurement, run BEFORE any policy is trained.  The
value-guided certificate search in this project failed because a trivial
heuristic already solved every instance, leaving nothing for a learned policy
to win.  That was discovered after building the learner.  Here the order is
reversed: measure the spread between fixed strategies first, and only build a
policy if the spread is real.

Correctness is checked against the Lawrence--Krammer--Bigelow representation,
which is faithful and is an independent code path from handle reduction.  Two
words represent the same braid exactly when their LKB matrices agree.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np

from markov_equivalence.topology_unknot_v3.fidelity_ladder.rungs import (
    LKBReference,
)
from markov_equivalence.topology_unknot_v3.handle_reduction import (
    STRATEGIES,
    free_reduce,
    handle_reduce,
    k_shortest_sampler,
)


PROTOCOL = "topology_unknot_v3_handle_reduction_headroom_v1"


# --------------------------------------------------------------------------
# Instances: trivial braids written in a deliberately obfuscated way
# --------------------------------------------------------------------------


def obfuscate_trivial(rng, index, rounds):
    """Build a word representing the identity braid, by expanding moves only.

    Each move preserves the braid, so the result is certified trivial by
    construction and handle reduction must return the empty word.
    """
    word = []
    for _ in range(rounds):
        choice = rng.randrange(3)
        position = rng.randrange(len(word) + 1)
        if choice == 0:                                   # free insertion
            letter = rng.choice((-1, 1)) * rng.randint(1, index - 1)
            word[position:position] = [letter, -letter]
        elif choice == 1:                                 # braid relator
            left = rng.randint(1, index - 2)
            sign = rng.choice((-1, 1))
            relator = [sign * left, sign * (left + 1), sign * left,
                       -sign * (left + 1), -sign * left, -sign * (left + 1)]
            word[position:position] = relator
        else:                                             # conjugation
            letter = rng.choice((-1, 1)) * rng.randint(1, index - 1)
            word = [letter] + word + [-letter]
    return list(free_reduce(tuple(word)))


def lkb_signature(reference, word, width):
    """The actual LKB matrix, reconstructed from its normalised features.

    ``LKBReference`` returns ``(product / ||product||, log ||product||)``
    because it renormalises after every letter.  The empty word never enters
    that loop and so comes back as ``(I, 0)`` while a trivial non-empty word
    comes back as ``(I/sqrt(d), log sqrt(d))``.  Those are the same matrix
    under two conventions, so the features must be recombined before any
    comparison; comparing them raw reports every trivial reduction as a
    disagreement.
    """
    padded = list(word) + [0] * (width - len(word))
    features = reference.evaluate(np.asarray([padded], dtype=np.int64))[0]
    matrix, log_scale = features[:-1], float(features[-1])
    return matrix * np.exp(log_scale)


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


def measure(index=5, rounds_grid=(40, 80, 160, 320), instances=15,
            seed=20_260_809, random_restarts=32, step_cap=80_000):
    reference = LKBReference(index, q=0.55, t=1.3)
    rng = random.Random(seed)
    rows = []
    correctness_failures = 0
    triviality_failures = 0
    non_terminating = 0

    for rounds in rounds_grid:
        per_strategy = {name: {"steps": [], "peak": []} for name in STRATEGIES}
        best_of_random = {"steps": [], "peak": []}
        lengths = []
        for trial in range(instances):
            word = obfuscate_trivial(rng, index, rounds)
            if not word:
                continue
            lengths.append(len(word))
            width = max(len(word) * 4, 64)
            before = lkb_signature(reference, word, width)

            for name, strategy in STRATEGIES.items():
                result = handle_reduce(
                    word, strategy, random.Random(trial), step_cap=step_cap)
                if not result.terminated:
                    non_terminating += 1
                    continue
                # The word was trivial by construction.
                if not result.is_trivial:
                    triviality_failures += 1
                after = lkb_signature(
                    reference, list(result.final_word), width)
                # Scale the tolerance with the word length. Float64 drift
                # through hundreds of renormalised 36x36 products reaches
                # 1e-2 by length 738, so a fixed 1e-8 would report drift as
                # a mathematical disagreement.
                tolerance = max(1e-9, 1e-13 * len(word) ** 2)
                if not np.allclose(before, after, atol=tolerance):
                    correctness_failures += 1
                per_strategy[name]["steps"].append(result.steps)
                per_strategy[name]["peak"].append(result.peak_length)

            # An oracle proxy: best of many random selections.
            attempts = [
                handle_reduce(word, k_shortest_sampler(3),
                              random.Random(10_000 * trial + draw),
                              step_cap=step_cap)
                for draw in range(random_restarts)]
            attempts = [item for item in attempts if item.terminated]
            if attempts:
                best_of_random["steps"].append(
                    min(item.steps for item in attempts))
                best_of_random["peak"].append(
                    min(item.peak_length for item in attempts))

        summary = {}
        for name, values in per_strategy.items():
            if not values["steps"]:
                continue
            summary[name] = {
                "mean_steps": statistics.mean(values["steps"]),
                "median_steps": statistics.median(values["steps"]),
                "max_steps": max(values["steps"]),
                "mean_peak_length": statistics.mean(values["peak"]),
            }
        if best_of_random["steps"]:
            summary[f"best_of_{random_restarts}_k3_shortest"] = {
                "mean_steps": statistics.mean(best_of_random["steps"]),
                "median_steps": statistics.median(best_of_random["steps"]),
                "max_steps": max(best_of_random["steps"]),
                "mean_peak_length": statistics.mean(best_of_random["peak"]),
            }
        rows.append({
            "obfuscation_rounds": rounds,
            "instances": len(lengths),
            "mean_word_length": statistics.mean(lengths) if lengths else 0,
            "by_strategy": summary,
        })

    # Headroom: how much better is the best-of-N oracle than Dehornoy's rule?
    ratios = []
    for row in rows:
        baseline = row["by_strategy"].get("shortest_handle")
        oracle = row["by_strategy"].get(f"best_of_{random_restarts}_k3_shortest")
        if baseline and oracle and oracle["mean_steps"] > 0:
            ratios.append(baseline["mean_steps"] / oracle["mean_steps"])
        elif baseline and oracle and baseline["mean_steps"] == 0:
            ratios.append(1.0)
    headroom = statistics.mean(ratios) if ratios else None

    return {
        "protocol": PROTOCOL,
        "purpose": (
            "measure whether handle-selection strategy changes cost enough to "
            "justify a learned policy, BEFORE building one"),
        "configuration": {
            "braid_index": index, "obfuscation_rounds": list(rounds_grid),
            "instances_per_setting": instances, "seed": seed,
            "random_restarts": random_restarts, "step_cap": step_cap,
        },
        "correctness_audit": {
            "primary_check": (
                "exact and combinatorial: every instance is trivial by "
                "construction, so reduction must return the empty word"),
            "secondary_check": (
                "Lawrence--Krammer--Bigelow, faithful, independent path, with "
                "a length-scaled tolerance because float64 drift through "
                "hundreds of renormalised 36x36 products reaches 1e-2 by word "
                "length 738 and would otherwise masquerade as disagreement"),
            "braid_preserving_failures": correctness_failures,
            "triviality_disagreements": triviality_failures,
            "non_terminating_runs": non_terminating,
            "every_strategy_returns_a_correct_answer": bool(
                correctness_failures == 0 and triviality_failures == 0),
        },
        "by_obfuscation": rows,
        "headroom": {
            "definition": (
                "mean steps of the BEST fixed heuristic (shortest_handle) "
                "divided by mean steps of the best-of-N oracle. Measuring "
                "against Dehornoy's leftmost rule instead would overstate the "
                "headroom, because a one-line heuristic already beats it."),
            "mean_ratio": headroom,
            "interpretation": (
                "a ratio near 1 means strategy does not matter and a learned "
                "policy has nothing to win; a ratio well above 1 means there "
                "is room for one"),
        },
    }


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=5)
    parser.add_argument("--instances", type=int, default=25)
    parser.add_argument("--restarts", type=int, default=32)
    parser.add_argument(
        "--output", type=Path,
        default=root / "runs" / "topology_v3_handle_reduction_headroom.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    report = measure(index=args.index, instances=args.instances,
                     random_restarts=args.restarts)
    report["timing"] = {"wall_seconds": time.perf_counter() - started}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "correctness_audit": report["correctness_audit"],
        "headroom": report["headroom"],
        "by_obfuscation": [
            {"rounds": row["obfuscation_rounds"],
             "mean_len": round(row["mean_word_length"], 1),
             "steps": {name: round(value["mean_steps"], 2)
                       for name, value in row["by_strategy"].items()}}
            for row in report["by_obfuscation"]],
        "output": str(args.output.resolve()),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
