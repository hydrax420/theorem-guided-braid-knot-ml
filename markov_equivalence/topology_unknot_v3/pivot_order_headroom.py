"""Reproducible symbolic-pivot headroom probe from the companion paper.

The original compact result was retained without its ad-hoc driver.  This
module reconstructs the experiment as an ordinary, deterministic CLI.  It
compares fixed pivot rules with a best-of-N random reference while checking
that every ordering gives the same exact determinant.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import sympy as sym

from core.permutation import num_components
from markov_equivalence.comparison.invariants import reduced_burau_word


PROTOCOL = "topology_unknot_v3_pivot_order_headroom_reconstruction_v1"
DEFAULT_SETTINGS = ((4, 21), (5, 16), (5, 24), (6, 17))


def sample_knot_words(index, length, count, rng):
    """Sample distinct signed words whose closures are knots."""
    if length % 2 != (index - 1) % 2:
        raise ValueError("word length has the wrong parity for a knot closure")
    words = []
    seen = set()
    alphabet = tuple(range(1, index)) + tuple(range(-index + 1, 0))
    while len(words) < count:
        word = tuple(rng.choice(alphabet) for _ in range(length))
        if word in seen or num_components(word, index) != 1:
            continue
        seen.add(word)
        words.append(word)
    return words


def _expression_cost(value):
    return int(sym.count_ops(sym.cancel(value), visual=False))


def _trailing_cost(matrix, start):
    return sum(
        _expression_cost(matrix[row][column])
        for row in range(start, len(matrix))
        for column in range(start, len(matrix))
    )


def _choose_pivot(matrix, start, rule, rng):
    candidates = [
        (row, column)
        for row in range(start, len(matrix))
        for column in range(start, len(matrix))
        if matrix[row][column] != 0
    ]
    if not candidates:
        return None
    if rule == "first":
        return candidates[0]
    if rule in {"min_size", "max_size"}:
        reverse = rule == "max_size"
        return sorted(
            candidates,
            key=lambda item: (
                _expression_cost(matrix[item[0]][item[1]]), item),
            reverse=reverse,
        )[0]
    if rule == "min_row_then_col":
        row_costs = {
            row: sum(_expression_cost(matrix[row][column])
                     for column in range(start, len(matrix)))
            for row in range(start, len(matrix))
        }
        column_costs = {
            column: sum(_expression_cost(matrix[row][column])
                        for row in range(start, len(matrix)))
            for column in range(start, len(matrix))
        }
        return min(
            candidates,
            key=lambda item: (
                row_costs[item[0]], column_costs[item[1]], item),
        )
    if rule == "random":
        return rng.choice(candidates)
    raise ValueError(f"unknown pivot rule: {rule}")


def eliminate_with_cost(matrix, rule="first", rng=None):
    """Return exact determinant and peak trailing-expression cost."""
    rng = random.Random(0) if rng is None else rng
    work = [[sym.cancel(value) for value in row]
            for row in sym.Matrix(matrix).tolist()]
    dimension = len(work)
    determinant = sym.Integer(1)
    sign = 1
    peak = _trailing_cost(work, 0)
    for start in range(dimension):
        chosen = _choose_pivot(work, start, rule, rng)
        if chosen is None:
            return sym.Integer(0), peak
        pivot_row, pivot_column = chosen
        if pivot_row != start:
            work[start], work[pivot_row] = work[pivot_row], work[start]
            sign *= -1
        if pivot_column != start:
            for row in work:
                row[start], row[pivot_column] = row[pivot_column], row[start]
            sign *= -1
        pivot = sym.cancel(work[start][start])
        determinant = sym.cancel(determinant * pivot)
        for row in range(start + 1, dimension):
            multiplier = sym.cancel(work[row][start] / pivot)
            for column in range(start + 1, dimension):
                work[row][column] = sym.cancel(
                    work[row][column] - multiplier * work[start][column])
            work[row][start] = sym.Integer(0)
        peak = max(peak, _trailing_cost(work, start + 1))
    return sym.cancel(sign * determinant), peak


def evaluate_word(word, strands, random_draws, rng):
    matrix = sym.eye(strands - 1) - reduced_burau_word(word, strands)
    fixed = {}
    determinants = []
    for rule in ("first", "min_size", "max_size", "min_row_then_col"):
        determinant, cost = eliminate_with_cost(matrix, rule, rng)
        fixed[rule] = cost
        determinants.append(determinant)
    random_costs = []
    for _ in range(random_draws):
        determinant, cost = eliminate_with_cost(matrix, "random", rng)
        random_costs.append(cost)
        determinants.append(determinant)
    reference = determinants[0]
    if any(sym.cancel(value - reference) != 0 for value in determinants[1:]):
        raise AssertionError("pivot order changed the exact determinant")
    return {
        "word": list(word),
        "fixed_costs": fixed,
        "best_of_random": min(random_costs),
        "all_determinants_agree": True,
    }


def run_probe(settings=DEFAULT_SETTINGS, instances=6, random_draws=24,
              seed=20260809):
    rng = random.Random(seed)
    rows = []
    for strands, length in settings:
        records = [
            evaluate_word(word, strands, random_draws, rng)
            for word in sample_knot_words(strands, length, instances, rng)
        ]
        means = {
            rule: statistics.fmean(
                record["fixed_costs"][rule] for record in records)
            for rule in ("first", "min_size", "max_size", "min_row_then_col")
        }
        oracle = statistics.fmean(
            record["best_of_random"] for record in records)
        best_fixed = min(means.values())
        rows.append({
            "braid_index": strands,
            "word_length": length,
            "fixed_mean_costs": means,
            "best_of_random_mean_cost": oracle,
            "best_fixed_over_random_reference": best_fixed / oracle,
            "instances": records,
        })
    return {
        "protocol": PROTOCOL,
        "seed": seed,
        "instances_per_setting": instances,
        "random_draws_per_instance": random_draws,
        "metric": "peak SymPy count_ops over the trailing matrix",
        "by_setting": rows,
        "all_determinants_agree": all(
            record["all_determinants_agree"]
            for row in rows for record in row["instances"]),
    }


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", type=int, default=6)
    parser.add_argument("--random-draws", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument(
        "--output", type=Path,
        default=root / "results" / "recomputed_pivot_order_headroom.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    report = run_probe(
        instances=args.instances, random_draws=args.random_draws,
        seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "all_determinants_agree": report["all_determinants_agree"],
    }, indent=2))


if __name__ == "__main__":
    main()
