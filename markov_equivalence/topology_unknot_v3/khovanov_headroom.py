"""Does elimination order matter when computing Khovanov homology?

Section 11 of the manuscript proposes a learned policy over the choices inside
an exact Khovanov backend, and states the headroom measurement as a
precondition rather than a courtesy: the first experiment is a comparison of
fixed orderings against a best-of-N oracle, and if the spread is near one then
the 2^c state count was a poor proxy for the size of the decision that
actually matters and no policy should be built.

This module is that experiment.  The quantity measured is peak fill, the
largest number of nonzero entries held during Gaussian elimination of the
Khovanov differentials.  The rank, and therefore the homology, is independent
of the pivot order; only the cost varies.  That is the property the design
pattern asks for and it is asserted here on every run.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from fractions import Fraction
from pathlib import Path

from markov_equivalence.topology_unknot_v3.jones import jones_polynomial
from markov_equivalence.topology_unknot_v3.khovanov import (
    build_complex,
    differential_matrix,
    graded_euler_characteristic,
)


PROTOCOL = "topology_unknot_v3_khovanov_elimination_headroom_v1"


# --------------------------------------------------------------------------
# Verification against an independent Jones implementation
# --------------------------------------------------------------------------


def euler_matches_jones(word, strands):
    """Graded Euler characteristic must equal (q + 1/q) * Jones at q = A^-2."""
    characteristic = graded_euler_characteristic(
        build_complex(word, strands))
    kauffman = dict(jones_polynomial(word, strands))
    in_q = {}
    for exponent, coefficient in kauffman.items():
        if exponent % 2:
            raise ValueError("Kauffman exponent is odd; q = A^-2 fails")
        power = -exponent // 2
        in_q[power] = in_q.get(power, 0) + coefficient
    unnormalized = {}
    for power, coefficient in in_q.items():
        unnormalized[power + 1] = unnormalized.get(power + 1, 0) + coefficient
        unnormalized[power - 1] = unnormalized.get(power - 1, 0) + coefficient
    unnormalized = {k: v for k, v in unnormalized.items() if v}
    return characteristic == unnormalized


# --------------------------------------------------------------------------
# Elimination with a pluggable pivot rule
# --------------------------------------------------------------------------


def _nonzeros(rows):
    return sum(1 for row in rows for value in row.values() if value)


def eliminate(matrix, rule, rng):
    """Rank and peak fill of one differential under a pivot rule.

    Rows are sparse dictionaries.  The returned rank does not depend on the
    rule; the peak fill does.
    """
    rows = [
        {column: Fraction(value)
         for column, value in enumerate(row) if value}
        for row in matrix]
    live_rows = set(range(len(rows)))
    used_columns = set()
    rank = 0
    peak = _nonzeros(rows)
    while True:
        candidates = [
            (index, column)
            for index in live_rows
            for column in rows[index]
            if column not in used_columns and rows[index][column]]
        if not candidates:
            break
        pivot_row, pivot_column = rule(candidates, rows, rng)
        pivot = rows[pivot_row][pivot_column]
        for index in list(live_rows):
            if index == pivot_row:
                continue
            factor = rows[index].get(pivot_column)
            if not factor:
                continue
            scale = factor / pivot
            for column, value in rows[pivot_row].items():
                updated = rows[index].get(column, Fraction(0)) - scale * value
                if updated:
                    rows[index][column] = updated
                else:
                    rows[index].pop(column, None)
        live_rows.discard(pivot_row)
        used_columns.add(pivot_column)
        rank += 1
        peak = max(peak, _nonzeros(rows))
    return rank, peak


def _row_counts(rows):
    return {index: len(row) for index, row in enumerate(rows)}


def first_available(candidates, rows, rng):
    return min(candidates)


def markowitz(candidates, rows, rng):
    """Classic sparse-elimination rule: minimise (r-1)(c-1)."""
    column_counts = {}
    for row in rows:
        for column in row:
            column_counts[column] = column_counts.get(column, 0) + 1
    counts = _row_counts(rows)
    return min(candidates, key=lambda pair: (
        (counts[pair[0]] - 1) * (column_counts.get(pair[1], 1) - 1), pair))


def min_row(candidates, rows, rng):
    counts = _row_counts(rows)
    return min(candidates, key=lambda pair: (counts[pair[0]], pair))


def min_column(candidates, rows, rng):
    column_counts = {}
    for row in rows:
        for column in row:
            column_counts[column] = column_counts.get(column, 0) + 1
    return min(candidates, key=lambda pair: (
        column_counts.get(pair[1], 1), pair))


def uniform_random(candidates, rows, rng):
    return rng.choice(candidates)


RULES = {
    "first_available": first_available,
    "markowitz": markowitz,
    "min_row": min_row,
    "min_column": min_column,
    "random": uniform_random,
}


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


KNOTS = (
    ([1, 1, 1], 2, "trefoil"),
    ([1, -2, 1, -2], 3, "figure eight"),
    ([1, 1, 1, 1, 1], 2, "cinquefoil"),
    ([1, 1, 1, 1, 1, 1, 1], 2, "7_1"),
    ([1, 1, 1, 2, -1, 2], 3, "6-crossing B3"),
    ([1, 1, 1, -2, 1, -2], 3, "6-crossing B3 alternating"),
)


def measure(oracle_draws=24, seed=20_260_809, verify=True):
    rows = []
    rank_disagreements = 0
    verification = {}
    for word, strands, name in KNOTS:
        if verify:
            verification[name] = euler_matches_jones(word, strands)
        complex_data = build_complex(word, strands)
        totals = {rule: 0 for rule in RULES}
        oracle_total = 0
        blocks = 0
        for (homological, quantum) in sorted(complex_data["generators"]):
            matrix, height, width = differential_matrix(
                complex_data, homological, quantum)
            if not height or not width:
                continue
            blocks += 1
            reference = None
            for rule_name, rule in RULES.items():
                rank, peak = eliminate(
                    matrix, rule, random.Random(seed + blocks))
                if reference is None:
                    reference = rank
                elif rank != reference:
                    rank_disagreements += 1
                totals[rule_name] += peak
            best = min(
                eliminate(matrix, uniform_random,
                          random.Random(seed + 977 * draw + blocks))[1]
                for draw in range(oracle_draws))
            oracle_total += best
        best_fixed = min(totals.values())
        rows.append({
            "knot": name,
            "word": list(word),
            "crossings": len(word),
            "generators": sum(
                len(v) for v in complex_data["generators"].values()),
            "blocks": blocks,
            "peak_fill_by_rule": totals,
            f"best_of_{oracle_draws}_random": oracle_total,
            "best_fixed_over_oracle": (
                best_fixed / oracle_total if oracle_total else None),
        })
    ratios = [row["best_fixed_over_oracle"] for row in rows
              if row["best_fixed_over_oracle"]]
    return {
        "protocol": PROTOCOL,
        "purpose": (
            "the precondition Section 11 states before any Khovanov policy is "
            "built: measure whether elimination order changes cost enough to "
            "justify learning it"),
        "metric": (
            "summed peak fill, the largest count of nonzero entries held "
            "during Gaussian elimination, over every graded differential"),
        "correctness": {
            "euler_characteristic_matches_independent_jones": verification,
            "rank_disagreements_between_pivot_rules": rank_disagreements,
            "note": (
                "homology is independent of pivot order; only cost varies, "
                "which is the property the design pattern requires"),
        },
        "oracle_draws": oracle_draws,
        "by_knot": rows,
        "headroom": {
            "definition": (
                "summed peak fill of the best fixed rule divided by that of "
                "the best-of-N random oracle"),
            "mean_ratio": statistics.mean(ratios) if ratios else None,
            "range": [min(ratios), max(ratios)] if ratios else None,
        },
    }


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-draws", type=int, default=24)
    parser.add_argument(
        "--output", type=Path,
        default=root / "runs" / "topology_v3_khovanov_elimination_headroom.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    report = measure(oracle_draws=args.oracle_draws)
    report["timing"] = {"wall_seconds": time.perf_counter() - started}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "correctness": report["correctness"],
        "headroom": report["headroom"],
        "by_knot": [
            {"knot": row["knot"], "c": row["crossings"],
             "peak_fill": row["peak_fill_by_rule"],
             "oracle": row[f"best_of_{args.oracle_draws}_random"],
             "ratio": row["best_fixed_over_oracle"]}
            for row in report["by_knot"]],
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
