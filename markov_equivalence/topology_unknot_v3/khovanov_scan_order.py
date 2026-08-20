"""Does crossing order matter in a scanning Khovanov computation?

Section 11 lists four decisions a policy might make inside an exact Khovanov
backend.  The elimination-order probe settled one of them.  This module
settles the remaining structural one: the order in which crossings are added
in a Bar-Natan style scan, which controls how large the partial complex grows
before reductions apply, and is therefore the place where the $2^c$ figure
might genuinely bite.

The quantity a scan order controls is the *girth*: the largest number of arcs
crossing the boundary between processed and unprocessed crossings.  Peak
complex size after delooping and cancellation is exponential in girth, not in
crossing count, so girth is the right cost proxy and it is exactly computable
without building any complex.

For a closed braid the diagram is a $4$-valent graph on the crossings.  Its
edges are the maximal runs of pass-through segments between crossing
endpoints, wrapping through the closure.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import time
from pathlib import Path


PROTOCOL = "topology_unknot_v3_khovanov_scan_order_v1"


def diagram_edges(word, strands):
    """The 4-valent diagram graph of a closed braid, as a list of edges.

    Each crossing has four endpoints.  Following a strand position forward
    from a crossing, wrapping through the closure, reaches the next crossing
    that touches that position.  A 4-valent graph on ``c`` vertices has
    exactly ``2c`` edges, which is asserted.
    """
    count = len(word)
    if count == 0:
        return []
    touches = [{abs(letter), abs(letter) + 1} for letter in word]

    def next_crossing(position, after):
        for step in range(1, count + 1):
            index = (after + step) % count
            if position in touches[index]:
                return index
        return None

    # Walking DOWN from each of a crossing's two positions reaches exactly one
    # other crossing, so this enumerates every edge once: two per crossing,
    # 2c in total.  Deduplicating would be wrong, because two crossings can be
    # joined by two distinct arcs at the same position, one direct and one
    # through the closure.
    edges = []
    for index in range(count):
        for position in sorted(touches[index]):
            target = next_crossing(position, index)
            if target is None:
                continue
            edges.append((index, target, position))
    return edges


def girth(order, edges, count):
    """Largest processed/unprocessed cut over a scan order."""
    position_of = {crossing: step for step, crossing in enumerate(order)}
    peak = 0
    for step in range(1, count):
        processed = {crossing for crossing in order[:step]}
        cut = sum(
            1 for source, target, _ in edges
            if (source in processed) != (target in processed))
        peak = max(peak, cut)
    return peak


# --------------------------------------------------------------------------
# Orderings
# --------------------------------------------------------------------------


def word_order(count, edges, rng):
    """Scan along the braid word, the obvious order for a braid closure."""
    return list(range(count))


def random_order(count, edges, rng):
    order = list(range(count))
    rng.shuffle(order)
    return order


def greedy_min_cut(count, edges, rng):
    """Repeatedly append whichever crossing keeps the running cut smallest."""
    remaining = set(range(count))
    order = []
    processed = set()
    while remaining:
        best, best_cut = None, None
        for candidate in sorted(remaining):
            trial = processed | {candidate}
            cut = sum(
                1 for source, target, _ in edges
                if (source in trial) != (target in trial))
            if best_cut is None or cut < best_cut:
                best, best_cut = candidate, cut
        order.append(best)
        processed.add(best)
        remaining.discard(best)
    return order


ORDERS = {
    "braid_word_order": word_order,
    "greedy_min_cut": greedy_min_cut,
    "random": random_order,
}


KNOTS = (
    ([1, 1, 1], 2, "trefoil"),
    ([1, -2, 1, -2], 3, "figure eight"),
    ([1, 1, 1, 1, 1], 2, "cinquefoil"),
    ([1, 1, 1, 2, -1, 2], 3, "6-crossing B3"),
    ([1, 1, 1, 1, 1, 1, 1], 2, "7_1"),
    ([-1, -2, -2, 1, -2, 1, 2, -2], 3, "8-crossing B3"),
    ([-1, -2, -3, 1, -3, 2, -3, -2, -1], 4, "9-crossing B4"),
    ([1, -2, 2, -1, 2, -2, -2, -2, -2, 1], 3, "10-crossing B3"),
    ([-3, -2, -3, -2, 1, 2, -1, 3, 1, -1, 3], 4, "11-crossing B4"),
    ([-3, -2, -2, 3, -2, 2, -2, 1, -3, -2, 2, -2, 3], 4, "13-crossing B4"),
)


def measure(oracle_draws=400, seed=20_260_809, exhaustive_upto=7):
    rows = []
    for word, strands, name in KNOTS:
        count = len(word)
        edges = diagram_edges(word, strands)
        assert len(edges) == 2 * count, (
            f"{name}: 4-valent graph must have 2c edges, got {len(edges)}")
        rng = random.Random(seed + count)
        fixed = {
            label: girth(rule(count, edges, rng), edges, count)
            for label, rule in ORDERS.items()}
        oracle = min(
            girth(random_order(count, edges, random.Random(seed + draw)),
                  edges, count)
            for draw in range(oracle_draws))
        exact = None
        if count <= exhaustive_upto:
            exact = min(
                girth(list(candidate), edges, count)
                for candidate in itertools.permutations(range(count)))
        best_fixed = min(fixed.values())
        rows.append({
            "knot": name,
            "word": list(word),
            "strands": strands,
            "crossings": count,
            "girth_by_order": fixed,
            f"best_of_{oracle_draws}_random": oracle,
            "exhaustive_minimum": exact,
            "best_fixed_over_oracle": best_fixed / oracle if oracle else None,
            "best_fixed_over_exhaustive": (
                best_fixed / exact if exact else None),
            "word_order_is_optimal": (
                fixed["braid_word_order"] == exact if exact
                else fixed["braid_word_order"] <= oracle),
        })
    ratios = [row["best_fixed_over_oracle"] for row in rows
              if row["best_fixed_over_oracle"]]
    exact_ratios = [row["best_fixed_over_exhaustive"] for row in rows
                    if row["best_fixed_over_exhaustive"]]
    return {
        "protocol": PROTOCOL,
        "purpose": (
            "settle the remaining structural decision of Section 11: whether "
            "crossing order in a scanning Khovanov computation leaves room "
            "for a learned policy"),
        "metric": (
            "girth, the largest processed/unprocessed cut over a scan order. "
            "Peak complex size after delooping and cancellation is "
            "exponential in girth rather than in crossing count."),
        "oracle_draws": oracle_draws,
        "by_knot": rows,
        "headroom": {
            "mean_best_fixed_over_oracle": (
                statistics.mean(ratios) if ratios else None),
            "mean_best_fixed_over_exhaustive": (
                statistics.mean(exact_ratios) if exact_ratios else None),
            "word_order_optimal_count": sum(
                1 for row in rows if row["word_order_is_optimal"]),
            "instances": len(rows),
        },
    }


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-draws", type=int, default=400)
    parser.add_argument(
        "--output", type=Path,
        default=root / "runs" / "topology_v3_khovanov_scan_order.json")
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
        "headroom": report["headroom"],
        "by_knot": [
            {"knot": row["knot"], "c": row["crossings"], "n": row["strands"],
             "girth": row["girth_by_order"],
             "oracle": row[f"best_of_{args.oracle_draws}_random"],
             "exhaustive": row["exhaustive_minimum"],
             "word_order_optimal": row["word_order_is_optimal"]}
            for row in report["by_knot"]],
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
