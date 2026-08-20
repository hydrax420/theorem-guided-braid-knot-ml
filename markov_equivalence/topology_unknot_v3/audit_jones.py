"""Audit exact Jones coverage on named hard negatives and complex unknots."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from markov_equivalence.topology_unknot_v3.jones import jones_polynomial


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluate(rows):
    results = []
    for row in rows:
        start = time.perf_counter()
        polynomial = jones_polynomial(row["word"])
        elapsed_ms = 1_000.0 * (time.perf_counter() - start)
        results.append({
            "id": row["id"],
            "family": row["family"],
            "nonunit": polynomial != ((0, 1),),
            "polynomial": [list(term) for term in polynomial],
            "elapsed_ms": elapsed_ms,
        })
    timings = [row["elapsed_ms"] for row in results]
    return results, {
        "median_ms": statistics.median(timings),
        "mean_ms": statistics.mean(timings),
        "maximum_ms": max(timings),
        "total_seconds": sum(timings) / 1_000.0,
    }


def parse_args(argv=None):
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hard_report", type=Path,
        default=package_root / "runs" /
        "unknot_alexander_trivial_frozen.json")
    parser.add_argument(
        "--complex_unknots", type=Path,
        default=package_root / "runs" /
        "unknot_same_grid_pipeline_certificates.json")
    parser.add_argument(
        "--output", type=Path,
        default=package_root / "runs" /
        "topology_v3_jones_audit.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    hard_artifact = json.loads(args.hard_report.read_text())
    unknot_artifact = json.loads(args.complex_unknots.read_text())
    hard_rows = [
        {
            "id": row["presentation_id"],
            "family": row["target_name"],
            "word": row["word"],
        }
        for row in hard_artifact["presentation_predictions"]
        if int(row["label"]) == 0
    ]
    unknot_rows = [
        {
            "id": row["pair_id"],
            "family": "certified_complex_grid_unknot",
            "word": row["word"],
        }
        for row in unknot_artifact["certificates"]
    ]
    hard_results, hard_timings = _evaluate(hard_rows)
    unknot_results, unknot_timings = _evaluate(unknot_rows)
    family_totals = Counter(row["family"] for row in hard_results)
    family_certified = Counter(
        row["family"] for row in hard_results if row["nonunit"])
    hard_certified = sum(row["nonunit"] for row in hard_results)
    false_certificates = sum(row["nonunit"] for row in unknot_results)
    report = {
        "protocol": "exact_jones_named_hard_and_complex_unknot_audit_v1",
        "inputs": {
            "hard_report": str(args.hard_report.resolve()),
            "hard_report_sha256": _sha256(args.hard_report),
            "complex_unknots": str(args.complex_unknots.resolve()),
            "complex_unknots_sha256": _sha256(args.complex_unknots),
        },
        "hard_negatives": {
            "n": len(hard_results),
            "certified_nonunknot": hard_certified,
            "coverage": hard_certified / len(hard_results),
            "family_coverage": {
                family: {
                    "certified": family_certified[family],
                    "n": total,
                    "coverage": family_certified[family] / total,
                }
                for family, total in sorted(family_totals.items())
            },
            "timings": hard_timings,
            "rows": hard_results,
        },
        "certified_complex_unknots": {
            "n": len(unknot_results),
            "false_nonunknot_certificates": false_certificates,
            "false_certificate_rate": false_certificates / len(unknot_results),
            "unit_polynomial_abstentions": sum(
                not row["nonunit"] for row in unknot_results),
            "timings": unknot_timings,
            "rows": unknot_results,
        },
        "semantics": {
            "nonunit_jones": "sound one-sided non-unknot certificate",
            "unit_jones": "abstention, never an unknot certificate",
        },
    }
    if hard_certified != len(hard_results):
        raise AssertionError("Jones failed to cover every declared hard negative")
    if false_certificates:
        raise AssertionError("Jones issued a false certificate on a known unknot")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "hard_negative_coverage": report["hard_negatives"]["coverage"],
        "complex_unknot_false_certificate_rate": report[
            "certified_complex_unknots"]["false_certificate_rate"],
        "hard_negative_median_ms": hard_timings["median_ms"],
        "output": str(args.output.resolve()),
    }, indent=2))
    return report


if __name__ == "__main__":
    main()
