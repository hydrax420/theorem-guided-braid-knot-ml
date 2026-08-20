"""CLI for the registry-driven exact-representation fidelity ladder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .core import run_ladder
from .rungs import build_registry


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[2]
    registry = build_registry()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rungs", nargs="+", choices=tuple(registry),
        default=list(registry), help="ordered subset of registered rungs")
    parser.add_argument("--profile", choices=("smoke", "full"),
                        default="full")
    parser.add_argument(
        "--output", type=Path, default=root / "runs" /
        "topology_v3_exact_representation_ladder.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {args.output}")
    registry = build_registry()
    report = run_ladder(
        registry, keys=args.rungs, profile=args.profile)
    report["artifact"] = {
        "path": str(args.output.resolve()),
        "schema_stable_single_json_report": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["artifact"]["sha256_after_write"] = _sha256(args.output)
    # The digest cannot be embedded in the file without changing itself; print
    # it and leave the JSON explicitly marked as externally hashable.
    summaries = {
        rung["key"]: {
            "verdict": rung["verdict"],
            "global": rung["global"],
            "by_index": {
                key: value for key, value in rung["by_index"].items()},
        } for rung in report["rungs"]}
    print(json.dumps({
        "verdict": report["verdict"],
        "rungs": summaries,
        "output": str(args.output.resolve()),
        "output_sha256": _sha256(args.output),
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
