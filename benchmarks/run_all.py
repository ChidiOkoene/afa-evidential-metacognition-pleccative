#!/usr/bin/env python3
"""Run v1, v2, and v3 benchmarks and write combined results under results/."""

from __future__ import annotations

import argparse
import json

from benchmarks._paths import RESULTS_DIR
from benchmarks.run_v1 import run_v1
from benchmarks.run_v2 import run_v2
from benchmarks.run_v3 import run_v3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-seeds", type=int, default=80)
    parser.add_argument("--v2-seeds", type=int, default=80)
    parser.add_argument("--v3-seeds", type=int, default=40)
    parser.add_argument("--phase-seeds", type=int, default=30)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke run with fewer seeds (not for publication numbers).",
    )
    args = parser.parse_args()

    if args.quick:
        args.v1_seeds = min(args.v1_seeds, 8)
        args.v2_seeds = min(args.v2_seeds, 8)
        args.v3_seeds = min(args.v3_seeds, 8)
        args.phase_seeds = min(args.phase_seeds, 10)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {RESULTS_DIR}")

    v1 = run_v1(n_seeds=args.v1_seeds)
    v2 = run_v2(n_seeds=args.v2_seeds)
    v3 = run_v3(n_seeds=args.v3_seeds, phase_seeds=args.phase_seeds)

    index = {
        "v1_figure": v1.get("figure"),
        "v2_figure": v2.get("figure"),
        "v3_figure": v3.get("figure"),
        "artifacts": sorted(p.name for p in RESULTS_DIR.glob("*")),
    }
    (RESULTS_DIR / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print("\n=== ALL BENCHMARKS COMPLETE ===")
    print(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
