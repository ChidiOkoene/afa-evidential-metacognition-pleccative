#!/usr/bin/env python3
"""Run v1–v4 and pleccative cyclic benchmarks; write results under results/."""

from __future__ import annotations

import argparse
import json

from benchmarks._paths import RESULTS_DIR
from benchmarks.run_pleccative_cyclic import run_pleccative_cyclic
from benchmarks.run_v1 import run_v1
from benchmarks.run_v2 import run_v2
from benchmarks.run_v3 import run_v3
from benchmarks.run_v4 import run_v4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-seeds", type=int, default=80)
    parser.add_argument("--v2-seeds", type=int, default=80)
    parser.add_argument("--v3-seeds", type=int, default=40)
    parser.add_argument("--phase-seeds", type=int, default=30)
    parser.add_argument("--cyclic-seeds", type=int, default=80)
    parser.add_argument("--v4-seeds", type=int, default=40)
    parser.add_argument("--v4-c3-seeds", type=int, default=80)
    parser.add_argument("--v4-hyst-seeds", type=int, default=60)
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
        args.cyclic_seeds = min(args.cyclic_seeds, 8)
        args.v4_seeds = min(args.v4_seeds, 6)
        args.v4_c3_seeds = min(args.v4_c3_seeds, 8)
        args.v4_hyst_seeds = min(args.v4_hyst_seeds, 8)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {RESULTS_DIR}")

    v1 = run_v1(n_seeds=args.v1_seeds)
    v2 = run_v2(n_seeds=args.v2_seeds)
    v3 = run_v3(n_seeds=args.v3_seeds, phase_seeds=args.phase_seeds)
    cyclic = run_pleccative_cyclic(n_seeds=args.cyclic_seeds)
    v4 = run_v4(
        n_seeds=args.v4_seeds,
        c3_seeds=args.v4_c3_seeds,
        hyst_seeds=args.v4_hyst_seeds,
    )

    index = {
        "v1_figure": v1.get("figure"),
        "v2_figure": v2.get("figure"),
        "v3_figure": v3.get("figure"),
        "pleccative_cyclic_figure": cyclic.get("figure"),
        "v4_figures": v4.get("figures"),
        "artifacts": sorted(p.name for p in RESULTS_DIR.glob("*")),
    }
    (RESULTS_DIR / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print("\n=== ALL BENCHMARKS COMPLETE ===")
    print(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
