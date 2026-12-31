"""Run with `python -m benchmarks.release_gates --help` from the repo root."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from modeldiff import __version__

from .discovery import simulate_discovery
from .gates import simulate_gates

RELEASE = "0.5.0"
ROOT = Path("benchmarks/release_gates")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", "gates", "discovery", "replay"), default="all")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--quick", action="store_true", help="small smoke run")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--download", action="store_true", help="fetch missing public archives")
    args = parser.parse_args()
    if __version__ != RELEASE:
        parser.error(f"this study requires modeldiff-ml=={RELEASE}, found {__version__}")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "modeldiff_ml": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy")},
        "quick": args.quick,
    }

    def save(name: str, result: dict) -> None:
        target = args.output / f"{name}.json"
        target.write_text(json.dumps({**metadata, **result}, indent=2, allow_nan=False) + "\n")
        print(f"Wrote {target}", flush=True)

    if args.study in {"all", "gates"}:
        from .plot import render

        print("Simulating label-budget tradeoffs...", flush=True)
        gates = simulate_gates(args.seed, 100 if args.quick else 2_000, quick=args.quick)
        save("gates", gates)
        render(gates, args.output)
    if args.study in {"all", "discovery"}:
        print("Simulating discovery and independent replication...", flush=True)
        save(
            "discovery",
            simulate_discovery(args.seed + 1, 2 if args.quick else 60, quick=args.quick),
        )
    if args.study in {"all", "replay"}:
        from .replay import run_replays

        print("Replaying Adult and Bank Marketing model updates...", flush=True)
        replays = run_replays(args.seed + 2, args.data_dir, download=args.download)
        save(
            "replay",
            {
                **replays,
                "scikit_learn": version("scikit-learn"),
                "threadpoolctl": version("threadpoolctl"),
            },
        )


if __name__ == "__main__":
    main()
