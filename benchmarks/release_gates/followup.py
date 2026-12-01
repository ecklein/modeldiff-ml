"""Run the v0.5.0 paper follow-up without overwriting the initial benchmark."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from modeldiff import __version__

from .followup_sim import simulate_followup


def main() -> None:
    root = Path("benchmarks/release_gates")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", "simulation", "replay"), default="all")
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, default=root / "output" / "followup")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if __version__ != "0.5.0":
        parser.error(f"expected modeldiff-ml==0.5.0, got {__version__}")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "modeldiff_ml": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "quick": args.quick,
        "dependencies": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "threadpoolctl")
        },
    }

    def save(name: str, data: dict) -> None:
        path = args.output / f"{name}.json"
        path.write_text(json.dumps({**metadata, **data}, indent=2, allow_nan=False) + "\n")
        print(f"Wrote {path}", flush=True)

    if args.study in {"simulation", "all"}:
        from .followup_plot import render

        print("Simulating matched release-gate decisions...", flush=True)
        study = simulate_followup(args.seed, 32 if args.quick else 2_000, quick=args.quick)
        save("simulation", study)
        render(study, args.output)
    if args.study in {"replay", "all"}:
        from .followup_replay import run_followup_replays

        print("Replaying frozen suites across model updates...", flush=True)
        save(
            "replay",
            run_followup_replays(
                args.seed + 1, args.data_dir, download=args.download, quick=args.quick
            ),
        )


if __name__ == "__main__":
    main()
