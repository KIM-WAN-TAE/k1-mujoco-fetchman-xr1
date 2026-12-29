"""Rebuild the original RGB and supervision pack from verified simulator replays."""
import argparse
import json
from pathlib import Path

import prepare_near_table_ab as pack

PROJECT = Path(__file__).resolve().parents[2]
REFERENCE = PROJECT / "tech_report/training_data/baseline_20261209/fetchman_approach_50"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--reuse-recorded-rgb", action="store_true", help="reuse archived RGB/state, regenerate corrected motor labels")
    a = p.parse_args()
    if a.out.exists():
        p.error(f"output exists: {a.out}")
    recorded = json.loads((REFERENCE / "dataset.json").read_text())
    args = ["--dataset", recorded["source"], "--scene", recorded["scene"], "--out", str(a.out),
            "--fit-through", str(len(recorded["episodes"]) - 1), "--workers", str(a.workers)]
    split = {int(i): name for i, name in recorded["split"].items()}
    if any(split[i] != pack.SPLIT[str(i)] for i in range(9)):
        p.error("baseline split no longer matches the packer")
    for i, name in split.items():
        if i >= 9 and name != "fit":
            args.extend([f"--additional-{name}", str(i)])
    if a.reuse_recorded_rgb:
        args.extend(["--reuse-observations-from", str(REFERENCE)])
    pack.main(args)


if __name__ == "__main__":
    main()
