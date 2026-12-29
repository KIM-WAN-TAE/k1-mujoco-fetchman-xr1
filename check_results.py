"""Recompute cumulative pass rates and check that the report matches the policy."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check():
    scenario = json.loads((ROOT / "results/scenario_manifest.json").read_text())
    summary = json.loads((ROOT / "results/summary.json").read_text())
    with (ROOT / "weights/fetchman/model.pt").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != scenario["model_sha256"]:
            raise ValueError("The recorded scenarios use a different checkpoint")
    with (ROOT / "results/cases.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [int(row["case"]) for row in rows]
    if ids != [case["case"] for case in summary["cases"]] or len(set(ids)) != summary["evaluated"]:
        raise ValueError("Missing or duplicate case")
    for stage, expected in summary["passed"].items():
        actual = sum(row[stage] == "True" for row in rows)
        if actual != expected:
            raise ValueError(f"{stage} mismatch: {actual} vs {expected}")
        print(f"{stage:24s} {actual:2d}/{len(rows)}")
    for row in rows:
        if row["first_failure"]:
            print(f"Case {row['case']:>2}: {row['first_failure']}")


if __name__ == "__main__":
    check()
