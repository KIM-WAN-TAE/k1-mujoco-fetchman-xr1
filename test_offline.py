"""Public checks for the joint interface and the recorded MuJoCo trials."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from robot_state import ROOT, read_state, xr1_joints


def read_json(path):
    return json.loads((ROOT / path).read_text())


class StateTest(unittest.TestCase):
    def test_state_conversion_preserves_joint_identity(self):
        state = read_state(ROOT / "state.json")
        order = read_json("weights/carry/protocol.json")["navigation_joint_order"]
        joints = xr1_joints(state)
        self.assertEqual(list(joints), read_json("weights/xr1/normalization.json")["joint_order"])
        self.assertEqual([joints[j] for j in order], state[:23])

    def test_malformed_state_rejected(self):
        state = read_state(ROOT / "state.json")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for bad in (state[:-1], state[:-1] + [2], [True] + state[1:],
                        [float("nan")] + state[1:]):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    read_state(path)


class TrialTest(unittest.TestCase):
    def test_trial_manifest_and_stage_counts(self):
        report = read_json("results/summary.json")
        manifest = read_json("results/scenario_manifest.json")
        with (ROOT / "results/cases.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        ids = [int(row["case"]) for row in rows]
        self.assertEqual(len(set(ids)), report["evaluated"])
        for source in (report, manifest):
            self.assertEqual(ids, [case["case"] for case in source["cases"]])
        for key, count in report["passed"].items():
            self.assertEqual(sum(row[key] == "True" for row in rows), count, key)
            for row, case in zip(rows, report["cases"], strict=True):
                self.assertEqual(row[key], "" if case.get(key) is None else str(case[key]))
        for row in rows:
            if row["xr1_table"] == "True":
                self.assertGreaterEqual(float(row["stable_release_s"]), 0.5)
                self.assertEqual(row["first_failure"], "")
            else:
                self.assertTrue(row["first_failure"])


if __name__ == "__main__":
    unittest.main()
