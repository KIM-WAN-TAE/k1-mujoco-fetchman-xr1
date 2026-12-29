"""Validate a FetchMan observation and export the same pose for XR-1."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_state(path):
    state = json.loads(path.read_text())
    if (not isinstance(state, list) or len(state) != 28 or
            not all(type(x) in (int, float) and math.isfinite(x) for x in state)):
        raise ValueError("Expected a flat JSON array of 28 finite numbers")
    if any(x not in (0, 1) for x in state[26:]):
        raise ValueError("Expected left and right foot contact flags (0 or 1) at indices 26 and 27")
    return state


def xr1_joints(state):
    protocol = json.loads((ROOT / "weights/carry/protocol.json").read_text())
    stats = json.loads((ROOT / "weights/xr1/normalization.json").read_text())
    angles = dict(zip(protocol["navigation_joint_order"], state[:23], strict=True))
    order = stats["joint_order"]
    if len(order) != 23 or len(angles) != 23 or set(order) != angles.keys():
        raise ValueError("FetchMan and XR-1 must describe the same 23 joints")
    return {name: angles[name] for name in order}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path, nargs="?", default=ROOT / "state.json")
    parser.add_argument("--output", type=Path, help="Write XR-1 joint angles to this JSON file")
    args = parser.parse_args()
    data = read_state(args.state)
    joints = xr1_joints(data)
    print(f"{len(joints)} joints (rad), angular velocity (rad/s) {data[23:26]}, "
          f"foot contact (left, right) {data[26:]}")
    if args.output:
        if args.output.resolve() == args.state.resolve():
            parser.error("Choose a different output file to preserve the input state")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(joints, indent=2) + "\n")
