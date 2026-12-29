"""Run the selected policy on paired features from a recorded K1 observation."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "fetchman"))
from mask_rolling_model import ARCH, FreshRolling, bound_plan
from train_near_table_fetchman import PHASES


@torch.inference_mode()
def predict(checkpoint, observations):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["architecture"] != ARCH:
        raise ValueError("Expected a K1 rolling RGB + mask checkpoint")
    policy = FreshRolling(ck["dim"])
    policy.load_state_dict(ck["state_dict"])
    policy.eval()
    inputs = [torch.as_tensor(observations[key]).unsqueeze(0) for key in ("vision", "prop", "mask")]
    for tensor, shape in zip(inputs, [(1, 2, 13, ck["dim"]), (1, 28), (1, 2, 1, 120, 160)]):
        if tensor.shape != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Expected finite inputs with shape {shape}")
    plan, shelf, phase = policy(*inputs)
    if not all(torch.isfinite(x).all() for x in (plan, shelf, phase)):
        raise ValueError("Non-finite prediction")
    return dict(step=ck["step"], phase=PHASES[phase.argmax().item()],
                waypoints_xy_m=bound_plan(plan)[0, :, :2].tolist(),
                goal_xy_m=shelf[0, :2].tolist())


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "weights/fetchman/model.pt"
    with np.load(ROOT / "sample.npz", allow_pickle=False) as sample:
        print(json.dumps(predict(path, sample), indent=2))
