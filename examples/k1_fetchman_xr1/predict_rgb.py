"""Apply FetchMan to two head RGB frames and the current 28-value robot state."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from demo import ROOT, predict
from robot_state import read_state
from dino_walk_policy import FrozenDINO
from train_box_segmenter import Segmenter
from mask_rolling_model import pack_observation


def checked(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong weights: {path}")


@torch.inference_mode()
def encode(current, previous, prop, encoder):
    cfg = json.loads((ROOT / "weights/fetchman/config.json").read_text())
    detector = ROOT / "weights/segmentation/segmenter.pt"
    checked(detector, cfg["detector_sha256"])
    checked(encoder / "model.safetensors", cfg["encoder_weights_sha256"])
    checkpoint = torch.load(detector, map_location="cpu", weights_only=True)
    net = Segmenter().eval()
    net.load_state_dict(checkpoint["state"])
    dino = FrozenDINO(encoder).eval()
    frames = []
    for path in (current, previous):
        with Image.open(path) as image:
            if image.size != (320, 240):
                raise ValueError("Expected 320x240 head RGB")
            frames.append(image.convert("RGB"))
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    mask = net(x.float() / 255).sigmoid() >= checkpoint["threshold"]
    area = mask.sum((1, 2))
    mask &= ((area >= 4) & (area < 8000))[:, None, None]
    scaled = np.stack([np.asarray(f.resize((112, 84), Image.Resampling.BOX)) for f in frames])
    vision = dino(torch.from_numpy(scaled).permute(0, 3, 1, 2))
    return dict(vision=vision, prop=torch.as_tensor(prop, dtype=torch.float32),
                mask=pack_observation(x, mask))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, default=ROOT / "now.png")
    parser.add_argument("--previous", type=Path, default=ROOT / "previous.png")
    parser.add_argument("--state", type=Path, default=ROOT / "state.json")
    parser.add_argument("--encoder", type=Path, default=ROOT / "data/encoder")
    args = parser.parse_args()
    inputs = encode(args.current, args.previous, read_state(args.state), args.encoder)
    print(json.dumps(predict(ROOT / "weights/fetchman/model.pt", inputs), indent=2))
