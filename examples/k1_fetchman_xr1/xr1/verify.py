"""Check the XR-1 adapter, normalization and optional training recordings on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import io

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / "weights/xr1"
config = json.loads((folder / "config.json").read_text())
snapshot = json.loads((folder / "snapshot.json").read_text())
stats = json.loads((folder / "normalization.json").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(base=None):
    model = folder / snapshot["checkpoint"]
    assert digest(model) == snapshot["checkpoint_sha256"]
    with model.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        keys = set(json.loads(f.read(length))) - {"__metadata__"}
    assert keys == set(config["trainable_keys"])
    assert config["variant"] == snapshot["variant"] == "A"
    assert len(stats["joint_order"]) == 23
    print(f'XR-1 A step {snapshot["step"]}, {len(keys)} tensors, 23 joints')
    if base:
        import torch
        from safetensors.torch import load_file
        weights = torch.load(base, map_location="cpu", mmap=True, weights_only=True)["module"]
        parameters = {k.removeprefix("model."): v for k, v in weights.items()}
        for k, v in load_file(model).items():
            if k.startswith("vlm.") or k not in parameters or parameters[k].shape != v.shape:
                raise ValueError(f"Base mismatch for {k}")
        print(f"All {len(keys)} adapter tensors match the base checkpoint")
    root = ROOT / "xr1_data"
    if not root.exists():
        return
    manifest = root / "dataset.json"
    assert digest(manifest) == snapshot["dataset_sha256"] == config["data_sha256"]
    episodes = json.loads(manifest.read_text())["episodes"]
    assert len(episodes) == snapshot["fit_episodes"] == len({ep["id"] for ep in episodes})
    windows = 0
    placements = 0
    for ep in episodes:
        path = root / f'episode_{ep["id"]:03d}'
        with np.load(path / "supervision.npz", allow_pickle=False) as z:
            offsets = z["offsets"]
            assert ep["split"] == "fit" and len(z["phase"]) + 1 == len(offsets)
            assert offsets[0] == 0 and np.all(np.diff(offsets) > 0)
            skills = ep.get("supervised_skills", ["grasp", "place"])
            assert "grasp" in skills
            placements += "place" in skills
            for skill in skills:
                frames = np.flatnonzero(z["phase"] == {"grasp": 2, "place": 5}[skill])
                assert len(frames) >= 30 and np.all(np.diff(frames) == 1)
                windows += len(frames)
            assert np.isfinite(z["joints"]).all() and np.isfinite(z["target"]).all()
        with (path / "head.jpgpack").open("rb") as stream:
            assert offsets[-1] == stream.seek(0, 2)
            stream.seek(0)
            with Image.open(io.BytesIO(stream.read(int(offsets[1])))) as image:
                image.verify()
    assert windows == config["windows"]["fit"]
    print(f"{len(episodes)} grasps, {placements} placements, {windows} windows verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    verify(parser.parse_args().base)
