"""Predict a 30-step arm trajectory from a saved RGB frame and ordered K1 joints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

from train_near_table_xr1 import messages
from train_xr1_grasp import (ACTION_EPS, HORIZON, WIDTH, CustomCollate, cuda_batch,
                             normalize_quantile, resize_image, xr1)

ROOT = Path(__file__).resolve().parents[1]


def load_policy(base, directory, device):
    config = json.loads((directory / "config.json").read_text())
    snap = json.loads((directory / "snapshot.json").read_text())
    checkpoint = directory / snap["checkpoint"]
    with checkpoint.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != snap["checkpoint_sha256"]:
            raise ValueError("XR-1 checkpoint checksum mismatch")
    if config["variant"] != "A" or config["data_sha256"] != snap["dataset_sha256"]:
        raise ValueError("Expected the K1 variant A adapter and matching normalization")
    if device == "cpu":
        # Use the equivalent Transformers operations on CPUs without Triton kernels.
        from mibot.models.VLM import qwen3vl
        from transformers.models.qwen3_vl import modeling_qwen3_vl
        qwen3vl.Qwen3VLTextRMSNorm = modeling_qwen3_vl.Qwen3VLTextRMSNorm
        qwen3vl.apply_rotary_pos_emb = modeling_qwen3_vl.apply_rotary_pos_emb
    with torch.device(device):
        model = xr1(freq_coefficient=1., freq_excluded_dims=[], ffn_gradient_checkpointing=False,
                    async_train=False, action_dim=WIDTH, state_dim=WIDTH, action_length=HORIZON)
    base_state = torch.load(base, map_location="cpu", mmap=True, weights_only=True)["module"]
    model.load_state_dict({k.removeprefix("model."): v for k, v in base_state.items()}, strict=True)
    del base_state
    patch = load_file(checkpoint)
    params = dict(model.named_parameters())
    if set(patch) != set(config["trainable_keys"]):
        raise ValueError("Unexpected XR-1 parameter names")
    with torch.no_grad():
        for name, value in patch.items():
            if name.startswith("vlm.") or params[name].shape != value.shape:
                raise ValueError(name)
            params[name].copy_(value)
    return model.requires_grad_(False).eval(), config


@torch.inference_mode()
def infer(base, folder, rgb, joints, skill, device="cuda"):
    model, config = load_policy(base, folder, device)
    stats = json.loads((folder / "normalization.json").read_text())
    ordered = np.array([joints[name] for name in stats["joint_order"]], dtype=np.float32)
    if ordered.shape != (23,) or not np.isfinite(ordered).all():
        raise ValueError("Expected 23 finite joint positions")
    state = torch.zeros(1, 1, WIDTH)
    state[0, 0, :23] = torch.as_tensor(normalize_quantile(
        ordered, np.array(stats["state_q01"], np.float32), np.array(stats["state_q99"], np.float32)))
    collate = CustomCollate()
    image = resize_image(rgb, factor=32, max_pixels=80000)
    prompt = config["prompts"][int(skill == "place")]
    batch = collate.processor.apply_chat_template(messages(image, prompt), tokenize=True,
        return_dict=True, return_tensors="pt", do_resize=False)
    batch["position_ids"] = collate._position_ids(batch)
    mask = torch.zeros(1, HORIZON, WIDTH, dtype=torch.bool, device=device)
    mask[:, :, config["active_indices"]] = True
    batch.update(action=torch.zeros(1, HORIZON, WIDTH, dtype=torch.bfloat16), action_mask=mask, state=state)
    with torch.autocast(device, dtype=torch.bfloat16):
        output = model.generate(cuda_batch(batch) if device == "cuda" else batch)[0, :, :26].float().cpu().numpy()
    actions = output * (np.asarray(stats["std_per_action_step"], np.float32) + ACTION_EPS)
    actions += np.asarray(stats["mean_per_action_step"], np.float32)
    if not np.isfinite(actions).all():
        raise FloatingPointError("Nonfinite action")
    indices = config["active_indices"]
    return {"joints": [stats["joint_order"][i] for i in indices], "actions": actions[:, indices].tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=ROOT / "weights/xr1")
    parser.add_argument("--skill", choices=["grasp", "place"], default="grasp")
    parser.add_argument("--image", type=Path, default=ROOT / "xr1/head.png")
    parser.add_argument("--joints", type=Path, default=ROOT / "xr1/joints.json")
    args = parser.parse_args()
    with Image.open(args.image) as frame:
        result = infer(args.base, args.adapter, frame.convert("RGB"),
                       json.loads(args.joints.read_text()), args.skill, args.device)
    print(json.dumps(result, indent=2))
