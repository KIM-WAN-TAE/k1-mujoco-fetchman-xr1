"""Fetch only the official XR-1 checkpoint required by the K1 training script."""
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

root = Path(__file__).resolve().parents[1]
cfg = json.loads((root / "weights/xr1/config.json").read_text())
print(hf_hub_download(repo_id=cfg["base_model"], revision=cfg["base_revision"],
                      filename="model_states.pt", local_dir=root / "external/base"))
