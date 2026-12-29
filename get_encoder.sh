#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/encoder
if [[ ! -f data/encoder/model.safetensors ]]; then
  gh release download v1.0.0 -R KIM-WAN-TAE/k1-fetchman-xr1 --pattern model.safetensors --dir data/encoder
fi
cp weights/encoder-config.json data/encoder/config.json
python - <<'PY'
from pathlib import Path
import json
import hashlib
with Path("data/encoder/model.safetensors").open("rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest() != json.loads(Path("weights/fetchman/config.json").read_text())["encoder_weights_sha256"]:
        raise SystemExit("Encoder checksum mismatch. Move the damaged file and retry.")
print("Encoder verified")
PY
