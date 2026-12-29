#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?Usage: bash train.sh outputs/run01 [--preflight-only]}
shift
mkdir -p "$out"
exec python -u fetchman/train_merged.py \
  --dataset data/original_50 --new-dataset data/center_right_50 \
  --prepared-index data/manifest.json --mask-data data/aux/mask_data \
  --reset data/aux/pre_step_resets.npz --shifted data/aux/shifted_pairs.npz \
  --recovery-views data/aux/recovery_render_fit.npz --encoder data/encoder \
  --detector data/segmentation/segmenter.pt --baseline-model data/policy/model.pt \
  --out "$out/policy" "$@"
