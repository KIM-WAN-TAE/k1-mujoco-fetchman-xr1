#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
work=$(cd -- "$here/../.." && pwd)
output=${K1_FINAL_E2E:?K1_FINAL_E2E is required}
n="$work/runs/k1_near_table_native_waypoint_20261208"
d="$work/runs/k1_near_table_ab50_jointfix_20261209"
stack=${K1_STACK:?Set K1_STACK to the local K1 simulator root}
xr="$stack/training_outputs/ikea_sonic_box_carry/vision_tuned_100k_eval_20261130/xr1_runtime"
native="$stack/runtime/local/venvs/warehouse-native-venv/lib/python3.12/site-packages"
base=$(<"$xr/base.path")
egl=$(readlink -f /usr/lib/x86_64-linux-gnu/libEGL.so.1)
ctrl="$n/remote_reports/50_alignment/final/controller"
cfg="$d/eval_random10_step012500/local_fallback_inputs"
ref="$d/fetchman_hardcase_plus17_20261209/teacher_assets/refinement"
carry="$n/carry_from_held_20261209"
teacher="$d/fetchman_hardcase_collection_20261209/teacher_assets"
ev="$d/eval_fetchman_A_step021750"
scene="$n/carry_from_held_20261209/stacking_v2_20261209/integrated_scene/stack_scene/description/mujoco/k1/scene_gantry.xml"
if [[ ${K1_E2E_TASK:-stack} == table ]]; then
  scene="$stack/data/recordings/ikea/ikea-20261125_094140-AJUUve/description/mujoco/k1/scene_gantry.xml"
fi
ckpt="$work/runs/k1_mask_xr1_moving_box_video_20261209/xr1_080000"
mode=$1
shift
case "$mode" in
  grasp) runner="$here/grasp_live.py"; extra=(--fetchman "$cfg/fetchman.pt" --encoder "$work/runs/k1_fetchman_official_k1/encoder");;
  stack) runner="$here/stack_xr1.py"; extra=();;
  table) runner="$here/table_xr1.py"; extra=(--teacher-assets "$teacher");;
  *) exit 2;;
esac
exec docker run --rm --init --network none --pull=never --gpus all --shm-size=2g \
 -e "K1_E2E_LIVE_RECOVERY=${K1_E2E_LIVE_RECOVERY:-0}" \
 -e "K1_INFERENCE_PREVIEW=${K1_INFERENCE_PREVIEW:-}" \
 --user "$(id -u):$(id -g)" -e HOME=/tmp -e "HF_HUB_CACHE=$xr/hub" -e HF_HUB_OFFLINE=1 \
 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics -e MUJOCO_GL=egl \
 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
 -e LP_NUM_THREADS=2 -e MALLOC_ARENA_MAX=2 -e PYTHONDONTWRITEBYTECODE=1 \
 -e "PYTHONPATH=$here:$ref:$ev:$xr/pydeps:$xr/source:$stack:$ctrl:$work/src:$cfg/native_source:/sim-deps:$cfg/vendor_py312:$carry:$carry/stacking_v2_20261209:$teacher/reference_staged:$teacher/refinement" \
 -v "$work:$work:ro" -v "$stack:$stack:ro" -v "$output:$output:rw" \
 -v "$native/mujoco:/sim-deps/mujoco:ro" -v "$native/glfw:/sim-deps/glfw:ro" \
 -v "$native/OpenGL:/sim-deps/OpenGL:ro" -v "$native/onnxruntime:/sim-deps/onnxruntime:ro" \
 -v "$egl:/usr/lib/x86_64-linux-gnu/libEGL.so.1:ro" \
 -w "$ev" --entrypoint python haeun/lerobot-xvla:0.7.0-cu130 -u "$runner" \
 --scene "$scene" --base "$base" --xr1 "$ckpt" "${extra[@]}" "$@"
