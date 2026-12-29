#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
runs=$(cd -- "$here/../../runs" && pwd)
c="$runs/k1_near_table_native_waypoint_20261208/carry_from_held_20261209"
h="$runs/k1_near_table_ab50_jointfix_20261209/fetchman_hardcase_collection_20261209"
s="$c/stacking_v2_20261209"
inputs=$1
out=$2
shift 2
cd "$c"
source <(sed '/^case /,$d' run_rolling_loaded_fetchman.sh)
cd "$c"
export PYTHONPATH="$s:$c:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
if [[ ${K1_E2E_TASK:-stack} == table ]]; then
  extra=()
  if [[ ${K1_E2E_LIVE_RECOVERY:-0} == 1 ]]; then
    extra+=(--table-pose-recovery --live-grip-recovery)
  fi
  if [[ ${K1_E2E_ROBUST_CARRY_PROFILE:-0} == 1 ]]; then
    extra+=(--robust-carry-profile)
  fi
  exec "$py" -u "$here/carry_stack.py" --scene "$scene" --augmented-scene "$scene" --table-only \
   --assets "$h/teacher_assets" --inputs "$inputs" --out "$out" \
   --model "$c/rolling_loaded_model_v1/model.pt" --table-calibration "$c/rolling_loaded_table_fit.json" \
   --handoff planted --warm-sonic --grip-lift .024 --clearance-raise-m 0 --grip-slip-comp .014 \
   --stable-goal --movement-floor .105 --goal-aligned-floor --pulse --turn-preview --recover-terminal-yaw "${extra[@]}" "$@"
fi
exec "$py" -u "$here/carry_stack.py" --scene "$scene" \
 --augmented-scene "$s/integrated_scene/stack_scene/description/mujoco/k1/scene_gantry.xml" \
 --assets "$h/teacher_assets" --inputs "$inputs" --out "$out" \
 --model "$c/rolling_loaded_model_v1/model.pt" --table-calibration "$c/rolling_loaded_table_fit.json" \
 --stack-recipe "$s/recipe_integrated_supported_regrasp_full50_01.json" \
 --handoff planted --warm-sonic --grip-lift .024 --clearance-raise-m .061 --raise-by-stack-gap \
 --grip-slip-comp .014 --stack-precenter 2 --stable-goal --movement-floor .105 \
 --goal-aligned-floor --pulse --turn-preview --recover-terminal-yaw
