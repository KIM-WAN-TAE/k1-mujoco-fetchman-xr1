#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source_dir=external/Xiaomi-Robotics-1
commit=0dd7aef8dc87296246aae812a1f59ccb708e5546
if [[ ! -d "$source_dir/.git" ]]; then
  git clone --filter=blob:none https://github.com/XiaomiRobotics/Xiaomi-Robotics-1.git "$source_dir"
fi
git -C "$source_dir" switch --detach "$commit"
if ! git -C "$source_dir" apply --reverse --check "$PWD/xr1/k1.patch" 2>/dev/null; then
  git -C "$source_dir" apply "$PWD/xr1/k1.patch"
fi
echo "Run source xr1/env.sh in the current shell."
