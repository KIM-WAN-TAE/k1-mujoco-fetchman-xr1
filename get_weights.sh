#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
repo=KIM-WAN-TAE/k1-fetchman-xr1
revision=ac4799a2e3fa8907b40d991a20e2ba9819faf86c
case ${1:-all} in
  fetchman|xr1|carry|all) group=${1:-all} ;;
  *) echo "Usage: bash get_weights.sh [fetchman|xr1|carry|all]" >&2; exit 2 ;;
esac
stage=$(mktemp -d .extract.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
while read -r hash file; do
  case "$group:$file" in
    all:*|fetchman:weights/fetchman/*|fetchman:weights/segmentation/*|xr1:weights/xr1/*|carry:weights/carry/*) ;;
    *) continue ;;
  esac
  if [[ -f "$file" ]]; then
    echo "$hash  $file" | sha256sum --check
    continue
  fi
  echo "Downloading $file"
  # Stream binary data directly to disk without terminal text conversion.
  python - "$repo" "$revision" "$file" "$stage/model" <<'PYTHON'
import shutil
import subprocess
import sys
import urllib.request

repo, revision, path, destination = sys.argv[1:]
token = subprocess.check_output(["gh", "auth", "token", "--hostname", "github.com"], text=True).strip()
request = urllib.request.Request(
    f"https://api.github.com/repos/{repo}/contents/{path}?ref={revision}",
    headers={"Accept": "application/vnd.github.raw+json", "Authorization": f"Bearer {token}"},
)
with urllib.request.urlopen(request, timeout=120) as response, open(destination, "wb") as output:
    shutil.copyfileobj(response, output)
PYTHON
  echo "$hash  $stage/model" | sha256sum --check --status
  mkdir -p "$(dirname "$file")"
  mv -n "$stage/model" "$file"
  echo "$hash  $file" | sha256sum --check
done < WEIGHTSUMS
