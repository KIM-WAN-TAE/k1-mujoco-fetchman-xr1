#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
repo=KIM-WAN-TAE/k1-fetchman-xr1
case ${1:-fetchman} in
  fetchman) prefix=fetchman-v1.tar.part-; sums=SHA256SUMS; target=data ;;
  xr1) prefix=xr1-v1.tar.part-; sums=XR1SUMS; target=xr1_data ;;
  *) echo 'Usage: bash download.sh [fetchman|xr1]' >&2; exit 2 ;;
esac
if [[ -e "$target" && "$target" != data ]]; then
  echo "$target already exists. Move it before extracting another copy." >&2
  exit 1
fi
mkdir -p downloads
while read -r hash file; do
  if ! echo "$hash  downloads/$file" | sha256sum --check --status 2>/dev/null; then
    gh release download v1.0.0 -R "$repo" --pattern "$file" --dir downloads --clobber
  fi
done < "$sums"
(cd downloads && sha256sum -c "../$sums")
stage=$(mktemp -d .extract.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
while read -r hash file; do
  cat "downloads/$file"
done < "$sums" | tar -xf - -C "$stage"
if [[ "$target" == data && -d data ]]; then
  if [[ -n $(find data -mindepth 1 -maxdepth 1 ! -name encoder -print -quit) ]]; then
    echo "Existing training data found in data/. Move it before extracting." >&2
    exit 1
  fi
  for f in data/encoder/*; do
    [[ -f "$f" ]] || continue
    cmp "$f" "$stage/$f"
  done
  cp -an "$stage/data/." data/
else
  mv -T "$stage/data" "$target"
fi
