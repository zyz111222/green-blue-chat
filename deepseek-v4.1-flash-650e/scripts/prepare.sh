#!/usr/bin/env bash
# Verified: allowlisted input preparation, 2026-12-27.
set -euo pipefail
source "$(dirname "$0")/common.sh" "$1"
src=${AIS_SRC:?Set AIS_SRC to the approved AISBench input directory}
manifest="$root/configs/$role/inputs.sha256"
[[ -d "$src" ]] || { echo "AIS_SRC is not a directory: $src" >&2; exit 1; }
[[ ! -e "$inputs" || -z "$(find "$inputs" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
  echo "Refusing to overwrite non-empty input directory: $inputs" >&2; exit 3;
}
( cd "$src" && sha256sum -c "$manifest" )
mkdir -p "$inputs"
while read -r hash file; do
  [[ "$file" != /* && "$file" != *..* ]] || { echo "Unsafe manifest path: $file" >&2; exit 1; }
  mkdir -p "$inputs/$(dirname "$file")"
  cp -p -- "$src/$file" "$inputs/$file"
done < "$manifest"
( cd "$inputs" && sha256sum -c "$manifest" )
printf 'INPUTS_READY role=%s path=%s\n' "$role" "$inputs"
