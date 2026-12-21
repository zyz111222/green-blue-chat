#!/usr/bin/env bash
# Source node only. Copy just the allowlisted private files.
source "$(dirname "$0")/common.sh"
src=$(realpath "${AIS_SRC:?set AIS_SRC to the original ais directory}")
manifest="$root/configs/$role/inputs.sha256"
(cd "$src" && sha256sum -c "$manifest")
mkdir "$inputs"
mkdir "$inputs/b6_datasets"
while read -r hash file; do
  cp -- "$src/$file" "$inputs/$file"
done < "$manifest"
(cd "$inputs" && sha256sum -c "$manifest")
echo "Private inputs ready in $inputs"
