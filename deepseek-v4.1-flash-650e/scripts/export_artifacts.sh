#!/usr/bin/env bash
# Export private Docker images for an approved fresh-host transfer.
set -euo pipefail
role=${1:?Usage: export_artifacts.sh p|d OUTPUT_DIR}
out=${2:?Usage: export_artifacts.sh p|d OUTPUT_DIR}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/configs/images.sh"
case "$role" in
  p) images=("$P_SERVICE" "$P_CLIENT") ;;
  d) images=("$D_SERVICE" "$D_CLIENT") ;;
  *) echo 'role must be p or d' >&2; exit 2 ;;
esac
mkdir -p "$out"
for image in "${images[@]}"; do
  test "$(docker image inspect -f '{{.Id}}' "$image")" = "$image" || { echo "Image is not present under exact ID: $image" >&2; exit 1; }
done
archive="$out/$role-images.tar"
docker save -o "$archive" "${images[@]}"
sha256sum "$archive" > "$archive.sha256"
printf 'EXPORTED_IMAGES=%s\n' "$archive"
echo 'The archive excludes weights, inputs and writable caches.'
