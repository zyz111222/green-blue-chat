#!/usr/bin/env bash
# Import images exported by export_artifacts.sh and verify their exact IDs.
set -euo pipefail
role=${1:?Usage: import_artifacts.sh p|d INPUT_DIR}
dir=${2:?Usage: import_artifacts.sh p|d INPUT_DIR}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/configs/images.sh"
archive="$dir/$role-images.tar"
[[ -f "$archive" && -f "$archive.sha256" ]] || { echo "Missing $archive or checksum" >&2; exit 1; }
( cd "$dir" && sha256sum -c "$(basename "$archive").sha256" )
docker load -i "$archive"
case "$role" in
  p) images=("$P_SERVICE" "$P_CLIENT") ;;
  d) images=("$D_SERVICE" "$D_CLIENT") ;;
  *) echo 'role must be p or d' >&2; exit 2 ;;
esac
for image in "${images[@]}"; do
  test "$(docker image inspect -f '{{.Id}}' "$image")" = "$image" || { echo "Imported image ID mismatch: $image" >&2; exit 1; }
done
printf 'IMPORTED_IMAGES_OK role=%s\n' "$role"
