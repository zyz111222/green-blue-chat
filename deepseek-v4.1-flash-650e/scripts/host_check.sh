#!/usr/bin/env bash
# Verified: green-128k1k host prerequisites, 2026-12-27.
set -euo pipefail
source "$(dirname "$0")/common.sh" "$1"
role=$1
printf 'HOST_CHECK_START role=%s profile=%s\n' "$role" "$PROFILE"
[[ "$(uname -m)" == aarch64 ]] || { echo 'The service host must be aarch64.' >&2; exit 1; }
for command_name in docker python3 ip ss curl sha256sum npu-smi; do
  command -v "$command_name" >/dev/null || { echo "Missing command: $command_name" >&2; exit 1; }
done
docker info >/dev/null
docker version --format 'DOCKER_SERVER={{.Server.Version}}'
printf 'KERNEL=%s NOFILE=%s MEMLOCK=%s\n' "$(uname -r)" "$(ulimit -n)" "$(ulimit -l)"
check_host
require_image "$img"
require_image "$client_img"
verify_model
check_cards_idle
check_ports_free
for mount in /usr/local/Ascend/driver /usr/local/Ascend/firmware /usr/local/dcmi /usr/local/sbin/npu-smi /etc/ascend_install.info /etc/hccl_rootinfo.json; do
  [[ -e "$mount" ]] || { echo "Missing required host mount source: $mount" >&2; exit 1; }
done
printf 'MODEL_HOST_PATH=%s\nSERVICE_IMAGE=%s\nCLIENT_IMAGE=%s\n' "$MODEL_HOST_PATH" "$img" "$client_img"
printf 'HOST_CHECK_PASS role=%s\n' "$role"
