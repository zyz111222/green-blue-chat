#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
config_file=${CONFIG_FILE:-$root/local/cluster.env}
test -r "$config_file" || { echo "Missing $config_file. Run scripts/bootstrap_fresh_machine.sh first." >&2; exit 2; }
# shellcheck disable=SC1090
source "$config_file"
source "$root/configs/images.sh"
role=${1:?specify p or d}
case "$role" in
  p) img=${P_SERVICE:?P_SERVICE missing}; client_img=${P_CLIENT:?P_CLIENT missing}; host=${P_IP:?P_IP missing}; shm=12g ;;
  d) img=${D_SERVICE:?D_SERVICE missing}; client_img=${D_CLIENT:?D_CLIENT missing}; host=${D_IP:?D_IP missing}; shm=16g ;;
  *) echo 'expected p or d' >&2; exit 2 ;;
esac
test "${P_IP:?}" != "${D_IP:?}" || { echo 'P_IP and D_IP must differ' >&2; exit 2; }
PROFILE=${PROFILE:-green-128k1k}
MODEL_HOST_PATH=${MODEL_HOST_PATH:-/home/weights/DeepSeek-V4.1-Flash-1214}
MODEL_CONTAINER_PATH=${MODEL_CONTAINER_PATH:-/home/weights/DeepSeek-V4.1-Flash-1214}
INPUTS_ROOT=${INPUTS_ROOT:-$root/local/inputs-$role}
inputs=$INPUTS_ROOT
SERVICE_PREFIX=${SERVICE_PREFIX:-gbc-650e}
service=$SERVICE_PREFIX-$role
proxy=$service-proxy
export P_IP D_IP NIC P_NAME D_NAME PROFILE MODEL_CONTAINER_PATH
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

function require_image() {
  local expected=${1:?image id required} actual
  actual=$(docker image inspect -f '{{.Id}}' "$expected" 2>/dev/null || true)
  [[ "$actual" == "$expected" ]] || {
    echo "Missing exact local image. expected=$expected actual=${actual:-<absent>}" >&2
    exit 1
  }
}

function check_fd() {
  docker exec "$1" bash -c 'test "$(ulimit -n)" = 65535' || {
    echo "nofile is not 65535 in $1" >&2; exit 1;
  }
}

function check_host() {
  ip -o -4 addr show dev "${NIC:?}" | awk -v h="$host" 'split($4,a,"/") && a[1]==h {ok=1} END{exit !ok}' || {
    echo "Wrong interface or role. NIC=$NIC expected_ip=$host" >&2; exit 1;
  }
}

function check_health() {
  [[ "$(curl --max-time 2 -s -o /dev/null -w '%{http_code}' "http://$1")" == 200 ]]
}

function check_ports_free() {
  local ports=${1:-7100 7101 7102 7103 7104 7105 7106 7107 12321 1998 1999 26010 27010}
  local listening
  listening=$(ss -lnt 2>/dev/null || true)
  for port in $ports; do
    grep -Eq ":${port}[[:space:]]" <<<"$listening" && {
      echo "Port $port is already listening. Stop only the confirmed old experiment." >&2
      exit 3
    }
  done
}

function check_cards_idle() {
  local out cards running
  command -v npu-smi >/dev/null || { echo 'npu-smi is required' >&2; exit 1; }
  out=$(npu-smi info)
  echo "$out"
  cards=$(grep -c 'Ascend950\|98304' <<<"$out" || true)
  [[ "$cards" -ge 8 ]] || { echo "Expected at least 8 NPU cards, found $cards" >&2; exit 1; }
  running=$(grep -c -E 'No running processes|No running process' <<<"$out" || true)
  [[ "$running" -ge 8 ]] || { echo 'Target host has running NPU processes. Do not kill them automatically.' >&2; exit 1; }
}

function verify_model() {
  local model=${MODEL_HOST_PATH:?MODEL_HOST_PATH missing}
  test -d "$model" || { echo "Missing model directory $model" >&2; exit 1; }
  (cd "$model" && sha256sum -c "$root/configs/model.sha256")
  python3 - "$model" <<'PY'
from pathlib import Path
import json, sys
base=Path(sys.argv[1])
index=base/'model.safetensors.index.json'
if not index.is_file(): raise SystemExit('missing model.safetensors.index.json')
shards=set(json.loads(index.read_text())['weight_map'].values())
if len(shards) != 48 or not all((base/s).is_file() and (base/s).stat().st_size for s in shards):
    raise SystemExit('Expected 48 non-empty model shards')
print(f'MODEL_SHARDS_OK {len(shards)}')
PY
}
