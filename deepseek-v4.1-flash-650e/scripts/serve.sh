#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh" "$1"
profile=${2:-${PROFILE:-green-128k1k}}
[[ "$profile" == green-128k1k ]] || { echo 'Only the explicit green-128k1k profile is executable here.' >&2; exit 2; }
[[ "$D_MOE_CORES" == 28 ]] || { echo "D_MOE_CORES must be 28 for green-128k1k, got ${D_MOE_CORES:-unset}" >&2; exit 2; }
check_host
require_image "$img"
verify_model
for mount in /usr/local/Ascend/{driver,firmware} /usr/local/dcmi /usr/local/sbin/npu-smi /etc/{ascend_install.info,hccl_rootinfo.json}; do
  test -e "$mount" || { echo "Missing host mount $mount" >&2; exit 1; }
done
check_cards_idle
check_ports_free
if docker inspect "$service" >/dev/null 2>&1; then
  echo "Container $service already exists. Inspect it manually; this script never removes containers." >&2
  exit 3
fi
config=$root/configs/$role
extra=(
  -e "D_MOE_CORES=$D_MOE_CORES"
  -e "DG_MEGA_MOE_NUM_AI_CORES=$D_MOE_CORES"
  -e "P_MAX_MODEL_LEN=${P_MAX_MODEL_LEN:-163840}"
  -e "D_MAX_MODEL_LEN=${D_MAX_MODEL_LEN:-163840}"
  -e "P_MAX_NUM_BATCHED_TOKENS=${P_MAX_NUM_BATCHED_TOKENS:-8192}"
  -e "P_MAX_NUM_SEQS=${P_MAX_NUM_SEQS:-24}"
  -e "D_MAX_NUM_BATCHED_TOKENS=${D_MAX_NUM_BATCHED_TOKENS:-768}"
  -e "D_MAX_NUM_SEQS=${D_MAX_NUM_SEQS:-128}"
  -v "${TRITON_VOLUME:-$root/local/triton-$role}:/root/.triton/cache"
)
if [[ "$role" == d ]]; then
  dgemm=${D_GEMM_DIR:-$root/local/dgemm}
  mkdir -p "$dgemm"
  extra+=( -v "$dgemm:/tmp/deep_gemm_jit" )
fi
for name in DEPS_CATLASS_230 FI_SRC ASCEND8_SRC TLA_DSL CATLASS_CPPGEN THREE_OP_ENABLE THREE_OP_COMMIT; do
  [[ -n "${!name:-}" ]] && extra+=( -e "$name=${!name}" )
done
for src in DEPS_CATLASS_230 FI_SRC ASCEND8_SRC TLA_DSL CATLASS_CPPGEN; do
  path=${!src:-}
  [[ -z "$path" ]] || { test -d "$path" || { echo "$src does not exist: $path" >&2; exit 1; }; extra+=( -v "$path:$path:ro" ); }
done
docker run -d --pull=never --init --name "$service" --privileged --network host --shm-size 512g \
  --add-host "${P_NAME:-node-p}:$P_IP" --add-host "${D_NAME:-node-d}:$D_IP" \
  -e P_IP -e D_IP -e NIC -e P_NAME -e D_NAME -e PROFILE -e MODEL_CONTAINER_PATH \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}" -e P_HCCL_BUFFSIZE="${P_HCCL_BUFFSIZE:-1024}" \
  -e D_HCCL_BUFFSIZE="${D_HCCL_BUFFSIZE:-1600}" "${extra[@]}" \
  --ulimit nofile=65535:65535 --ulimit memlock=-1:-1 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v "$MODEL_HOST_PATH:$MODEL_CONTAINER_PATH:ro" \
  -v "$config:/opt/dsv41:ro" -w /opt/dsv41 \
  -v "$root/scripts/entry.sh:/opt/entry.sh:ro" "$img" bash /opt/entry.sh "$role"
check_fd "$service"
for attempt in {1..120}; do
  [[ "$(docker inspect -f '{{.State.Running}}' "$service")" == true ]] || break
  ok=0
  for port in {7100..7107}; do check_health "$host:$port/health" && ((ok+=1)); done
  echo "$(date -Iseconds) $role $ok/8 profile=$profile cores=$D_MOE_CORES"
  [[ "$ok" == 8 ]] && exit 0
  sleep 5
done
docker logs --tail 80 "$service" >&2
exit 1
