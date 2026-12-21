#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
check_host
require_image "$img"
(cd "$model" && sha256sum -c "$root/configs/model.sha256")
python3 - "$model" <<'PY'
from pathlib import Path
import sys, json
base=Path(sys.argv[1])
shards=set(json.loads((base/'model.safetensors.index.json').read_text())['weight_map'].values())
if len(shards)!=48 or not all((base/s).is_file() and (base/s).stat().st_size for s in shards):
    raise SystemExit("Expected 48 non-empty model shards")
PY
for mount in /usr/local/Ascend/{driver,firmware} /usr/local/dcmi /usr/local/sbin/npu-smi /etc/{ascend_install.info,hccl_rootinfo.json}; do
  test -e "$mount" || { echo "Missing host mount $mount" >&2; exit 1; }
done
idle=$(npu-smi info)
echo "$idle"
awk '/98304/{n++;if($(NF-3)>5500)b++}END{exit(n!=8||b>0)}' <<< "$idle"
test "$(grep -c 'No running processes' <<< "$idle")" = 8
ports=$(ss -lnt)
if grep -E ':(710[0-7]|12321|1998|1999|26010|27010) ' <<< "$ports"; then exit 3; fi
config=$root/configs/$role
case "$role:${2:-auto}" in
  p:auto|d:auto) cores=20 ;;
  d:fixed20|d:fixed28)
    cores=${2#fixed}
    config=$(mktemp -d "$root/local/$2.XXXXXXXX")
    sed 's/--max-model-len 1048576/--max-model-len 1048576 --kv-cache-memory-bytes 8589934592/' \
      configs/d/run_dp_template.sh > "$config/run_dp_template.sh"
    echo "172a0f5a4db27a8b8723fdcb226fff96eeeb38ce9ab9c0dd72efafd57f6593d3  $config/run_dp_template.sh" | sha256sum -c - ;;
  *) echo 'expected p, d, d fixed20 or d fixed28' >&2; exit 2 ;;
esac
extra=()
if [[ "$role" == d ]]; then
  dg=${D_GEMM_DIR:-$root/local/dg}
  mkdir -p "$dg"
  extra=(-e DG_MEGA_MOE_NUM_AI_CORES="$cores" -v "$dg:/tmp/deep_gemm_jit")
fi
docker run -d --pull=never --init --name "$service" --privileged --network host --shm-size 512g \
  --add-host "${P_NAME:-node-p}:$P_IP" --add-host "${D_NAME:-node-d}:$D_IP" -e P_IP -e D_IP -e NIC \
  --ulimit nofile=65535:65535 --ulimit memlock=-1:-1 "${extra[@]}" \
  -v "${TRITON_VOLUME:-gbc-650e-$role-triton}:/root/.triton/cache" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v "$model:$model:ro" -v "$config:/opt/dsv41:ro" -w /opt/dsv41 \
  -v "$root/scripts/entry.sh:/opt/entry.sh:ro" "$img" bash /opt/entry.sh "$role"
check_fd "$service"
while [[ "$(docker inspect -f '{{.State.Running}}' "$service")" == true ]]; do
  ok=0
  for port in {7100..7107}; do
    if check_health "$host:$port/health"; then ((ok+=1)); fi
  done
  echo "$(date -Iseconds) $role $ok/8"
  if [[ $ok == 8 ]]; then exit 0; fi
  sleep 5
done
docker logs --tail 40 "$service"
exit 1
