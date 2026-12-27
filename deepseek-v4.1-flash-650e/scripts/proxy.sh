#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" "$1"
check_host
require_image "$img"
check_fd "$service"
workers=${PROXY_WORKERS:-8}
for port in {7100..7107}; do
  check_health "$host:$port/health"
done
if [[ "$role" == p ]]; then
  endpoint=1998/health
  pods=""
  for port in {7100..7107}; do pods+="http://$P_IP:$port,"; done
  docker run -d --pull=never --network host --name "$proxy" --ulimit nofile=65535:65535 \
    -v "$root/scripts/multi_proxy.py:/opt/pp/multi_proxy.py:ro" -w /opt/pp -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e PROXY_BACKENDS="${pods%,}" -e PROXY_STATE_FILE=/dev/shm/proxy_state_1998.bin "$img" \
    uvicorn multi_proxy:app --host 127.0.0.1 --port 1998 --workers "$workers" --log-level warning --backlog 4096
else
  endpoint=1999/healthcheck
  docker run -d --pull=never --network host --name "$proxy" --ulimit nofile=65535:65535 "$img" \
    python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 127.0.0.1 --port 1999 --workers "$workers" \
    --prefiller-hosts $(printf "$P_IP %.0s" {1..8}) --prefiller-ports {7100..7107} \
    --decoder-hosts $(printf "$D_IP %.0s" {1..8}) --decoder-ports {7100..7107}
fi
check_fd "$proxy"
for i in {1..60}; do
  if check_health "127.0.0.1:$endpoint"; then echo "$endpoint HTTP 200"; exit 0; fi
  sleep 1
done
docker logs --tail 24 "$proxy"
exit 1
