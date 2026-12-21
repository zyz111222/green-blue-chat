#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage=${2:?warm16 warm128 e16a e16b e16c e128a e128b e128c}
case "$role:$stage" in
  p:warm16|p:warm128) ;;
  d:e16a)   set -- 16384 112 0 ep8_e16full ;;
  d:e16b)   set -- 16384 112 0 b99clean16 ;;
  d:e16c)   set -- 16384 112 0 b99third16 ;;
  d:e128a)  set -- 131072 128 0.9 ep8_e128local ;;
  d:e128b)  set -- 131072 128 0.9 b99other128 ;;
  d:e128c)  set -- 131072 128 0.9 k4more128 ;;
  *) echo "Wrong role or case" >&2; exit 2 ;;
esac
check_host
require_image "$client_img"
check_fd "$service"
check_fd "$proxy"
for node in "$P_IP" "$D_IP"; do
  for port in {7100..7107}; do check_health "$node:$port/health"; done
done
(cd "$inputs" && sha256sum -c "$root/configs/$role/inputs.sha256")
out=$(mktemp -d "$root/local/$stage.XXXXXXXX")
echo "Results in $out"
if [[ $role == d ]]; then
  check_health 127.0.0.1:1999/healthcheck
  {
    docker inspect -f '{{.Image}}' "$service"
    docker exec "$service" printenv DG_MEGA_MOE_NUM_AI_CORES
    docker exec "$service" sha256sum /opt/dsv41/run_dp_template.sh
  } > "$out/profile.txt"
  count=$(($2 * 10))
  dataset=b6_datasets/$4.jsonl
  test "$(wc -l < "$inputs/$dataset")" = "$count"
fi
# Inputs stay read-only. Each invocation has a fresh writable working directory.
client=$(docker run -d --rm --pull=never --network host --ulimit nofile=65535:65535 \
  --shm-size "$shm" -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e P_IP -e D_IP \
  -v "$out:/results" -v "$inputs:/bench:ro" -v "$model:$model:ro" \
  -v "$root/scripts:/runner:ro" -w /results --entrypoint /bin/bash "$client_img" -c 'exec sleep infinity')
trap 'docker stop -t 3 "$client" >/dev/null' EXIT
check_fd "$client"
if [[ $role == p ]]; then
  since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  docker exec "$client" python3 -u /runner/warm.py "$stage" | tee "$out/warm.log"
  for i in {1..30}; do
    if docker logs --since "$since" "$service" 2>&1 | grep -F 'EPLB cycle committed' | tail -1; then exit 0; fi
    sleep 2
  done
  echo "No new EPLB commit observed, check P logs before scoring" >&2
  exit 1
fi
python3 scripts/snap.py "$out/pre.json"
docker exec "$client" python3 -u /runner/run_case.py --name result --role e2e --port 1999 \
  --input-len "$1" --output-len 1024 --concurrency "$2" --data-num "$count" \
  --repeat-rate "$3" --dataset "/bench/$dataset" --perf-mode stable_stage 2>&1 | tee "$out/summary.log"
sleep 2
python3 scripts/snap.py "$out/post.json"
grep -F "Completion: $count/$count " "$out/summary.log"
grep -F 'Stable stage calculation completed' "$out/result/run.log" | tail -1
python3 scripts/score.py "$out"
