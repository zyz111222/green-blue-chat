#!/usr/bin/env bash
# Verified: three-round green 128K/1K/90% cache gate, 2026-12-27.
set -euo pipefail

role=${1:?Usage: bench.sh p|d STAGE}
stage=${2:?Usage: bench.sh p|d STAGE}
source "$(dirname "$0")/common.sh" "$role"
check_host
require_image "$client_img"
check_fd "$service"
check_fd "$proxy"
for port in {7100..7107}; do
  check_health "$host:$port/health" || { echo "Unhealthy pod $host:$port" >&2; exit 1; }
done
(cd "$inputs" && sha256sum -c "$root/configs/$role/inputs.sha256")

if [[ "$stage" == warm128 ]]; then
  out="$root/local/${role}-warm128-$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$out"
  client=$(docker run -d --rm --pull=never --network host --ulimit nofile=65535:65535 --shm-size 12g \
    -e P_IP -e D_IP -v "$inputs:/bench:ro" -v "$root/scripts:/runner:ro" \
    -w /results --entrypoint /bin/bash "$client_img" -c 'exec sleep infinity')
  trap 'docker stop -t 3 "$client" >/dev/null 2>&1 || true' EXIT
  docker exec "$client" python3 -u /runner/warm_direct.py --role "$role" --rounds 2 | tee "$out/warm.log"
  echo "WARM_RESULT=$out"
  exit 0
fi

case "$role:$stage" in
  p:p128a|p:p128b|p:p128c)
    case "$stage" in
      p128a) dataset=b6_datasets/ep8_e128local.jsonl ;;
      p128b) dataset=b6_datasets/b99other128.jsonl ;;
      p128c) dataset=b6_datasets/k4more128.jsonl ;;
    esac
    input_len=${TARGET_INPUT_LEN:-131072}
    output_len=${TARGET_OUTPUT_LEN:-1024}
    concurrency=${P_BENCH_CONCURRENCY:-80}
    data_num=${P_BENCH_REQUESTS:-320}
    repeat_rate=${TARGET_CACHE_RATE:-0.9}
    endpoint=1998
    min_qps=${TARGET_P_QPS:-12}
    ;;
  d:d128a|d:d128b|d:d128c)
    case "$stage" in
      d128a) dataset=b6_datasets/ep8_e128local.jsonl ;;
      d128b) dataset=b6_datasets/b99other128.jsonl ;;
      d128c) dataset=b6_datasets/k4more128.jsonl ;;
    esac
    input_len=${TARGET_INPUT_LEN:-131072}
    output_len=${TARGET_OUTPUT_LEN:-1024}
    concurrency=${D_BENCH_CONCURRENCY:-512}
    data_num=${D_BENCH_REQUESTS:-1280}
    repeat_rate=${TARGET_CACHE_RATE:-0.9}
    endpoint=1999
    min_qps=${TARGET_D_QPS:-40}
    ;;
  *) echo "Unknown role/stage: $role $stage" >&2; exit 2 ;;
esac

dataset_path="$inputs/$dataset"
[[ -f "$dataset_path" ]] || { echo "Missing dataset: $dataset_path" >&2; exit 1; }
lines=$(wc -l < "$dataset_path")
(( lines >= data_num )) || { echo "Dataset has $lines rows, need $data_num: $dataset" >&2; exit 1; }

out=$(mktemp -d "$root/local/$stage.XXXXXXXX")
python3 "$root/scripts/snap.py" "$out/pre.json"
client=$(docker run -d --rm --pull=never --network host --ulimit nofile=65535:65535 --shm-size 16g \
  -e P_IP -e D_IP -e MODEL_NAME=dsv4_1 -e PROFILE -e MODEL_CONTAINER_PATH \
  -v "$out:/results" -v "$inputs:/bench:ro" -v "$root/scripts:/runner:ro" \
  -w /results --entrypoint /bin/bash "$client_img" -c 'exec sleep infinity')
trap 'docker stop -t 3 "$client" >/dev/null 2>&1 || true' EXIT
docker exec "$client" python3 -u /runner/run_case.py --name result --role "$role" --port "$endpoint" \
  --input-len "$input_len" --output-len "$output_len" --concurrency "$concurrency" --data-num "$data_num" \
  --repeat-rate "$repeat_rate" --dataset "/bench/$dataset" --perf-mode stable_stage \
  --input-tolerance "${INPUT_TOLERANCE:-2}" 2>&1 | tee "$out/summary.log"
python3 "$root/scripts/snap.py" "$out/post.json"
floor=$(python3 -c 'import os; print(float(os.environ.get("TARGET_CACHE_RATE","0.9"))-float(os.environ.get("CACHE_TOLERANCE","0.005")))')
python3 "$root/scripts/score.py" "$out" --role "$role" --expected-input "$input_len" \
  --expected-output "$output_len" --input-tolerance "${INPUT_TOLERANCE:-2}" \
  --min-qps "$min_qps" --min-cache "$floor"
printf 'BENCH_PASS role=%s stage=%s output=%s\n' "$role" "$stage" "$out"
