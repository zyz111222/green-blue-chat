#!/usr/bin/env bash
set -eo pipefail
p_ip=$P_IP
d1_ip=$D_IP
nic=$NIC
examples=/vllm-workspace/vllm-ascend/examples
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

case "$1" in
  p) local_ip=$p_ip;  master=$p_ip;  size=8; rank=0; export HCCL_BUFFSIZE=1024; unset HCCL_OP_EXPANSION_MODE ;;
  d) local_ip=$d1_ip; master=$d1_ip; size=8; rank=0; export HCCL_BUFFSIZE=1600; unset HCCL_OP_EXPANSION_MODE ;;
  *) echo "Usage: bash start.sh {p|d}" >&2; exit 2 ;;
esac

unset HCCL_INTRA_ROCE_ENABLE HCCL_ALGO ASCEND_GLOBAL_RESOURCE_CONFIG
unset aicpu_headers CPLUS_INCLUDE_PATH MC_ASCEND_GLOBAL_RESOURCE_CONFIG
source /usr/local/Ascend/cann/set_env.sh
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then source /usr/local/Ascend/nnal/atb/set_env.sh; fi

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=$local_ip HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic TP_SOCKET_IFNAME=$nic HCCL_SOCKET_IFNAME=$nic
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=3600
export VLLM_USE_FASTOKENS=1 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True OMP_PROC_BIND=false OMP_NUM_THREADS=10
export EP_JIT_CACHE_DIR=${EP_JIT_CACHE_DIR:-/tmp/deep_ep_jit}
export TILELANG_CACHE_DIR=${TILELANG_CACHE_DIR:-/tmp/tilelang_cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$HOME/.triton/cache}
if [[ $1 == p ]]; then
  export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm}
else
  export VLLM_CACHE_ROOT=$(mktemp -d /tmp/vllm-ep8.XXXXXXXX)
fi
mkdir -p "${DG_JIT_CACHE_DIR%%:*}" "${EP_JIT_CACHE_DIR%%:*}" "$TILELANG_CACHE_DIR" "$TRITON_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR" "$VLLM_CACHE_ROOT"
export PD_ROLE="$1"

exec python3 "$examples/external_online_dp/launch_online_dp.py" \
  --dp-size "$size" --dp-size-local 8 --dp-rank-start "$rank" \
  --dp-address "$master" --dp-rpc-port 12321 --vllm-start-port 7100
