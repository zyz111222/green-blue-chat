#!/usr/bin/env bash
# Verified: green-128k1k target profile, evidence 2026-12-18.
# DG_MEGA_MOE_NUM_AI_CORES is injected by serve.sh and must be 28 for this profile.
set -eu
export ASCEND_RT_VISIBLE_DEVICES=$1
mkdir -p /tmp/dsv41
cd /tmp/dsv41
model_path=${MODEL_CONTAINER_PATH:?MODEL_CONTAINER_PATH is required}

exec vllm serve "$model_path" \
  --host "$VLLM_HOST_IP" --port "$2" --served-model-name dsv4_1 \
  --data-parallel-size "$3" --data-parallel-size-local 1 --data-parallel-rank "$4" \
  --data-parallel-address "$5" --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" --enable-expert-parallel --enable-eplb \
  --eplb-config '{"window_size":64,"step_interval":256,"policy":"stair","num_redundant_experts":16,"communicator":"torch_gloo","log_balancedness":true,"log_balancedness_interval":64}' \
  --max-model-len "${D_MAX_MODEL_LEN:-163840}" --gpu-memory-utilization 0.92 --block-size 128 \
  --max-num-batched-tokens "${D_MAX_NUM_BATCHED_TOKENS:-768}" --max-num-seqs "${D_MAX_NUM_SEQS:-128}" \
  --quantization deepseek_v4_fp8 \
  --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41"}' \
  --kernel-config '{"moe_backend":"deep_gemm_mega_moe","linear_backend":"deep_gemm","sparse_indexer_topk_backend":"deep_select"}' \
  --no-swa-bounded-replay --engram-config '{"cpu_offload":false,"dp_shared_memory":false,"embedding_across_dp":true}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --renderer-num-workers 4 --trust-remote-code --limit-mm-per-prompt '{"video":0}' \
  --logprobs-mode processed_logprobs --async-scheduling --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12,24,48,96,144,192,240,288,336,384,480,576,672,768],"max_cudagraph_capture_size":768}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false,"rejection_sample_method":"standard"}' \
  --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"multistream_dsv4_dsa_overlap":true,"multistream_engram_overlap":false,"combine_quant_mode":4,"finegrained_tp_config":{"lmhead_tensor_parallel_size":1},"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":27010}'
