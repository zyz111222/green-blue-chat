#!/usr/bin/env bash
set -eu
export ASCEND_RT_VISIBLE_DEVICES=$1
mkdir -p /tmp/dsv41
cd /tmp/dsv41

exec vllm serve /home/weights/DeepSeek-V4.1-Flash-1214 \
  --host "$VLLM_HOST_IP" --port "$2" --served-model-name dsv4_1 \
  --data-parallel-size "$3" --data-parallel-size-local 1 --data-parallel-rank "$4" \
  --data-parallel-address "$5" --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" --enable-expert-parallel --enable-eplb --eplb-config '{"window_size":64,"step_interval":128,"policy":"stair","num_redundant_experts":16,"communicator":"torch_gloo"}' \
  --max-model-len 1048576 --gpu-memory-utilization 0.95 --block-size 128 \
  --max-num-batched-tokens 8192 --max-num-seqs 32 \
  --quantization deepseek_v4_fp8 \
  --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41"}' \
  --kernel-config '{
    "moe_backend":"deep_gemm_mega_moe",
    "linear_backend":"deep_gemm",
    "sparse_indexer_topk_backend":"deep_select"
  }' \
  --engram-config '{"cpu_offload":false,"dp_shared_memory":false,"embedding_across_dp":true}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --renderer-num-workers 8 --trust-remote-code --limit-mm-per-prompt '{"video":0}' \
  --logprobs-mode processed_logprobs \
  --async-scheduling --enable-prefix-caching --swa-bounded-replay \
  --compilation-config '{"mode":0,"cudagraph_mode":"NONE"}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
  --additional-config '{
    "enable_cpu_binding":true,
    "multistream_engram_overlap":false,
    "multistream_overlap_shared_expert":false,
    "multistream_dsv4_dsa_overlap":true,
    "finegrained_tp_config":{"lmhead_tensor_parallel_size":1}
  }' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":26010}'
