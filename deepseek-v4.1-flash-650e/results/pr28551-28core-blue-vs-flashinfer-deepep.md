# 28 核 Ascend 950DT：PR #28551（FlashInfer 3-op + MegaMHC + DeepEP MegaMoE）vs 蓝区基线实测配置与数据对照

> 日期：2026-12-29｜性质：蓝区单机 8 卡（DP8/EP8）同口径对照与 Level-1 Profiling 拆解，供绿区同机配置/性能逐项核对差异。
> **证据边界**：本页纯 D 与纯 P 数据均采用 `enable_force_eplb=true`（纯 P `peak_to_mean=1.1`、纯 D 合成采信长度 `3.51`）独立单机脚本压测，用于算子与整网瓶颈定位，**不替代** `green-128k1k-gate.md` 的三轮 AISBench 真实门禁验收。

---

## 一、软件栈与关键提交（复现基线）

| 组件 | 蓝区对照栈（Blue） | 开源算子栈（Candidate: FlashInfer + DeepEP） |
|---|---|---|
| 基础镜像 | `dsv4.1-650e-p2-w4a4-aot-a5-openeuler-50891361642-1-arm64-temp-20261222` | 同基础镜像（保留镜像内 `/opt/deep_gemm_prebuilt`、`_cann_ops_custom`、`vllm_ascend_C`） |
| CANN | `9.3.0.P253` | `9.3.0.P253` |
| `vllm` | 镜像内置 `0.35.0` | `0.36.0`（纯 Python）+ `meteorjson 3.13.0` |
| `vllm-ascend` | 镜像内置 | PR #28551 分支 `codex/dsv41-28core-flashinfer-3op-mhc-moe` @ `4cde833`（含 `_zero_tail_rows`、`SymmBuffer(..., base=)`、W4A8 单份 URMA/MTE 权重布局） |
| `flashinfer-ascend` | 未使用（走镜像内置 Attention/MHC） | 合并 MR !244（`fbb7fe2`）+ MR !239（`236ec51`），`FLASHINFER_AOT_ALL=0` + `ascend-catlass==2.3.0` |
| `DeepEP` MegaMoE | 镜像内置 `deep_gemm_pod`（`DG_POD_EP8_MESH=1`） | 基于上游 PR #89（`1ffc38c`）的 `Ascend/DeepEP` PR #97（`feat/megamoe-base-and-ll-weights` @ `2a0ea12`，新增 `SymmBuffer(..., base=)`、`layout="a4w4_ll"|"a8w4_ll"|"ll"` 预转、`_shared_workspace` 双向同步与双 URMA 保护） |
| 硬件规格 | 8 × Ascend 950DT（`Aicore Count: 28`，标称 `1650 MHz`） | 同规格 8 × Ascend 950DT（`Aicore Count: 28`，标称 `1650 MHz`） |
| 容器 FD 上限 | `--ulimit nofile=65535:65535`（容器内实测 `65535`） | `--ulimit nofile=65535:65535`（容器内实测 `65535`） |
| 模型权重 | 本地 `DeepSeek-V4.1-Flash-1214`（`<MODEL_PATH>`，禁止走 `/mnt` 网络盘；首轮 `cg=128` 亦测过 `1017`） | 同权重 `<MODEL_PATH>` |

---

## 二、完整脱敏启动配置（供绿区逐行 Diff）

### 2.1 公共环境变量
```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
unset HCCL_OP_EXPANSION_MODE HCCL_INTRA_ROCE_ENABLE HCCL_ALGO ASCEND_GLOBAL_RESOURCE_CONFIG
unset aicpu_headers CPLUS_INCLUDE_PATH MC_ASCEND_GLOBAL_RESOURCE_CONFIG
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export VLLM_HOST_IP="<HOST_IP>" HCCL_IF_IP="<HOST_IP>"
export GLOO_SOCKET_IFNAME="<NIC>" TP_SOCKET_IFNAME="<NIC>" HCCL_SOCKET_IFNAME="<NIC>"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_BUFFSIZE=1600          # Pure D=1600; Pure P=200
export HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=3600
export VLLM_USE_FASTOKENS=1 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false OMP_NUM_THREADS=10
export DG_JIT_CACHE_DIR="/work/cache/dg_jit:/opt/deep_gemm_prebuilt"
```

### 2.2 Pure D（W4A4，28 核，FULL ACLGraph）启动命令
- **Candidate（FlashInfer + DeepEP）额外环境变量**：
  ```bash
  export LD_LIBRARY_PATH="<SHMEM_INSTALL_LIB>:${LD_LIBRARY_PATH:-}"
  export DEEPEP_SHMEM_ENDPOINT="tcp://<HOST_D>:29610"
  export CATLASS_DSL_CACHE_DIR="/work/cache_shared/catlass_dsl"
  export FLASHINFER_NPU_CACHE_DIR="/work/cache_shared/flashinfer"
  ```
- **Blue-Zone 对照额外环境变量**：
  ```bash
  export DG_MEGA_MOE_NUM_AI_CORES=28
  export DG_POD_EP8_MESH=1
  ```
- **两组完全一致的 `vllm serve` 参数（DP8 / EP8 / TP1）**：
  ```bash
  vllm serve "<MODEL_PATH>" \
    --host "$VLLM_HOST_IP" --port "$PORT" --served-model-name dsv4_1 \
    --data-parallel-size 8 --data-parallel-size-local 1 --data-parallel-rank "$RANK" \
    --data-parallel-address "<HOST_D>" --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 1 --enable-expert-parallel \
    --max-model-len 163840 --gpu-memory-utilization 0.92 --block-size 128 \
    --max-num-batched-tokens 768 --max-num-seqs 128 \
    --quantization deepseek_v4_fp8 \
    --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41"}' \
    --kernel-config '{"moe_backend":"deep_gemm_mega_moe_opt","linear_backend":"deep_gemm","sparse_indexer_topk_backend":"deep_select"}' \
    --no-swa-bounded-replay --engram-config '{"cpu_offload":false,"dp_shared_memory":false,"embedding_across_dp":true}' \
    --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
    --renderer-num-workers 4 --trust-remote-code --limit-mm-per-prompt '{"video":0}' \
    --logprobs-mode processed_logprobs --async-scheduling --enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12,24,48,96,144,192,240,288,336,384,480,576,672,768],"max_cudagraph_capture_size":768}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false,"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51}' \
    --additional-config '{"enable_cpu_binding":true,"enable_force_eplb":true,"multistream_overlap_shared_expert":false,"multistream_dsv4_dsa_overlap":true,"multistream_engram_overlap":false,"combine_quant_mode":4,"finegrained_tp_config":{"lmhead_tensor_parallel_size":1}}'
  ```
  *(注：Candidate 的 Level-1 Profiling 轮次额外固定了 `--kv-cache-memory-bytes 8432640000` 并开启 `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/work/prof_traces","torch_profiler_with_stack":false,"max_iterations":14}'`。)*

### 2.3 Pure P（W4A8，28 核，`chunk=8192`）启动命令
```bash
vllm serve "<MODEL_PATH>" \
  --host "$VLLM_HOST_IP" --port "$PORT" --served-model-name dsv4_1 \
  --data-parallel-size 8 --data-parallel-size-local 1 --data-parallel-rank "$RANK" \
  --data-parallel-address "<HOST_P>" --data-parallel-rpc-port 12321 \
  --tensor-parallel-size 1 --enable-expert-parallel \
  --max-model-len 163840 --gpu-memory-utilization 0.94 --kv-cache-memory-bytes 1342177280 --block-size 128 \
  --max-num-batched-tokens 8192 --max-num-seqs 24 \
  --language-model-only --quantization deepseek_v4_fp8 \
  --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41"}' \
  --kernel-config '{"moe_backend":"deep_gemm_mega_moe","linear_backend":"deep_gemm","sparse_indexer_topk_backend":"deep_select"}' \
  --engram-config '{"cpu_offload":false,"dp_shared_memory":false,"embedding_across_dp":true}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --renderer-num-workers 8 --trust-remote-code --limit-mm-per-prompt '{"video":0}' \
  --logprobs-mode processed_logprobs --async-scheduling --enable-prefix-caching --swa-bounded-replay --enforce-eager \
  --compilation-config '{"mode":0,"cudagraph_mode":"NONE"}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true,"rejection_sample_method":"standard"}' \
  --additional-config '{"enable_cpu_binding":true,"enable_force_eplb":true,"force_eplb_peak_to_mean":1.1,"multistream_engram_overlap":false,"multistream_overlap_shared_expert":false,"multistream_dsv4_dsa_overlap":true,"finegrained_tp_config":{"lmhead_tensor_parallel_size":1}}'
```

---

## 三、整网实测数据汇总

### 3.1 Pure D（128K/1K，100% 前缀复用，W4A4，28 核，`accept=3.51`，`enable_force_eplb=true`）

#### (A) 对齐绿区 `cg=92 (552)` + `kv_consumer` + `recompute_scheduler_enable=true` + `1214` 权重（2026-12-29 最终同口径对照）
- **配置要点**：双方完全一致开启 `--kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":27010}'`、`"scheduler_config":{"recompute_scheduler_enable":true}`、`--max-num-seqs 92`、`cudagraph_capture_sizes=[6,12,24,48,96,144,192,240,288,336,384,480,552]`、`max_cudagraph_capture_size=552`、`DeepSeek-V4.1-Flash-1214`，KV 容量对齐（Blue `7.92 GiB` vs Candidate `7.85 GiB`）。Blue 端因 `util=0.93` + `mbt=1024/768` 预热在 `FlashMLA.prefill` 触发 `AICore trap (507015)`，已将 Blue 端对齐至 `util=0.92`、`--max-num-batched-tokens 552`（不影响纯 D 解码批量上限 `92×6=552`）。
- **压测口径**：`input_len=131073`、`prefix_len=131072`（`cache_hit_rate=0.999985`）、`output_len=1024`（`--ignore-eos`）、`N=4×C`、全 8 组均 **`failed=0`、`preemptions=0`、`accept=3.50`**、0 次运行期 JIT 编译。

| 并发 `C` (`N=4C`) | 蓝区 `cg=92`（Blue）<br>full / **AISBench stable** / TPOT mean (P50) | 开源栈 `cg=92`（Candidate）<br>full / **AISBench stable** / TPOT mean (P50) | Candidate 相对 Blue 收益<br>full / **stable** / TPOT | Blue 实测 `fmin` / `Tmax` | Candidate 实测 `fmin` / `Tmax` |
|---:|---|---|---|---|---|
| **512** (2048) | `24.73` / **`36.65`** / `18.87 ms` (`18.94`) | **`26.58`** / **`38.71`** / **`17.73 ms`** (`17.79`) | **`+7.52%`** / **`+5.60%`** / **`-6.04%`** | `625–1175 MHz` / `75°C` | `750–1250 MHz` / `72°C` |
| **640** (2560) | `25.91` / **`37.59`** / `22.91 ms` (`22.93`) | **`28.31`** / **`41.17`** / **`20.78 ms`** (`20.86`) | **`+9.25%`** / **`+9.51%`** / **`-9.30%`** | `650–975 MHz` / `75°C` | `750–1200 MHz` / `71°C` |
| **688** (2752) | `25.02` / **`36.44`** / `25.54 ms` (`25.63`) | **`26.85`** / **`38.91`** / **`23.67 ms`** (`23.78`) | **`+7.32%`** / **`+6.78%`** / **`-7.32%`** | `500–1150 MHz` / `78°C` | `700–1300 MHz` / `73°C` |
| **700** (2800) | `25.13` / **`36.76`** / `25.85 ms` (`25.95`) | **`26.80`** / **`39.10`** / **`24.09 ms`** (`24.19`) | **`+6.62%`** / **`+6.36%`** / **`-6.81%`** | `550–1025 MHz` / `79°C` | `650–1325 MHz` / `75°C` |

- **收益拆解（区分算子收益与温差降频）**：
  1. 两台蓝区测试机持续满载均撞上 `780–788 W` 功耗墙并发生 8 卡联合降频（蓝区机较开源栈机温度高 `3–4°C`，`fmin` 掉得更深约 `100–200 MHz`）。
  2. 结合同口径 `cg=128` 温态对测（`+3.6% ~ +5.8%`）与满频 `1650 MHz` 单步 Profiling Amdahl 核算（`MegaMoE 36.9% × 1.092× → +3.4%` + `Attn/MegaMHC → ~+1.1%` = `+4.5%`），上述 `+6.4% ~ +9.5%` 实测领先由 **已证实纯算子软件收益 `~+4.0% ~ +5.8%`** 与 **机台温差/降频差异 `~+2% ~ +3.5%`** 共同组成。
  3. 开源栈 `C=640`（每卡 80 并发，精确命中 `480` 图）在 786W 降频下仍取得 **`41.17` AISBench 稳态 QPS / `20.78 ms` TPOT**；`C=688/700`（命中 `552` 图，单步计算量 `+15%`）在 786W 功耗墙下因降频加剧反降至 `38.91–39.10` 稳态 QPS / `23.67–24.09 ms` TPOT。

#### (B) 早期 `cg=128 (768)` + `kv_consumer` + `recompute_scheduler_enable=true`（`1017` 权重，供对照）
| 并发 `C` (`N=4C`) | Blue `v2` (`full` / `stable` / `TPOT P50`) | Candidate `v6` (`full` / `stable` / `TPOT P50`) | 相对收益 |
|---:|---|---|---|
| **512** (2048) | `24.47` / `36.19` / `18.92 ms` | `25.88` / — / `18.06 ms` | `+5.8% full` / `-4.5% TPOT` |
| **640** (2560) | `26.58` / `38.57` / `22.37 ms` | `27.68` / — / `21.15 ms` | `+4.1% full` / `-5.5% TPOT` |
| **700** (2800) | `25.77` / `37.67` / `25.30 ms` | `26.89` / `38.98` / `24.18 ms` | `+4.4% full` / `+3.5% stable` / `-4.4% TPOT` |
| **768** (3072) | `27.50` / `39.78` / `25.98 ms` | `28.48` / — / `25.01 ms` | `+3.6% full` / `-3.7% TPOT` |

### 3.2 Pure P（128K 输入，精确 `90.04%` 前缀复用，W4A8，`chunk=8192`，`force_eplb_peak_to_mean=1.1`，`output=1`，主指标为 `full_qps`）
按评审建议去掉错误的 `1.25 GiB` KV 上限、对齐 `HCCL_BUFFSIZE=1024` 与 `DeepSeek-V4.1-Flash-1214` 权重后的三路同口径对照（全组 **`failed=0`、`preemptions=0`、`cache_hit=0.9004`、`--seed-offset` 避免跨轮缓存污染**）：

| 栈 | 并发 `C` (`N`) | KV 容量 / Token 数 | **全程 QPS (`full_qps`)** | TTFT P50 (ms) | 相对蓝区同档变化 |
|---|---:|---|---:|---:|---|
| Blue `50891361642`（原版 Attn + DeepGEMM MoE） | `C=64` (256) | 默认 (`util=0.878`) | `10.89` | `5,221` | 基线 (`C=64`) |
| Blue `50891361642`（原版 Attn + DeepGEMM MoE） | `C=80` (320) | 默认 (`util=0.878`) | `11.56` | `6,749` | 基线 (`C=80, 4×C`) |
| Blue `50891361642`（原版 Attn + DeepGEMM MoE） | `C=80` (640) | 默认 (`util=0.878`) | **`11.75`** | `6,705` | 距绿区 `12.05` 仅 `-2.4%` |
| **Candidate: DeepEP #89 W4A8 + 原版 Attn (`THREE_OP=0`)** | `C=64` (256) | `1.75 GiB` / `245,911` | **`11.34`** | `5,431` | **`+4.1%`**（反超蓝区 `10.89`） |
| **Candidate: DeepEP #89 W4A8 + 原版 Attn (`THREE_OP=0`)** | `C=80` (320) | `1.75 GiB` / `245,911` | **`11.50`** | `7,035` | **`-0.5%`**（与蓝区 `11.56` 基本持平） |
| **Candidate: 全开源栈（FlashInfer 3-op ON + MegaMHC + DeepEP #89）** | `C=80` (640) | `2.94 GiB` / `413,860` | **`10.49`** | `7,522` | **`-10.8%`**（较旧 `1.25 GiB` 限容 `6.78` 大涨 `+54.7%`；剩余 `-10.8%` 全部来自 FlashInfer Prefill 3-op `SWA mqsfm +81%` / `mla_epilogue_950 +24%`） |

*(注：开源栈 Pure P 若去掉 `--enforce-eager`，`compile_or_warm_up_model()` 会以 `8192` token 触发 DSpark Draft 层 DeepEP MTE `plan_quantized` 分配 `8.77 GiB` workspace 导致 OOM；需在 `deepep_mega_moe.py` 将 Draft `max_tokens` 限制在 `max_num_seqs × (num_spec_tokens + 1)`。)*

---

## 四、Pure D 单步 Level-1 Profiling 逐算子拆解（Candidate，`C=512 / B=64 / T=384`）

在未降频稳态窗口采集 14 步（10,332 条核函数记录），排除 profiler flush 步后的 7 个干净步（Step 0/2/4/6/8/10/12）：
- **单步设备总跨度 `span = 46.91–47.54 ms`**（均值 **`47.20 ms`**，折算满频 `TPOT = 13.49 ms` / 8 卡 `37.1 QPS`）
- **NPU 有效忙碌 `busy = 45.10–46.08 ms`（占比 `96.2%`）**；步内所有空洞总和 **`gap_sum = 1.46–1.86 ms`**（最大单空洞仅 `0.36 ms`）

| 类别 | 实际运行内核 | 次数/步 | 耗时/步 (ms) | 占比 | 单次均值 (µs) |
|---|---|---:|---:|---:|---:|
| **MegaMoE (DeepEP A4W4 LL)** | `mega_moe_panel_kernel` | 43 (40+3) | **`17.41`** | 36.9% | `404.8` |
| **MLA Epilogue (FlashInfer)** | `mla_epilogue_950` (`kernel`) | 43 | **`4.83`** | 10.2% | `112.3` |
| **MLA SparseAttn (FlashInfer)** | Target `sparse_flash_mla_csa_batched` (40) + Draft `swa_fused` (3) | 43 | **`4.46`** | 9.5% | `107.3` / `54.4` |
| **MLA Prolog (FlashInfer)** | `_mla_prolog_950_dt_phased` | 43 | **`3.78`** | 8.0% | `88.0` |
| **Indexer (`deep_select`)** | `_quantize_mxfp4_indexer` (`1.70`) + `paged_mqa_logits` (`1.48`) + `sparse_mqa` (`0.54`) + `topk` (`0.31`) + 辅助 | 8 层 | **`4.52`** | 9.6% | — |
| **LM Head (`TP=1`)** | `deep_gemm::bf16_gemm_impl`（Target `1.48` + Draft `1.14`） | 2 | **`2.62`** | 5.6% | `1483` / `1137` |
| **MegaMHC (FlashInfer)** | `deep_gemm::mega_mhc_kernel` | 82 | **`2.38`** | 5.0% | `29.0` |
| **HCCL（Engram 跨 DP）** | `hcom_allGather` + `hcom_alltoall` + `HcclLaunch` | 6 | **`1.66`** | 3.5% | — |
| **MegaGate** | `deep_gemm::mega_gate_impl` | 43 | **`0.74`** | 1.6% | `17.3` |
| **`_zero_tail_rows`** | Triton 动态尾部清零 | 43 | **`0.09`** | 0.2% | `2.0` |
| **其它小算子 + 步内空洞** | `ZerosLike 0.59`, `QuantMatmul 0.57`, `Cast 0.37`, `Engram 0.29`, 空洞 `1.67` | — | **`4.71`** | 10.0% | — |

---

## 五、28 核单算子实测对照（2026-12-27，Blue vs Candidate）

### 5.1 Attention 3-op（µs，越低越好）
| Case | Blue 总计 (op1 / op2 / op3) | Candidate 总计 (op1 / op2 / op3) | 变化 |
|---|---:|---:|---:|
| `Decode_MTP5_SWA_L128K_B64_Q6` (`T=384`) | `240.1` (`74.0 / 58.6 / 107.5`) | **`221.9`** (`88.7 / 33.1 / 103.0`) | **`-7.6%`** |
| `Decode_MTP5_C1_L128K_B64_Q6` (`T=384`) | `305.2` (`73.8 / 122.9 / 106.7`) | **`302.1`** (`88.8 / 109.1 / 103.2`) | **`-1.0%`** |
| `Decode_MTP5_C1_L128K_B96_Q6` (`T=576`) | `435.5` (`97.9 / 173.9 / 159.5`) | `444.2` (`116.2 / 156.9 / 162.9`) | `+2.0%` |
| `Decode_MTP5_SWA_L128K_B128_Q6` (`T=768`) | `424.3` (`123.4 / 99.0 / 203.1`) | **`403.8`** (`141.3 / 56.1 / 198.8`) | **`-4.8%`** |
| `Decode_MTP5_C1_L128K_B128_Q6` (`T=768`) | `555.4` (`123.6 / 225.1 / 203.4`) | **`554.4`** (`141.4 / 206.2 / 199.0`) | **`-0.2%`** |
| `Prefill_SWA_L128K_B1_Q8192` | `3974.2` (`1359.6 / 976.5 / 2235.4`) | `5060.0` (`1396.0 / 1770.0 / 2786.9`) | **`+27.3%`（纯 P 主要差距）** |
| `Prefill_C1_L128K_B1_Q8192` | `5403.4` (`1494.3 / 3158.2 / 2378.6`) | `5755.8` (`1671.4 / 2811.6 / 2936.4`) | `+6.5%` |
| `Prefill_C2_L128K_B1_Q8192` | `5676.3` (`1683.5 / 2981.2 / 2371.9`) | `5799.9` (`1615.5 / 2893.8 / 2941.6`) | `+2.2%` |

### 5.2 MegaMHC 与 MegaMoE（µs，越低越好）
| 算子 / 形状 | Blue | Candidate (FlashInfer / DeepEP) | 变化 |
|---|---:|---:|---:|
| `MegaMHC T=384` (fp8 / fp4) | `31.52 / 33.88` | **`28.27 / 31.62`** | **`-10.3% / -6.7%`** |
| `MegaMHC T=768` (fp8 / fp4) | `51.84 / 54.84` | **`47.78 / 54.42`** | **`-7.8% / -0.8%`** |
| `MegaMHC T=8192` (fp8 / fp4) | `369.43 / 414.58` | `392.09 / 438.04` | `+6.1% / +5.7%` |
| `MegaMoE A4 Decode T=192` | `419.8` | **`369.4`** | **`-12.0%`** |
| `MegaMoE A4 Decode T=384` | `494.0` | **`452.2`** | **`-8.5%`** |
| `MegaMoE A4 Decode T=576` | `536.1` | `539.6` | `+0.7%` |
| `MegaMoE A4 Decode T=768` | `567.5` | **`527.0`** | **`-7.1%`** |
| `MegaMoE A8 Prefill T=8192` (PR #66) | `5560.7` | `5908.5` | `+6.3%`（PR #89 单算子待补测） |

---

## 六、供绿区机器重点核对的 5 项差距清单（待绿区确认）

1. **硬件功耗墙与实测频率（首要核对）**：蓝区 28 核节点持续满载时触及 ~778 W 功耗墙，`Aicore curFreq` 从标称 `1650 MHz` 降至 `1225 MHz`（Blue）/`1375 MHz`（Candidate），直接将 `C=512` 单步从满频 `47.2 ms`（`13.5 ms TPOT`）拉长到 `~56.6 ms`（加步间调度实测 `62.3 ms / 17.8 ms TPOT`）。请绿区核对压测期 `npu-smi info -t common` 实测 `curFreq`、功率上限及是否降频。
2. **单步 Profiling 逐模块对照（`C=512`）**：请绿区对照第 4 节单步 `47.20 ms` 拆解（`MegaMoE 17.41ms`、`MLA 3-op 13.07ms`、`Indexer 4.52ms`、`LM Head 2.62ms`、`MegaMHC 2.38ms`、`HCCL 1.66ms`、`空洞 1.67ms`），定位绿区若达 40 QPS @ 20 ms TPOT 时哪些模块明显更短。
3. **关键配置与 `configs/d/run_dp_template.sh` 差异核对**：
   - 相比本仓 `configs/d/run_dp_template.sh`：本页单机对照使用 `enable_force_eplb=true` + `synthetic_acceptance_length=3.51` + `moe_backend="deep_gemm_mega_moe_opt"`（无 `--kv-transfer-config`、未开 `recompute_scheduler_enable`）；而模板为 `--enable-eplb`（`num_redundant_experts=16`）+ `rejection_sample_method="standard"` + `moe_backend="deep_gemm_mega_moe"` + `recompute_scheduler_enable=true`。请绿区核对 `standard` 实测采信率是否高于 `3.51`（例如 `~3.7+`）、以及绿区最终实测使用的 `moe_backend`、并发与输入/输出长度。
   - `multistream_engram_overlap`：蓝区与模板均为 `false`（串行 `Engram + HCCL` 约 `1.95 ms/step`），绿区是否开启 `true`？
   - `lmhead_tensor_parallel_size`：蓝区与模板均为 `1`（占 `2.62 ms/step`），绿区是否不同？
4. **纯 P 差距定位**：Candidate 纯 P `C=64` 稳态 `7.53 QPS` 落后蓝区 `8.82 QPS`（`-14.6%`），单算子实测差距集中在 FlashInfer Prefill 的 `mla_epilogue_950`（`+24%`）和 `SWA mqsfm`（`+81%`）；绿区纯 P `>12 QPS` 使用的 `chunk`、并发及是否启用 3-op 需核对。
5. **已知算子/框架工程问题（非性能瓶颈但影响冷启动与显存）**：
   - `flashinfer-ascend` `mixed_quant_sparse_flash_mla/kernels.py:15697` 在 `capturing=True` 时关闭 `dynamic_swa`，导致 Draft 层把 `kv_cache.shape[0]`（`num_blocks`）编入 CATLASS 缓存键，自动 `--gpu-memory-utilization` 跨卡差 1–4 个 block 即触发多份重编（建议上游对所有 paged KV 路径固定第 0 维动态）。
   - `ascend-catlass==2.3.0` `execution.py` 与 `mega_mhc` `deep_jit/runtime/runtime.hpp` 缺跨进程 `flock`，8 卡并发冷启会触发 8× 重复 `bisheng` 编译（补齐 per-key `flock` + 固定 `--kv-cache-memory-bytes` 后冷启从 `2565s` 降至 `677s`）。
