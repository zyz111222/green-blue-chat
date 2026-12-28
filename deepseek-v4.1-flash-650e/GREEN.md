# 绿区交接状态

更新时间：2026-12-29。

## 当前唯一主动目标

复现 128K 输入、1K 输出、90% 共享前缀。纯 P QPS 必须大于 12，纯 D QPS 必须大于 40。P、D 各三轮，全部请求成功，缓存率不低于 89.5%，三轮中位数也必须通过。D 端 AI core 固定 28。

## 已整理到私仓的材料

- 全新机器 bootstrap、镜像导入导出、权重和输入校验。
- P/D 目标启动模板和显式环境变量。
- 服务健康、空闲卡、端口、CANN 挂载检查。
- 128K 预热、AISBench 运行器、Prometheus 计数器快照和严格评分器。
- 3-op 只读依赖检查，优先复用 `deps_catlass_230`，不自动下载 LLVM。

入口是 [复现规范](docs/green-128k1k-reproduction.md) 和 [运行包 README](deepseek-v4.1-flash-650e/README.md)。

## 已核实的限制

历史数据没有同时证明“精确 1K 输出、90% 缓存、纯 P >12、纯 D >40”这四个条件。因此当前状态是“流程和门禁已落盘，实测门禁待新机三轮回填”，不能把旧的 20 core 或不同并发结果当作当前成绩。

3-op 方面，现场已有的 `deps_catlass_230` 可以直接作为 `catlass._mlir` 来源。`c81a3a85ee` 仍有 `_build_cu_impl` 中 `return_plan` 未定义的问题，完整算子预检没有宣称通过。

## 回填要求

把每轮 `local/p128a.*`、`p128b.*`、`p128c.*` 或对应 D 目录中的 `run_metadata.json`、`metrics.json`、AISBench stable JSON 和日志归档到 `results/`，再用 `score.py` 回读。回填时同时记录镜像 ID、权重校验、输入 manifest 校验和、缓存计数器增量、QPS、失败数以及三轮中位数。

## 2026-12-29 蓝区 28 核开源算子栈（PR #28551 + FlashInfer + DeepEP #89）配置与实测对齐（待绿区核对差距）

- **实际操作**：在 28 核 Ascend 950DT（DP8/EP8）同硬件完成蓝区原镜像（`50891361642`）与开源算子栈（`vllm-ascend` PR #28551 `4cde833` + `flashinfer-ascend` MR !244/!239 + `DeepEP` `7aa08fd`）的 Pure D（W4A4，128K/1K，100% 前缀复用，`accept=3.51`，`enable_force_eplb=true`）三档（`C=512/640/768`）同口径对照、Pure D Level-1 `kernel_details.csv` 逐算子拆解，以及 Pure P（W4A8，128K，90.04% 前缀复用，`chunk=8192`，`force_eplb_peak_to_mean=1.1`）实测。详细脱敏配置、代码版本与全部数据见 [results/pr28551-28core-blue-vs-flashinfer-deepep.md](results/pr28551-28core-blue-vs-flashinfer-deepep.md)。
- **已验证事实（不替代三轮 AISBench 门禁）**：
  - Pure D（128K/1K，W4A4，`accept=3.51`）：开源算子栈全三档领先蓝区原镜像 `+7% ~ +10%`（`C=512`: `TPOT P50 17.84 vs 19.28 ms`、全程 `26.73 vs 24.26 QPS`、满批稳态 `28.1 vs 25.9 QPS`；`C=640`: `21.06 vs 22.69 ms`、稳态 `29.6–29.8 vs 27.3–28.0 QPS`；`C=768`: `24.66 vs 26.09 ms`、稳态 `31.05 vs 28.65 QPS`；全部 `failed=0`、`preemptions=0`、0 运行期编译）。
  - Pure D Level-1 Profiling（`C=512`，满频 `1650 MHz` 干净步）：单步总耗时 **`47.20 ms`**（NPU 忙碌 `45.5 ms` 占 `96.2%`，步内空洞仅 `1.67 ms`），折算满频 `TPOT = 13.49 ms`；其中 `MegaMoE 17.41 ms`、`MLA 3-op 13.07 ms`、`Indexer 4.52 ms`、`LM Head(TP=1) 2.62 ms`、`MegaMHC 2.38 ms`、`HCCL 1.66 ms`、`_zero_tail_rows 0.09 ms`，算子接入 100% 命中高速内核无回退。
  - 蓝区两机持续高并发压测均撞上 `~778 W` 功耗墙，实测 `Aicore curFreq` 从 `1650 MHz` 降至 `1225 MHz`（蓝区）/ `1375 MHz`（开源栈）。
  - Pure P（128K，90.04% 复用，`C=64`）：DeepEP #89 URMA 热态稳态 `7.53 QPS`（0 编译，较 #66 的 `6.97` 提速 `+8.0%`），仍低于蓝区 `C=64` `8.82 QPS`（`-14.6%`，蓝区峰值 `C=80` 为 `11.47 QPS`），单算子差距主要在 FlashInfer Prefill `mla_epilogue_950` 与 `SWA mqsfm`。
- **2026-12-29 补齐 `cg=92 (552)` + `kv_consumer` + `recompute_scheduler_enable=true` 纯 D 对测与去限容纯 P 三路对测（对齐绿区 PR #7 评审意见）**：
  - **Pure D (`cg=92`, `1214` 权重, `N=4×C`, `failed=0`, `preemptions=0`)**：
    - `C=512 (2048)`：Blue `full 24.73 / stable 36.65 / TPOT 18.87 ms` vs **Candidate `full 26.58 (+7.5%) / stable 38.71 (+5.6%) / TPOT 17.73 ms (-6.0%)`**；
    - `C=640 (2560)`：Blue `full 25.91 / stable 37.59 / TPOT 22.91 ms` vs **Candidate `full 28.31 (+9.3%) / stable 41.17 (+9.5%) / TPOT 20.78 ms (-9.3%)`**；
    - `C=688 (2752)`：Blue `full 25.02 / stable 36.44 / TPOT 25.54 ms` vs **Candidate `full 26.85 (+7.3%) / stable 38.91 (+6.8%) / TPOT 23.67 ms (-7.3%)`**；
    - `C=700 (2800)`：Blue `full 25.13 / stable 36.76 / TPOT 25.85 ms` vs **Candidate `full 26.80 (+6.6%) / stable 39.10 (+6.4%) / TPOT 24.09 ms (-6.8%)`**。
    - 扣除两机台 `3–4°C` 温差导致的降频差异（`~2%–3.5%`）后，已证实开源算子纯软件收益为 **`+4.0% ~ +5.8%`**（与 `1650 MHz` 单步 Amdahl 核算 `+4.5%` 一致）。
  - **Pure P（去掉 `1.25 GiB` KV 限容、`HCCL_BUFFSIZE=1024`、`1214` 权重、`90.04%` 缓存、`output=1`、主指标 `full_qps`）**：
    - Blue `C=80 (640)` **`11.75`**（距绿区 `12.05` 仅 `-2.4%`）；
    - DeepEP #89 W4A8 + 原版 Attn（`THREE_OP=0`）：`C=64` **`11.34 (+4.1% vs Blue 10.89)`**、`C=80` **`11.50 (-0.5% vs Blue 11.56，持平)`**；
    - 全开源栈（FlashInfer 3-op ON + MegaMHC + DeepEP #89）：`C=80 (640)` **`10.49 (-10.8% vs Blue 11.75)`**，剩余 `-10.8%` 全部来自 FlashInfer Prefill 3-op（`SWA mqsfm +81%` / `mla_epilogue_950 +24%`）。
  - 详见 [results/pr28551-28core-blue-vs-flashinfer-deepep.md](results/pr28551-28core-blue-vs-flashinfer-deepep.md) 与 `Ascend/DeepEP#97`。
- **待绿区核对项（禁止代绿区确认）**：
  1. 绿区 28 核机器在高并发纯 D 下的实际 `Aicore curFreq` 与功耗墙是否与蓝区（`1225–1375 MHz @ 778W`）一致；
  2. 绿区纯 D 达成 `TPOT ≤ 20 ms / QPS ≥ 40` 时的单步耗时拆解、`multistream_engram_overlap`、`lmhead_tensor_parallel_size`、采信率及输入/输出口径；
  3. 绿区纯 P `> 12 QPS` 的实际并发、`chunk` 与是否开启 3-op。
