# 算子验证同步状态

本文件是算子接入、101 验证和远端合入状态的统一回填位置。Antigravity 每完成一个里程碑，立即在本文件末尾追加记录。只写已经发生并且可以回读的事实。

## 回填要求

- 每条记录包含更新时间、主机和卡范围、分支与完整 commit、共同基线、实际执行脚本、原始日志或结果路径、精度结论、性能对照、远端 PR 状态、阻塞项和下一步。
- “代码审计通过”“命令已启动”“准备推送”都属于进行中状态，不能写成验证通过。
- 精度必须同时写明 Eager 和 ACLGraph，至少覆盖 `T=460`、`ori_topk_length`、NaN/Inf 检查和随机索引对照。没有原始日志路径就不填写通过。
- 性能必须写明算子、对照版本、是否纯 ACLGraph、卡号、样本数、单位和原始结果文件。没有三方原始数据就不宣称收益。
- 当前验收仍以仓库门禁为准。输入 131072、输出 1024、缓存率至少 0.895，纯 P QPS 严格大于 12，纯 D QPS 严格大于 40，三轮都要有可回读证据。
- `104` 保持冻结。任何触碰都要先记录授权和原因。
- 不要把历史 20 core、不同输出长度、不同并发或不同缓存条件的数字填入当前门禁。

## 必填字段

| 字段 | 记录内容 |
| --- | --- |
| 时间 | 中国标准时间，精确到分钟 |
| 环境 | 主机、容器、卡范围和 CANN/镜像指纹 |
| 代码 | 分支、完整 commit、共同基线和工作树状态 |
| 命令 | 实际运行的脚本和关键参数 |
| 证据 | 原始日志、结果目录和校验文件路径 |
| 精度 | Eager、ACLGraph、T=460、`ori_topk_length`、NaN/Inf 和随机索引结论 |
| 性能 | 算子、对照版本、纯 ACLGraph、卡号、样本数、单位和数值 |
| 远端 | PR !2 head、上游 PR #28551 CI 和 DCO 状态 |
| 结论 | 已完成、进行中或阻塞，以及下一步 |

## 当前快照

记录时间为 2026-12-27 20:00 CST，来源是已核读的 Antigravity 监督记录。

- 本地待验证分支为 `flashinfer-clean-rev30`，当前记录的 commit 为 `3b6825d`。监督记录称它已保留 `Nice_try:3op-opt@268d48df` 的缓存池、`dyn_q`、`_capture_pa`、两处 `fp4_l2_ctl = 0 if cmp_fp4 else 4`，并合入尾块 masked lane 清零、动态 softmax 防 NaN/Inf 和 `ori_topk_length` 图重放透传。
- 101 在 19:56 开始八卡隔离验证，先做 `T=460` 和卡 0–3 的严格精度/UT，再做卡 4–7 的纯 ACLGraph 三方单算子对照。最新记录没有给出原始日志、精度通过结果或收益数值，所以这一步仍是进行中。
- 远端 `zouyizhou/flashinfer-ascend-nicetry` 的 PR !2 当前记录仍为 `06bd06d2a0`，`Nice_try:3op-opt` 当前记录仍为 `268d48df68`。尚未看到 PR !2 已刷新后的可回读证据。
- 上游 [vllm-ascend PR #28551](https://github.com/vllm-project/vllm-ascend/pull/28551) 当前 commit 为 `8557b69a2c`。监督记录核到 `ci-basic` 的 mypy 步骤失败，CodeQL 也失败，unit-test 因此被跳过，精确 E2E 还需要 `ready-precise` 门禁。
- 真实 1P1D 还没有用这套修复版算子完成一轮可回读的整网验证。当前不能把代码审计结果写成绿区性能已复现。

## 我方审查意见

1. 先回填 101 卡 0–3 的 `T=460`、`ori_topk_length`、NaN/Inf 和随机索引原始结果，再决定是否刷新 PR !2。没有日志不推断通过。
2. 早先的祖先关系检查出现过 `fatal: Not a valid object name 268d48df68`。本次更新必须写清共同基线和 `git merge-base` 输出，避免把不同历史上的同名优化当成已合入。
3. 卡 4–7 的性能表要同时列出修复版、旧 PR !2 和幻方基线，统一纯 ACLGraph、卡号、形状、warmup、采样数和单位。只有同口径三方数据才可谈收益。
4. `PR #28551` 的 mypy 和 CodeQL 红灯需要单独闭环。远端 CI 红灯和 101 实卡验证是两条独立门禁，不能互相替代。
5. 每次里程碑完成后马上追加本文件，避免只在聊天线程里报“已启动”或“已完成”。

## 2026-12-27 20:05 CST 追加核验

来源为监督线程最新回读，尚未启动整网服务，也未触碰 `104`。

- 算子级实卡回归：101 上 `T=8192, ratio=1` 的随机非单调合法索引，Prolog→Sparse MLA→Epilogue 的 Eager/ACLGraph 均为 `nan=0, inf=0, graph exact=True`。
- `T=10240, ratio=1/2` 的真实 NPU Eager/ACLGraph 也已通过。当前线程汇总矩阵为 `T=552/8192/10240`、`ratio=0/1/2`、随机非单调索引，Eager/ACLGraph 均为 `nan=0, inf=0, graph exact=True`。
- 这组结果只证明算子接入正确性，尚不证明整网 1P1D、128K/1K/90% cache 或纯 P/D QPS 门禁。
- 当前代码审计发现过一次 Python 合并错误。`attention_run` 路由条件残留未定义 `live_batched`，随后核对 `528b0f6` 后改为保留 `dyn_q` 路径。这个问题必须在最终 commit 与 `git merge-base` 证据中闭环，不能把一次重跑通过等同于分支完整。
- 当前待回填证据包括 101 八卡各卡原始日志、真实脚本、完整 commit、共同基线、源码 SHA256，以及 `operator_integration_acceptance.md` 的具体记录位置。
- 本地证据文件：`D:\zyz\项目\aiagent\.tmp\dsv41-28core-overnight\operator_integration_acceptance.md`。补丁暂存：`D:\zyz\项目\aiagent\.tmp\dsv41-28core-overnight\operator_patch\kernels_dynamic_softmax.patch`。
- 远端 PR !2 的 head、上游 PR #28551 的 mypy/CodeQL 状态仍单独跟踪。没有三方纯 ACLGraph 原始数据，不填写算子收益。没有真实 1P1D，不宣称绿区性能复现。
- 下一步先完成 `live_batched`/`dyn_q`/`ori_topk_length` 审计并记录共同基线，随后再做真实 1P1D。`104` 继续冻结。
## 追加记录

后续记录按时间倒序追加在本行之前，每条都保留上面的必填字段。
