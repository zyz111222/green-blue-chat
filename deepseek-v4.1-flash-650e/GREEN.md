# 绿区交接状态

更新时间：2026-12-27。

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
