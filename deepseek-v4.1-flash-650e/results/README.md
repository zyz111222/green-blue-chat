# 结果目录

当前精确门禁结果尚未回填。结果必须来自本仓库的新鲜启动流程，不能用历史不同条件的数字代替。

- `green-128k1k-gate.md` 是当前门禁表和回填格式。
- `rounds.csv`、`w4a4.md`、`w4a4-rounds.csv` 是历史归档，只用于追溯，不参与当前评分。
- 当前评分器要求输出 1024、输入 131072 ± 2、缓存率至少 89.5%、请求全成功，并且纯 P QPS >12 或纯 D QPS >40。

回填前请保留每轮的 `run_metadata.json`、`metrics.json`、`samples.json`、AISBench stable JSON、`summary.log` 和 `run.log`，同时记录镜像和输入校验结果。

- operator-status.md 是算子接入与 101 验证的实时回填文件。每个里程碑都要把可回读证据追加到该文件。
