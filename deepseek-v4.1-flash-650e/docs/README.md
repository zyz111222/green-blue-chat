# 当前文档入口

- [全新机器复现规范](green-128k1k-reproduction.md) 记录目标、制品、启动顺序、QPS 和缓存门禁。
- [3-op 构建与预检流程](3op-build-flow.md) 记录 `deps_catlass_230` 复用、`return_plan` 门禁和只读检查。

历史测量保留在 `results/` 作为证据，不能当作当前精确目标已经通过。当前主动脚本只接受 `green-128k1k` 和 D 端 28 core。
