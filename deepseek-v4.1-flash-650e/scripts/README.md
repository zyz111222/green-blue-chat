# 脚本入口

| 脚本 | 用途 |
|---|---|
| `bootstrap_fresh_machine.sh` | 创建 `local/cluster.env` 和隔离缓存目录，打印全新机器流程 |
| `export_artifacts.sh` / `import_artifacts.sh` | 按角色搬运并校验精确 Docker Image ID |
| `prepare.sh` | 按输入 manifest 校验并复制 AISBench 文件，拒绝覆盖已有目录 |
| `host_check.sh` | 检查 ARM、Docker、CANN 挂载、权重、空闲卡和端口 |
| `check_3op_deps.sh` | 只读验证现成 `deps_catlass_230` 和可选预检，不下载 LLVM |
| `serve.sh` | 以显式 `green-128k1k` 配置启动 8 个 rank，D 固定 28 core |
| `proxy.sh` | 启动 P 1998 或 D 1999 的本机代理 |
| `probe.sh` | 做 P-D 配对短探针或 1M 长请求检查 |
| `bench.sh` | 运行预热和当前目标的三轮 P/D 基准 |
| `run_case.py` | 执行 AISBench，采集服务指标并保存完整元数据 |
| `score.py` | 严格校验输出、输入、成功率、缓存率、QPS 和三轮中位数 |
| `snap.py` | 保存本机 NPU、容器和进程快照 |

所有服务脚本都要求先有 `local/cluster.env`。脚本不会猜测 IP、镜像、模型、用户名或远程路径，不会自动 kill 进程，不会自动拉取私有制品。
