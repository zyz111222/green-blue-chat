# DeepSeek V4.1 Flash 650E 蓝区复现包

本目录只保留一个可执行目标配置。它用于全新机器复现绿区的纯 P、纯 D 基准。

- 输入长度 131072 token，输出长度 1024 token。
- 共享前缀目标 90%，脚本使用三份独立数据集做三轮验证。
- D 端 AI core 显式固定为 28，主流程不再提供 20 核自动回退。
- 纯 P 门禁是每秒请求数大于 12，纯 D 门禁是每秒请求数大于 40。
- 每一轮都必须满足输出精确为 1024、输入误差不超过 2、请求全部成功、缓存率不低于 89.5%。三轮中位数也必须过门禁。

## 从全新机器开始

先在每台机器取得本目录和经批准的私有制品。权重、镜像、AISBench 输入和 3-op 依赖均不从公网自动下载。

```bash
bash scripts/bootstrap_fresh_machine.sh
cp configs/cluster.env.example local/cluster.env
# 编辑 local/cluster.env，填写本机角色、P_IP、D_IP、NIC 和私有制品路径
bash scripts/import_artifacts.sh p /path/to/p-images        # P 机
bash scripts/import_artifacts.sh d /path/to/d-images        # D 机
bash scripts/prepare.sh p                                  # 仅在有 AIS_SRC 的授权源机
bash scripts/prepare.sh d
bash scripts/host_check.sh p                               # 或 d
bash scripts/check_3op_deps.sh                             # 只读检查，已存在时才运行
```

`configs/images.sh` 中的四个完整 Docker Image ID、`configs/model.sha256` 中的权重校验和、`configs/{p,d}/inputs.sha256` 中的输入校验和必须保持不变。`host_check.sh` 会检查 ARM 主机、Docker、CANN 挂载、8 张空闲卡、端口和 48 个非空权重分片。

## 启动和验收

P、D 机器都先执行服务，再分别启动本机代理。代理端口固定为 P 的 1998 和 D 的 1999。

```bash
bash scripts/serve.sh p                 # P 机
bash scripts/proxy.sh p
bash scripts/serve.sh d                 # D 机
bash scripts/proxy.sh d
bash scripts/probe.sh pairs             # D 机回环短探针
bash scripts/bench.sh p warm128
bash scripts/bench.sh d warm128
```

纯 P 三轮如下。

```bash
bash scripts/bench.sh p p128a
bash scripts/bench.sh p p128b
bash scripts/bench.sh p p128c
python3 scripts/score.py local/p128a.* local/p128b.* local/p128c.* --role p --min-qps 12 --min-cache 0.895
```

纯 D 三轮如下。

```bash
bash scripts/bench.sh d d128a
bash scripts/bench.sh d d128b
bash scripts/bench.sh d d128c
python3 scripts/score.py local/d128a.* local/d128b.* local/d128c.* --role d --min-qps 40 --min-cache 0.895
```

每个结果目录都包含 `run_metadata.json`、`metrics.json`、`samples.json`、`summary.log`、`run.log` 和 AISBench 稳态结果。`score.py` 只接受严格匹配的当前目标，任何一项失败都会返回非零状态。

## 3-op 依赖

先复用现场已经编译好的 `deps_catlass_230`，再运行 `scripts/check_3op_deps.sh`。这个脚本只设置 `PYTHONPATH` 并做导入和可选只读预检，不会通过代理下载 LLVM，也不会启动编译。`c81a3a85ee` 的 `return_plan` 问题仍要在预检日志中闭环后，才能打开 `THREE_OP_ENABLE=1`。

## 证据边界

历史结果不代表当前门禁已经通过。仓库已核实的旧记录包含不同输出长度、并发量或缓存条件，不能拿来宣称当前精确目标已经达到。当前包只提供可复现的配置、检查和严格验收入口，实际 P>12 与 D>40 必须由三轮新结果证明。
