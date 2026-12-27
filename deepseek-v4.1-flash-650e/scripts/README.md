# 执行位置与退出

从项目根目录运行，顺序见 [快速复现](../README.md)。每次新启动的服务、代理和客户端均以 nofile=65535:65535 运行，再在容器中打印并核对 65535。服务脚本持续检查 8 个 /health。若启动过程异常，在另一终端查看 `docker logs --tail 100 gbc-650e-d` 或对应 P 日志。

| 入口 | 用途 |
| --- | --- |
| prepare.sh p 或 d | 在原机校验和暂存私有输入，已有目录时拒绝覆盖 |
| serve.sh p 或 d | 检查本机 IP、镜像、模型、空闲卡与端口，调用 entry.sh 与角色模板 |
| proxy.sh p 或 d | P 在回环 1998 启动 multi_proxy.py，D 在回环 1999 启动镜像自带负载均衡代理，均 8 workers |
| probe.sh pairs 或 long | 在 D 主机验证全部 64 条 KV 通路与冒烟请求，或发送一次合成满窗请求 |
| bench.sh p warm16 或 warm128 | P 客户端直接向各 rank 预热，打印实际输入长度，检查新 EPLB 记录 |
| bench.sh d e128a 等 | 使用一次性 AISBench 容器，run_case.py 读取 /bench，在 /results 下写配置、日志、明细与采样 |

## 3-op 预检入口

3-op 接入使用现场已有的只读脚本 `preflight_gate_mhc_mla.py`。本仓库不把依赖现场路径的脚本副本当作服务启动脚本，完整顺序和标志见 [构建与蓝区预检流程](../docs/3op-build-flow.md)。

```bash
python3 /path/to/preflight_gate_mhc_mla.py | tee preflight.log
```

看到 `PRECHECK_PASS` 之前，不进入 `serve.sh`、`proxy.sh` 或压测脚本。预检失败时保留 traceback、源码短 SHA 和镜像标识，追加到 [GREEN.md](../GREEN.md)。

## 回退

停止发压，查看 D 的 `curl -fsS http://127.0.0.1:1999/healthcheck`，确认 request_num=0，逐个核对两端 /metrics 中 num_requests_running 和 num_requests_waiting 都为 0。用 docker inspect 确认名称、镜像和创建时间属于本次运行。先停代理再停服务。切换 D 只执行 D 端，结束整个实验时两端分别执行。

```bash
role=d  # P 机改 p
docker stop -t 15 "gbc-650e-$role-proxy" && docker stop -t 60 "gbc-650e-$role"
docker rm "gbc-650e-$role-proxy" "gbc-650e-$role"
npu-smi info
```

只移除已停止且确认属于本次实验的容器。保留 local/ 和缓存卷供核对。复原默认配置时用原模板重新启动 D，无需编辑文件。
