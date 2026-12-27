# DeepSeek-V4.1-Flash-1214 · 650E 双机 1P1D

目标是复现 **双端 1,048,576 上下文、Engram 驻 NPU、P 开 EPLB、D 保留图、两端 DSpark 5**。默认用 D 20 核自动 KV。历史实测 128K 输入、约 90% P 命中、输出 1024 的三轮稳态中位数为 **10.7032 QPS**。16K 的 9.1454 QPS 来自 D 固定 8 GiB。详见 [分轮记录](results/)、[绿区沟通](GREEN.md) 和 [排障](docs/)。

**蓝区 W4A4 实验** · [128K 性能与复测条件](results/w4a4.md) · [逐轮 CSV](results/w4a4-rounds.csv)

**3-op 接入** · [构建与蓝区预检流程](docs/3op-build-flow.md)。该流程先复用现成的 `deps_catlass_230`，再检查 `return_plan` 和只读算子门禁。当前没有把 16K、128K 或 1M 验收写成已完成。

同机 D 28 核，W4A4 将 E2E 稳态中位数从 9.8874 提升至 **10.6408 QPS**（+7.62%），TPOT 从 9.4 降至 7.8 ms，TTFT 从 2.146 升至 2.907 s。该实验每轮 4 倍并发请求，依赖 #101 的单机 EP8 额外适配。下方默认脚本仍复现 #99 的 10 倍并发方案。

## 先备齐依赖

两台各 8 卡的 950DT 650E，互通的独立受控网络，Linux Bash、Python 3.10+、Docker、ip、ss、curl、sha256sum 和 npu-smi。两端使用同一版代码。在各自项目目录执行下文命令。服务使用 privileged、host 网络、可信模型远程代码和只读驱动挂载，限授权隔离环境。确认可用内存、空闲卡和端口。

**需要原机私有制品。** 按 [镜像、模型与输入清单](configs/) 准备服务镜像和本地 1214 权重。单次合成 1M 探针不需要 AISBench。复测 QPS 还要客户端镜像和经授权的固定输入。仅克隆本仓库无法取得这些制品。

```bash
mkdir -p local
cp -n configs/cluster.env.example local/cluster.env
# 在两机分别填写相同 P_IP、D_IP 以及本机 NIC。该文件会被 Bash 加载。
# 在原机准备对应输入，每台只做一次。迁移到新机器时按 configs/ 的说明拷贝。
bash scripts/prepare.sh p  # 仅 P 原机
bash scripts/prepare.sh d  # 仅 D 原机
```

## 启动和验收

两机各开终端。确认旧实例无请求且已退出，检查 npu-smi info 中 8 卡无进程、显存回落。端口和显存检查失败时先人工排查。不要终止其他任务。

| 顺序 | P 机 | D 机 | 通过条件 |
| --- | --- | --- | --- |
| 1 | `bash scripts/serve.sh p` | `bash scripts/serve.sh d` | 两端各 8/8，7100–7107 全部 HTTP 200 |
| 2 | `bash scripts/proxy.sh p` | `bash scripts/proxy.sh d` | 本机 1998/health 和 1999/healthcheck 返回 200，D 代理注册 8+8 |
| 3 | 空闲 | `bash scripts/probe.sh pairs` | Mooncake 64/64，短请求返回 42 |
| 4 | `bash scripts/bench.sh p warm128` | 空闲 | 前缀两端各两轮，P 再完成 768 请求，核对本轮 EPLB 提交 |
| 5 | 空闲 | `for t in e128a e128b e128c; do bash scripts/bench.sh d "$t" || exit 1; done` | 每轮 1280/1280，输出均为 1024 |
| 6 | 空闲 | `bash scripts/probe.sh long` | 实测输入 1047552、输出 1024，首行命中标记 |

只检查长上下文时按 1 → 2 → 3 → 6 执行。对比性能时把长请求放最后，避免污染缓存。每轮独立保存到 local/，先核对日志再看 QPS。**至少跑三轮，报告所有轮次及中位数**。不要连续复用同一份输入计分。

### 对照配置与运行顺序

复现旧 16K 或完整历史顺序，按下表从上到下执行。切换 D 时先停止并移除本次 D 代理和服务，确认卡空闲，再重新执行 D 启动、代理、pairs。保留 P 服务和代理。只复现默认值时可直接走上方流程，须注明冷启动差异。

| D 启动参数 | 业务预热与计分 |
| --- | --- |
| `bash scripts/serve.sh d fixed28` | 28 核固定 8 GiB，先 16K 三轮，再 128K 三轮 |
| `bash scripts/serve.sh d fixed20` | 20 核固定 8 GiB，先 16K 三轮，再 128K 三轮 |
| `bash scripts/serve.sh d` | 20 核自动 KV，128K 三轮，随后单次 1M |

16K 在 P 机先执行 `bash scripts/bench.sh p warm16`，完成后在 D 机执行 `for t in e16a e16b e16c; do bash scripts/bench.sh d "$t" || exit 1; done`。转 128K 时重新执行步骤 4、5。实际输入长度、稳态窗口、命中率和达标线见 [results/](results/)。

每轮末尾自动打印稳态指标。把同一配置三轮打印的实际输出路径传给 `python3 scripts/score.py local/e128a.XXXXXXXX local/e128b.XXXXXXXX local/e128c.XXXXXXXX`，替换各自随机后缀。脚本核对输入档、D 镜像、核数及启动模板后取中位数，另需人工确认 P 与缓存状态一致。

[脚本与清理](scripts/) · [现场依赖](configs/) · [已知偏差](docs/)
