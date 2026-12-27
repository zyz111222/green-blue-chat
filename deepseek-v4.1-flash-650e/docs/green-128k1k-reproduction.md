# 绿区 128K/1K/90% 复现规范

## 目标

在全新、无历史缓存假设的双机环境复现：纯 P 请求输入 131072 token、输出 1024 token、共享前缀 90%，QPS 严格大于 12。纯 D 使用同样的请求条件，QPS 严格大于 40。P 和 D 各跑三份独立输入，三轮都过门禁且中位数过门禁。

缓存门禁按请求期间的服务计数器增量计算。`prefix_cache_hits + external_prefix_cache_hits` 除以 `prefix_cache_queries + external_prefix_cache_queries` 必须不低于 0.895。0.005 是 90% 目标的有限样本容差，真实值会写入每轮 `metrics.json`。

## 机器和制品

- ARM64 主机，8 张目标卡全部空闲。
- Docker 能在本机看到 `configs/images.sh` 中的完整 Image ID。
- 权重目录存在索引和 48 个非空分片，并通过 `configs/model.sha256`。
- 高速网卡由 `NIC` 指定，P_IP 和 D_IP 必须不同且出现在该网卡上。
- 主机必须提供 CANN driver、firmware、dcmi、npu-smi、`ascend_install.info` 和 `hccl_rootinfo.json`。
- 输入、模型、镜像和 3-op 编译树均从授权的私有制品渠道搬运。脚本不联网下载它们。

## 启动顺序

1. `bootstrap_fresh_machine.sh` 建立配置和隔离缓存目录。
2. 填写 `local/cluster.env`，再导入镜像和输入。
3. `host_check.sh` 在每台机器核对硬件、权重、进程和端口。
4. `serve.sh` 启动 8 个 P 或 D rank。D 必须显式为 28 core。
5. `proxy.sh` 启动 P 1998 或 D 1999。
6. `probe.sh pairs` 做短请求闭环，再执行 `bench.sh`。

服务端口为 7100–7107。P proxy 为 1998，D proxy 为 1999。脚本发现已有同名服务或占用端口会停止，禁止自动删除或 kill。

## 运行和判定

`bench.sh p p128a|p128b|p128c` 和 `bench.sh d d128a|d128b|d128c` 会校验输入 manifest，启动一次性客户端，保存服务计数器前后快照，执行 AISBench 稳态模式，并检查每条请求。输出必须全为 1024，输入在 131072 ± 2，所有 ID 唯一且成功。

`score.py` 会读取 AISBench stable 结果和 `run_metadata.json`。只有 QPS 大于角色门槛、缓存率达到门槛、稳定窗口无失败并且请求数完整时才返回成功。三轮命令传入三个结果目录后，脚本还会检查三轮中位数。

## 3-op 约束

现成的 `DEPS_CATLASS_230` 是首选依赖。先运行 `check_3op_deps.sh`，确认 `catlass._mlir` 从该目录导入，再运行记录在 `PREFLIGHT_SCRIPT` 的只读检查。当前 `c81a3a85ee` 仍需修复 `_build_cu_impl` 的 `return_plan` 未定义问题，未闭环前保持 `THREE_OP_ENABLE=0`。这条路径不下载 LLVM、不通过代理拉取 AscendNPU-IR，也不在脚本内编译。

## 证据边界

旧结果中的 20 core、不同输出长度、不同并发和不同缓存条件只属于历史归档。它们不能替代本规范的三轮精确验收。本仓库不会把历史数字写成当前门禁通过。
