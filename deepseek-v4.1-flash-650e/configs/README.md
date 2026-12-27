# 配置和制品清单

## 当前生效的目标

`cluster.env.example` 是唯一入口配置。复制为 `local/cluster.env` 后填写机器地址和私有路径。当前主动配置是 `PROFILE=green-128k1k`、`D_MOE_CORES=28`、输入 131072、输出 1024、缓存 90%。脚本没有 20 核默认值。

四个本地镜像必须与 `images.sh` 中的完整 Image ID 一致。`serve.sh` 使用 `--pull=never`，ID 不一致时直接失败。

## 权重

`MODEL_HOST_PATH` 指向完整的 DeepSeek-V4.1-Flash-1214 权重目录。`model.sha256` 校验索引文件和权重文件，启动前还会核对索引里的 48 个非空分片。权重路径只读挂载到 `MODEL_CONTAINER_PATH`，不会复制进仓库。

## AISBench 输入

`p/inputs.sha256` 和 `d/inputs.sha256` 是角色各自的完整 allowlist。它们覆盖 AISBench 辅助源码、三份 128K 数据集和固定预热请求。把原始目录填入 `AIS_SRC` 后运行 `scripts/prepare.sh p` 或 `scripts/prepare.sh d`，脚本会先校验再复制，拒绝覆盖非空目标目录。新机只需把 `local/inputs-p`、`local/inputs-d` 搬入并再次执行 sha256 校验。

## 角色模板

- P 使用 8 个 DP rank、Engram、EPLB、`max_num_batched_tokens=8192`、`max_num_seqs=24`、`max_model_len=163840`、DSpark5 eager 和 Mooncake producer 26010。
- D 使用 8 个 DP rank、显式 28 AI core、`max_num_batched_tokens=768`、`max_num_seqs=128`、`max_model_len=163840`、FULL_DECODE_ONLY 图捕获到 768、DSpark5 非 eager 和 Mooncake consumer 27010。
- 两端 HCCL_BUFFSIZE 分别是 1024 和 1600，OMP_NUM_THREADS 是 10，P 的 proxy workers 是 8。

这些值写在 `p/run_dp_template.sh` 和 `d/run_dp_template.sh`，启动结果应从容器环境和日志回读确认。

## 3-op 依赖

`DEPS_CATLASS_230` 必须指向已经存在的编译树，并且其中要有 `catlass/_mlir/__init__.py`。可选的 `FI_SRC`、`ASCEND8_SRC`、`TLA_DSL`、`CATLASS_CPPGEN` 只能填写已经存在的本地目录。`check_3op_deps.sh` 会验证导入路径和可选预检，禁止自动下载或编译 LLVM。当前提交指纹记录在 `THREE_OP_COMMIT=c81a3a85ee`。

## 制品搬运

在有权访问镜像的机器运行 `scripts/export_artifacts.sh p OUT` 或 `d OUT`，把生成的 tar 和 sha256 文件搬到新机，再运行 `scripts/import_artifacts.sh`。镜像归档不包含权重、输入和可写缓存。缓存目录必须使用当前项目的 `local/` 子目录，不能复用其他实验目录。
