# 环境与制品清单

## 先按 Docker Image ID 对齐

服务基于 [蓝区构建 #99](https://github.com/vllm-ascend/vllm-ascend-0day/actions/runs/50476586243) 后在现场补缓存。基础标签为 `quay.io/atlas-ci/vllm-atlas-temp:dsv4.1-650e-0350rc-qli-20261219-a5-openeuler-50476586243-1-arm64-temp-20261219`。该标签只用来追溯，不能直接替代以下本地层。完整值见 [images.sh](images.sh)，均为本地 Docker Image ID，不能当作注册表 manifest digest 使用。

| 角色 | 现场标签 | ID 前缀 |
| --- | --- | --- |
| P 服务及纯 P 代理 | `zyz-650e-local:b99-k10-50635600` | a02855a16655 |
| D 服务及 E2E 代理 | `zyz-650e-local:b99-aot-e3f4bce5` | 4e000744c263 |
| P 预热客户端 | 下述公共前缀加 `r249` | 847052cc5b13 |
| D 计分客户端 | 下述公共前缀加 `r262` | 2c6f17e59501 |

客户端标签前缀为 `swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261208-`。P 机同名 D 标签曾指向另一镜像。**从 D 原机导出 D**。脚本按完整 ID 启动，禁止自动拉取。已有对应 ID 可跳过导出。

```bash
# 在各自原机执行，P 机设置 role=p，D 机设置 role=d
role=p
source configs/images.sh
case "$role" in
  p) ids=("$P_SERVICE" "$P_CLIENT") ;;
  d) ids=("$D_SERVICE" "$D_CLIENT") ;;
  *) exit 2 ;;
esac
mkdir -p local
docker image inspect -f '{{.Id}}' "${ids[@]}"
# 先确认磁盘空间，以下命令将导出两个大镜像
test ! -e "local/$role.tar" && docker save -o "local/$role.tar" "${ids[@]}" && (
  cd local && sha256sum "$role.tar" > "$role.tar.sha256"
)
```

授权通道转移 tar 及校验文件到目标机 local/。在目标机设置匹配的 role，执行 `(cd local && sha256sum -c "$role.tar.sha256" && docker load -i "$role.tar")`。重新加载 images.sh 并按上例 inspect。docker save 不含外部卷、运行时可写层、权重或压测输入。

## 现场对照

- 两台 950DT 650E，各 8 × 96 GiB，arm64，openEuler 24.03 LTS-SP4，驱动 25.6.t6。内核 P 为 6.6.0-159.4.25.180.oe2403sp4.aarch64，D 为 6.6.0-159.4.24.178.oe2403sp4.aarch64。
- 服务镜像内 vLLM 0.35.0+empty，vllm-ascend 0.1.dev8111+g3659e7831，源码 3659e783173e3e4cd74c8a1fc2a3181e6e127886。torch 2.13.0+cpu，torch_npu 2.13.0.post1+dev20261216，transformers 5.19.0，triton 3.6.0，triton-ascend 3.6.0+dev20261215，DeepGEMM 0.1.6+local，Mooncake Transfer 0.3.14.post1。
- 两端本地放置完整可信的 `/home/weights/DeepSeek-V4.1-Flash-1214`。启动校验 [三个元数据文件](model.sha256) 和索引中的 48 个非空分片。另用模型发布方清单核对分片内容，仓库未提供完整权重哈希。
- 原端保留 Triton 卷 `zyz-b99-e3f4bce5-triton` 和 D 侧 DeepGEMM 目录。新机默认独立空缓存，首次可能补编译。可在 local/cluster.env 指定同版本可信的 TRITON_VOLUME 和 D_GEMM_DIR。保留 `/tmp/deep_gemm_jit:/opt/deep_gemm_prebuilt` 搜索顺序。P 使用镜像默认 vLLM 缓存，D 每次创建独立 vLLM 缓存。服务使用 512g shm，预热和计分客户端分别为 12g 和 16g。

## 3-op 预检依赖

3-op 的构建和预检按 [构建与蓝区预检流程](../docs/3op-build-flow.md) 执行。当前交接优先复用现场已有的 `deps_catlass_230` 编译产物，不把 LLVM 或 AscendNPU-IR 下载作为第一步。

蓝区将授权共享挂载中的依赖目录记为 `<catlass-deps>`，并确认下面两个文件存在。

```text
<catlass-deps>/catlass/__init__.py
<catlass-deps>/catlass/_mlir/__init__.py
```

只读导入检查如下。

```bash
export DEPS_CATLASS_230="<catlass-deps>"
export PYTHONPATH="${DEPS_CATLASS_230}:<fi-src>:${PYTHONPATH:-}"
python3 -c 'import catlass._mlir; print(catlass._mlir.__file__)'
```

实际路径必须落在 `<catlass-deps>/catlass/_mlir/` 下。导入通过只代表依赖可见，仍需完成 `return_plan` 核对和算子预检。

## 运行配置

| 项目 | [P 原始模板](p/run_dp_template.sh) | [D 原始模板](d/run_dp_template.sh) |
| --- | --- | --- |
| 模型 | dsv4_1，FP8，DP8/TP1/EP8 | 同 P |
| 上下文与 KV | 1048576，0.95 自动，block 128 | 同 P，默认无固定字节数 |
| tokens / seqs / renderer | 8192 / 32 / 8，K10 为缓存名 | 384 / 64 / 4 |
| EPLB | stair，window 64，interval 128，冗余 16，torch_gloo | 关闭 |
| 执行 | mode 0，图 NONE，DSpark 5 强制 eager，SWA bounded replay 开 | FULL_DECODE_ONLY，22 档至 384，DSpark 5 standard，SWA bounded replay 关 |
| Engram | cpu_offload=false，dp_shared_memory=false，embedding_across_dp=true | 同 P |
| MegaMoE | 镜像默认 | DG_MEGA_MOE_NUM_AI_CORES=20，combine_quant_mode=4，重计算调度开 |
| KV 传输 | MooncakeConnectorV2 producer，26010 | consumer，27010 |
| 网络 | 7100–7107，RPC 12321，HCCL_BUFFSIZE=1024 | 7100–7107，RPC 12321，HCCL_BUFFSIZE=1600 |

双端开启 prefix caching、async scheduling、DSA overlap，关闭共享专家及 Engram overlap。详细内核、捕图尺寸及所有参数以两份模板和 [entry.sh](../scripts/entry.sh) 为准。主机需有完整驱动、固件、dcmi、ascend_install.info 和 hccl_rootinfo.json 挂载源。HCCL/Mooncake 通信网络须事先配通。

## 固定输入

在授权原机填写 AIS_SRC，指向包含 b6_datasets/ 的原始 ais 目录。prepare.sh 按 [P 清单](p/inputs.sha256) 和 [D 清单](d/inputs.sha256) 校验并复制文件。新机将对应 local/inputs-p 或 local/inputs-d 保持目录结构转入，执行 `(cd local/inputs-d && sha256sum -c ../../configs/d/inputs.sha256)`，P 机替换两个 d 为 p。D 的六份 AISBench 辅助源码也需原件。无授权时只做合成探针。随机生成同长度文本会改变命中率和投机接受度，不能复用历史成绩。
