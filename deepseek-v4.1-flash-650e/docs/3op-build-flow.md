# FlashInfer 3-op 构建与蓝区预检流程

## 目标

本页用于把 DeepSeek-V4.1-Flash 650E 的 28 核算子接入交给蓝区复现。内容覆盖依赖定位、Python 路径、只读算子预检和验收边界。服务启动、16K 请求、长上下文请求和最终性能记录由蓝区按本页通过后继续完成。

本页不把 Python 模块导入通过写成整套服务通过。当前记录只支持先复用已经编译好的 `deps_catlass_230`，再处理源码中的 `return_plan` 问题。

## 记录核对后的结论

| 项目 | 当前结论 | 交接含义 |
| --- | --- | --- |
| `catlass._mlir` | 记录显示两台交付容器都能从 `deps_catlass_230/catlass/_mlir/__init__.py` 导入 | 先把现成依赖目录放入 `PYTHONPATH`，不要先拉取或编译 LLVM、Torch-MLIR、AscendNPU-IR |
| MegaGate | 记录显示 `(384, 6)` 和 `(128, 3)` 的 eager、ACLGraph 捕获与重放均通过 | 可沿用幻方 `deep_gemm.bf16_mega_gate` 作为门控候选，并在蓝区再次执行只读门禁 |
| MegaMHC FP4 | 预检脚本包含独立的 FP4 门禁 | 需要在蓝区输出 `MHC_FP4_OK`，不能用 MegaGate 结果代替 |
| MLA T=552 | 预检脚本覆盖 eager、ACLGraph 捕获和改变 `ori_topk_length` 后的重放 | 需要在蓝区输出三个 MLA 门禁，才能进入服务启动 |
| Indexer MQA logits 与 T | 当前最新记录没有给出最终算子来源和完整通过标志 | 保持待确认，不在本页定版 |
| `return_plan` | 当前 `c81a3a85ee` 代码仍在 `_build_cu_impl` 中读取未出现在函数签名里的变量 | 先由源码维护者补回正确的参数传递或作用域，再重跑预检 |

## 版本和依赖输入

Antigravity 记录把当前 3-op 源码标识为 `c81a3a85ee`。这里保留短标识方便对照，完整提交号和实际源码目录由蓝区在受控环境中核对后填写到本次 GREEN 回复。

蓝区需要准备以下输入。

- 与当前交接一致的 FlashInfer 3-op 源码目录，记作 `<fi-src>`
- 现场已编译的 `deps_catlass_230` 目录，记作 `<catlass-deps>`
- 当前环境已有的 Ascend、TLA DSL 和 Catlass 生成器源码目录，按现场实际位置填写
- 只读预检脚本 `preflight_gate_mhc_mla.py`

`<catlass-deps>` 应指向包含以下文件的目录。

```text
<catlass-deps>/catlass/__init__.py
<catlass-deps>/catlass/_mlir/__init__.py
```

如果这两个文件不存在，先记录为制品缺失并停止本流程。不要把代理下载 LLVM 作为默认修复动作。

## 构建环境准备

以下命令只设置当前 shell 的环境变量。路径使用占位符，蓝区按授权挂载点替换。

```bash
export FI_SRC="<fi-src>"
export DEPS_CATLASS_230="<catlass-deps>"
export ASCEND8_SRC="<ascend8-src>"
export TLA_DSL="<tla-dsl-src>"
export CATLASS_CPPGEN="<catlass-cppgen-src>"

export PYTHONPATH="${DEPS_CATLASS_230}:${FI_SRC}:${ASCEND8_SRC}:${TLA_DSL}:${CATLASS_CPPGEN}:${PYTHONPATH:-}"
```

路径顺序需要保持。`deps_catlass_230` 放在源码目录之前，避免 Python 重新落到未编译的 Catlass 源码树。

## 第一道门禁

先做导入检查。该检查不会启动服务，也不会占用模型服务端口。

```bash
python3 -c 'import catlass._mlir; print(catlass._mlir.__file__)'
```

通过条件是输出路径落在 `<catlass-deps>/catlass/_mlir/` 下。若报 `No module named catlass._mlir`，只检查下面三项。

1. `DEPS_CATLASS_230` 是否指向编译产物根目录
2. `PYTHONPATH` 中是否把该目录放在源码目录之前
3. 当前容器 Python 与编译产物的架构和 ABI 是否一致

这三项完成前，不进入 LLVM 或 AscendNPU-IR 构建。

## `return_plan` 代码门禁

当前记录中的源码片段如下，已裁剪到相关函数。

```python
def _build_cu_impl(cu, seqused, batch, per_batch, device, acc=None, host=False):
    replayable = return_plan or torch_npu.npu.is_current_stream_capturing()
```

`_build_cu_impl` 的参数列表没有 `return_plan`，而调用链在 `attention_run` 和 `prepare_run` 中会使用该值。蓝区需要在源码侧核对目标语义，并把 `return_plan` 从定义它的调用层显式传到需要它的层，或按当前设计在正确作用域重新取得。修复后先做 Python 静态检查和只读预检，不要用服务启动结果掩盖这个错误。

## 只读算子预检

使用现有的 `preflight_gate_mhc_mla.py`。脚本的设计是加载三个算子，执行 eager、ACLGraph 捕获和重放检查，然后输出机器可读标志。

```bash
python3 /path/to/preflight_gate_mhc_mla.py | tee preflight.log
```

预检顺序和通过标志如下。

| 阶段 | 必须看到的标志 | 通过含义 |
| --- | --- | --- |
| 环境 | `PRECHECK_START`、`TORCH_OK`、三个 `ABI_OK` | Python、torch、torch_npu 和算子加载器可用 |
| MegaGate | `GATE_EAGER_OK`、`GATE_GRAPH_OK` | eager 和 ACLGraph 门控输出可用 |
| MegaMHC | `MHC_FP4_OK` | FP4 输出路径可用 |
| MLA | `MLA_T552_EAGER_OK`、`MLA_T552_GRAPH_OK`、`MLA_T552_REPLAY_OK` | T=552 的 eager、捕获和改变 `ori_topk_length` 后的重放均通过 |
| 总结 | `PRECHECK_PASS` | 所有必需标志齐全 |

只要出现 `PRECHECK_FAIL`，就把完整 traceback 和当前源码短 SHA 记录到 GREEN，保持服务未启动状态。当前已有记录在 MegaGate 门禁之后，于 MLA 进入 `_build_cu_impl` 时以 `NameError: name 'return_plan' is not defined` 结束，因此不能把该次记录写成完整预检通过。

## 进入服务验证的条件

蓝区在满足下列条件后再接入服务。

1. `catlass._mlir` 导入路径确认来自 `<catlass-deps>`
2. `return_plan` 作用域问题已由源码维护者核对并修复
3. 预检日志包含全部必需标志和 `PRECHECK_PASS`
4. 记录本次源码短 SHA、镜像标识和预检日志摘要

服务验证按项目主 README 的顺序继续。先做双端健康检查和短请求，再做 16K，最后做 128K 或 1M。算子预检通过不能替代语义正确性、跨机通信和长上下文验收。

## 失败处理和回退

- 缺少 `deps_catlass_230` 时，记录制品缺失，走授权的制品转移流程。不要在交付窗口临时拉取大体量 LLVM 依赖。
- 导入通过但 `return_plan` 仍报错时，保留当前源码和 traceback，回退到上一个可导入的源码快照，等待参数传递修复。
- MegaGate 通过而 MLA 或 MegaMHC 失败时，按失败标志单独定位。不要把已通过的门禁当作整套 3-op 通过。
- 16K 或长上下文失败时，回到项目已有的服务回退步骤，保留本次日志和输入校验值。

## GREEN 回复格式

蓝区完成后在 [GREEN.md](../GREEN.md) 追加一条记录，至少包含以下内容。

```text
源码短 SHA
镜像标识
catlass._mlir 实际导入路径
预检标志清单
PRECHECK_PASS 或 PRECHECK_FAIL
失败 traceback 摘要
是否启动服务
下一步负责人
```

本页只记录可公开的流程和判定边界。主机地址、账号、密钥、权重路径、原始对话和完整现场日志留在受控环境。
