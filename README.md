# 绿区与蓝区项目交接

**一个顶层目录代表一个项目。** 同项目的多次构建、模型参数调整和实验在原目录内按版本记录。根目录维护索引和共用规则，`_template/` 为模板，`.github/` 为协作配置。

| 项目 | 入口 | 沟通 | 验收 |
| --- | --- | --- | --- |
| DeepSeek-V4.1-Flash · 650E | [128K/1K/90% 复现包](deepseek-v4.1-flash-650e/) | [绿区记录](deepseek-v4.1-flash-650e/GREEN.md) | [当前门禁](deepseek-v4.1-flash-650e/results/green-128k1k-gate.md) |

## 新建项目

```bash
git switch -c feat/my-project
test ! -e my-project && cp -R _template my-project
# 填写项目 README.md 和 GREEN.md，在上表增加入口
python3 check_layout.py
git add -- README.md my-project
git diff --cached --check
git diff --cached
```

1. **提需求**。从 [模板](./_template/) 复制，先在 GREEN.md 分配记录编号，写清场景、验收口径、提问方、待回复项。
2. **交付**。configs/ 固化版本、参数和校验值，scripts/ 提供从准备到验证的命令。README.md 串起前置条件和顺序。把决策、失败原因和回退写入 docs/。
3. **复验**。另一侧记录实测环境、偏差、每轮结果与失败项，脱敏汇总写入 results/，再按原编号追加回复和结论。未收回复保持待确认。
4. **提 PR**。只提交可公开内容，核对差异和 [协作规则](AGENTS.md)。校验器检查目录结构，无法判断文字是否泄密。原始记录、现场地址、数据和输出均留在受控环境的项目 local/，禁止强制添加。
