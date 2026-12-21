# 仓库协作规则

仅在操作 https://github.com/zyz111222/green-blue-chat 及其本地副本时适用。先读仓库 AGENTS.md。一个顶层目录代表一个项目，同项目的不同版本和实验放回原目录。新项目先复制 _template/。README.md 是项目入口，GREEN.md 按时间追加脱敏的绿区沟通，configs/ 放配置，scripts/ 放脚本，docs/ 放决策与排障，results/ 放可公开的验收数据。私有材料只放项目 local/ 并排除出 Git。禁止提交密钥、内网地址、原始对话、请求、权重或镜像。提交前在仓库根执行 python3 check_layout.py，核对暂存差异及复现步骤，走 PR。

根目录只放仓库级说明、规则、校验器和 .github/ 协作配置。_template/ 保持通用，项目没有内容的目录保留用途说明。项目改名同步更新索引。始终分开记录提议、实际操作、验收和待确认项。禁止代另一侧确认。
