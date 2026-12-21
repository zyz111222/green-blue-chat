"""Validate tracked and unignored project files from the Git working tree."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
files = subprocess.check_output(
    ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
    cwd=root).decode("utf-8").split("\0")
allowed = {"README.md", "AGENTS.md", "CLAUDE.md", "GEMINI.md", ".gitattributes",
           ".gitignore", "check_layout.py", "LICENSE", "CONTRIBUTING.md"}
areas = {"scripts", "configs", "docs", "results"}
required = {"README.md", "GREEN.md"}
projects = {"_template"}
errors = []
for name in filter(None, files):
    path = root / name
    if not path.is_file():
        continue
    parts = name.split("/")
    if "local" in parts or path.suffix in {".env", ".log", ".jsonl", ".safetensors", ".zip", ".tar"} or path.name == ".env" or name.endswith(".tar.gz"):
        errors.append("禁止提交现场文件 " + name)
    if parts[0] == ".github" or name in allowed:
        continue
    if len(parts) == 1:
        errors.append("根目录散落文件 " + name)
        continue
    projects.add(parts[0])
    if not (len(parts) == 2 and parts[1] in required or len(parts) >= 3 and parts[1] in areas):
        errors.append("请按模板归档 " + name)

index = (root / "README.md").read_text(encoding="utf-8")
for project in sorted(projects):
    for item in sorted(required | {a + "/README.md" for a in areas}):
        path = root / project / item
        if f"{project}/{item}" not in files or not path.is_file() or not path.read_bytes().strip():
            errors.append(f"缺少文件或内容 {project}/{item}")
        elif project != "_template" and item in required and (root / "_template" / item).is_file() and path.read_bytes() == (root / "_template" / item).read_bytes():
            errors.append(f"请填写 {project}/{item}")
    if project != "_template" and f"]({project}/)" not in index:
        errors.append(f"请在 README.md 索引添加 ]({project}/)")
if errors:
    raise SystemExit("\n".join(errors))
print(f"Layout OK ({len(projects)-1} projects + template)")
