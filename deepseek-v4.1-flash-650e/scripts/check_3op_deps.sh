#!/usr/bin/env bash
# Read-only 3-op dependency gate. It never downloads or compiles LLVM.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
config=${CONFIG_FILE:-$root/local/cluster.env}
[[ -r "$config" ]] || { echo "Missing $config" >&2; exit 2; }
source "$config"
catlass=${DEPS_CATLASS_230:?Set DEPS_CATLASS_230 to the approved compiled dependency root}
[[ -f "$catlass/catlass/__init__.py" ]] || { echo "Missing $catlass/catlass/__init__.py" >&2; exit 1; }
[[ -f "$catlass/catlass/_mlir/__init__.py" ]] || { echo "Missing $catlass/catlass/_mlir/__init__.py" >&2; exit 1; }
paths=("$catlass")
for name in FI_SRC ASCEND8_SRC TLA_DSL CATLASS_CPPGEN; do
  value=${!name:-}
  [[ -z "$value" ]] || { [[ -d "$value" ]] || { echo "$name is not a directory: $value" >&2; exit 1; }; paths+=("$value"); }
done
export PYTHONPATH="$(IFS=:; echo "${paths[*]}"):${PYTHONPATH:-}"
module_path=$(python3 -c 'import catlass._mlir; print(catlass._mlir.__file__)')
case "$module_path" in
  "$catlass"/catlass/_mlir/*) ;;
  *) echo "catlass._mlir resolved outside DEPS_CATLASS_230: $module_path" >&2; exit 1 ;;
esac
printf 'CATLASS_MLIR_IMPORT_PASS=%s\n' "$module_path"
if [[ -n "${PREFLIGHT_SCRIPT:-}" ]]; then
  [[ -f "$PREFLIGHT_SCRIPT" ]] || { echo "Missing PREFLIGHT_SCRIPT: $PREFLIGHT_SCRIPT" >&2; exit 1; }
  log=${PREFLIGHT_LOG:-$root/local/preflight-$(date -u +%Y%m%dT%H%M%SZ).log}
  python3 "$PREFLIGHT_SCRIPT" | tee "$log"
  grep -Fx 'PRECHECK_PASS' "$log" >/dev/null || { echo 'PRECHECK_PASS was not observed.' >&2; exit 1; }
else
  echo 'PRECHECK_NOT_RUN: set PREFLIGHT_SCRIPT to run the full read-only gate.'
fi
