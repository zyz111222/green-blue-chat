#!/usr/bin/env bash
# Verified: green-128k1k handoff, 2026-12-27.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$root/local"
if [[ ! -e "$root/local/cluster.env" ]]; then
  cp "$root/configs/cluster.env.example" "$root/local/cluster.env"
  echo "Created $root/local/cluster.env. Fill P_IP, D_IP, NIC, model and private artifact paths."
else
  echo "Keeping existing $root/local/cluster.env"
fi
mkdir -p "$root/local/triton-p" "$root/local/triton-d" "$root/local/dgemm"
role=${1:-}
if [[ -n "$role" ]]; then
  [[ "$role" == p || "$role" == d ]] || { echo 'Usage: bootstrap_fresh_machine.sh [p|d]' >&2; exit 2; }
  bash "$root/scripts/host_check.sh" "$role"
else
  cat <<'EOF'
Next steps on a fresh host:
  1. Edit local/cluster.env with P_IP, D_IP, NIC and approved private artifact paths.
  2. Import the exact local Docker images, 48 model shards and role input bundle.
  3. Run: bash scripts/host_check.sh p   (or d)
  4. Run: bash scripts/serve.sh p         (or d)
  5. Start the role proxy, run a short probe, then execute all three benchmark rounds.
No script downloads LLVM, model weights or private AISBench inputs automatically.
EOF
fi
