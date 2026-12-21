#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" d
check_host
check_health 127.0.0.1:1999/healthcheck
case "${1:-}" in
  pairs)
    python3 -u scripts/warm_pd_pairs.py --p "$P_IP" --d "$D_IP"
    python3 scripts/smoke.py ;;
  long)
    out=$(mktemp -d "$root/local/check1m.XXXXXXXX")
    echo "Results in $out"
    cd "$out"
    python3 -u "$root/scripts/long.py" check1m 1047552 1024 ;;
  *) echo "Expected pairs or long" >&2; exit 2 ;;
esac
