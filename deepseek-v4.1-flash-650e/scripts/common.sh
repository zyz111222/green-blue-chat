#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
source local/cluster.env
source configs/images.sh
role=${1:?specify p or d}
case "$role" in
  p) img=$P_SERVICE; client_img=$P_CLIENT; host=${P_IP:?}; shm=12g ;;
  d) img=$D_SERVICE; client_img=$D_CLIENT; host=${D_IP:?}; shm=16g ;;
  *) echo "expected p or d" >&2; exit 2 ;;
esac
test "${P_IP:?}" != "${D_IP:?}"
export P_IP D_IP NIC
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
service=gbc-650e-$role
proxy=$service-proxy
model=/home/weights/DeepSeek-V4.1-Flash-1214
inputs=$root/local/inputs-$role
function require_image {
  [[ "$(docker image inspect -f '{{.Id}}' "$1")" == "$1" ]] || {
    echo "Missing exact image $1 on this host" >&2
    exit 1
  }
}
function check_fd {
  docker exec "$1" bash -c 'ulimit -n; test "$(ulimit -n)" = 65535'
}
function check_host {
  ip -o -4 addr show dev "${NIC:?}" | awk -v h="$host" 'split($4,a,"/") && a[1]==h {ok=1} END{exit !ok}' ||
    { echo "Wrong interface or role for $host" >&2; exit 1; }
}
function check_health {
  [[ "$(curl --max-time 2 -s -o /dev/null -w '%{http_code}' "http://$1")" == 200 ]]
}
