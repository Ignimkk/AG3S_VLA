#!/usr/bin/env bash
# 노트북 (Linux/macOS): SDM 의 policy server (127.0.0.1:8100, pod 안) 를 노트북의 모든 interface 8100 으로 연다.
# UPC 는 ws://<노트북 로봇-LAN IP>:8100 으로 붙는다.
#
# usage: bash tunnel.sh <SDM ssh host> [port]
#   <SDM ssh host> 는 ~/.ssh/config 에서 VS Code 가 SDM 에 붙을 때 쓰는 Host 이름 그대로.
# 끊기면 5 초 뒤 다시 붙는다. 끄기: Ctrl-C 두 번.
set -u
HOST="${1:?usage: bash tunnel.sh <SDM ssh host> [port]}"
PORT="${2:-8100}"
echo "UPC 에서 쓸 주소 (로봇 LAN 쪽을 고른다):"
(ip -4 -o addr show 2>/dev/null || ifconfig 2>/dev/null) | grep -E 'inet ' | grep -v 127.0.0.1 | awk '{print "  " $0}' | cut -c1-100
while true; do
  echo "$(date '+%F %T') ssh -L 0.0.0.0:${PORT} -> ${HOST}:127.0.0.1:${PORT}"
  ssh -N -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
      -L "0.0.0.0:${PORT}:127.0.0.1:${PORT}" "$HOST"
  echo "$(date '+%F %T') tunnel 끊김 (rc=$?), 5 s 뒤 다시"
  sleep 5
done
