#!/usr/bin/env bash
# UPC 로 옮길 묶음: upc_client/ + 이 fork 의 openpi-client 패키지. 결과는 outputs/ (git 제외) 에 남는다.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/rby1_pi05"
cp -r "$ROOT/integration/rby1/real/upc_client" "$STAGE/rby1_pi05/"
cp -r "$ROOT/integration/rby1/real/laptop" "$STAGE/rby1_pi05/"
cp "$ROOT/integration/rby1/real/REAL_ROBOT_INFERENCE_KO.md" "$STAGE/rby1_pi05/"
rsync -a --exclude '__pycache__' --exclude '*_test.py' \
  "$ROOT/third_party/openpi/packages/openpi-client/" "$STAGE/rby1_pi05/openpi-client/"
find "$STAGE" -name '__pycache__' -prune -exec rm -rf {} +
mkdir -p "$ROOT/outputs"
OUT="$ROOT/outputs/rby1_real_upc_bundle_$(date -u -d '+9 hours' +%Y%m%dT%H%M)_$(git -C "$ROOT" rev-parse --short HEAD).tar.gz"
tar czf "$OUT" -C "$STAGE/rby1_pi05" .
echo "$OUT"
tar tzf "$OUT" | sed 's/^/  /' | head -40
