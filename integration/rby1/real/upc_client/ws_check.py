"""UPC (또는 노트북) 에서 policy server 까지 연결 · latency 점검. 로봇 · 카메라 없이 돈다.

usage:
  python ws_check.py --host <노트북 IP 또는 127.0.0.1> --port 8100 [--n 20]

통과 기준:
- server metadata 를 받는다
- actions shape (50, 16), 모두 유한값
- 첫 call 을 뺀 왕복 latency 중앙값 (노트북 tunnel 너머) 이 1 chunk 실행 시간보다 충분히 짧다
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from openpi_client import websocket_client_policy

from rby1_real_spec import ACTION_HORIZON, MODEL_IMAGE_HW, PROMPT, RIGHT_ARM_START_RAD, policy_state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()

    t0 = time.perf_counter()
    client = websocket_client_policy.WebsocketClientPolicy(host=a.host, port=a.port)
    print(f"connected in {(time.perf_counter() - t0) * 1000:.0f} ms; metadata: {client.get_server_metadata()}")

    h, w = MODEL_IMAGE_HW
    rng = np.random.default_rng(0)
    state = policy_state(RIGHT_ARM_START_RAD, 0.999)
    lat = []
    for i in range(a.n):
        obs = {
            "images": {c: rng.integers(0, 256, size=(3, h, w), dtype=np.uint8)
                       for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
            "state": state,
            "prompt": PROMPT,
        }
        t = time.perf_counter()
        out = client.infer(obs)
        dt = (time.perf_counter() - t) * 1000
        act = np.asarray(out["actions"])
        ok = act.shape == (ACTION_HORIZON, 16) and np.isfinite(act).all()
        print(f"[{i:02d}] {dt:7.1f} ms  actions {act.shape} finite={bool(np.isfinite(act).all())}"
              + ("" if ok else "  <-- 이상"))
        if i > 0:
            lat.append(dt)
    if lat:
        lat = np.asarray(lat)
        print(f"latency (첫 call 제외) median {np.median(lat):.1f} ms, p90 {np.percentile(lat, 90):.1f} ms, "
              f"max {lat.max():.1f} ms")


if __name__ == "__main__":
    main()
