"""발표 데모용 회피 proxy (과제 특화 · 논문에 쓰지 않음). UPC client <-> (이 proxy) <-> 정책 서버.

UPC 의 pi05_client.py 는 그대로, port 만 이 proxy 로 바꾼다. proxy 는 정책 chunk 를 받아 avoid.modify_chunk 로
장애물 상자 위로 오른손 운반 경로를 들어 올린 chunk 를 돌려준다. CPU 만 쓴다 (chunk 당 약 10 ms).

usage (SDM, worktree root):
  python integration/rby1/real/demo_avoid/avoid_proxy.py --upstream-port 8100 --port 8101 \
      --box integration/rby1/real/demo_avoid/obstacle_box.json [--passthrough]
- --box 파일은 요청마다 수정 시각을 보고 바뀌면 다시 읽는다 (서버를 다시 띄우지 않고 상자를 바꿀 수 있다). 없으면 고치지 않는다.
- --passthrough: 고치지 않고 기록만 (장애물 있음 · 없음 비교 영상용).
- 기록: <log-dir>/avoid_<시각>.jsonl (요청마다 hit step 수, 최대 들어 올림, IK 오차, 계산 시간).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "third_party/openpi/src"))
sys.path.insert(0, str(ROOT / "third_party/openpi/packages/openpi-client/src"))

import avoid as av  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402

log = logging.getLogger("avoid_proxy")


class AvoidPolicy:
    def __init__(self, up, kin, box_path, cfg, passthrough, log_path):
        self.up, self.kin, self.box_path, self.cfg, self.passthrough = up, kin, box_path, cfg, passthrough
        self.box, self.box_mtime = None, None
        self.log = open(log_path, "a")
        self.n = 0

    @property
    def metadata(self):
        return self.up.get_server_metadata()

    def _load_box(self):
        if not self.box_path or not os.path.exists(self.box_path):
            self.box = None
            return
        mt = os.path.getmtime(self.box_path)
        if mt != self.box_mtime:
            self.box = av.Box.from_json(self.box_path)
            self.box_mtime = mt
            log.info("box loaded: min %s max %s", self.box.lo.round(3).tolist(), self.box.hi.round(3).tolist())

    def infer(self, obs):
        t0 = time.perf_counter()
        out = dict(self.up.infer(obs))
        t_up = (time.perf_counter() - t0) * 1000
        self._load_box()
        info = {"modified": False}
        if self.box is not None and not self.passthrough:
            chunk = np.asarray(out["actions"], np.float64)
            new, info = av.modify_chunk(chunk, np.asarray(obs["state"], np.float64), self.kin, self.box, self.cfg)
            info["modified"] = bool(info.get("hit_steps", 0))
            out["actions"] = new.astype(np.float32)
            info.pop("lift_m", None)
        t_all = (time.perf_counter() - t0) * 1000
        self.n += 1
        rec = {"n": self.n, "t": time.time(), "upstream_ms": round(t_up, 1), "total_ms": round(t_all, 1),
               "grip_state": float(np.asarray(obs["state"])[av.R_GRIP]), "passthrough": self.passthrough,
               "box": None if self.box is None else [self.box.lo.tolist(), self.box.hi.tolist()], **info}
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        if info.get("modified"):
            log.info("#%d lifted %d steps, max %.3f m, ik err %.4f m, %.0f ms", self.n, info["hit_steps"], info["max_lift_m"],
                     info["ik_pos_err_max_m"], t_all)
        return out

    def reset(self):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, default=8100)
    ap.add_argument("--port", type=int, default=8101)
    ap.add_argument("--box", default=str(HERE / "obstacle_box.json"))
    ap.add_argument("--hand", default=str(ROOT / "integration/rby1/real/calib/results/hand_capsules_v1.json"))
    ap.add_argument("--passthrough", action="store_true")
    ap.add_argument("--margin-m", type=float, default=0.04)
    ap.add_argument("--log-dir", default=str(ROOT / "outputs/2026-11-15_rby1_real_demo_avoid/proxy_logs"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from openpi.serving import websocket_policy_server

    cfg = av.AvoidConfig(margin_m=a.margin_m)
    kin = av.RightArmKinematics(a.hand)
    up = websocket_client_policy.WebsocketClientPolicy(host=a.upstream_host, port=a.upstream_port)
    pathlib.Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    pol = AvoidPolicy(up, kin, a.box, cfg, a.passthrough, pathlib.Path(a.log_dir) / f"avoid_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    log.info("proxy 0.0.0.0:%d -> %s:%d | box %s | passthrough %s", a.port, a.upstream_host, a.upstream_port, a.box, a.passthrough)
    websocket_policy_server.WebsocketPolicyServer(policy=pol, host="0.0.0.0", port=a.port, metadata=pol.metadata).serve_forever()


if __name__ == "__main__":
    main()
