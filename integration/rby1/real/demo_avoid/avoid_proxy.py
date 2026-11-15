"""발표 데모용 회피 proxy (과제 특화 · 논문에 쓰지 않음). UPC client <-> (이 proxy) <-> 정책 서버.

UPC 의 pi05_client.py 는 그대로, port 만 이 proxy 로 바꾼다. proxy 는 정책 chunk 를 받아 avoid.modify_chunk_climb 로
"쥔 뒤 먼저 수직으로 올리고, 블록이 상자보다 높아야 옆으로" 고친 chunk 를 돌려준다. CPU 만 쓴다 (앞 20 step, chunk 당 약 50 ms).

usage (SDM, worktree root):
  python integration/rby1/real/demo_avoid/avoid_proxy.py --upstream-port 8100 --port 8101 \
      --box integration/rby1/real/demo_avoid/obstacle_box.json [--passthrough]
- --box 파일은 요청마다 수정 시각을 보고 바뀌면 다시 읽는다 (서버를 다시 띄우지 않고 상자를 바꿀 수 있다). 없으면 고치지 않는다.
- --passthrough: 고치지 않고 기록만 (장애물 있음 · 없음 비교 영상용).
- 기록: <log-dir>/avoid_<시각>.jsonl (요청마다 단계, hit step 수, 최대 들어 올림, IK 오차, 계산 시간).
- 단계 (EpisodePhase): pre (잡기 전 · 닫는 중, 고치지 않음) -> held (state 그리퍼 닫힘) -> released (다시 열림, 돌아오는 경로).
  held · released 에서 고친다. 요청 간격이 --new-episode-gap-s 보다 길면 새 episode 로 보고 pre 로 되돌린다
  (client 는 시작 자세로 8 s 이동한 뒤 첫 요청을 보낸다).
- episode 첫 요청의 front 이미지 (224, 정책 입력) 에 상자를 그려 <log-dir>/first_<시각>.jpg 로 저장한다 — 컵 위치 확인용.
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


class EpisodePhase:
    def __init__(self, cfg, gap_s):
        self.cfg, self.gap_s = cfg, gap_s
        self.phase, self.t_last, self.ep = "pre", None, 0

    def update(self, grip_state: float, now: float) -> tuple[str, bool]:
        new_ep = self.t_last is None or now - self.t_last > self.gap_s
        if new_ep:
            self.phase = "pre"
            self.ep += 1
        self.t_last = now
        closed = grip_state < self.cfg.state_closed_below
        if self.phase == "pre" and closed:
            self.phase = "held"
        elif self.phase == "held" and not closed:
            self.phase = "released"
        return self.phase, new_ep


def save_overlay(img224: np.ndarray, box, path):
    """정책 입력 front 이미지 (224x224, 640x480 를 pad 해 줄인 것) 에 상자를 투영해 저장."""
    sys.path.insert(0, str(ROOT / "integration/rby1/real/calib"))
    import cv2
    import handeye_check as hc
    C = json.load(open(ROOT / "integration/rby1/real/calib/results/calib_board1_1114_v4.json"))
    T = np.array(C["T_base_headcam_left_eye"])
    conf = sorted((ROOT / "outputs/calib_raw/board1_1114_v2/calib_board1_1114").glob("info_*/SN23282.conf"))[0]
    K_raw, dist = hc.zed_left_hd(conf)
    K = hc.zed_crop_K(K_raw)
    im = np.asarray(img224)
    if im.shape[0] == 3:
        im = im.transpose(1, 2, 0)
    pad = (224 - 168) // 2
    img = cv2.resize(np.ascontiguousarray(im[pad:224 - pad]), (640, 480), interpolation=cv2.INTER_CUBIC)[:, :, ::-1].copy()
    Tcb = hc.inv(T)
    lo, hi = box.lo, box.hi
    cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pc = (Tcb[:3, :3] @ cs.T).T + Tcb[:3, 3]
    uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, dist)
    uv = uv.reshape(-1, 2).astype(int)
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                cv2.line(img, tuple(uv[i]), tuple(uv[j]), (0, 0, 255), 2)
    cv2.imwrite(str(path), img)


class AvoidPolicy:
    def __init__(self, up, kin, box_path, cfg, passthrough, log_path, gap_s=4.0):
        self.up, self.kin, self.box_path, self.cfg, self.passthrough = up, kin, box_path, cfg, passthrough
        self.box, self.box_mtime = None, None
        self.log_path = pathlib.Path(log_path)
        self.log = open(log_path, "a")
        self.n = 0
        self.phase = EpisodePhase(cfg, gap_s)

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
        state = np.asarray(obs["state"], np.float64)
        phase, new_ep = self.phase.update(float(state[av.R_GRIP]), time.time())
        if new_ep and self.box is not None:
            try:
                p = self.log_path.parent / f"first_{time.strftime('%Y%m%d_%H%M%S')}_ep{self.phase.ep}.jpg"
                save_overlay(obs["images"]["cam_high"], self.box, p)
                log.info("episode %d start, overlay %s", self.phase.ep, p)
            except Exception as e:  # noqa: BLE001 - 확인 그림 실패로 실행을 막지 않는다
                log.warning("overlay failed: %s", e)
        info = {"modified": False}
        if self.box is not None and not self.passthrough:
            chunk = np.asarray(out["actions"], np.float64)
            new, info = av.modify_chunk_climb(chunk, state, self.kin, self.box, self.cfg, active=phase in ("held", "released"))
            info["modified"] = bool(info.get("hit_steps", 0))
            out["actions"] = new.astype(np.float32)
            info.pop("lift_m", None)
        info["phase"], info["ep"] = phase, self.phase.ep
        t_all = (time.perf_counter() - t0) * 1000
        self.n += 1
        rec = {"n": self.n, "t": time.time(), "upstream_ms": round(t_up, 1), "total_ms": round(t_all, 1),
               "grip_state": float(np.asarray(obs["state"])[av.R_GRIP]), "passthrough": self.passthrough,
               "box": None if self.box is None else [self.box.lo.tolist(), self.box.hi.tolist()], **info}
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        if info.get("modified"):
            log.info("#%d %s lifted %d steps, max %.3f m, ik err %.4f m, %.0f ms", self.n, phase, info["hit_steps"], info["max_lift_m"],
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
    ap.add_argument("--held-len-m", type=float, default=0.03, help="쥔 물체가 손가락 끝 아래로 나온 길이 (빨간 블록 0.03, 컵 0.10)")
    ap.add_argument("--held-radius-m", type=float, default=0.035)
    ap.add_argument("--lift-rate-m", type=float, default=0.01)
    ap.add_argument("--new-episode-gap-s", type=float, default=4.0)
    ap.add_argument("--modify-steps", type=int, default=20,
                    help="chunk 앞 몇 step 을 고칠지. client --exec-steps (10) 보다 커야 한다. climb 은 앞에서부터 굴리므로 뒤를 안 고쳐도 앞은 같다")
    ap.add_argument("--log-dir", default=str(ROOT / "outputs/2026-11-15_rby1_real_demo_avoid/proxy_logs"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from openpi.serving import websocket_policy_server

    cfg = av.AvoidConfig(margin_m=a.margin_m, held_len_m=a.held_len_m, held_radius_m=a.held_radius_m, lift_rate_m=a.lift_rate_m,
                         modify_steps=a.modify_steps)
    kin = av.RightArmKinematics(a.hand)
    up = websocket_client_policy.WebsocketClientPolicy(host=a.upstream_host, port=a.upstream_port)
    pathlib.Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    pol = AvoidPolicy(up, kin, a.box, cfg, a.passthrough, pathlib.Path(a.log_dir) / f"avoid_{time.strftime('%Y%m%d_%H%M%S')}.jsonl",
                      gap_s=a.new_episode_gap_s)
    log.info("proxy 0.0.0.0:%d -> %s:%d | box %s | passthrough %s | %s", a.port, a.upstream_host, a.upstream_port, a.box, a.passthrough, cfg)
    websocket_policy_server.WebsocketPolicyServer(policy=pol, host="0.0.0.0", port=a.port, metadata=pol.metadata).serve_forever()


if __name__ == "__main__":
    main()
