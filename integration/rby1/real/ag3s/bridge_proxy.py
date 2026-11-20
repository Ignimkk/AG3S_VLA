"""AG3S 관측 bridge proxy (SDM, CPU 만). UPC client <-> (이 proxy) <-> AG3S 서버 (`serve_safe.py --robot rby1`). 2026-11-15.

UPC client 는 정책 키 (`images` · `state` · `prompt`) 에 `raw/*` (ZED 좌우 gray PNG · D435i depth PNG · joints24 · stamps,
`obs_bridge.py` 머리말) 를 더해 보낸다. proxy 는 `raw/*` 를 지우고 `obs_bridge.raw_to_ag3s` 로 만든 `ag3s/*`
(`AG3S/trajopt/wire.py` 계약) 를 더해 upstream 으로 보내고, 응답을 그대로 돌려준다.

- `raw/*` 가 없는 요청은 **손대지 않고** 그대로 보낸다 (일반 정책 서버 · 옛 client 와 호환).
- UPC 가 `ag3s/*` 키를 직접 실으면 (예: `ag3s/reset` · `ag3s/phase` · `ag3s/exec_feedback`) 그 값이 proxy 기본값을 이긴다.
- `ag3s/seq`: proxy 가 1 부터 센다 (proxy 수명 동안 단조). 응답의 `seq` 가 다르면 경고를 남긴다.
- `ag3s/reset`: 요청 간격이 `--new-episode-gap-s` 보다 길면 새 episode 로 보고 그 첫 요청에 True.
- `ag3s/exec_feedback`: UPC 가 실행 기록을 보내지 않으므로 `available=False` (+ 이유). 서버는 이를 "사실 없음" 으로 읽는다.
- `ag3s/phase` = `approach`, `ag3s/active_manipulators` = ("right",) — 실물 red_block 은 오른손이 대상을 잡는다 (빈 목록이면 대상이 장애물이 된다; 시뮬레이션 client 기본은 ()).
- 응답: 그대로. 단 openpi `WebsocketPolicyServer` 가 `server_timing` 을 자기 값으로 덮으므로 upstream 의 값은
  `server_timing_upstream` 으로 옮겨 둔다 (키 하나 추가).
- 변환이 실패하면 예외를 그대로 올린다 (기본, fail closed: 서버가 연결을 닫고 client 가 멈춘다).
  `--on-error forward` 면 `ag3s/*` 없이 정책 키만 보낸다 (AG3S 서버는 카메라 없음 -> 미인증으로 판정).

기록: `<log-dir>/bridge_<시각>.jsonl` (요청마다 decode · rectify · SGBM · reproject · FK · bridge total · upstream ms, 판정 요약),
episode 첫 요청마다 `<log-dir>/ep<k>_<시각>_fused.png` (세 카메라 base 점군 top/side + 테이블 면 + 손 capsule) 와
`..._raw.npz` (raw/* 그대로, 재현용). 그림은 별도 thread 1 개에서 그려 제어 루프를 막지 않는다.

usage (SDM, worktree root, CPU):
  JAX_PLATFORMS=cpu /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python integration/rby1/real/ag3s/bridge_proxy.py \
      --upstream-port 8200 --port 8201 [--sgbm-scale 0.5|1.0]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "third_party/openpi/src"))
sys.path.insert(0, str(ROOT / "third_party/openpi/packages/openpi-client/src"))

import obs_bridge as ob  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402

log = logging.getLogger("ag3s_bridge")
VERDICT_KEYS = ("safe", "ag3s_status", "geometry_certified", "trajopt_status", "max_violation_m")


def save_check(path: pathlib.Path, packed: dict, cfg: ob.BridgeConfig, hand: dict, title: str) -> None:
    """episode 첫 요청의 확인 그림: 서버와 같은 역투영으로 세 카메라 base 점군 (로봇 제거 없음, 빠른 판)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import bridge_check as bc
    from AG3S.ag3s.experiments.common import figstyle as fs

    clouds = bc.clouds_from_packed(packed)
    q20 = np.asarray(packed[f"ag3s/robot_state/{packed['ag3s/cameras'][0]}"], np.float64)
    col = {ob.CAM_HEAD: fs.CATEGORICAL[0], ob.CAM_LEFT: fs.CATEGORICAL[2], ob.CAM_RIGHT: fs.CATEGORICAL[1]}
    rep = {}
    for cam, P in clouds.items():
        t = P[np.abs(P[:, 2] - cfg.table_z) < 0.03]
        rep[cam] = float((np.median(t[:, 2]) - cfg.table_z) * 1000) if len(t) > 100 else None
    fig, axs = plt.subplots(1, 2, figsize=(15, 7))
    for ax, (i, j, lab) in zip(axs, ((0, 1, "top x-y (m)"), (0, 2, "side x-z (m)"))):
        for cam, P in clouds.items():
            sel = P[:: max(1, len(P) // 30000)]
            tz = rep.get(cam)
            ax.scatter(sel[:, i], sel[:, j], s=0.25, c=col[cam], alpha=0.35, lw=0,
                       label=f"{cam} {len(P)} pts, table {'n/a' if tz is None else f'{tz:+.1f} mm'}")
        for a, b, r in bc.hand_caps_base(q20, cfg.chain, hand):
            bc.draw_capsule(ax, a, b, r, i, j, fs.CATEGORICAL[7])
        if j == 2:
            ax.axhline(cfg.table_z, color="0.3", lw=0.9, ls="--", label=f"table z {cfg.table_z:.4f}")
            ax.set_ylim(cfg.table_z - 0.15, cfg.table_z + 0.75)
        else:
            ax.set_ylim(-0.6, 0.6)
        ax.set_xlim(-0.05, 1.35)
        ax.set_aspect("equal")
        ax.grid(color=fs.GRID_INK, lw=0.5)
        ax.set_title(f"{title}: {lab}  (robot not removed; red = hand capsules)", fontsize=9)
        ax.legend(fontsize=7, markerscale=12, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    path.with_suffix(".json").write_text(json.dumps({"table_z_median_minus_ref_mm": rep,
                                                     "points": {c: int(len(P)) for c, P in clouds.items()}}, indent=1))


class BridgePolicy:
    def __init__(self, up, cfg: ob.BridgeConfig, log_dir: pathlib.Path, *, gap_s: float, phase: str,
                 manipulators, on_error: str, save_first: bool, hand: dict, save_all: bool = True,
                 accept_mm: float | None = None, arc_box: str | None = None):
        self.up, self.cfg, self.log_dir = up, cfg, log_dir
        self.gap_s, self.phase, self.manipulators = gap_s, phase, tuple(manipulators)
        self.on_error, self.save_first, self.hand, self.save_all = on_error, save_first, hand, save_all
        self.accept_mm = accept_mm
        self.arc, self.arc_phase = None, "pre"
        if arc_box:
            import sys as _sys
            _sys.path.insert(0, str(ROOT / "integration/rby1/real/demo_avoid"))
            import avoid as _av
            acfg = _av.AvoidConfig(modify_steps=20, climb_rate_m=0.015)
            self.arc = (_av, _av.RightArmKinematics(str(ROOT / "integration/rby1/real/calib/results/hand_capsules_v1.json")),
                        _av.Box.from_json(arc_box), acfg)
            log.warning("bridge ARC on (demo): box %s", arc_box)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.log = open(log_dir / f"bridge_{stamp}.jsonl", "a")
        self.n, self.seq, self.ep, self.t_last = 0, 0, 0, None
        self.prev = None          # 직전 요청: {seq, t_step_start, actions, actions_reference} (exec_feedback 용)
        self.t_step = 0
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    @property
    def metadata(self):
        return self.up.get_server_metadata()

    def _first_of_episode(self, raw: dict, packed: dict) -> None:
        tag = f"ep{self.ep:03d}_{time.strftime('%Y%m%d_%H%M%S')}"
        try:
            np.savez(self.log_dir / f"{tag}_raw.npz", **{k.replace("/", "__"): np.asarray(v) for k, v in raw.items()})
        except Exception as e:  # noqa: BLE001 - 기록 실패로 실행을 막지 않는다
            log.warning("raw save failed: %s", e)
        if self.save_first:
            def job():
                try:
                    save_check(self.log_dir / f"{tag}_fused.png", packed, self.cfg, self.hand, tag)
                    log.info("episode %d check image %s", self.ep, self.log_dir / f"{tag}_fused.png")
                except Exception as e:  # noqa: BLE001
                    log.warning("check image failed: %s", e)
            self.pool.submit(job)

    def infer(self, obs: dict) -> dict:
        t0 = time.perf_counter()
        self.n += 1
        if not ob.has_raw(obs):
            out = dict(self.up.infer(obs))
            if "server_timing" in out:
                out["server_timing_upstream"] = out.pop("server_timing")
            rec = {"n": self.n, "t": time.time(), "raw": False, "upstream_ms": round((time.perf_counter() - t0) * 1e3, 1)}
            self.log.write(json.dumps(rec) + "\n")
            self.log.flush()
            return out
        now = time.monotonic()
        if "raw/reset" in obs:
            # client 가 episode 첫 요청에 raw/reset=True 를 보낸다. 시간 간격으로 가르면 요청 간격 (서버 + 전송 + 8 step 실행)
            # 이 gap 을 넘을 때 매 요청이 새 episode 가 되어 서버가 매번 reset 된다 (11-15 shadow 2 회차: 15 요청 = 14 episode).
            new_ep = bool(np.asarray(obs["raw/reset"])) or self.t_last is None
        else:
            new_ep = self.t_last is None or now - self.t_last > self.gap_s
        self.t_last = now
        if new_ep:
            self.ep += 1
        self.seq += 1
        raw = {k: v for k, v in obs.items() if k.startswith("raw/")}
        policy_obs = ob.strip_raw(obs)
        if self.save_all:   # 오프라인 재생용: 요청 전체 (정책 이미지 · state · prompt + raw/*), 약 1 MB
            try:
                d = self.log_dir / f"ep{self.ep:03d}_requests"
                d.mkdir(exist_ok=True)
                np.savez(d / f"req{self.seq:05d}.npz", **{k.replace("/", "__"): np.asarray(v) for k, v in obs.items()
                                                           if k != "images"},
                         **{f"images__{k}": np.asarray(v) for k, v in obs.get("images", {}).items()})
            except Exception as e:  # noqa: BLE001
                log.warning("request save failed: %s", e)
        given = {k: v for k, v in policy_obs.items() if k.startswith("ag3s/")}
        diag: dict = {}
        err = None
        if new_ep:
            self.prev, self.t_step = None, 0
            self.arc_phase = "pre"
        g_now = float(np.asarray(policy_obs["state"])[15])
        if self.arc_phase == "pre" and g_now < 0.6:
            self.arc_phase = "held"
        elif self.arc_phase == "held" and g_now > 0.9:
            self.arc_phase = "released"
        exec_fb = self._exec_feedback(raw, policy_obs)
        try:
            packed = ob.raw_to_ag3s(raw, self.cfg, seq=self.seq, reset=new_ep, phase=self.phase,
                                    active_manipulators=self.manipulators, diag=diag, exec_feedback=exec_fb)
        except Exception as e:  # noqa: BLE001
            if self.on_error == "raise":
                log.exception("raw_to_ag3s failed (fail closed)")
                raise
            log.exception("raw_to_ag3s failed; forwarding policy keys only")
            packed, err = {}, repr(e)
        req = {**policy_obs, **packed, **given}
        seq_sent = int(req.get("ag3s/seq", self.seq))
        t_bridge = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        out = dict(self.up.infer(req))
        t_up = (time.perf_counter() - t1) * 1e3
        if "server_timing" in out:
            out["server_timing_upstream"] = out.pop("server_timing")
        arc = None
        if self.arc is not None and self.arc_phase in ("held", "released") and "actions" in out:
            # 발표 데모 (11-15 22:1x 사용자: 컵에 접근하다 컵 위로 올라갔다 다시 조금 내려오는 궤적, 마지막에 놓기):
            # 쥔 뒤 · 놓은 뒤 AG3S refined chunk 위에 언덕 높이 규칙 (avoid.modify_chunk_arc). 이 구간의 safe 는 arc 가 컵을 다루므로
            # True 로 두고 서버 판정은 arc_server_verdict 로 남긴다.
            av, kin, box, acfg = self.arc
            t_arc = time.perf_counter()
            new, ainfo = av.modify_chunk_arc(np.asarray(out["actions"], np.float64), np.asarray(policy_obs["state"], np.float64),
                                             kin, box, acfg, True)
            arc = {"phase": self.arc_phase, "max_lift_m": round(ainfo["max_lift_m"], 3), "held_xy_steps": ainfo["held_xy_steps"],
                   "ik_pos_err_max_m": round(ainfo["ik_pos_err_max_m"], 4), "ms": round((time.perf_counter() - t_arc) * 1e3, 1),
                   "server_safe": None if out.get("safe") is None else bool(np.asarray(out["safe"])),
                   "server_reasons": [r.get("kind") for r in (out.get("verdict_reasons") or []) if isinstance(r, dict) and r.get("action") == "hold"]}
            out["actions"] = new.astype(np.float32)
            out["safe"] = np.bool_(True)
            out["bridge_arc"] = arc
        accepted = None
        if self.accept_mm is not None and out.get("safe") is not None and not bool(np.asarray(out["safe"])):
            # 발표 데모용 (11-15 22:0x 사용자 지시 "결과를 빨리"): HOLD 사유가 collision · unverified 뿐이고 refined 의 최대 침범이
            # accept_mm 이하면 refined 를 실행하게 safe=True 로 바꾼다 (서버 장애물 여유 10 mm 안쪽). 바꾼 사실은 응답 · log 에 남긴다.
            holds = [r for r in (out.get("verdict_reasons") or []) if isinstance(r, dict) and r.get("action") == "hold"]
            kinds = {r.get("kind") for r in holds}
            viol_mm = float(np.asarray(out.get("max_violation_m", np.inf))) * 1000.0
            if holds and kinds <= {"collision", "unverified"} and viol_mm <= self.accept_mm:
                out["safe"] = np.bool_(True)
                out["bridge_accepted"] = {"kinds": sorted(kinds), "max_violation_mm": round(viol_mm, 1), "accept_mm": self.accept_mm}
                accepted = out["bridge_accepted"]
                log.warning("bridge accepted refined despite %s (max violation %.1f mm <= %.1f)", sorted(kinds), viol_mm, self.accept_mm)
        got = out.get("seq")
        if packed and got is not None and int(got) != seq_sent:
            log.warning("response seq %s != sent %d", got, seq_sent)
        if new_ep and packed:
            self._first_of_episode(raw, packed)
        if "actions" in out:
            self.prev = {"seq": seq_sent, "t_step_start": self.t_step,
                         "actions": np.asarray(out["actions"], np.float64),
                         "actions_reference": np.asarray(out.get("actions_reference", out["actions"]), np.float64)}
        verdict = {k: (out[k] if not isinstance(out.get(k), np.generic) else out[k].item()) for k in VERDICT_KEYS if k in out}
        reasons = [r.get("kind") for r in (out.get("verdict_reasons") or []) if isinstance(r, dict)]
        rec = {"n": self.n, "t": time.time(), "raw": True, "ep": self.ep, "seq": seq_sent, "reset": bool(req.get("ag3s/reset")),
               "overridden_by_client": sorted(given), "error": err,
               "bridge_ms": round(t_bridge, 1), "upstream_ms": round(t_up, 1),
               "total_ms": round((time.perf_counter() - t0) * 1e3, 1), "steps_ms": diag.get("timing_ms"),
               "cameras": diag.get("cameras"), "valid_frac": diag.get("valid_frac"),
               "stamp_skew_ms": diag.get("stamp_skew_ms"), "robot_minus_cam_ms": diag.get("robot_minus_cam_ms"),
               "head_pose_dev_deg": diag.get("head_pose_dev_deg"), "notes": diag.get("notes"),
               "response_seq": None if got is None else int(got), "verdict": verdict, "reasons": reasons,
               "upstream_timing_ms": out.get("timing_ms"), "bridge_accepted": accepted, "bridge_arc": arc,
               "exec_feedback": {k: exec_fb.get(k) for k in ("available", "reason", "seq", "n_exec", "executed_chunk")}}
        self.log.write(json.dumps(rec, default=str) + "\n")
        self.log.flush()
        tm = diag.get("timing_ms") or {}
        log.info("#%d ep%d seq%d%s bridge %.0f ms (decode %.0f · sgbm %.0f · reproj %.0f) upstream %.0f ms | %s %s %s",
                 self.n, self.ep, seq_sent, " RESET" if rec["reset"] else "", t_bridge, tm.get("decode_ms", -1),
                 tm.get("sgbm_ms", -1), tm.get("reproject_ms", -1), t_up, verdict, reasons, diag.get("notes") or "")
        return out

    def _exec_feedback(self, raw: dict, policy_obs: dict) -> dict:
        """client 의 raw/exec_prev = [직전 chunk 에서 실행한 step 수, 0 정책 원본 · 1 AG3S · 2 hold] 와 직전 응답으로
        wire.make_exec_feedback 을 만든다 (서버 grasp latch 가 "닫혔고 멈췄다" 를 보고 쥔 물체를 attach 하려면 필요 —
        11-15 shadow 2 재생: 피드백 없음 -> latch 가 latched 에 머물고 들어 올린 블록 근처가 collision).
        측정 개도 = 이번 요청 state (왼 [7], 오른 [15], 1 = 열림). applied = 계획 행 (client 는 step 0.05 rad 로 자르지만
        gripper 는 자르지 않는다)."""
        from AG3S.trajopt import wire
        ep = raw.get("raw/exec_prev")
        if self.prev is None or ep is None:
            return wire.no_exec_feedback("real RB-Y1: first chunk of the episode (no previous chunk)")
        n_done, mode = int(np.asarray(ep).reshape(-1)[0]), int(np.asarray(ep).reshape(-1)[1])
        n_steps = max(n_done, 8) if mode == 2 else max(n_done, 1)
        chunk = self.prev["actions_reference"] if mode == 0 else self.prev["actions"]
        executed = [mode != 2 and k < n_done for k in range(n_steps)]
        rows = chunk[:n_steps]
        planned = np.stack([rows[:, 7], rows[:, 15]], 1).clip(0, 1)
        state = np.asarray(policy_obs["state"], np.float64)
        hold_g = np.array([state[7], state[15]])
        applied = np.where(np.asarray(executed)[:, None], planned, hold_g[None, :])
        arm = np.concatenate([rows[:, 0:7], rows[:, 8:15]], 1)
        fb = wire.make_exec_feedback(
            seq=self.prev["seq"], t_step_start=self.prev["t_step_start"], executed=executed,
            executed_chunk={0: "reference", 1: "refined", 2: "none"}[mode], ipc="ok" if mode != 2 else "unsafe",
            hold_kind=None if mode != 2 else "unsafe", hold_reason=None if mode != 2 else "server safe=False",
            planned_gripper=planned, applied_gripper=applied, applied_arm=arm, measured_gripper=hold_g)
        self.t_step = self.prev["t_step_start"] + n_steps
        return fb

    def reset(self):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, default=8200)
    ap.add_argument("--port", type=int, default=8201)
    ap.add_argument("--calib", default=str(ob.DEFAULT_CALIB))
    ap.add_argument("--conf", default=None, help="ZED SN23282.conf (기본: outputs/calib_raw/board1_1114_v2/... 첫 번째)")
    ap.add_argument("--hand", default=str(ROOT / "integration/rby1/real/calib/results/hand_capsules_v6.json"))  # 2026-11-19: calib v6 짝
    ap.add_argument("--sgbm-scale", type=float, default=0.5,
                    help="SGBM rectified 해상도 배율. 0.5 (기본): 요청당 약 50 ms; 1.0: 약 155 ms (bridge_check README)")
    ap.add_argument("--sgbm-uniqueness", type=int, default=10,
                    help="SGBM uniquenessRatio (기본 10). 2026-11-20 basket_left replay 후보 20")
    ap.add_argument("--head-lr-check", action="store_true",
                    help="head 좌우 시차 일관성 검사 (오른쪽 기준 SGBM 한 번 더, 0.5 배율에서 약 +12 ms): 무늬 없는 손목 · "
                         "카메라 막대의 공중 점을 지운다 (outputs/2026-11-20_rby1_real_basket_left_ag3s §10). 기본 off")
    ap.add_argument("--no-letterbox", action="store_true",
                    help="depth 를 640x480 그대로 (정책 영상이 resize_with_pad 가 아닐 때만)")
    ap.add_argument("--keep-head-if-moved", action="store_true",
                    help="torso/head 가 calibration 자세에서 1° 넘게 벗어나도 zed_left 를 보낸다 (기본: 뺀다)")
    ap.add_argument("--phase", default="approach")
    ap.add_argument("--accept-refined-max-mm", type=float, default=None, metavar="MM",
                    help="데모용 (기본 off): safe=False 라도 사유가 collision · unverified 뿐이고 max_violation <= MM 이면 safe=True 로 바꿔 refined 실행")
    ap.add_argument("--arc-box", default=None, metavar="JSON",
                    help="발표 데모 (기본 off): 쥔 뒤 · 놓은 뒤 refined chunk 에 컵 (box JSON) 을 넘는 언덕 높이 규칙 (demo_avoid.avoid.modify_chunk_arc)")
    ap.add_argument("--no-save-all", action="store_true", help="요청 전체 저장 (오프라인 재생용, 요청당 ~1 MB) 을 끈다")
    ap.add_argument("--crop-box", nargs="+", default=None, metavar="V",
                    help="작업 공간 crop: x0 y0 z0 x1 y1 z1 (base, m) 또는 none. 기본 0.15 -0.8 0.65 1.3 0.8 1.6 (테이블 아래 · 바닥 · 먼 곳 제거)")
    ap.add_argument("--manipulators", nargs="*", default=["right"],
                    help="대상에 닿아도 되는 손 (ag3s/active_manipulators). 빈 목록이면 대상 블록이 장애물이 되어 잡기 chunk 가 HOLD 된다 (pipeline.py:5085-5096)")
    ap.add_argument("--new-episode-gap-s", type=float, default=4.0)
    ap.add_argument("--on-error", choices=("raise", "forward"), default="raise")
    ap.add_argument("--no-check-image", action="store_true")
    ap.add_argument("--cv-threads", type=int, default=2)
    ap.add_argument("--log-dir", default=str(ROOT / "outputs/2026-11-15_rby1_real_ag3s/bridge_logs"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import cv2
    cv2.setNumThreads(a.cv_threads)
    from openpi.serving import websocket_policy_server

    cfg = ob.load_config(a.calib, a.conf, letterbox=not a.no_letterbox, sgbm_scale=a.sgbm_scale,
                         crop_box=(None if a.crop_box == ['none'] else 'default' if a.crop_box is None else ((float(a.crop_box[0]), float(a.crop_box[1]), float(a.crop_box[2])), (float(a.crop_box[3]), float(a.crop_box[4]), float(a.crop_box[5])))),
                         drop_head_if_moved=not a.keep_head_if_moved, sgbm_uniqueness=a.sgbm_uniqueness,
                         head_lr_check=a.head_lr_check)
    log_dir = pathlib.Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    up = websocket_client_policy.WebsocketClientPolicy(host=a.upstream_host, port=a.upstream_port)
    pol = BridgePolicy(up, cfg, log_dir, gap_s=a.new_episode_gap_s, phase=a.phase, manipulators=a.manipulators,
                       on_error=a.on_error, save_first=not a.no_check_image, hand=json.load(open(a.hand)),
                       save_all=not a.no_save_all, accept_mm=a.accept_refined_max_mm,
                       arc_box=a.arc_box)
    log.info("ag3s bridge 0.0.0.0:%d -> %s:%d | sgbm scale %.2f uniq %d lr %s | letterbox %s | calib %s | conf %s | log %s",
             a.port, a.upstream_host, a.upstream_port, a.sgbm_scale, a.sgbm_uniqueness, a.head_lr_check, cfg.letterbox, cfg.calib_path, cfg.conf_path, log_dir)
    websocket_policy_server.WebsocketPolicyServer(policy=pol, host="0.0.0.0", port=a.port, metadata=pol.metadata).serve_forever()


if __name__ == "__main__":
    main()
