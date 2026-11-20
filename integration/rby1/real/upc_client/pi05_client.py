"""실물 RB-Y1 red_block pi0.5 client (UPC 에서 실행). 원격 policy server (SDM) 에 관측을 보내고 action chunk 를 실행한다.

구조 (동기식, 가장 단순하고 안전한 방식):
  관측 (카메라 3 + 오른팔 · 오른 그리퍼) -> server.infer -> chunk (50, 16)
  -> 앞 EXEC_STEPS 개를 15 Hz 로 오른팔 · 오른 그리퍼에 보냄 -> 다시 관측 ...
  추론하는 동안 로봇은 마지막 목표에 머문다. 왼팔 · 왼 그리퍼에는 명령을 보내지 않는다 (학습 데이터에서 상수).

모드:
  --robot fake   로봇 · 카메라 없이 loop 전체를 돈다 (SDM 이나 노트북에서 서버 · 경로 점검)
  --robot rby1   실물. 처음에는 반드시 --dry-run (명령을 보내지 않고 action 과 현재 자세 차이만 기록)

안전장치 (모두 실행 전 검사):
  - chunk 가 (50, 16) 이 아니거나 NaN/Inf 면 정지
  - 첫 목표가 현재 자세에서 --jump-abort-rad 보다 멀면 정지 (시작 자세가 학습 분포 밖이라는 뜻)
  - 매 step 목표 변화를 --max-step-rad 로 자른다 (자른 횟수를 기록)
  - SDK joint limit 으로 clamp (robot_io_rby1 가 제공할 때)
  - Ctrl-C / 예외 -> 현재 자세 hold 후 종료
  - --max-seconds 넘으면 정지

usage (UPC):
  source ~/mk_dev/rby1/collect/env.sh && conda activate rby1_client   # 준비 자세 RBY1_* · vendor rby1-lerobot
  python pi05_client.py --host <노트북 IP> --port 8100 --robot rby1-lerobot --dry-run --max-seconds 20
  python pi05_client.py --host <노트북 IP> --port 8100 --robot rby1-lerobot --exec-steps 10 --max-seconds 60

AG3S 모드 (--ag3s shadow|on, 2026-11-15 추가). SDM 의 AG3S bridge (port 8201 -> serve_safe 8200) 에 붙는다:
  매 요청에 원본 관측 raw/* 를 더 보낸다 (robot.grab_ag3s_raw(), RAW_KEYS_DOC 참고). 기하 (head stereo depth, K, T_base_cam) 는
  SDM bridge 가 calibration v4 로 계산한다. 응답: actions (AG3S 가 고친 것), actions_reference (정책 원본), safe, verdict_reasons.
  shadow: 정책 원본 (actions_reference) 을 실행하고 AG3S 결과 · 판정은 기록만 한다 (로봇 동작은 --ag3s off 와 같다).
  on:     AG3S 의 actions 를 실행한다. safe == False 면 그 chunk 를 실행하지 않고 (자세 유지) 다시 요청한다.
          --ag3s-max-holds 번 연속 hold 면 정지 (rc 4).
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import time

import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy

import rby1_real_spec as spec

log = logging.getLogger("pi05_client")


# ------------------------------------------------------------------------------------------------
# fake 로봇 · 카메라: 목표를 2 frame 늦게 따라가는 1차 모델 (데이터의 action(t) ~= state(t+2) 와 맞춤)
# ------------------------------------------------------------------------------------------------
class FakeRobot:
    joint_limits = None

    def __init__(self) -> None:
        self.q = spec.ACTIVE_START_RAD.copy()
        self.g = spec.ACTIVE_GRIPPER_START
        self._pending: list[tuple[np.ndarray, float]] = []

    def read(self) -> tuple[np.ndarray, float]:
        return self.q.copy(), float(self.g)

    def command(self, q7: np.ndarray, g01: float, dt: float) -> None:
        self._pending.append((q7.copy(), g01))
        if len(self._pending) > spec.ACTION_LEADS_STATE_FRAMES:
            self.q, self.g = self._pending.pop(0)
            self.g = max(self.g, 0.49)  # 블록을 쥐면 0.49 에서 멈춤

    def hold(self) -> None:
        self._pending.clear()

    def close(self) -> None:
        pass

    def grab_ag3s_raw(self) -> dict:
        """시험용 가짜 원본 (규약 RAW_KEYS_DOC 와 같은 key · 형태)."""
        rng = np.random.default_rng(len(self._pending))
        head = rng.integers(0, 256, size=(720, 1280), dtype=np.uint8)
        dep = np.full((480, 640), 600, dtype=np.uint16)
        j24 = np.zeros(24)
        t = time.monotonic()
        return {"raw/head_left": encode_png(head), "raw/head_right": encode_png(head),
                "raw/left_depth": encode_png(dep), "raw/right_depth": encode_png(dep),
                "raw/depth_scale": np.array([0.001, 0.001]), "raw/joints24": j24,
                "raw/gripper_raw": np.zeros(2), "raw/stamps": np.array([t, t, t, t])}


class FakeCameras:
    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)

    def grab(self) -> dict[str, np.ndarray]:
        h, w = spec.TRAIN_IMAGE_HW
        return {name: self.rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8) for name in spec.CAMERAS.values()}

    def close(self) -> None:
        pass


# ------------------------------------------------------------------------------------------------
class VideoRecorder:
    """step 마다 카메라 최신 frame 을 mp4 로 (별도 thread 에서 encode 해 제어 주기를 밀지 않는다)."""

    def __init__(self, out_dir: pathlib.Path, fps: float) -> None:
        import queue
        import threading

        import cv2

        self.cv2, self.q, self.writers, self.out_dir, self.fps = cv2, queue.Queue(maxsize=64), {}, out_dir, fps
        self.dropped = 0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def push(self, frames: dict[str, np.ndarray]) -> None:
        try:
            self.q.put_nowait(frames)
        except Exception:  # noqa: BLE001  (queue full -> drop, 제어가 우선)
            self.dropped += 1

    def _run(self) -> None:
        while True:
            frames = self.q.get()
            if frames is None:
                break
            for name, img in frames.items():
                w = self.writers.get(name)
                if w is None:
                    h, wd = img.shape[:2]
                    w = self.cv2.VideoWriter(str(self.out_dir / f"video_{name}.mp4"),
                                             self.cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (wd, h))
                    self.writers[name] = w
                w.write(self.cv2.cvtColor(img, self.cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        self.q.put(None)
        self.th.join(timeout=30)
        for w in self.writers.values():
            w.release()


RAW_KEYS_DOC = """raw/* (모두 numpy, msgpack_numpy 로 간다). 정책 이미지와 **같은 순간 · 같은 frame** 에서 만든다.
  raw/head_left, raw/head_right : PNG bytes (1-D uint8), ZED 왼 · 오른 눈 흑백 uint8 1280x720 (정책 front 를 자르기 전 raw frame)
  raw/left_depth, raw/right_depth: PNG bytes (1-D uint8), D435i depth uint16 640x480, color 에 align, raw 단위
  raw/depth_scale               : float64 (2,) [left, right] m / 단위
  raw/joints24                  : float64 (24,) rad, rby1 SDK 순서 (sidecar joints24.npy 와 같은 순서)
  raw/gripper_raw               : float64 (2,) (sidecar gripper_raw.npy 와 같은 의미)
  raw/stamps                    : float64 (4,) [t_robot, t_head, t_left, t_right] time.monotonic() 초
client 가 더하는 것: raw/seq int64 (), raw/reset bool (), raw/exec_prev int64 (2,) = [직전 chunk 에서 실행한 step 수, 무엇을 실행했나 0 정책 원본 · 1 AG3S · 2 hold]
"""


def encode_png(img: np.ndarray, level: int = 1) -> np.ndarray:
    import cv2
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, level])
    if not ok:
        raise RuntimeError("png encode 실패")
    return np.frombuffer(buf.tobytes(), dtype=np.uint8)


def make_obs(images_hwc: dict[str, np.ndarray], q7: np.ndarray, g01: float,
             state16: np.ndarray | None = None) -> dict:
    h, w = spec.MODEL_IMAGE_HW
    imgs = {}
    for name in spec.CAMERAS.values():
        img = images_hwc[name]
        assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8, (name, img.shape, img.dtype)
        small = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, h, w))
        imgs[name] = np.ascontiguousarray(small.transpose(2, 0, 1))  # CHW (AlohaInputs 가 HWC 로 되돌림)
    state = spec.policy_state(q7, g01) if state16 is None else np.asarray(state16, dtype=np.float32)
    return {"images": imgs, "state": state, "prompt": spec.PROMPT}


def run(args: argparse.Namespace) -> int:
    spec.use_profile(args.profile)
    if spec.ACTIVE == "right":
        log.info("profile %s | prompt %r | 움직이는 팔 right | left arm hold %s | left gripper raw hold %.3f | start %s",
                 spec.PROFILE, spec.PROMPT, np.round(np.degrees(spec.LEFT_ARM_HOLD_RAD), 1).tolist(), spec.LEFT_GRIPPER_RAW_HOLD,
                 np.round(np.degrees(spec.ACTIVE_START_RAD), 1).tolist())
    else:
        log.info("profile %s | prompt %r | 움직이는 팔 left (그리퍼 뒤집지 않음) | right arm hold %s | right gripper hold %.3f | start %s",
                 spec.PROFILE, spec.PROMPT, np.round(np.degrees(spec.RIGHT_ARM_HOLD_RAD), 1).tolist(), spec.RIGHT_GRIPPER_HOLD,
                 np.round(np.degrees(spec.ACTIVE_START_RAD), 1).tolist())
        if args.ag3s != "off":
            # 2026-11-20: SDM bridge 는 `--manipulators left` (+ `--head-lr-check`), 서버는 RBY1_PROFILE=basket_left 로 띄운다.
            # raw/* (head 좌우 · 양 손목 depth · joints24 · gripper_raw) 는 손과 무관하다. 손 모델 v6 은 좌우 모두 있다.
            log.warning("AG3S %s · 왼손: SDM bridge 가 --manipulators left 로 떠 있어야 한다 (오른손 기본이면 잡을 컵이 장애물)",
                        args.ag3s)
        if args.robot == "rby1":
            raise SystemExit("왼손 profile 은 --robot rby1-lerobot 또는 fake 만 (Rby1RightArm 은 오른팔 전용)")
    if args.robot == "fake":
        robot, cams = FakeRobot(), FakeCameras()
    elif args.robot == "rby1-lerobot":   # 권장: 수집과 같은 rby1-lerobot Rby1 class
        import robot_io_rby1
        robot = robot_io_rby1.Rby1Lerobot(
            address=args.address, dry_run=args.dry_run,
            zed=args.zed, left_serial=args.left_serial, right_serial=args.right_serial, slow=args.slow,
            ag3s_raw=(args.ag3s != "off"))   # UPC: --ag3s 일 때만 depth · raw hook (off 면 지금과 같음)
        cams = robot                     # 같은 객체: close 는 한 번만
        if args.ag3s != "off" and not hasattr(robot, "grab_ag3s_raw"):
            raise SystemExit("--ag3s 에는 robot.grab_ag3s_raw() 가 필요하다 (robot_io_rby1.Rby1Lerobot)")
    else:                                # rby1_sdk 직접 (그리퍼 driver 미완)
        import robot_io_rby1
        robot = robot_io_rby1.Rby1RightArm(address=args.address, dry_run=args.dry_run)
        cams = robot_io_rby1.Cameras.from_args(args)

    if hasattr(robot, "move_to_start") and not args.no_move_to_start:
        log.info("시작 자세 (학습 데이터 첫 frame 평균, %s 팔) 로 이동: %s", spec.ACTIVE, np.round(spec.ACTIVE_START_RAD, 3).tolist())
        robot.move_to_start()

    out_dir = pathlib.Path(args.record_dir) / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"t": [], "q": [], "g": [], "cmd_q": [], "cmd_g": [], "cmd_g_policy": [], "clipped": [], "infer_ms": [], "chunk_first": [],
           "meas_q_right": [], "meas_q_left": [], "meas_grip_raw": []}
    ag3s_rec = {"chunks_ag3s": [], "chunks_ref": [], "safe": [], "exec_mode": [], "raw_bytes": [], "raw_ms": [],
                "reasons": [], "server_timing": []}
    exec_prev = np.array([0, 0], dtype=np.int64)
    n_holds = 0
    n_req = 0
    chunks, obs_imgs, obs_state, obs_t = [], [], [], []
    frames_dir = out_dir / "frames_full"
    if args.save_full_images:
        frames_dir.mkdir(exist_ok=True)
    video = None
    if args.video and hasattr(robot, "latest_frames"):
        try:
            video = VideoRecorder(out_dir, spec.FPS / args.slow)
        except Exception as e:  # noqa: BLE001
            log.warning("video 기록 끔: %r", e)
    stop_reason = "max_seconds"
    t_closed = t_reopened = None
    settle_log: list[list[float]] = []
    grip_latch = spec.GripperLatch(args.gripper_close_below, args.gripper_open_above) if args.gripper_latch else None
    if grip_latch is not None:
        log.info("그리퍼 이진화 켬: 명령 < %.2f 이면 %.2f 넘게 열 때까지 0 (완전 닫힘)", grip_latch.close_below, grip_latch.open_above)

    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    log.info("server metadata: %s", client.get_server_metadata())

    period = 1.0 / spec.FPS * args.slow
    t_start = time.monotonic()
    last_cmd_q: np.ndarray | None = None
    n_clipped = 0
    rc = 0
    try:
        while time.monotonic() - t_start < args.max_seconds:
            images = cams.grab()
            state16 = robot.policy_state16() if hasattr(robot, "policy_state16") else None
            if state16 is not None:
                q, g = state16[spec.ACTIVE_ARM].astype(np.float64), float(state16[spec.ACTIVE_GRIPPER])
            else:
                q, g = robot.read()
            obs = make_obs(images, q, g, state16)
            if args.ag3s != "off":
                t_raw = time.perf_counter()
                raw = robot.grab_ag3s_raw()          # grab() 과 같은 관측 순간 (UPC 구현 규약)
                obs.update(raw)
                obs["raw/seq"] = np.int64(n_req)
                obs["raw/reset"] = np.bool_(n_req == 0)
                obs["raw/exec_prev"] = exec_prev.copy()
                ag3s_rec["raw_ms"].append((time.perf_counter() - t_raw) * 1000)
                ag3s_rec["raw_bytes"].append(int(sum(np.asarray(v).nbytes for k, v in raw.items())))
            t0 = time.perf_counter()
            resp = client.infer(obs)
            n_req += 1
            infer_ms = (time.perf_counter() - t0) * 1000
            chunk = np.asarray(resp["actions"])
            exec_mode = 0
            if args.ag3s != "off":
                ref = np.asarray(resp.get("actions_reference", resp["actions"]))
                safe = resp.get("safe", None)
                safe_b = None if safe is None else bool(np.asarray(safe))
                reasons = resp.get("verdict_reasons", [])
                ag3s_rec["chunks_ag3s"].append(np.asarray(resp["actions"], dtype=np.float32))
                ag3s_rec["chunks_ref"].append(ref.astype(np.float32))
                ag3s_rec["safe"].append(np.nan if safe_b is None else float(safe_b))
                ag3s_rec["reasons"].append(json.dumps(reasons, default=str, ensure_ascii=False))
                ag3s_rec["server_timing"].append(json.dumps(resp.get("server_timing", {}), default=str))
                dev = float(np.abs(np.asarray(resp["actions"])[:args.exec_steps, spec.ACTIVE_ARM]
                                   - ref[:args.exec_steps, spec.ACTIVE_ARM]).max())
                log.info("AG3S safe=%s | ag3s vs policy (exec steps) max %.3f rad | reasons %s | raw %.0f ms %.1f MB",
                         safe_b, dev, reasons, ag3s_rec["raw_ms"][-1], ag3s_rec["raw_bytes"][-1] / 1e6)
                if args.ag3s == "shadow":
                    chunk, exec_mode = ref, 0
                elif safe_b is False:
                    n_holds += 1
                    ag3s_rec["exec_mode"].append(2)
                    exec_prev = np.array([0, 2], dtype=np.int64)
                    log.warning("AG3S safe=False -> hold (%d 연속)", n_holds)
                    if n_holds >= args.ag3s_max_holds:
                        log.error("hold %d 번 연속 -> 정지", n_holds)
                        rc, stop_reason = 4, "ag3s_hold"
                        break
                    robot.hold()
                    time.sleep(args.ag3s_hold_wait_s)
                    continue
                else:
                    chunk, exec_mode = np.asarray(resp["actions"]), 1
                n_holds = 0
                ag3s_rec["exec_mode"].append(exec_mode)
            if chunk.shape != (spec.ACTION_HORIZON, 16) or not np.isfinite(chunk).all():
                log.error("bad chunk shape=%s finite=%s -> stop", chunk.shape, np.isfinite(chunk).all())
                rc = 2
                break
            chunks.append(chunk.astype(np.float32))
            obs_imgs.append({k: v for k, v in obs["images"].items()})
            obs_state.append(np.asarray(obs["state"], dtype=np.float32))
            obs_t.append(time.monotonic() - t_start)
            if args.save_full_images:
                from PIL import Image
                for name, img in images.items():
                    Image.fromarray(img).save(frames_dir / f"{len(chunks) - 1:04d}_{name}.jpg", quality=90)
            jump = float(np.abs(chunk[0, spec.ACTIVE_ARM] - q).max())
            log.info("infer %.0f ms | first-target jump %.3f rad | idle (반대쪽) drift %.4f",
                     infer_ms, jump, float(np.abs(chunk[:, spec.IDLE_DIMS] - obs["state"][spec.IDLE_DIMS]).max()))
            if jump > args.jump_abort_rad and not args.dry_run:
                log.error("first target %.3f rad from current pose (> %.3f) -> stop. 시작 자세를 확인할 것 "
                          "(spec.ACTIVE_START_RAD)", jump, args.jump_abort_rad)
                rc = 3
                break
            if jump > args.jump_abort_rad:
                log.warning("dry-run: first-target jump %.3f rad > %.3f (실행이었다면 정지)", jump, args.jump_abort_rad)
            # dry-run 은 로봇이 안 움직이므로 기준을 매번 측정 자세로 (안 그러면 step 제한이 헛되이 걸림)
            ref = q if (last_cmd_q is None or args.dry_run) else last_cmd_q
            for k in range(min(args.exec_steps, spec.ACTION_HORIZON)):
                tick = time.monotonic()
                tq, tg = spec.split_action(chunk[k])
                tg_policy = tg
                if grip_latch is not None:
                    was = grip_latch.closed
                    tg = grip_latch(tg)
                    if grip_latch.closed != was:
                        log.info("그리퍼 이진화: %s (정책 %.3f)", "닫힘 유지 시작" if grip_latch.closed else "열림", tg_policy)
                if robot.joint_limits is not None:
                    tq = np.clip(tq, robot.joint_limits[0], robot.joint_limits[1])
                step = np.clip(tq - ref, -args.max_step_rad, args.max_step_rad)
                clipped = bool(np.any(step != tq - ref))
                n_clipped += clipped
                tq = ref + step
                robot.command(tq, tg, period)
                ref = tq
                last_cmd_q = tq
                # 실물 lerobot backend 는 get_observation 이 카메라까지 읽어 느리므로 step 안에서는 명령값만 기록한다
                qm, gm = (tq, tg) if getattr(robot, "skip_step_read", False) else robot.read()
                meas = robot.read_measured() if hasattr(robot, "read_measured") else None
                now = time.monotonic() - t_start
                for key, val in (("t", now), ("q", qm), ("g", gm), ("cmd_q", tq),
                                 ("cmd_g", tg), ("cmd_g_policy", tg_policy), ("clipped", clipped), ("infer_ms", infer_ms if k == 0 else np.nan),
                                 ("chunk_first", k == 0),
                                 ("meas_q_right", np.full(7, np.nan) if meas is None else meas["q_right"]),
                                 ("meas_q_left", np.full(7, np.nan) if meas is None else meas["q_left"]),
                                 ("meas_grip_raw", np.full(2, np.nan) if meas is None or meas["grip_raw"] is None
                                  else np.resize(meas["grip_raw"], 2))):
                    rec[key].append(val)
                if video is not None:
                    fr = robot.latest_frames()
                    if fr is not None:
                        video.push(fr)
                # 과제 끝 판정: 그리퍼를 닫았다가 (명령 < 0.5) 다시 연 (> 0.9) 뒤 N 초가 지나면 정지
                if tg < 0.5 and t_closed is None:
                    t_closed = now
                if t_closed is not None and t_reopened is None and tg > 0.9:
                    t_reopened = now
                    log.info("그리퍼 다시 엶 (닫음 %.1f s -> 엶 %.1f s)", t_closed, t_reopened)
                time.sleep(max(0.0, period - (time.monotonic() - tick)))
            exec_prev = np.array([min(args.exec_steps, spec.ACTION_HORIZON), exec_mode], dtype=np.int64)
            # 그리퍼가 움직이는 도중에는 새 관측을 찍지 않는다 (닫히는 도중 관측 -> 정책이 반쯤 연 명령부터 내 컵을 놓음)
            if args.gripper_settle_wait_s > 0 and not args.dry_run and hasattr(robot, "read_measured"):
                n_exec = min(args.exec_steps, spec.ACTION_HORIZON)
                gi = 0 if spec.ACTIVE == "right" else 1
                if spec.gripper_in_transit(rec["cmd_g"][-n_exec:], [m[gi] for m in rec["meas_grip_raw"][-n_exec:]]):
                    def _read_g(_gi=gi):
                        m = robot.read_measured()
                        return None if m is None or m["grip_raw"] is None else float(np.resize(m["grip_raw"], 2)[_gi])
                    waited, settled = spec.wait_gripper_settled(_read_g, max_s=args.gripper_settle_wait_s)
                    settle_log.append([time.monotonic() - t_start, waited, float(settled)])
                    log.info("그리퍼 멈춤 대기 %.2f s (%s)", waited, "멈춤" if settled else "시간 초과")
            if args.stop_after_release_s > 0 and t_reopened is not None and \
                    time.monotonic() - t_start - t_reopened >= args.stop_after_release_s:
                stop_reason = "released"
                log.info("놓은 뒤 %.1f s 지남 -> 정지 (과제 끝으로 판정)", args.stop_after_release_s)
                break
    except KeyboardInterrupt:
        log.warning("Ctrl-C -> hold")
        rc = 130
        stop_reason = "ctrl_c"
    except Exception:
        log.exception("error -> hold")
        rc = 1
        stop_reason = "error"
    finally:
        try:
            robot.hold()
        finally:
            robot.close()
            if cams is not robot:
                cams.close()
            if video is not None:
                video.close()
        np.savez_compressed(out_dir / "rollout.npz", **{k: np.asarray(v) for k, v in rec.items()},
                            chunks=np.asarray(chunks), obs_state=np.asarray(obs_state), obs_t=np.asarray(obs_t))
        if args.ag3s != "off":
            np.savez_compressed(out_dir / "ag3s.npz", **{k: np.asarray(v) for k, v in ag3s_rec.items()})
        np.savez_compressed(out_dir / "obs_images_224.npz",
                            **{f"{i:04d}_{k}": v for i, d in enumerate(obs_imgs) for k, v in d.items()})
        summary = {"rc": rc, "stop_reason": stop_reason, "t_gripper_closed": t_closed, "t_gripper_reopened": t_reopened,
                   "video_dropped": None if video is None else video.dropped,
                   "q_is_command_not_measured": bool(getattr(robot, "skip_step_read", False)),
                   "seconds": time.monotonic() - t_start, "n_infer": len(chunks),
                   "n_steps": len(rec["t"]), "n_clipped": int(n_clipped), "args": vars(args),
                   "gripper_settle_waits": settle_log,
                   "infer_ms_median": float(np.nanmedian(rec["infer_ms"])) if rec["infer_ms"] else None,
                   "ag3s": None if args.ag3s == "off" else {
                       "mode": args.ag3s, "n_resp": len(ag3s_rec["safe"]),
                       "n_unsafe": int(np.sum(np.asarray(ag3s_rec["safe"]) == 0)) if ag3s_rec["safe"] else 0,
                       "n_exec_ag3s": int(np.sum(np.asarray(ag3s_rec["exec_mode"]) == 1)) if ag3s_rec["exec_mode"] else 0,
                       "n_hold": int(np.sum(np.asarray(ag3s_rec["exec_mode"]) == 2)) if ag3s_rec["exec_mode"] else 0,
                       "raw_ms_median": float(np.median(ag3s_rec["raw_ms"])) if ag3s_rec["raw_ms"] else None,
                       "raw_mb_median": float(np.median(ag3s_rec["raw_bytes"])) / 1e6 if ag3s_rec["raw_bytes"] else None}}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        log.info("saved %s : %s", out_dir, summary)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--profile", choices=tuple(spec.PROFILES), default="red_block",
                    help="과제별 prompt · 움직이는 팔 · 반대쪽 고정값 · 시작 자세 (rby1_real_spec.PROFILES). basket_left = 왼손")
    ap.add_argument("--robot", choices=("fake", "rby1-lerobot", "rby1"), default="fake",
                    help="rby1-lerobot (권장, 수집과 같은 Rby1 class) / rby1 (rby1_sdk 직접, 그리퍼 미완)")
    ap.add_argument("--no-move-to-start", action="store_true", help="시작 자세 이동을 건너뛴다")
    ap.add_argument("--address", default="192.168.30.1:50051", help="RB-Y1 gRPC 주소 (UPC 에서는 보통 이 값)")
    ap.add_argument("--dry-run", action="store_true", help="실물: 명령을 보내지 않는다 (관측 · 추론 · 기록만)")
    ap.add_argument("--exec-steps", type=int, default=10, help="chunk 에서 실행할 step 수 (10 = 0.67 s)")
    ap.add_argument("--slow", type=float, default=1.0, help="실행 주기 배율 (2.0 = 절반 속도). 처음 시험용")
    ap.add_argument("--max-step-rad", type=float, default=0.05, help="step 당 joint 변화 상한 (0.05 rad @15 Hz = 0.75 rad/s)")
    ap.add_argument("--jump-abort-rad", type=float, default=0.25, help="첫 목표가 현재 자세에서 이보다 멀면 정지")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--stop-after-release-s", type=float, default=6.0,
                    help="그리퍼를 닫았다 다시 연 뒤 이 시간이 지나면 정지 (0 = 끔)")
    ap.add_argument("--save-full-images", action=argparse.BooleanOptionalAction, default=True,
                    help="추론마다 원본 해상도 이미지 3장을 JPEG 로 저장 (frames_full/)")
    ap.add_argument("--video", action="store_true", help="step 마다 카메라 최신 frame 을 mp4 로 (rby1-lerobot)")
    ap.add_argument("--zed", default="/dev/v4l/by-id/usb-Technologies__Inc._ZED-video-index0",
                    help="rby1-lerobot: front ZED 장치 (번호가 바뀌므로 by-id 경로)")
    ap.add_argument("--left-serial", default="215222079577", help="rby1-lerobot: left 손목 D435i")
    ap.add_argument("--right-serial", default="045322074647", help="rby1-lerobot: right 손목 D435i")
    ap.add_argument("--record-dir", default="rollouts")
    ap.add_argument("--gripper-latch", action="store_true",
                    help="그리퍼 이진화 (기본 off): 정책이 --gripper-close-below 아래로 닫으면 --gripper-open-above 넘게 열 때까지 "
                         "0 (완전 닫힘) 을 보낸다. 11-20 실물 실패의 공통 원인 = 쥔 동안 0.1-0.45 덜 닫힘 명령")
    ap.add_argument("--gripper-close-below", type=float, default=0.5)
    ap.add_argument("--gripper-settle-wait-s", type=float, default=0.0,
                    help="chunk 실행 끝에 그리퍼가 움직이는 중이면 멈출 때까지 최대 이 시간 (s) 기다린 뒤 다음 관측을 찍는다 "
                         "(0 = 끔, 권장 1.5). 닫히는 도중 관측 -> 다시 열기 실패를 막는다")
    ap.add_argument("--gripper-open-above", type=float, default=0.6)
    ap.add_argument("--ag3s", choices=("off", "shadow", "on"), default="off",
                    help="off: 지금과 같음 / shadow: 원본 관측을 보내 AG3S 판정만 기록, 정책 원본 실행 / on: AG3S action 실행")
    ap.add_argument("--ag3s-max-holds", type=int, default=5, help="on: safe=False 연속 이 횟수면 정지")
    ap.add_argument("--ag3s-hold-wait-s", type=float, default=0.3, help="on: hold 뒤 다시 요청하기 전 대기")
    # 카메라 인자는 robot_io_rby1.Cameras.add_args 가 더한다 (실물 모드에서만 의미 있음)
    try:
        import robot_io_rby1
        robot_io_rby1.Cameras.add_args(ap)
    except ImportError:
        pass
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
