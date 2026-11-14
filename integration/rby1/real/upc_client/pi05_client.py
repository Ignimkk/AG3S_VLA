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
        self.q = spec.RIGHT_ARM_START_RAD.copy()
        self.g = spec.RIGHT_GRIPPER_START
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
    log.info("profile %s | prompt %r | left arm hold %s | left gripper raw hold %.3f | start %s", spec.PROFILE, spec.PROMPT,
             np.round(np.degrees(spec.LEFT_ARM_HOLD_RAD), 1).tolist(), spec.LEFT_GRIPPER_RAW_HOLD,
             np.round(np.degrees(spec.RIGHT_ARM_START_RAD), 1).tolist())
    if args.robot == "fake":
        robot, cams = FakeRobot(), FakeCameras()
    elif args.robot == "rby1-lerobot":   # 권장: 수집과 같은 rby1-lerobot Rby1 class
        import robot_io_rby1
        robot = robot_io_rby1.Rby1Lerobot(
            address=args.address, dry_run=args.dry_run,
            zed=args.zed, left_serial=args.left_serial, right_serial=args.right_serial, slow=args.slow)
        cams = robot                     # 같은 객체: close 는 한 번만
    else:                                # rby1_sdk 직접 (그리퍼 driver 미완)
        import robot_io_rby1
        robot = robot_io_rby1.Rby1RightArm(address=args.address, dry_run=args.dry_run)
        cams = robot_io_rby1.Cameras.from_args(args)

    if hasattr(robot, "move_to_start") and not args.no_move_to_start:
        log.info("시작 자세 (학습 데이터 첫 frame 평균) 로 이동: %s", np.round(spec.RIGHT_ARM_START_RAD, 3).tolist())
        robot.move_to_start()

    out_dir = pathlib.Path(args.record_dir) / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"t": [], "q": [], "g": [], "cmd_q": [], "cmd_g": [], "clipped": [], "infer_ms": [], "chunk_first": [],
           "meas_q_right": [], "meas_q_left": [], "meas_grip_raw": []}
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
                q, g = state16[spec.RIGHT_ARM].astype(np.float64), float(state16[spec.RIGHT_GRIPPER])
            else:
                q, g = robot.read()
            obs = make_obs(images, q, g, state16)
            t0 = time.perf_counter()
            chunk = np.asarray(client.infer(obs)["actions"])
            infer_ms = (time.perf_counter() - t0) * 1000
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
            jump = float(np.abs(chunk[0, spec.RIGHT_ARM] - q).max())
            log.info("infer %.0f ms | first-target jump %.3f rad | left idx0-7 drift %.4f",
                     infer_ms, jump, float(np.abs(chunk[:, :8] - obs["state"][:8]).max()))
            if jump > args.jump_abort_rad and not args.dry_run:
                log.error("first target %.3f rad from current pose (> %.3f) -> stop. 시작 자세를 확인할 것 "
                          "(spec.RIGHT_ARM_START_RAD)", jump, args.jump_abort_rad)
                rc = 3
                break
            if jump > args.jump_abort_rad:
                log.warning("dry-run: first-target jump %.3f rad > %.3f (실행이었다면 정지)", jump, args.jump_abort_rad)
            # dry-run 은 로봇이 안 움직이므로 기준을 매번 측정 자세로 (안 그러면 step 제한이 헛되이 걸림)
            ref = q if (last_cmd_q is None or args.dry_run) else last_cmd_q
            for k in range(min(args.exec_steps, spec.ACTION_HORIZON)):
                tick = time.monotonic()
                tq, tg = spec.split_action(chunk[k])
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
                                 ("cmd_g", tg), ("clipped", clipped), ("infer_ms", infer_ms if k == 0 else np.nan),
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
        np.savez_compressed(out_dir / "obs_images_224.npz",
                            **{f"{i:04d}_{k}": v for i, d in enumerate(obs_imgs) for k, v in d.items()})
        summary = {"rc": rc, "stop_reason": stop_reason, "t_gripper_closed": t_closed, "t_gripper_reopened": t_reopened,
                   "video_dropped": None if video is None else video.dropped,
                   "q_is_command_not_measured": bool(getattr(robot, "skip_step_read", False)),
                   "seconds": time.monotonic() - t_start, "n_infer": len(chunks),
                   "n_steps": len(rec["t"]), "n_clipped": int(n_clipped), "args": vars(args),
                   "infer_ms_median": float(np.nanmedian(rec["infer_ms"])) if rec["infer_ms"] else None}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        log.info("saved %s : %s", out_dir, summary)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--profile", choices=("red_block", "basket"), default="red_block",
                    help="과제별 prompt · 왼팔 · 왼 그리퍼 · 시작 자세 (rby1_real_spec.PROFILES)")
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
