"""UPC 하드웨어 계층: RB-Y1 오른팔 (rby1_sdk) · 오른 그리퍼 · 카메라 3대.

pi05_client.py 가 쓰는 interface:
  robot.read() -> (q7 rad ndarray, gripper01 float)      # 오른팔 · 오른 그리퍼 측정값
  robot.command(q7, gripper01, dt)                        # 오른팔 절대 목표 · 그리퍼 0-1 (0 닫힘)
  robot.hold() / robot.close()
  robot.joint_limits = (lower7, upper7) 또는 None
  cams.grab() -> {"cam_high": HWC uint8 RGB, "cam_left_wrist": ..., "cam_right_wrist": ...}

SDK 호출은 RainbowRobotics/rby1-sdk 의 python 예제를 따른다:
  00_helper.py (power/servo/control manager), 32_command_stream.py (command stream),
  35_leader_arm_teleop_with_monitor.py (BodyComponentBasedCommandBuilder, joint limit, gripper Dynamixel).
주의: 아래 SDK 호출은 SDM 에서 실행해 보지 못했다 (rby1_sdk 없음). UPC 에서 --dry-run 으로 먼저 확인한다.
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np

import rby1_real_spec as spec

log = logging.getLogger("robot_io_rby1")


# ------------------------------------------------------------------------------------------------
# 오른팔
# ------------------------------------------------------------------------------------------------
class Rby1RightArm:
    def __init__(self, address: str, dry_run: bool, model: str = "a", hold_time_s: float = 1.0,
                 min_time_scale: float = 1.0) -> None:
        import rby1_sdk as rby  # UPC 에만 있다

        self.rby = rby
        self.dry_run = dry_run
        self.hold_time_s = hold_time_s
        self.min_time_scale = min_time_scale
        self.robot = rby.create_robot(address, model)
        if not self.robot.connect():
            raise RuntimeError(f"rby1 connect 실패: {address}")
        self.model = self.robot.model()
        self.ra = np.asarray(self.model.right_arm_idx)
        assert len(self.ra) == 7, self.ra

        dyn = self.robot.get_dynamics()
        st = dyn.make_state([], self.model.robot_joint_names)
        lo = np.asarray(dyn.get_limit_q_lower(st))[self.ra]
        hi = np.asarray(dyn.get_limit_q_upper(st))[self.ra]
        margin = np.deg2rad(2.0)
        self.joint_limits = (lo + margin, hi - margin)
        log.info("right arm idx %s, limits lo %s hi %s", self.ra.tolist(), np.round(lo, 3), np.round(hi, 3))

        self.stream = None
        if not dry_run:
            if not self.robot.is_power_on(".*"):
                self.robot.power_on(".*")
            self.robot.servo_on(".*")
            self.robot.reset_fault_control_manager()
            self.robot.enable_control_manager()
            self.stream = self.robot.create_command_stream(priority=1)

        self.gripper = RightGripper(dry_run=dry_run)

    def read(self) -> tuple[np.ndarray, float]:
        state = self.robot.get_state()
        q = np.asarray(state.position)[self.ra].astype(np.float64)
        return q, self.gripper.read01()

    def _arm_command(self, q7: np.ndarray, min_time: float):
        rby = self.rby
        arm = (rby.JointPositionCommandBuilder()
               .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(self.hold_time_s))
               .set_minimum_time(min_time)
               .set_position(np.asarray(q7, dtype=np.float64)))
        body = rby.BodyComponentBasedCommandBuilder().set_right_arm_command(arm)
        return rby.RobotCommandBuilder().set_command(rby.ComponentBasedCommandBuilder().set_body_command(body))

    def command(self, q7: np.ndarray, gripper01: float, dt: float) -> None:
        if self.dry_run:
            return
        self.stream.send_command(self._arm_command(q7, dt * self.min_time_scale))
        self.gripper.command01(gripper01)

    def hold(self) -> None:
        if self.dry_run or self.stream is None:
            return
        q, _ = self.read()
        try:
            self.stream.send_command(self._arm_command(q, 0.5))
            time.sleep(0.5)
        finally:
            self.stream.cancel()
            self.stream = None

    def close(self) -> None:
        self.gripper.close()


# ------------------------------------------------------------------------------------------------
# 권장 backend: 수집에 쓴 rby1-lerobot Rby1 class 그대로 (UPC ~/mk_dev/rby1/vendor/rby1-lerobot, 6d9c619 + 패치).
# UPC Claude 확인 (2026-11-14 12:4x):
#   - 수집: collect/record.sh red_block, --dataset.fps=15, --robot.type=rby1 --robot.action_mode=joint
#     --robot.use_impedance=false --robot.move_to_ready_on_connect=true, teleop rby1_leader_arm.
#   - feature key 는 `.pos` 가 없다 (right_arm_0 … right_gripper_0). upstream dev 의 `.pos` 이름과 다르다.
#     -> 실행 때 robot.action_features 를 보고 접미사를 정한다.
#   - 카메라: front = ZED 왼쪽 눈 (ZedLeftCameraConfig, 2560x720@15 -> 4:3 crop -> 640x480),
#     left = D435i 215222079577, right = D435i 045322074647, 640x480@15, RGB.
#   - 그리퍼: obs right_gripper_0 = 1 - hw (1 = 열림), left_gripper_0 = hw (뒤집지 않음 -> 변환 때 1 - x).
#     명령 right 는 rby1.py 가 1 - action 으로 바꿔 보낸다 -> 데이터 규약 (1 = 열림) 그대로 보낸다.
#   - connect(): 전원 · servo · control manager · tool flange 12V · 양쪽 그리퍼 homing, 그리고
#     move_to_ready_on_connect=True 면 준비 자세 (torso · head · 양팔) 로 이동. 준비 자세 값은
#     vendor constants.py 가 import 때 RBY1_* 환경변수에서 읽는다 -> **collect/env.sh 를 source 한 shell 에서 실행**.
#   - 왼팔: 수집 때처럼 use_left_arm=True, 준비 자세 상수를 매 step 보낸다. 왼 그리퍼 key 는 보내지 않는다 (현재값 유지).
# ------------------------------------------------------------------------------------------------
DEFAULT_ZED = "/dev/v4l/by-id/usb-Technologies__Inc._ZED-video-index0"
DEFAULT_LEFT_SERIAL = "215222079577"
DEFAULT_RIGHT_SERIAL = "045322074647"


def _install_ag3s_hooks():
    """collect/sidecar.py (11-14 sidecar 수집) 의 카메라 · 로봇 메모리 패치를 건다. 설치된 lerobot · vendor 파일은 그대로."""
    import os
    import sys
    cdir = os.environ.get("COLLECT_DIR") or os.path.expanduser("~/mk_dev/rby1/collect")
    if cdir not in sys.path:
        sys.path.insert(0, cdir)
    os.environ["SIDECAR"] = "1"
    import sidecar
    sc = sidecar.get()
    sc.enabled = True
    sc.install()
    log.info("AG3S 원본: sidecar hook 설치 (depth align · ZED raw · joints24 · gripper_raw), 노출 고정 %s", sc.fix_exposure)
    return sc


def _encode_png():
    """pi05_client.encode_png (실행 중인 것이 있으면 그것)."""
    import sys
    fn = getattr(sys.modules.get("__main__"), "encode_png", None)
    if fn is None:
        import pi05_client
        fn = pi05_client.encode_png
    return fn


class Rby1Lerobot:
    """robot interface + cameras interface 를 한 객체로 제공한다 (get_observation 이 둘을 같이 준다)."""

    CAM_KEYS = {"front": "cam_high", "left": "cam_left_wrist", "right": "cam_right_wrist"}
    skip_step_read = True

    def __init__(self, address: str, dry_run: bool, zed: str = DEFAULT_ZED,
                 left_serial: str = DEFAULT_LEFT_SERIAL, right_serial: str = DEFAULT_RIGHT_SERIAL,
                 fps: int = int(spec.FPS), slow: float = 1.0, ag3s_raw: bool = False) -> None:
        import dataclasses
        import os

        if not any(k.startswith("RBY1_READY") for k in os.environ):
            raise SystemExit("RBY1_READY_* 환경변수가 없다: 먼저 `source ~/mk_dev/rby1/collect/env.sh` "
                             "(준비 자세 · torso · head 값이 수집과 달라진다)")
        # AG3S 원본 (--ag3s): 11-14 수집 sidecar 의 메모리 패치를 connect 전에 건다 (UPC 2026-11-15).
        #   D435i 에 depth 스트림 + rs.align(color), ZED crop 전 raw frame 참조, get_state 전체(24) · 그리퍼 엔코더 · 시각.
        #   정책 영상(ZED crop · D435i color)은 그대로 (sidecar 시험: crop bit 일치, color 15 fps). FIX_EXPOSURE=1 이면 수집 고정값.
        self._sc = _install_ag3s_hooks() if ag3s_raw else None
        from lerobot_robot_rby1 import Rby1, Rby1Config
        from lerobot_robot_rby1.zed_camera import ZedLeftCameraConfig
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig

        h, w = spec.TRAIN_IMAGE_HW
        cams = {
            "front": ZedLeftCameraConfig(index_or_path=zed, width=2560, height=720, fps=fps),
            "left": RealSenseCameraConfig(serial_number_or_name=left_serial, fps=fps, width=w, height=h),
            "right": RealSenseCameraConfig(serial_number_or_name=right_serial, fps=fps, width=w, height=h),
        }
        want = dict(address=address, action_mode="joint", use_impedance=False, move_to_ready_on_connect=True,
                    use_right_arm=True, use_left_arm=True, use_gripper=True, use_torso=False,
                    use_mobile_base=False, cameras=cams)
        if slow != 1.0:
            # command() 는 dt 를 쓰지 않고 plugin 의 normal_min_time (수집 0.07 s) 으로 보낸다. --slow 면 주기가 길어져
            # 빨리 가서 멈추기를 반복하므로 (UPC Claude 지적) min_time 을 실행 주기에 맞춘다.
            want["normal_min_time"] = slow / spec.FPS
        names = {f.name for f in dataclasses.fields(Rby1Config)}
        kw = {k: v for k, v in want.items() if k in names}
        skipped = sorted(set(want) - set(kw))
        if skipped:
            log.warning("Rby1Config 에 없는 필드라 넘기지 않음: %s", skipped)
        self.dry_run = dry_run
        self.robot = Rby1(Rby1Config(**kw))
        feats = list(self.robot.action_features)
        self.sfx = ".pos" if "right_arm_0.pos" in feats else ""
        need = [f"right_arm_{i}{self.sfx}" for i in range(7)] + [f"left_arm_{i}{self.sfx}" for i in range(7)] \
            + [f"right_gripper_0{self.sfx}", f"left_gripper_0{self.sfx}"]
        missing = [k for k in need if k not in feats]
        if missing:
            raise SystemExit(f"action_features 에 없는 key: {missing} (있는 것: {feats})")
        log.info("Rby1.connect(): 전원 · servo · 그리퍼 homing (~6 s) · 준비 자세 이동 (~5 s) — 로봇이 움직인다")
        self.robot.connect()
        self.joint_limits = None   # Rby1 이 관절 한계로 clip 한다
        self._obs = None
        self._fresh = False

    def _k(self, name: str) -> str:
        return f"{name}{self.sfx}"

    def _observe(self) -> dict:
        self._obs = self.robot.get_observation()
        return self._obs

    def _cached_or_new(self) -> dict:
        o = self._obs if self._fresh else self._observe()
        self._fresh = False
        return o

    # robot interface
    def read(self) -> tuple[np.ndarray, float]:
        """움직이는 팔 (spec.ACTIVE) 의 관절 · 그리퍼. 그리퍼는 정책 규약 (1 = 열림): right 는 vendor 가 뒤집어 주고,
        left 는 ACTIVE == "left" profile 에서만 쓰며 그 데이터는 원본이 이미 정책 규약 (spec.LEFT_GRIPPER_FLIPPED=False)."""
        o = self._cached_or_new()
        side = spec.ACTIVE
        q = np.array([o[self._k(f"{side}_arm_{i}")] for i in range(7)], dtype=np.float64)
        return q, float(o[self._k(f"{side}_gripper_0")])

    def policy_state16(self) -> np.ndarray:
        """수집 순서 16D (측정값) -> policy state. read() 와 같은 관측을 쓴다 (grab -> policy_state16 순서)."""
        o = self._cached_or_new()
        real16 = np.array([o[self._k(f"right_arm_{i}")] for i in range(7)]
                          + [o[self._k(f"left_arm_{i}")] for i in range(7)]
                          + [o[self._k("right_gripper_0")], o[self._k("left_gripper_0")]], dtype=np.float32)
        return spec.real_to_policy_state(real16)

    def command(self, q7: np.ndarray, gripper01: float, dt: float) -> None:
        if self.dry_run:
            return
        self.robot.send_action(self._action(q7, gripper01))

    def _action(self, q7: np.ndarray, gripper01: float) -> dict:
        """움직이는 팔 = q7 · gripper01, 반대쪽 = profile 의 수집 상태 (명령 dict 는 수집 때 send_action 에 간 값과 같은 규약)."""
        if spec.ACTIVE == "right":
            act = {self._k(f"right_arm_{i}"): float(q7[i]) for i in range(7)}
            act.update({self._k(f"left_arm_{i}"): float(spec.LEFT_ARM_HOLD_RAD[i]) for i in range(7)})
            act[self._k("right_gripper_0")] = float(gripper01)
            act[self._k("left_gripper_0")] = float(spec.LEFT_GRIPPER_RAW_HOLD)   # profile 의 수집 원본값 (red_block 0.002, basket 0.999)
        else:   # basket_left: 왼팔 · 왼 그리퍼 (정책값 = 명령값), 오른팔 준비 자세 · 오른 그리퍼 열림 1.0
            act = {self._k(f"left_arm_{i}"): float(q7[i]) for i in range(7)}
            act.update({self._k(f"right_arm_{i}"): float(spec.RIGHT_ARM_HOLD_RAD[i]) for i in range(7)})
            act[self._k("left_gripper_0")] = float(gripper01)
            act[self._k("right_gripper_0")] = float(spec.RIGHT_GRIPPER_HOLD)
        return act

    def move_to_start(self, seconds: float = 8.0) -> None:
        """준비 자세 (= 뺀 ep000 시작 자세) -> 시작 자세 (데이터 첫 frame 평균). policy 명령이 아닌 준비 동작이라
        --dry-run 에서도 한다 (dry-run 관측도 학습 분포 안에서 보려고). 첫 send_action 부터 startup ramp
        (minimum_time 5.0 -> 0.07 s, 5 s) 가 걸려 천천히 간다."""
        q0, _ = self.read()
        log.info("시작 자세로 이동 (%s 팔): 현재와 차이 max %.3f rad", spec.ACTIVE, float(np.abs(q0 - spec.ACTIVE_START_RAD).max()))
        act = self._action(spec.ACTIVE_START_RAD, spec.ACTIVE_GRIPPER_START)
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            self.robot.send_action(act)
            time.sleep(1.0 / spec.FPS)
        self._fresh = False
        q1, g1 = self.read()
        err = float(np.abs(q1 - spec.ACTIVE_START_RAD).max())
        log.info("시작 자세 도달 (%s 팔): 차이 max %.3f rad, 그리퍼 %.3f", spec.ACTIVE, err, g1)
        if err > 0.05:
            raise RuntimeError(f"시작 자세에 도달하지 못함 (max {err:.3f} rad) — 로봇 상태 확인")

    def hold(self) -> None:
        if self.dry_run:
            return
        self._fresh = False
        q, g = self.read()
        self.command(q, g, 1.0 / spec.FPS)

    def close(self) -> None:
        # vendor disconnect(): stream cancel, control manager disable, tool flange 12V OFF -> 그리퍼 힘이 빠진다
        # (블록을 쥔 채 끝나면 떨어진다). 자세는 그대로 둔다.
        log.warning("disconnect: 그리퍼 전원이 꺼진다 (쥔 물체가 떨어질 수 있음)")
        self.robot.disconnect()

    # ---- 기록용 (UPC Claude 요청 11-14 13:4x) --------------------------------------------------------
    def read_measured(self) -> dict | None:
        """카메라 없이 실측 관절 (rby1_sdk state) 과 그리퍼 원시값을 읽는다. vendor 내부 속성을 쓰므로 실패하면 None."""
        try:
            sdk = self.robot._robot
            if getattr(self, "_sdk_idx", None) is None:
                m = sdk.model()
                self._sdk_idx = (np.asarray(m.right_arm_idx), np.asarray(m.left_arm_idx))
            pos = np.asarray(sdk.get_state().position, dtype=np.float64)
            out = {"q_right": pos[self._sdk_idx[0]], "q_left": pos[self._sdk_idx[1]], "grip_raw": None}
            for name in ("_gripper", "gripper", "_grippers"):
                gobj = getattr(self.robot, name, None)
                if gobj is not None and hasattr(gobj, "get_positions"):
                    out["grip_raw"] = np.asarray(gobj.get_positions(), dtype=np.float64)
                    break
            return out
        except Exception as e:  # noqa: BLE001
            if not getattr(self, "_meas_warned", False):
                log.warning("read_measured 실패 (기록만 빠짐): %r", e)
                self._meas_warned = True
            return None

    def latest_frames(self) -> dict[str, np.ndarray] | None:
        """연속 영상용: 카메라의 최신 frame (async_read). 실패하면 None."""
        try:
            cams = getattr(self.robot, "cameras")
            return {self.CAM_KEYS[k]: np.asarray(cams[k].async_read(timeout_ms=200), dtype=np.uint8) for k in self.CAM_KEYS}
        except Exception as e:  # noqa: BLE001
            if not getattr(self, "_frames_warned", False):
                log.warning("latest_frames 실패 (영상 기록만 빠짐): %r", e)
                self._frames_warned = True
            return None

    # ---- AG3S 원본 관측 (2026-11-15, --ag3s shadow|on) ----------------------------------------------------
    def grab_ag3s_raw(self) -> dict:
        """직전 grab() 과 **같은 관측 순간** 의 원본을 pi05_client.RAW_KEYS_DOC 규약으로 돌려준다.

        TODO(UPC): sidecar 수집 코드 (collect/record.sh 패치: head 좌 · 우 흑백, D435i aligned depth, joints24, gripper_raw,
        frames.csv 의 t_robot/t_head/t_left/t_right) 를 그대로 쓴다. 요점:
          - ZED: 정책 front 를 자르기 전 raw frame (2560x720 side-by-side) 의 왼쪽 · 오른쪽 절반을 흑백 (cv2.COLOR_RGB2GRAY) 으로.
            정책 front 이미지와 같은 frame 이어야 한다 (sidecar 6번 결정과 같음).
          - D435i: depth 를 color 에 align (rs.align(rs.stream.color)), uint16 640x480, depth_scale 은 sensor 값.
            수집 때와 같은 노출 · WB 고정값.
          - joints24: rby1_sdk state.position 전체 (sidecar joints24.npy 와 같은 순서), gripper_raw: sidecar 와 같은 의미.
          - 시각: time.monotonic() — 각 카메라 frame 을 받은 시각, 관절을 읽은 시각.
          - PNG 는 pi05_client.encode_png(img, level=1) 로 (Jetson CPU 부담을 줄이려고 압축 1).
        """
        import cv2
        if self._sc is None:
            raise RuntimeError("grab_ag3s_raw: Rby1Lerobot(ag3s_raw=True) 로 만들어야 한다 (connect 전에 depth · raw hook)")
        o = self._obs
        if o is None:
            raise RuntimeError("grab_ag3s_raw: 먼저 grab() 을 부를 것")
        cams = self.robot.cameras

        def same_frame(name):
            # grab() 이 받은 배열과 같은 객체(identity)인 기록 = 같은 frame
            hist = cams[name].__dict__.get("_mk_hist") or []
            h = next((x for x in reversed(hist) if x[0] is o[name]), None)
            if h is None:
                raise RuntimeError(f"grab_ag3s_raw: {name} 의 같은 frame 원본을 못 찾음")
            return h
        zf, lf, rf = same_frame("front"), same_frame("left"), same_frame("right")
        raw_bgr, t_head = zf[1], zf[2]                       # ZED 2560x720 BGR (OpenCV 가 준 그대로, crop 전)
        (dl, t_left, _), (dr, t_right, _) = lf[1], rf[1]     # color 에 align 한 depth uint16, frameset 받은 시각
        if dl is None or dr is None:
            raise RuntimeError("grab_ag3s_raw: D435i depth 가 없음 (depth 스트림 · align 실패)")
        w = raw_bgr.shape[1] // 2
        enc = _encode_png()
        info = self._sc.cam_info
        g = getattr(self.robot, "_gripper", None)
        grip = getattr(g, "_mk_raw", None) if g is not None else None
        imgs = {"raw/head_left": cv2.cvtColor(raw_bgr[:, :w], cv2.COLOR_BGR2GRAY),    # = RGB2GRAY of RGB
                "raw/head_right": cv2.cvtColor(raw_bgr[:, w:], cv2.COLOR_BGR2GRAY),
                "raw/left_depth": np.ascontiguousarray(dl), "raw/right_depth": np.ascontiguousarray(dr)}
        if getattr(self, "_png_pool", None) is None:   # PNG 4장을 동시에 (cv2 는 GIL 을 놓는다)
            from concurrent.futures import ThreadPoolExecutor
            self._png_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ag3s_png")
        futs = {k: self._png_pool.submit(enc, v, level=1) for k, v in imgs.items()}
        return {
            **{k: f.result() for k, f in futs.items()},
            "raw/depth_scale": np.array([info.get("left", {}).get("depth_scale_m_per_unit", np.nan),
                                         info.get("right", {}).get("depth_scale_m_per_unit", np.nan)], dtype=np.float64),
            "raw/joints24": np.asarray(self.robot._mk_q24, dtype=np.float64),        # get_state().position (grab 과 같은 호출)
            "raw/gripper_raw": (np.asarray(grip, dtype=np.float64) if grip is not None else np.full(2, np.nan)),
            "raw/stamps": np.array([self.robot._mk_t_robot, t_head, t_left, t_right], dtype=np.float64),
        }

    # cameras interface
    def grab(self) -> dict[str, np.ndarray]:
        o = self._observe()
        self._fresh = True
        return {self.CAM_KEYS[k]: np.asarray(o[k], dtype=np.uint8) for k in self.CAM_KEYS}


# ------------------------------------------------------------------------------------------------
# 오른 그리퍼 (Dynamixel, rby1_sdk.upc.GripperDeviceName)
# TODO(수집 코드와 맞추기): 정규화 식 · ID · homing 은 수집 때 코드와 같아야 한다. [U]
# ------------------------------------------------------------------------------------------------
class RightGripper:
    def __init__(self, dry_run: bool) -> None:
        self.dry_run = dry_run
        self._last = spec.RIGHT_GRIPPER_START
        raise NotImplementedError(
            "오른 그리퍼 driver 는 수집 코드 (rby1-lerobot gripper.py 또는 사용자 수집 스크립트) 의 정규화 식을 확인한 뒤 "
            "채운다. REAL_ROBOT_INFERENCE_KO.md §4 참고.")

    def read01(self) -> float:
        return self._last

    def command01(self, g: float) -> None:
        self._last = g

    def close(self) -> None:
        pass


# ------------------------------------------------------------------------------------------------
# 카메라: RealSense (serial) 또는 OpenCV (device index / path). 출력은 HWC uint8 **RGB**, 480x640.
# ------------------------------------------------------------------------------------------------
class Cameras:
    @staticmethod
    def add_args(ap: argparse.ArgumentParser) -> None:
        g = ap.add_argument_group("cameras (실물)")
        g.add_argument("--cam-backend", choices=("realsense", "opencv"), default="realsense")
        g.add_argument("--cam-front", default="", help="cam_high: RealSense serial 또는 OpenCV index/path")
        g.add_argument("--cam-left", default="", help="cam_left_wrist")
        g.add_argument("--cam-right", default="", help="cam_right_wrist")
        g.add_argument("--cam-fps", type=int, default=30)

    @classmethod
    def from_args(cls, a: argparse.Namespace) -> "Cameras":
        ids = {"cam_high": a.cam_front, "cam_left_wrist": a.cam_left, "cam_right_wrist": a.cam_right}
        missing = [k for k, v in ids.items() if not v]
        if missing:
            raise SystemExit(f"카메라 지정 필요: {missing} (--cam-front/--cam-left/--cam-right)")
        return cls(a.cam_backend, ids, a.cam_fps)

    def __init__(self, backend: str, ids: dict[str, str], fps: int) -> None:
        self.backend = backend
        h, w = spec.TRAIN_IMAGE_HW
        self.devs = {}
        if backend == "realsense":
            import pyrealsense2 as rs

            for name, serial in ids.items():
                pipe, cfg = rs.pipeline(), rs.config()
                cfg.enable_device(serial)
                cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
                pipe.start(cfg)
                self.devs[name] = pipe
        else:
            import cv2

            self.cv2 = cv2
            for name, dev in ids.items():
                cap = cv2.VideoCapture(int(dev) if dev.isdigit() else dev)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FPS, fps)
                if not cap.isOpened():
                    raise RuntimeError(f"camera {name} ({dev}) 열기 실패")
                self.devs[name] = cap
        for _ in range(10):  # 노출 안정화
            self.grab()

    def grab(self) -> dict[str, np.ndarray]:
        out = {}
        h, w = spec.TRAIN_IMAGE_HW
        for name, dev in self.devs.items():
            if self.backend == "realsense":
                frames = dev.wait_for_frames(timeout_ms=1000)
                img = np.asanyarray(frames.get_color_frame().get_data()).copy()   # rgb8
            else:
                ok, bgr = dev.read()
                if not ok:
                    raise RuntimeError(f"camera {name} read 실패")
                img = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
            if img.shape[:2] != (h, w):
                raise RuntimeError(f"camera {name} 해상도 {img.shape[:2]} != 학습 {(h, w)}")
            out[name] = img
        return out

    def close(self) -> None:
        for dev in self.devs.values():
            try:
                dev.stop() if self.backend == "realsense" else dev.release()
            except Exception:  # noqa: BLE001
                pass
