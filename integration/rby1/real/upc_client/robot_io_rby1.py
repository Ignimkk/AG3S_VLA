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
# 권장 backend: RainbowRobotics rby1-lerobot 의 Rby1 robot class (lerobot_robot_rby1 0.3.x)
#   - feature 순서 R7 · L7 · Rg · Lg, 그리퍼 1 = 열림, 카메라 key front/left/right -> 학습 데이터와 같다.
#   - 그리퍼 homing (양방향 ~6 s) 이 connect() 안에서 자동으로 돈다 (그리퍼가 움직인다).
#   - 첫 send_action 부터 5 s 동안 minimum_time 이 5.0 -> 0.07 s 로 줄어든다 (startup ramp).
#     그래서 policy 를 돌리기 전에 move_to_start() 로 시작 자세를 6 s 보내 ramp 를 끝낸다.
#   - 왼팔은 use_left_arm=False 로 빼서 명령하지 않는다 (SDK 가 현재 위치 유지).
# 출처: github.com/RainbowRobotics/rby1-lerobot (config_rby1.py, rby1.py, gripper.py, command_builders.py)
# ------------------------------------------------------------------------------------------------
class Rby1Lerobot:
    """robot interface + cameras interface 를 한 객체로 제공한다 (get_observation 이 둘을 같이 준다)."""

    CAM_KEYS = {"front": "cam_high", "left": "cam_left_wrist", "right": "cam_right_wrist"}

    def __init__(self, address: str, dry_run: bool, serials: dict[str, str], fps: int = 30) -> None:
        from lerobot_robot_rby1 import Rby1, Rby1Config
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig

        h, w = spec.TRAIN_IMAGE_HW
        cams = {k: RealSenseCameraConfig(serial_number_or_name=serials[k], fps=fps, width=w, height=h)
                for k in self.CAM_KEYS}
        cfg = Rby1Config(address=address, use_left_arm=False, use_right_arm=True, use_gripper=True,
                         use_torso=False, use_mobile_base=False, move_to_ready_on_connect=False, cameras=cams)
        self.dry_run = dry_run
        self.robot = Rby1(cfg)
        log.info("Rby1.connect() (그리퍼 homing ~6 s)")
        self.robot.connect()
        self.joint_limits = None   # Rby1 이 dynamics model 의 limit 로 자른다
        self._obs = None
        self._fresh = False

    # robot interface
    def _observe(self) -> dict:
        self._obs = self.robot.get_observation()
        return self._obs

    def read(self) -> tuple[np.ndarray, float]:
        # grab() 바로 뒤면 같은 관측을 쓴다 (이미지와 state 가 같은 순간)
        o = self._obs if self._fresh else self._observe()
        self._fresh = False
        q = np.array([o[f"right_arm_{i}.pos"] for i in range(7)], dtype=np.float64)
        return q, float(o["right_gripper_0.pos"])

    def command(self, q7: np.ndarray, gripper01: float, dt: float) -> None:
        if self.dry_run:
            return
        act = {f"right_arm_{i}.pos": float(q7[i]) for i in range(7)}
        act["right_gripper_0.pos"] = float(gripper01)
        self.robot.send_action(act)

    def move_to_start(self, seconds: float = 6.0) -> None:
        """시작 자세 (데이터 첫 frame 중앙값) 로 천천히. startup ramp 를 여기서 소진한다."""
        if self.dry_run:
            return
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            self.command(spec.RIGHT_ARM_START_RAD, spec.RIGHT_GRIPPER_START, 1.0 / spec.FPS)
            time.sleep(1.0 / spec.FPS)

    def hold(self) -> None:
        if self.dry_run:
            return
        q, g = self.read()
        self.command(q, g, 1.0 / spec.FPS)

    def close(self) -> None:
        self.robot.disconnect()

    # cameras interface (read() 직전 관측을 쓰지 않고 새로 읽는다: grab -> read 순서로 부른다)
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
