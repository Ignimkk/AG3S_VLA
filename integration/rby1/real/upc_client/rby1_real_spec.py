"""실물 RB-Y1 red_block policy 의 입출력 계약 (학습 데이터 rby1_red_block_16d_v1 기준).

이 파일의 값은 SDM 의 데이터에서 직접 확인한 것이다 (2026-11-14 04:0x KST, sdm-rby1real):
- conversion_manifest.json: real_to_sim / sim_to_real, left_gripper_flipped=true, 카메라 이름 매핑
- 64 episode parquet: 왼팔 · 왼 그리퍼 상수값, episode 첫 frame 중앙값, action(t) ~= state(t+2)
UPC 쪽 수집 코드 (master-arm teleop) 와 다른 점이 있으면 이 파일을 먼저 고친다.
"""
from __future__ import annotations

import numpy as np

# ---- 16-D 순서 -------------------------------------------------------------------------------
# policy (sim) 순서: [left_arm_0..6, left_gripper, right_arm_0..6, right_gripper]
# 실물 수집 순서 (변환 전): [right_arm_0..6, left_arm_0..6, right_gripper, left_gripper]
REAL_TO_SIM = np.array([7, 8, 9, 10, 11, 12, 13, 15, 0, 1, 2, 3, 4, 5, 6, 14])   # sim = real[REAL_TO_SIM]
SIM_TO_REAL = np.array([8, 9, 10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 5, 6, 15, 7])   # real = sim[SIM_TO_REAL]
LEFT_ARM = slice(0, 7)
LEFT_GRIPPER = 7
RIGHT_ARM = slice(8, 15)
RIGHT_GRIPPER = 15

# 변환할 때 왼 그리퍼 값을 뒤집었다 (left_gripper_flipped=true): policy 값 = 1 - 수집 값.
LEFT_GRIPPER_FLIPPED = True

# ---- 학습 데이터에서 상수인 값 (64 episode 전체, q99-q01 <= 3e-4) ----------------------------------
# 왼팔은 policy 가 움직이지 않도록 학습됐다. 실물에서도 왼팔에는 명령을 보내지 않고 이 자세에 둔다.
LEFT_ARM_HOLD_RAD = np.array([-0.1745, 0.3491, 0.0873, -2.2689, 0.0, 1.3090, -1.3963])
LEFT_GRIPPER_POLICY_VALUE = 0.998   # 뒤집은 뒤 값 (policy 입력에 넣는 값)
# 실물 명령용 왼 그리퍼 원시값 (vendor 하드웨어 규약 0 = 열림, 1 = 닫힘). 학습 데이터 원시값 ~0.002 (열림).
# use_left_arm=True 에서 이 key 를 빼면 vendor rby1.py 가 1.0 (끝까지 닫힘) 을 보낸다 (UPC Claude 확인 11-14).
LEFT_GRIPPER_RAW_OPEN = 1.0 - LEFT_GRIPPER_POLICY_VALUE

# ---- episode 시작 자세 (64 episode 첫 frame 의 **평균**, 오른팔 std 0.10-0.20 rad) --------------------
# 데이터는 움직임 시작 지점 (1 deg 문턱 + 5 frame) 에서 잘렸고, 각 session 의 ep000 (준비 자세 시작) 은 뺐다.
# 로봇의 준비 자세 (connect 때 이동) 는 뺀 ep000 의 시작 자세와 같다 -> policy 가 본 시작 자세가 아니다.
# 그래서 준비 자세 다음에 오른팔을 이 평균 자세로 옮긴 뒤 시작한다 (사용자 결정: 평균 사용, 11-14).
# 평균 (deg): [-26.87, -23.23, -3.21, -119.12, -23.28, 93.60, 74.59]. 중앙값과의 차이 <= 0.054 rad.
RIGHT_ARM_START_RAD = np.array([-0.4689, -0.4055, -0.0560, -2.0791, -0.4063, 1.6336, 1.3018])
RIGHT_ARM_START_STD_RAD = np.array([0.096, 0.198, 0.140, 0.105, 0.180, 0.185, 0.182])
RIGHT_GRIPPER_START = 0.999   # 열림

# ---- 시간 · 이미지 -------------------------------------------------------------------------------
FPS = 15.0
ACTION_HORIZON = 50                  # chunk 길이 (3.3 s)
# action(t) 는 목표 위치이고 측정 state 가 약 2 frame (133 ms) 뒤에 따라온다 (mean |a_t - s_t+2| = 0.003 rad).
ACTION_LEADS_STATE_FRAMES = 2
CAMERAS = {  # 수집 이름 -> policy 이름. 학습 영상은 480x640 RGB, AV1.
    "front": "cam_high",
    "left": "cam_left_wrist",
    "right": "cam_right_wrist",
}
TRAIN_IMAGE_HW = (480, 640)
MODEL_IMAGE_HW = (224, 224)          # client 에서 resize_with_pad 로 줄여 보낸다 (서버도 같은 함수로 줄인다)
PROMPT = "Pick up the red block and place it in the basket"

# 오른 그리퍼: action 은 0-1 연속값 (닫힘 0), state 는 블록을 쥐면 ~0.49 에서 멈춘다.


def real_to_policy_state(real16: np.ndarray) -> np.ndarray:
    """수집 순서의 16-D (raw 정규화 값) -> policy 입력 state."""
    real16 = np.asarray(real16, dtype=np.float32)
    assert real16.shape == (16,), real16.shape
    s = real16[REAL_TO_SIM].copy()
    if LEFT_GRIPPER_FLIPPED:
        s[LEFT_GRIPPER] = 1.0 - s[LEFT_GRIPPER]
    return s


def policy_state(active_arm_rad: np.ndarray, active_gripper01: float,
                 left_arm_rad: np.ndarray | None = None, left_gripper_policy: float | None = None) -> np.ndarray:
    """움직이는 팔 측정값에서 바로 policy state 를 만든다 (fake · rby1_sdk 직접 경로). 반대쪽은 학습 상수.
    (ACTIVE == "right" 일 때 예전 인자 이름 그대로: 왼쪽 측정값이 있으면 그것을 쓴다.)"""
    s = np.zeros(16, dtype=np.float32)
    if ACTIVE == "right":
        s[LEFT_ARM] = LEFT_ARM_HOLD_RAD if left_arm_rad is None else left_arm_rad
        s[LEFT_GRIPPER] = LEFT_GRIPPER_POLICY_VALUE if left_gripper_policy is None else left_gripper_policy
    else:
        s[RIGHT_ARM] = RIGHT_ARM_HOLD_RAD
        s[RIGHT_GRIPPER] = RIGHT_GRIPPER_HOLD
    s[ACTIVE_ARM] = active_arm_rad
    s[ACTIVE_GRIPPER] = active_gripper01
    return s


def split_action(a16: np.ndarray) -> tuple[np.ndarray, float]:
    """policy action 한 step -> (움직이는 팔 7 rad 절대 목표, 그 그리퍼 0-1). 반대쪽은 쓰지 않는다 (profile 의 ACTIVE)."""
    a16 = np.asarray(a16)
    assert a16.shape == (16,), a16.shape
    return a16[ACTIVE_ARM].astype(np.float64), float(np.clip(a16[ACTIVE_GRIPPER], 0.0, 1.0))



def gripper_in_transit(cmd_g, meas_g, *, cmd_jump: float = 0.2, moving_eps: float = 0.01, look_back: int = 3) -> bool:
    """방금 실행한 구간 끝에서 그리퍼가 움직이는 중인가 (2026-11-21, `--gripper-settle-wait-s`).

    cmd_g = 실행한 그리퍼 명령열, meas_g = 같은 step 의 측정 개도 (없으면 None · NaN). 둘 중 하나면 True:
    - 마지막 `look_back` step 안에서 명령이 `cmd_jump` 넘게 바뀌었다 (닫기 · 열기 명령이 막 나갔다).
    - 마지막 두 측정값이 `moving_eps` 넘게 다르다 (손가락이 아직 움직인다).
    """
    c = np.asarray(cmd_g, dtype=np.float64)
    if c.size >= 2 and float(np.abs(c[-1] - c[-(look_back + 1):-1]).max()) > cmd_jump:
        return True
    if meas_g is None:
        return False
    m = np.asarray(meas_g, dtype=np.float64)
    return bool(m.size >= 2 and np.isfinite(m[-2:]).all() and abs(m[-1] - m[-2]) > moving_eps)


def wait_gripper_settled(read, *, max_s: float = 1.5, min_s: float = 0.3, poll_s: float = 0.05, eps: float = 0.01,
                         quiet: int = 3, sleep=None, clock=None) -> tuple[float, bool]:
    """그리퍼 측정 개도가 멈출 때까지 기다린다 (팔 명령은 보내지 않는다 = 마지막 명령 자세 유지). (기다린 s, 멈췄나) 를 돌려준다.

    `read()` = 측정 개도 (float, 못 읽으면 None). `poll_s` 마다 읽어 변화가 `eps` 미만인 것이 `quiet` 번 이어지고
    `min_s` 가 지났으면 멈춘 것으로 본다 (컵을 쥐면 명령 0 까지 못 가고 0.02-0.06 에서 멈추므로 명령값과 비교하지 않는다).
    `max_s` 를 넘기면 그만 기다린다.

    근거 (`outputs/2026-11-21_rby1_real_basket_left_live_analysis` §5): 11-20 실물 31 회에서 닫기 명령 뒤 첫 관측의 그리퍼
    개도가 0.46-0.85 (닫히는 도중) 였던 8 회 중 7 회가 실패했다. 정책은 chunk 를 관측 개도 근처에서 시작하므로
    0.6-0.94 를 먼저 명령해 쥔 컵을 다시 놓는다. 관측 개도가 0.36 아래 (거의 다 닫힘) 였거나 경계가 없던 15 회는 11 회가 쥐기를 유지했다.
    """
    import time as _time
    sleep = _time.sleep if sleep is None else sleep
    clock = _time.monotonic if clock is None else clock
    t0 = clock()
    prev = read()
    if prev is None:
        return 0.0, False
    n = 0
    while clock() - t0 < max_s:
        sleep(poll_s)
        cur = read()
        if cur is None:
            break
        n = n + 1 if abs(cur - prev) < eps else 0
        prev = cur
        if n >= quiet and clock() - t0 >= min_s:
            return clock() - t0, True
    return clock() - t0, False


class GripperLatch:
    """그리퍼 이진화 (2026-11-21, client `--gripper-latch`, 기본 off). 값은 이 client 의 그리퍼 규약 (0 닫힘, 1 열림).

    정책이 한 번 `close_below` 아래로 닫으라고 하면, `open_above` 넘게 열라고 할 때까지 0 (완전 닫힘) 을 보낸다.
    그 사이 정책의 0.1-0.45 같은 '덜 닫힘' 명령은 버린다. 열린 상태에서는 정책 값을 그대로 보낸다.
    근거: 11-20 실물 basket_left 31 회 (`outputs/2026-11-21_rby1_real_basket_left_live_analysis` §4).
    - 컵을 쥔 채 덜 닫힘 명령 (0.15-0.34) 으로 벌어져 실패한 것은 1-2 회뿐이다.
    - 실패의 주원인은 빈손 닫힘 (7 회) 과 다시 열기 (4 회) 다. 이 둘은 이진화로 고쳐지지 않는다. 그래서 기본 off 다.
    """

    def __init__(self, close_below: float = 0.5, open_above: float = 0.6):
        if not 0.0 < close_below <= open_above < 1.0:
            raise ValueError(f"need 0 < close_below <= open_above < 1, got {close_below}, {open_above}")
        self.close_below, self.open_above = float(close_below), float(open_above)
        self.closed = False

    def __call__(self, g: float) -> float:
        g = float(g)
        if not self.closed and g < self.close_below:
            self.closed = True
        elif self.closed and g > self.open_above:
            self.closed = False
        return 0.0 if self.closed else g


# ---- 과제별 설정 (profile) ----------------------------------------------------------------------
# use_profile(name) 이 위의 전역값을 바꾼다. pi05_client.py --profile 로 고른다.
#   red_block (11-14): 위의 값 그대로.
#   basket    (11-15): 오른손 · 오른쪽 컵 -> 바구니 (rby1_basket_cup_16d_v1). 수집 내내 왼 그리퍼 닫힘
#             (sidecar gripper_calib: 왼쪽 close_rad 0.588 ≈ 수집 중 encoder 0.598), 왼팔은 ep3-11 자세.
#             (11-19 정정: 왼 그리퍼 calib 이름이 뒤바뀌어 있다 — encoder 0.598 은 실제로 "열림". basket_left 의 왼 손목 영상에서
#              0.598 일 때 손가락이 벌어져 있고 컵을 쥐면 8.7. 이 profile 은 수집 원본값을 그대로 보내므로 실물 동작은 수집과 같다.)
#   basket_left (11-19): **왼손** · 왼쪽 컵 -> 바구니 (rby1_basket_left_cup_16d_v1, 60 ep). 오른팔은 준비 자세 고정 · 오른 그리퍼
#             열림 1.0. 왼 그리퍼는 수집 원본이 이미 정책 규약 (1 = 열림) 이라 변환 때 뒤집지 않았다 -> LEFT_GRIPPER_FLIPPED=False,
#             명령도 정책값 그대로 (데이터의 action = 수집 때 send_action 에 넘긴 값). 수집은 RBY1_POSE_PROFILE=mirror.
PROFILES = {
    "red_block": dict(
        PROMPT="Pick up the red block and place it in the basket",
        LEFT_ARM_HOLD_RAD=[-0.1745, 0.3491, 0.0873, -2.2689, 0.0, 1.3090, -1.3963],
        LEFT_GRIPPER_POLICY_VALUE=0.998,          # 열림 (정책 규약 1 = 열림)
        RIGHT_ARM_START_RAD=[-0.4689, -0.4055, -0.0560, -2.0791, -0.4063, 1.6336, 1.3018],
    ),
    "basket": dict(
        PROMPT="Pick up the right cup and place it in the basket",
        LEFT_ARM_HOLD_RAD=[-0.6029, 0.6504, -0.1856, -1.9742, 0.2961, 1.7012, -0.8713],   # deg [-34.5, 37.3, -10.6, -113.1, 17.0, 97.5, -49.9]
        LEFT_GRIPPER_POLICY_VALUE=0.001,          # 닫힘
        RIGHT_ARM_START_RAD=[-0.5274999737739563, -0.8274999856948853, 0.10050000250339508, -1.784000039100647, -0.8331000208854675, 1.3488999605178833, 1.1615999937057495],  # ep 1-11 첫 frame 평균 (deg [-30.200000762939453, -47.400001525878906, 5.800000190734863, -102.19999694824219, -47.70000076293945, 77.30000305175781, 66.5999984741211]); ep 0 은 준비 자세 시작이라 뺌 (11-15 계산 · 권장, 시연에서 확인 필요)
    ),
}
PROFILES["basket_left"] = dict(
    PROMPT="Pick up the left cup and place it in the basket",
    ACTIVE="left",
    LEFT_GRIPPER_FLIPPED=False,
    # 60 ep 첫 frame (자른 뒤) 평균, std [0.085 0.054 0.064 0.093 0.066 0.112 0.098] rad, 중앙값과 차 <= 0.024 rad.
    # deg [-23.76, 27.12, 3.99, -117.51, 21.52, 84.98, -75.82]. 준비 자세 (mirror) 와 최대 8.6 deg 차이 -> 이동 필요.
    LEFT_ARM_START_RAD=[-0.4147, 0.4734, 0.0697, -2.0510, 0.3756, 1.4832, -1.3234],
    LEFT_GRIPPER_START=1.0,                   # 열림 (정책값 = 명령값)
    # 오른팔: 수집 내내 준비 자세 (action ptp 0). deg [-26.87, -23.23, -3.21, -119.10, -23.28, 93.59, 74.59] = RBY1_READY_RIGHT_DEG.
    RIGHT_ARM_HOLD_RAD=[-0.4689, -0.4054, -0.0560, -2.0787, -0.4063, 1.6335, 1.3018],
    RIGHT_GRIPPER_HOLD=1.0,                   # 열림 (데이터 action 1.0 고정, state 0.9994)
    # 아래 셋은 오른손 경로 호환용 (쓰지 않음)
    LEFT_ARM_HOLD_RAD=[-0.4147, 0.4734, 0.0697, -2.0510, 0.3756, 1.4832, -1.3234],
    LEFT_GRIPPER_POLICY_VALUE=1.0,
    RIGHT_ARM_START_RAD=[-0.4689, -0.4054, -0.0560, -2.0787, -0.4063, 1.6335, 1.3018],
)
PROFILE = "red_block"

# 움직이는 팔 (profile 의 ACTIVE, 기본 right). pi05_client · robot_io_rby1 은 이 값들로 팔을 고른다.
ACTIVE = "right"
ACTIVE_ARM = RIGHT_ARM
ACTIVE_GRIPPER = RIGHT_GRIPPER
IDLE_DIMS = slice(0, 8)                    # 반대쪽 팔 + 그리퍼 (policy 가 움직이지 않도록 학습된 차원)
ACTIVE_START_RAD = RIGHT_ARM_START_RAD
ACTIVE_GRIPPER_START = RIGHT_GRIPPER_START
RIGHT_ARM_HOLD_RAD = RIGHT_ARM_START_RAD   # ACTIVE == "left" 에서만 쓴다
RIGHT_GRIPPER_HOLD = 1.0


def use_profile(name: str) -> None:
    global PROMPT, LEFT_ARM_HOLD_RAD, LEFT_GRIPPER_POLICY_VALUE, LEFT_GRIPPER_RAW_OPEN, LEFT_GRIPPER_RAW_HOLD, RIGHT_ARM_START_RAD, PROFILE
    global ACTIVE, ACTIVE_ARM, ACTIVE_GRIPPER, IDLE_DIMS, ACTIVE_START_RAD, ACTIVE_GRIPPER_START, LEFT_GRIPPER_FLIPPED
    global RIGHT_ARM_HOLD_RAD, RIGHT_GRIPPER_HOLD
    pr = PROFILES[name]
    PROFILE = name
    PROMPT = pr["PROMPT"]
    ACTIVE = pr.get("ACTIVE", "right")
    LEFT_GRIPPER_FLIPPED = pr.get("LEFT_GRIPPER_FLIPPED", True)
    if ACTIVE == "right":
        ACTIVE_ARM, ACTIVE_GRIPPER, IDLE_DIMS = RIGHT_ARM, RIGHT_GRIPPER, slice(0, 8)
        ACTIVE_START_RAD, ACTIVE_GRIPPER_START = np.array(pr["RIGHT_ARM_START_RAD"]), RIGHT_GRIPPER_START
    else:
        assert not LEFT_GRIPPER_FLIPPED, "왼손 profile 은 왼 그리퍼를 뒤집지 않은 데이터만 (명령값 = 정책값)"
        ACTIVE_ARM, ACTIVE_GRIPPER, IDLE_DIMS = LEFT_ARM, LEFT_GRIPPER, slice(8, 16)
        ACTIVE_START_RAD, ACTIVE_GRIPPER_START = np.array(pr["LEFT_ARM_START_RAD"]), float(pr["LEFT_GRIPPER_START"])
        RIGHT_ARM_HOLD_RAD, RIGHT_GRIPPER_HOLD = np.array(pr["RIGHT_ARM_HOLD_RAD"]), float(pr["RIGHT_GRIPPER_HOLD"])
    LEFT_ARM_HOLD_RAD = np.array(pr["LEFT_ARM_HOLD_RAD"])
    LEFT_GRIPPER_POLICY_VALUE = pr["LEFT_GRIPPER_POLICY_VALUE"]
    # 실물 명령용 왼 그리퍼 원시값 (vendor 하드웨어 규약 0 = 열림, 1 = 닫힘) = 1 - 정책값. red_block 0.002 (열림), basket 0.999 (닫힘).
    LEFT_GRIPPER_RAW_HOLD = 1.0 - LEFT_GRIPPER_POLICY_VALUE
    LEFT_GRIPPER_RAW_OPEN = LEFT_GRIPPER_RAW_HOLD      # 예전 이름 (호환)
    RIGHT_ARM_START_RAD = np.array(pr["RIGHT_ARM_START_RAD"])


LEFT_GRIPPER_RAW_HOLD = LEFT_GRIPPER_RAW_OPEN
