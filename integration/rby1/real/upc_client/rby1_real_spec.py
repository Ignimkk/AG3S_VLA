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


def policy_state(right_arm_rad: np.ndarray, right_gripper01: float,
                 left_arm_rad: np.ndarray | None = None, left_gripper_policy: float | None = None) -> np.ndarray:
    """측정값에서 바로 policy state 를 만든다. 왼쪽은 측정값이 없으면 학습 상수를 쓴다."""
    s = np.zeros(16, dtype=np.float32)
    s[LEFT_ARM] = LEFT_ARM_HOLD_RAD if left_arm_rad is None else left_arm_rad
    s[LEFT_GRIPPER] = LEFT_GRIPPER_POLICY_VALUE if left_gripper_policy is None else left_gripper_policy
    s[RIGHT_ARM] = right_arm_rad
    s[RIGHT_GRIPPER] = right_gripper01
    return s


def split_action(a16: np.ndarray) -> tuple[np.ndarray, float]:
    """policy action 한 step -> (오른팔 7 rad 절대 목표, 오른 그리퍼 0-1). 왼쪽은 쓰지 않는다."""
    a16 = np.asarray(a16)
    assert a16.shape == (16,), a16.shape
    return a16[RIGHT_ARM].astype(np.float64), float(np.clip(a16[RIGHT_GRIPPER], 0.0, 1.0))


# ---- 과제별 설정 (profile) ----------------------------------------------------------------------
# use_profile(name) 이 위의 전역값을 바꾼다. pi05_client.py --profile 로 고른다.
#   red_block (11-14): 위의 값 그대로.
#   basket    (11-15): 오른손 · 오른쪽 컵 -> 바구니 (rby1_basket_cup_16d_v1). 수집 내내 왼 그리퍼 닫힘
#             (sidecar gripper_calib: 왼쪽 close_rad 0.588 ≈ 수집 중 encoder 0.598), 왼팔은 ep3-11 자세.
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
PROFILE = "red_block"


def use_profile(name: str) -> None:
    global PROMPT, LEFT_ARM_HOLD_RAD, LEFT_GRIPPER_POLICY_VALUE, LEFT_GRIPPER_RAW_OPEN, LEFT_GRIPPER_RAW_HOLD, RIGHT_ARM_START_RAD, PROFILE
    pr = PROFILES[name]
    PROFILE = name
    PROMPT = pr["PROMPT"]
    LEFT_ARM_HOLD_RAD = np.array(pr["LEFT_ARM_HOLD_RAD"])
    LEFT_GRIPPER_POLICY_VALUE = pr["LEFT_GRIPPER_POLICY_VALUE"]
    # 실물 명령용 왼 그리퍼 원시값 (vendor 하드웨어 규약 0 = 열림, 1 = 닫힘) = 1 - 정책값. red_block 0.002 (열림), basket 0.999 (닫힘).
    LEFT_GRIPPER_RAW_HOLD = 1.0 - LEFT_GRIPPER_POLICY_VALUE
    LEFT_GRIPPER_RAW_OPEN = LEFT_GRIPPER_RAW_HOLD      # 예전 이름 (호환)
    RIGHT_ARM_START_RAD = np.array(pr["RIGHT_ARM_START_RAD"])


LEFT_GRIPPER_RAW_HOLD = LEFT_GRIPPER_RAW_OPEN
