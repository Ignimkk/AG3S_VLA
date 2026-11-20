"""실물 RB-Y1 raw 관측 -> AG3S `ag3s/*` 요청 키 (SDM 쪽, CPU 만). 2026-11-15.

UPC client 가 정책 키 (`images` · `state` · `prompt`) 옆에 싣는 `raw/*` 를 받아, AG3S 서버
(`AG3S/trajopt/serve_safe.py --robot rby1`) 가 읽는 `ag3s/*` 를 `AG3S.trajopt.wire.pack_request` 로 만든다.
계약의 정본은 `AG3S/trajopt/wire.py` 이고, 시뮬레이션에서 같은 키를 만드는 것은
`AG3S/trajopt/client.py:SafeRemoteClient._pack` + `AG3S/ag3s/experiments/sources/mujoco_source.py:TransportScene` 이다.

## 입력 `raw/*` (parent session 이 정한 형식)

| 키 | 형식 |
|---|---|
| `raw/head_left` · `raw/head_right` | PNG bytes (1-D uint8), ZED 왼 · 오른 눈 gray uint8 1280x720 (정책 front 를 자른 바로 그 frame) |
| `raw/left_depth` · `raw/right_depth` | PNG bytes, D435i z16 640x480 color-aligned, raw 단위 |
| `raw/depth_scale` | float64 (2,) [left, right] m / unit |
| `raw/joints24` | float64 (24,) rad, SDK 순서 `JOINTS24_SDK` (sidecar `meta.json` `joint_names` 와 같다) |
| `raw/gripper_raw` | (2,) [right, left] Dynamixel rad (기록만, AG3S 에 쓰지 않는다) |
| `raw/stamps` | float64 (4,) [t_robot, t_head, t_left, t_right] U-PC time.monotonic |

## 출력 (wire 계약, 카메라 `zed_left` · `wrist_cam_l` · `wrist_cam_r` = `wire.DEFAULT_CAMERAS`)

- `ag3s/depth/<cam>` (H, W) uint16 mm, 0 = 없음. `ag3s/K/<cam>` (3, 3) **pinhole** (서버는 왜곡 없이 역투영한다,
  `AG3S/ag3s/stages/reconstruction.py:from_depth`). `ag3s/T_base_cam/<cam>` (4, 4) camera -> URDF base,
  **OpenCV 축** (x 오른쪽 · y 아래 · z 앞; MuJoCo client 도 `diag(1,-1,-1)` 로 바꿔 OpenCV 로 보낸다,
  `mujoco_source.py:T_base_cam`). calibration 도 OpenCV 축이라 변환 없이 그대로 쓴다.
- `ag3s/robot_state/<cam>` (20,) float64 = `DEFAULT_RBY1_JOINTS` (torso_0-5, right_arm_0-6, left_arm_0-6).
  실기는 관절을 t_robot 한 번 읽으므로 세 카메라에 같은 값.
- `ag3s/stamp/<cam>` = 그 카메라 frame 을 받은 U-PC monotonic 시각, `ag3s/stamp_mode = "render_end"`.

### 영상 기하 — 정책 영상과 같은 화면에 depth 를 놓는다

서버는 attention grid (16x16) 를 depth 영상 크기로 **늘려서** 화소에 붙인다
(`AG3S/ag3s/stages/attention_lifting.py:GridAttentionAdapter.to_pixel_map`). 시뮬레이션의 정책 영상은 4:3 을
224x224 로 늘인 것이라 640x480 depth 와 그대로 맞지만, **실기 UPC client 는 `resize_with_pad` (letterbox)** 다
(`integration/rby1/real/upc_client/pi05_client.py:make_obs`): 640x480 -> 224x168 + 위아래 28 px 검은 띠.
그래서 기본 (`letterbox=True`) 은 depth 를 **640x640 canvas** (위아래 80 px 는 0 = 없음) 에 놓고 K 의 cy 에 80 을
더한다. 그러면 depth 화소 (u, v) 와 정책 224 영상의 화소가 정확히 같은 비율 위치다.

head 는 ZED 공장 calibration 으로 rectify -> SGBM -> 원래 왼쪽 눈 좌표로 되돌려, 정책 crop
(`calib/handeye_check.py:zed_crop_K`, x∈[160,1120) 를 2/3 로) 과 **같은 K 의 왜곡 없는 pinhole 영상** 에 놓는다.
정책 영상 자체는 왜곡이 있다 (k1 = -0.17). 서버 역투영이 pinhole 이므로 3D 가 맞으려면 depth 는 왜곡을 풀어야 하고,
그 대가로 attention 은 영상 가장자리에서 왜곡만큼 어긋난다 (`distortion_shift_px` 로 잰다).
`rectified 왼쪽 눈` 과 `목표 pinhole` 은 광학 중심이 같고 회전만 다르므로, 목표 화소마다 rectified 화소를 미리
구해 두는 **역방향 사상** (z-buffer 가 필요 없다: 한 광선은 한 면만 본다) 으로 depth 를 옮긴다.
"""
from __future__ import annotations

import argparse
import configparser
import dataclasses
import json
import pathlib
import sys
import time
from typing import Any, Optional, Sequence

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CALIB_DIR = ROOT / "integration/rby1/real/calib"
for _p in (str(ROOT), str(CALIB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402

# 2026-11-19 사용자 결정: v6 (손목 재보정 촬영 calib_wrist3_1119; hand-eye + 팔 관절 영점 + head). v4 는 같은 폴더에 남아 있다.
DEFAULT_CALIB = CALIB_DIR / "results/calib_wrist3_1119_v6.json"
DEFAULT_CONF_GLOB = "outputs/calib_raw/board1_1114_v2/calib_board1_1114/info_*/SN23282.conf"
DEFAULT_URDF = ROOT / "robots/rby1/description/models/rby1a/urdf/model.urdf"

#: rby1 SDK `robot.model().robot_joint_names` 순서 (sidecar meta.json `joint_names`, 12 ep 모두 같다).
JOINTS24_SDK = (
    "right_wheel", "left_wheel",
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0", "head_1",
)
#: head 고정 자세 (calib JSON `head_fixed_pose`). 벗어나면 T_base_headcam 이 틀린다.
TORSO_FIXED_DEG = (0.0, 45.0, -90.0, 55.0, 0.0, 0.0)
HEAD_FIXED_DEG = (0.0, -40.0)

CAM_HEAD, CAM_LEFT, CAM_RIGHT = "zed_left", "wrist_cam_l", "wrist_cam_r"
CAMERAS = (CAM_HEAD, CAM_LEFT, CAM_RIGHT)
RAW_KEYS = ("raw/head_left", "raw/head_right", "raw/left_depth", "raw/right_depth",
            "raw/depth_scale", "raw/joints24", "raw/gripper_raw", "raw/stamps")

#: 정책 영상 letterbox: 640x480 -> 224 x 168 + 위아래 (224-168)//2 = 28 px. 640 화소 단위로 80 px.
SRC_W, SRC_H = 640, 480
LB_PAD = 80


def letterbox_K(K: np.ndarray, pad: int = LB_PAD) -> np.ndarray:
    K = np.array(K, np.float64)
    K[1, 2] += pad
    return K


# ---------------------------------------------------------------------------------------------- cfg
@dataclasses.dataclass
class HeadStereo:
    scale: float
    size: tuple[int, int]            # rectified (w, h)
    mL: tuple[np.ndarray, np.ndarray]
    mR: tuple[np.ndarray, np.ndarray]
    R1: np.ndarray
    P1: np.ndarray
    Q: np.ndarray
    sgbm: Any
    # 목표 (정책 crop pinhole) 화소 -> rectified 화소 (nearest) 와 z 변환
    tgt_hw: tuple[int, int]
    idx: np.ndarray                  # (Ht*Wt,) int64 flat index into rectified image, -1 = 밖
    inv_w: np.ndarray                # (Ht*Wt,) 1 / (R1 r_t)_z
    ur: np.ndarray                   # (Ht*Wt,) rectified 화소 좌표 (Q 에 넣는다)
    vr: np.ndarray
    # 2026-11-20 HSD (basket_left replay): 오른쪽 기준 SGBM 을 한 번 더 돌려 좌우 시차가 1 px 넘게 다르면 버린다.
    # 무늬 없는 흰 손목 · 검은 카메라 막대에서 SGBM 이 작은 시차를 골라 손 뒤 16-34 cm 공중에 점이 생긴다 (README §7). 기본 off.
    lr_check: bool = False


@dataclasses.dataclass
class BridgeConfig:
    calib: dict
    calib_path: str
    conf_path: str
    K_head_raw: np.ndarray
    dist_head: np.ndarray
    K_head: np.ndarray               # 보내는 K (pinhole, letterbox 면 cy + 80)
    T_base_head: np.ndarray
    K_wrist: dict                    # side -> 보내는 K
    T_link_cam: dict                 # side -> (4, 4)
    wrist_depth_corr: dict           # side -> 척도 보정 (calib v4 wrist_depth_scale)
    table_z: float
    letterbox: bool
    head: HeadStereo
    chain: Any
    z_range: tuple[float, float] = (0.2, 2.5)
    head_pose_tol_deg: float = 1.0
    drop_head_if_moved: bool = True
    # 작업 공간 crop (base 기준 lo, hi; None = 끔). 실물 head 는 테이블 너머 바닥까지 본다 -> 서버 지지면 검출이 바닥을 잡고
    # 블록이 테이블과 한 덩어리가 되어 대상 선택이 바닥 덩어리로 간다 (11-15 shadow 1 회차, chunk 8-32). 테이블 아래 · 먼 곳을 지운다.
    crop_box: Optional[tuple] = ((0.15, -0.8, 0.65), (1.3, 0.8, 1.6))
    # calib v6 `joint_zero_offsets_rad` (기록용, rad, DEFAULT_RBY1_JOINTS 순서). 적용은 chain 의 URDF 관절 원점에 들어가 있다
    # (`parse_urdf(joint_zero_offsets=...)`; 서버는 같은 값을 env AG3S_RBY1_JOINT_ZERO_OFFSETS 로). robot_state 는 측정값 그대로.
    q_offset_fk: Optional[np.ndarray] = None


def crop_depth(z: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, box) -> tuple[np.ndarray, float]:
    """depth (m, pinhole K, OpenCV 축) 화소를 base 로 올려 box 밖이면 0. (새 depth, 지운 비율)."""
    if box is None:
        return z, 0.0
    h, w = z.shape
    ok = z > 0
    if not ok.any():
        return z, 0.0
    v, u = np.nonzero(ok)
    zz = z[v, u]
    x = (u - K[0, 2]) / K[0, 0] * zz
    y = (v - K[1, 2]) / K[1, 1] * zz
    P = (T_base_cam[:3, :3] @ np.stack([x, y, zz])).T + T_base_cam[:3, 3]
    lo, hi = np.asarray(box[0]), np.asarray(box[1])
    out = ~np.all((P >= lo) & (P <= hi), axis=1)
    z = z.copy()
    z[v[out], u[out]] = 0.0
    return z, float(out.mean())


def _sgbm(scale: float, uniqueness: int = 10):
    nd = int(max(16, round(192 * scale / 16) * 16))
    bs = 5
    return cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * bs * bs, P2=32 * bs * bs,
                                 disp12MaxDiff=1, uniquenessRatio=int(uniqueness), speckleWindowSize=int(100 * scale * scale) or 25,
                                 speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def build_head_stereo(conf: str, K_tgt: np.ndarray, tgt_hw: tuple[int, int], scale: float = 1.0, *,
                      uniqueness: int = 10, lr_check: bool = False) -> HeadStereo:
    """`calib/head_stereo_hand.stereo_setup(conf, sign=-1.0)` 과 같은 규약 (11-14 확인: T = -(baseline, TY, TZ)),
    rectified 크기만 `scale` 배 (`stereoRectify(newImageSize=)`)."""
    c = configparser.ConfigParser()
    c.read(conf)

    def cam(sec):
        s = c[sec]
        K = np.array([[float(s["fx"]), 0, float(s["cx"])], [0, float(s["fy"]), float(s["cy"])], [0, 0, 1]])
        return K, np.array([float(s[k]) for k in ("k1", "k2", "p1", "p2", "k3")])
    KL, dL = cam("LEFT_CAM_HD")
    KR, dR = cam("RIGHT_CAM_HD")
    st = c["STEREO"]
    R, _ = cv2.Rodrigues(np.array([float(st["rx_hd"]), float(st["cv_hd"]), float(st["rz_hd"])]))
    T = -1.0 * np.array([float(st["baseline"]), float(st["ty"]), float(st["tz"])]) / 1000.0
    full = (1280, 720)
    size = (int(round(1280 * scale)), int(round(720 * scale)))
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(KL, dL, KR, dR, full, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
                                                newImageSize=size)
    mL = cv2.initUndistortRectifyMap(KL, dL, R1, P1, size, cv2.CV_16SC2)
    mR = cv2.initUndistortRectifyMap(KR, dR, R2, P2, size, cv2.CV_16SC2)
    Ht, Wt = tgt_hw
    v, u = np.mgrid[0:Ht, 0:Wt].astype(np.float64)
    r_t = np.stack([(u - K_tgt[0, 2]) / K_tgt[0, 0], (v - K_tgt[1, 2]) / K_tgt[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    r_r = r_t @ R1.T
    w = r_r[:, 2]
    ur = P1[0, 0] * r_r[:, 0] / w + P1[0, 2]
    vr = P1[1, 1] * r_r[:, 1] / w + P1[1, 2]
    ui, vi = np.rint(ur).astype(np.int64), np.rint(vr).astype(np.int64)
    inside = (w > 0) & (ui >= 0) & (ui < size[0]) & (vi >= 0) & (vi < size[1])
    idx = np.where(inside, vi * size[0] + ui, -1)
    return HeadStereo(scale=scale, size=size, mL=mL, mR=mR, R1=R1, P1=P1, Q=Q, sgbm=_sgbm(scale, uniqueness), tgt_hw=tgt_hw,
                      idx=idx, inv_w=1.0 / np.where(w > 0, w, 1.0), ur=ui.astype(np.float64), vr=vi.astype(np.float64),
                      lr_check=bool(lr_check))


def find_conf(conf: Optional[str] = None) -> str:
    if conf:
        return str(conf)
    hits = sorted(ROOT.glob(DEFAULT_CONF_GLOB))
    if not hits:
        raise FileNotFoundError(f"ZED factory calibration not found: {ROOT / DEFAULT_CONF_GLOB} (give --conf)")
    return str(hits[0])


def load_config(calib_path: str | pathlib.Path = DEFAULT_CALIB, conf_path: Optional[str] = None, *,
                letterbox: bool = True, sgbm_scale: float = 1.0, urdf: str | pathlib.Path = DEFAULT_URDF,
                drop_head_if_moved: bool = True, crop_box="default", sgbm_uniqueness: int = 10,
                head_lr_check: bool = False) -> BridgeConfig:
    import handeye_check as hc
    from AG3S.ag3s.robot_models.urdf_sphere_chain import DEFAULT_RBY1_JOINTS

    C = json.load(open(calib_path))
    conf = find_conf(conf_path)
    K_raw, dist = hc.zed_left_hd(conf)
    K_crop = hc.zed_crop_K(K_raw)
    # calib JSON 의 policy_crop K 와 같은지 (같은 함수로 만든 값이어야 한다)
    assert np.allclose(K_crop, np.array(C["head_intrinsics"]["policy_crop_640x480"]["K"]), atol=1e-6), "crop K mismatch"
    pad = LB_PAD if letterbox else 0
    K_head = letterbox_K(K_crop, pad)
    tgt_hw = (SRC_H + 2 * pad, SRC_W)
    head = build_head_stereo(conf, K_head, tgt_hw, scale=sgbm_scale, uniqueness=sgbm_uniqueness, lr_check=head_lr_check)
    K_wrist = {s: letterbox_K(np.array(C["wrist_intrinsics"][s]["K"]), pad) for s in ("left", "right")}
    for s in ("left", "right"):
        if np.abs(C["wrist_intrinsics"][s]["dist"]).max() > 0:
            raise ValueError(f"wrist {s} has non-zero distortion; pinhole depth assumption breaks")
    from AG3S.ag3s.robot_models.urdf_sphere_chain import UrdfSphereChain, parse_urdf
    offs = {str(j): float(v) for j, v in ((C.get("joint_zero_offsets_rad") or {}).get("values") or {}).items()}
    q_off = np.zeros(len(DEFAULT_RBY1_JOINTS))
    for j, v in offs.items():
        if j not in DEFAULT_RBY1_JOINTS:
            raise ValueError(f"calib joint offset for unknown joint {j!r}")
        q_off[DEFAULT_RBY1_JOINTS.index(j)] = v
    # 명시 인자 (env 무시): 서버 env 와 같은 값이어야 한다 — real_ag3s_serve.sh 가 같은 calib JSON 을 넘긴다
    chain = UrdfSphereChain(parse_urdf(str(urdf), joint_zero_offsets=offs), DEFAULT_RBY1_JOINTS)
    return BridgeConfig(
        calib=C, calib_path=str(calib_path), conf_path=conf, K_head_raw=K_raw, dist_head=dist, K_head=K_head,
        T_base_head=np.array(C["T_base_headcam_left_eye"], np.float64), K_wrist=K_wrist,
        T_link_cam={s: np.array(C[f"T_link_{s}_arm_6_cam"], np.float64) for s in ("left", "right")},
        wrist_depth_corr={s: float(C["wrist_depth_scale"][s]) for s in ("left", "right")},
        table_z=float(C["table_z_m"]), letterbox=letterbox, head=head, chain=chain,
        drop_head_if_moved=drop_head_if_moved, q_offset_fk=q_off,
        **({} if isinstance(crop_box, str) and crop_box == "default" else {"crop_box": crop_box}))


# ---------------------------------------------------------------------------------------------- pieces
def decode_png(buf, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray:
    arr = np.asarray(buf)
    if arr.ndim != 1:
        return arr                      # 이미 영상 (selftest / 옛 client)
    img = cv2.imdecode(np.frombuffer(arr.astype(np.uint8, copy=False).tobytes(), np.uint8), flags)
    if img is None:
        raise ValueError("PNG decode failed")
    return img


def q20_from_joints24(j24: np.ndarray) -> np.ndarray:
    j24 = np.asarray(j24, np.float64).reshape(-1)
    if j24.shape != (24,):
        raise ValueError(f"raw/joints24 must be (24,), got {j24.shape}")
    return j24[2:22].copy()             # torso_0-5, right_arm_0-6, left_arm_0-6 = DEFAULT_RBY1_JOINTS


def head_pose_dev_deg(j24: np.ndarray) -> float:
    j = np.degrees(np.asarray(j24, np.float64))
    return float(max(np.abs(j[2:8] - TORSO_FIXED_DEG).max(), np.abs(j[22:24] - HEAD_FIXED_DEG).max()))


def lr_consistent(Lr: np.ndarray, Rr: np.ndarray, disp: np.ndarray, H: HeadStereo, tol_px: float = 1.0) -> np.ndarray:
    """왼쪽 disparity 중 오른쪽 기준 disparity (좌우 뒤집어 같은 SGBM) 와 `tol_px` 넘게 다른 화소를 -1 로."""
    dR = cv2.flip(H.sgbm.compute(cv2.flip(Rr, 1), cv2.flip(Lr, 1)).astype(np.float32) / 16.0, 1)
    h, w = disp.shape
    ur = np.arange(w)[None, :] - np.rint(np.maximum(disp, 0.0)).astype(np.int64)
    ok = (ur >= 0) & (disp > 0)
    dr = np.where(ok, dR[np.arange(h)[:, None], np.clip(ur, 0, w - 1)], -1.0)
    out = disp.copy()
    out[~ok | (np.abs(disp - dr) > tol_px)] = -1.0
    return out


def head_disparity(L: np.ndarray, R: np.ndarray, H: HeadStereo) -> np.ndarray:  # 분석용
    Lr = cv2.remap(L, *H.mL, cv2.INTER_LINEAR)
    Rr = cv2.remap(R, *H.mR, cv2.INTER_LINEAR)
    disp = H.sgbm.compute(Lr, Rr).astype(np.float32) / 16.0
    return lr_consistent(Lr, Rr, disp, H) if H.lr_check else disp


def head_depth_from_disparity(disp: np.ndarray, H: HeadStereo, z_range=(0.2, 2.5)) -> np.ndarray:
    """rectified 왼쪽 disparity -> 목표 pinhole 화면의 z (m, 0 = 없음). 역방향 사상 (nearest)."""
    flat = disp.reshape(-1)
    ok = H.idx >= 0
    d = np.zeros(H.idx.shape, np.float64)
    d[ok] = flat[H.idx[ok]]
    ok &= d > 1.0
    # Q @ [u, v, d, 1] -> rectified 3D; 광선 위의 점이므로 z_t = Z_r / w
    Q = H.Q
    W = Q[3, 2] * d + Q[3, 3]
    Zr = np.where(ok, Q[2, 3] / np.where(ok, W, 1.0), 0.0)
    z = Zr * H.inv_w
    ok &= (z >= z_range[0]) & (z <= z_range[1])
    return np.where(ok, z, 0.0).reshape(H.tgt_hw)


def wrist_depth(raw_u16: np.ndarray, scale_m: float, corr: float, letterbox: bool, z_max: float = 3.0) -> np.ndarray:
    """D435i aligned depth -> m. calib v4: Pc = raw * depth_scale * wrist_depth_scale[side]. z_max 넘는 값 (65535 포화 등) 은 0."""
    if raw_u16.shape != (SRC_H, SRC_W):
        raise ValueError(f"wrist depth must be {(SRC_H, SRC_W)}, got {raw_u16.shape}")
    z = raw_u16.astype(np.float64) * float(scale_m) * float(corr)
    z[z > z_max] = 0.0
    if letterbox:
        z = np.pad(z, ((LB_PAD, LB_PAD), (0, 0)))
    return z


def distortion_shift_px(cfg: BridgeConfig) -> np.ndarray:
    """정책 영상 (왜곡 있음) 화소 -> 보내는 pinhole 화소의 이동 (640 화소 단위), 480x640. attention 어긋남의 크기."""
    K = cfg.calib["head_intrinsics"]["policy_crop_640x480"]["K"]
    K = np.array(K)
    v, u = np.mgrid[0:SRC_H, 0:SRC_W].astype(np.float64)
    pts = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, cfg.dist_head, P=K).reshape(SRC_H, SRC_W, 2)
    return np.hypot(und[..., 0] - u, und[..., 1] - v)


# ---------------------------------------------------------------------------------------------- main fn
def raw_to_ag3s(raw: dict, cfg: BridgeConfig, *, seq: int = 0, reset: bool = False,
                exec_feedback: Optional[dict] = None, phase: str = "approach",
                active_manipulators: Sequence[str] = (), diag: Optional[dict] = None) -> dict:
    """`raw/*` -> `ag3s/*` (wire.pack_request 결과 중 ag3s 키만). 순수 함수 (cfg 는 읽기만).

    `diag` 를 주면 단계 시간 (ms) · head 자세 편차 · 유효 화소 비율 · 중간 depth (m) 를 채운다.
    """
    from AG3S.trajopt import wire

    t0 = time.perf_counter()
    tm = {}
    j24 = np.asarray(raw["raw/joints24"], np.float64)
    q20 = q20_from_joints24(j24)
    stamps4 = np.asarray(raw["raw/stamps"], np.float64).reshape(-1)
    if stamps4.shape != (4,):
        raise ValueError(f"raw/stamps must be (4,), got {stamps4.shape}")
    dscale = np.asarray(raw["raw/depth_scale"], np.float64).reshape(-1)
    t = time.perf_counter()
    L = decode_png(raw["raw/head_left"], cv2.IMREAD_GRAYSCALE)
    R = decode_png(raw["raw/head_right"], cv2.IMREAD_GRAYSCALE)
    dl = decode_png(raw["raw/left_depth"])
    dr = decode_png(raw["raw/right_depth"])
    tm["decode_ms"] = (time.perf_counter() - t) * 1e3
    if L.shape != (720, 1280) or R.shape != (720, 1280):
        raise ValueError(f"head images must be 720x1280 gray, got {L.shape} {R.shape}")
    if dl.dtype != np.uint16 or dr.dtype != np.uint16:
        raise ValueError(f"wrist depth must be uint16, got {dl.dtype} {dr.dtype}")

    dev = head_pose_dev_deg(j24)
    cams = list(CAMERAS)
    notes = []
    if dev > cfg.head_pose_tol_deg:
        notes.append(f"torso/head moved {dev:.2f} deg from the calibrated fixed pose")
        if cfg.drop_head_if_moved:
            cams.remove(CAM_HEAD)
            notes.append("zed_left dropped (T_base_headcam no longer valid)")

    depth, K, T = {}, {}, {}
    if CAM_HEAD in cams:
        t = time.perf_counter()
        H = cfg.head
        # maps 가 newImageSize 로 만들어져 remap 이 곧 축소다 (sgbm_scale < 1)
        Lr = cv2.remap(L, *H.mL, cv2.INTER_LINEAR)
        Rr = cv2.remap(R, *H.mR, cv2.INTER_LINEAR)
        tm["rectify_ms"] = (time.perf_counter() - t) * 1e3
        t = time.perf_counter()
        disp = H.sgbm.compute(Lr, Rr).astype(np.float32) / 16.0
        if H.lr_check:
            disp = lr_consistent(Lr, Rr, disp, H)
        tm["sgbm_ms"] = (time.perf_counter() - t) * 1e3
        t = time.perf_counter()
        depth[CAM_HEAD] = head_depth_from_disparity(disp, H, cfg.z_range)
        tm["reproject_ms"] = (time.perf_counter() - t) * 1e3
        K[CAM_HEAD] = cfg.K_head
        T[CAM_HEAD] = cfg.T_base_head
    t = time.perf_counter()
    for cam, side, img, sc in ((CAM_LEFT, "left", dl, dscale[0]), (CAM_RIGHT, "right", dr, dscale[1])):
        depth[cam] = wrist_depth(img, sc, cfg.wrist_depth_corr[side], cfg.letterbox)
        K[cam] = cfg.K_wrist[side]
        T[cam] = cfg.chain.link_pose(q20, f"link_{side}_arm_6") @ cfg.T_link_cam[side]   # chain 에 calib 관절 영점 포함
    tm["wrist_fk_ms"] = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    crop_frac = {}
    for cam in list(depth):
        depth[cam], crop_frac[cam] = crop_depth(depth[cam], K[cam], T[cam], cfg.crop_box)
    tm["crop_ms"] = (time.perf_counter() - t) * 1e3
    st = {CAM_HEAD: stamps4[1], CAM_LEFT: stamps4[2], CAM_RIGHT: stamps4[3]}
    t = time.perf_counter()
    packed = wire.pack_request(
        {}, cameras=cams, depth=depth, intrinsics=K, extrinsics=T,
        robot_state={c: q20 for c in cams}, stamps={c: float(st[c]) for c in cams}, phase=phase,
        active_manipulators=tuple(active_manipulators), reset=bool(reset), seq=int(seq),
        exec_feedback=exec_feedback if exec_feedback is not None else wire.no_exec_feedback(
            "real RB-Y1 bridge: the UPC client sends no execution log"),
        render_stamps={c: float(st[c]) for c in cams}, stamp_mode="render_end")
    tm["pack_ms"] = (time.perf_counter() - t) * 1e3
    tm["total_ms"] = (time.perf_counter() - t0) * 1e3
    if diag is not None:
        diag.update(timing_ms={k: round(v, 2) for k, v in tm.items()}, head_pose_dev_deg=dev, notes=notes,
                    cameras=cams, t_robot=float(stamps4[0]),
                    stamp_skew_ms=float((max(st[c] for c in cams) - min(st[c] for c in cams)) * 1e3),
                    robot_minus_cam_ms={c: float((stamps4[0] - st[c]) * 1e3) for c in cams},
                    valid_frac={c: float((depth[c] > 0).mean()) for c in cams},
                    crop_removed_frac={c: round(crop_frac.get(c, 0.0), 3) for c in cams},
                    depth_m=depth, head_left=L, q20=q20)
    return packed


def strip_raw(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("raw/")}


def has_raw(obs: dict) -> bool:
    return any(k.startswith("raw/") for k in obs)


# ---------------------------------------------------------------------------------------------- sidecar
def raw_from_sidecar(sd: str | pathlib.Path, frame: int, *, as_png: bool = True) -> dict:
    """sidecar 폴더의 한 frame 을 UPC 가 보낼 `raw/*` 형식으로 (PNG bytes 그대로)."""
    sd = pathlib.Path(sd)
    m = json.load(open(sd / "meta.json"))
    if tuple(m["joint_names"]) != JOINTS24_SDK:
        raise ValueError(f"sidecar joint order differs from JOINTS24_SDK: {m['joint_names']}")
    J = np.load(sd / "joints24.npy")
    G = np.load(sd / "gripper_raw.npy")
    import csv
    rows = {int(r["frame_index"]): r for r in csv.DictReader(open(sd / "frames.csv"))}
    r = rows[frame]
    off = int(m.get("frame_index_offset", 0))

    def png(p):
        b = pathlib.Path(p).read_bytes()
        return np.frombuffer(b, np.uint8) if as_png else cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    name = f"{frame:06d}.png"
    ds = m["depth_scale_m_per_unit"]
    return {
        "raw/head_left": png(sd / "head_left" / name), "raw/head_right": png(sd / "head_right" / name),
        "raw/left_depth": png(sd / "left_depth" / name), "raw/right_depth": png(sd / "right_depth" / name),
        "raw/depth_scale": np.array([ds["left"], ds["right"]], np.float64),
        "raw/joints24": J[frame - off].astype(np.float64), "raw/gripper_raw": G[frame - off].astype(np.float64),
        "raw/stamps": np.array([float(r["t_robot"]), float(r["t_head"]), float(r["t_left"]), float(r["t_right"])]),
    }


def sidecar_dir(episode_dir: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(episode_dir)
    if (p / "meta.json").exists() and (p / "joints24.npy").exists():
        return p
    hits = sorted(p.glob("sidecar/*/meta.json"))
    if not hits:
        raise FileNotFoundError(f"no sidecar under {p}")
    return hits[0].parent


def describe(packed: dict) -> list[str]:
    out = []
    for k, v in packed.items():
        if isinstance(v, np.ndarray):
            out.append(f"{k}: ndarray {v.shape} {v.dtype}" + (f" min {v.min()} max {v.max()}" if v.size < 50 or v.dtype == np.uint16 else ""))
        elif isinstance(v, dict):
            out.append(f"{k}: dict {json.dumps({kk: (vv if not isinstance(vv, np.ndarray) else list(vv.shape)) for kk, vv in v.items()})}")
        else:
            out.append(f"{k}: {type(v).__name__} {v!r}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest-sidecar", required=True, help="episode 폴더 (또는 그 안의 sidecar/<episode>)")
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--calib", default=str(DEFAULT_CALIB))
    ap.add_argument("--conf", default=None)
    ap.add_argument("--sgbm-scale", type=float, default=1.0)
    ap.add_argument("--no-letterbox", action="store_true")
    ap.add_argument("--cv-threads", type=int, default=2)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    cv2.setNumThreads(a.cv_threads)
    cfg = load_config(a.calib, a.conf, letterbox=not a.no_letterbox, sgbm_scale=a.sgbm_scale)
    raw = raw_from_sidecar(sidecar_dir(a.selftest_sidecar), a.frame)
    for i in range(a.repeat):
        diag = {}
        packed = raw_to_ag3s(raw, cfg, diag=diag)
        print("timing", diag["timing_ms"])
    print("\n".join(describe(packed)))
    print("head_pose_dev_deg", round(diag["head_pose_dev_deg"], 3), "valid_frac", diag["valid_frac"],
          "stamp_skew_ms", round(diag["stamp_skew_ms"], 1), "robot_minus_cam_ms", diag["robot_minus_cam_ms"], diag["notes"])


if __name__ == "__main__":
    main()
