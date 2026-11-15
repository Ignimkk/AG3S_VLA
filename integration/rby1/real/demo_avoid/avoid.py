"""발표 데모용 장애물 회피 (과제 특화 · 논문에 쓰지 않음): 정책 action chunk 의 오른팔 경로를 장애물 상자 위로 들어 올린다.

방법
1. chunk (50, 16) 의 오른팔 관절 목표 -> FK -> 손목 link (link_right_arm_6) 자세.
2. 충돌 판정: 실물 손 capsule (hand_capsules_v1.json, link6 기준) + 그리퍼가 닫혀 있으면 손가락 아래 매달린 물체 capsule
   vs 장애물 상자 (base 기준 AABB, margin 만큼 키움).
3. 닿는 step 마다 손 전체가 상자 윗면 + margin 위로 가도록 필요한 z 증가량을 구하고, 앞뒤로 step 당 lift_rate_m 기울기로
   완만하게 올리고 내린다 (client 의 step 제한 0.05 rad · 첫 목표 0.25 rad 정지에 걸리지 않게).
   chunk 첫 step 의 올림은 "현재 손 높이 - 정책 첫 목표 높이" + lift_rate_m 까지만 (이미 올라가 있으면 그 높이를 이어 간다).
4. 바뀐 손목 자세 (위치만 z 이동, 방향 그대로) 를 IK (damped least squares, 위치 + 회전행렬 9 성분) 로 관절 목표로.
5. 언제 고치는가 (11-15 컵 시험): 잡기 전 · 그리퍼를 닫는 중에는 고치지 않는다 (잡기를 방해하지 않게). state 그리퍼가 닫힌 뒤
   (잡기 끝) 부터 놓은 뒤 돌아오는 경로까지 고친다. 단계 판단은 proxy (avoid_proxy.EpisodePhase) 가 하고 active 로 넘긴다.
torso · head · 왼팔은 수집 때 자세로 고정 (정책 state 의 왼팔 값, torso/head 는 collect/env.sh 준비 자세).
"""
from __future__ import annotations

import json
import pathlib
import sys
from dataclasses import dataclass, field

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

TORSO_RAD = np.radians([0, 45, -90, 55, 0, 0])
HEAD_RAD = np.radians([0, -40])
R_ARM = slice(8, 15)   # 정책 16D 에서 오른팔
R_GRIP = 15
L_ARM = slice(0, 7)


@dataclass
class Box:
    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def from_json(cls, path):
        d = json.load(open(path))
        return cls(np.asarray(d["min"], float), np.asarray(d["max"], float))

    def dist(self, P):
        """점들 -> 상자까지 거리 (안이면 음수 대신 0)."""
        d = np.maximum(np.maximum(self.lo - P, 0), np.maximum(P - self.hi, 0))
        return np.linalg.norm(d, axis=-1)


@dataclass
class AvoidConfig:
    margin_m: float = 0.04          # 상자와 손 · 물체 사이 여유
    ramp_steps: int = 6             # (예전 방식, 쓰지 않음) lift_rate_m 으로 바뀜
    lift_rate_m: float = 0.01       # step 당 올림 변화 상한 (15 Hz 1 cm ≈ 관절 0.04 rad, client step 제한 0.05 rad 안)
    max_lift_m: float = 0.25
    held_len_m: float = 0.03        # 그리퍼를 닫았을 때 손가락 끝 아래로 매달린 물체 길이 (빨간 블록; 컵을 쥐면 0.10)
    held_radius_m: float = 0.035    # (빨간 블록 2x4 반 길이 3.2 cm; 컵이면 0.045)
    grip_closed_below: float = 0.5  # 정책 그리퍼 값 (1 = 열림) 이 이보다 작으면 물체를 쥔 것으로 본다
    state_closed_below: float = 0.6 # state 그리퍼 (측정) 가 이보다 작으면 잡기가 끝난 것 (블록을 쥐면 ~0.51 에서 멈춤)
    climb_rate_m: float = 0.01      # climb 방식: step 당 올림 상한
    descend_rate_m: float = 0.01    # climb 방식: step 당 내림 상한
    xy_rate_m: float = 0.02         # climb 방식: step 당 수평 이동 상한 (정책 보통 속도 < 1 cm/step 이라 평소엔 걸리지 않는다)
    rot_rate_deg: float = 3.0       # climb 방식: step 당 손 방향 변화 상한 (올리는 동안 방향을 고정했다가 천천히 따라간다)
    # arc 방식 (11-15 사용자: "컵에 접근하다가 컵 위로 올라갔다가 다시 조금 내려오는 궤적, 마지막에 놓기")
    arc_margin_m: float = 0.04      # 컵 윗면과 쥔 블록 아래 끝 사이 여유
    arc_slope: float = 1.0          # 컵 테두리 (+ 블록 반 폭) 밖 수평 거리 1 m 당 요구 높이 감소 (1.0 = 45 도 언덕)
    arc_block_below_tip_m: float = 0.03   # 쥔 블록 아래 끝 = 손가락 끝 - 이 값
    arc_block_half_m: float = 0.035       # 쥔 블록 수평 반 폭
    ik_iters: int = 30
    ik_damping: float = 1e-3
    ik_rot_weight: float = 0.3      # 회전행렬 성분 가중 (m 단위 위치와 비슷하게)
    ik_ref_weight: float = 0.05     # null space 에서 정책 원래 관절 쪽으로 당기는 비율 (7 자유도 표류 -> step 사이 관절 튐 방지)
    modify_steps: int = 50          # chunk 앞 몇 step 까지 고칠지
    only_when_holding: bool = True  # 물체를 쥔 (그리퍼 닫힘) 운반 구간만 고친다 — 잡기 전 접근은 정책 그대로 (잡기를 방해하지 않게)


class RightArmKinematics:
    def __init__(self, hand_json: str | pathlib.Path):
        import casadi as ca
        from AG3S.ag3s.robot_models.urdf_sphere_chain import load_rby1

        names = [f"torso_{i}" for i in range(6)] + [f"right_arm_{i}" for i in range(7)] + [f"left_arm_{i}" for i in range(7)] + ["head_0", "head_1"]
        import os
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            self.chain = load_rby1(joint_names=names)
        finally:
            os.chdir(cwd)
        qr = ca.SX.sym("qr", 7)
        ql = ca.SX.sym("ql", 7)
        qf = ca.vertcat(ca.DM(TORSO_RAD), qr, ql, ca.DM(HEAD_RAD))
        T = self.chain.link_pose_symbolic(qf, "link_right_arm_6")
        feat = ca.vertcat(T[0:3, 3], ca.reshape(T[0:3, 0:3], 9, 1))
        self.f_T = ca.Function("T", [qr, ql], [T])
        self.f_feat = ca.Function("feat", [qr, ql], [feat, ca.jacobian(feat, qr)])
        off = ca.SX.sym("off", 3)   # link6 기준 점 (손가락 끝 등): 그 점의 위치 + 회전행렬
        feat_pt = ca.vertcat(T[0:3, 0:3] @ off + T[0:3, 3], ca.reshape(T[0:3, 0:3], 9, 1))
        self.f_feat_pt = ca.Function("feat_pt", [qr, ql, off], [feat_pt, ca.jacobian(feat_pt, qr)])
        lim = [(j.lower, j.upper) for j in self.chain.model.joints if j.name in [f"right_arm_{i}" for i in range(7)]] \
            if hasattr(self.chain, "model") else []
        self.lo = np.array([l for l, _ in lim], float) if len(lim) == 7 else np.full(7, -np.inf)
        self.hi = np.array([h for _, h in lim], float) if len(lim) == 7 else np.full(7, np.inf)
        H = json.load(open(hand_json))
        self.hand_caps = [(np.array(c["a"]), np.array(c["b"]), float(c["radius"]), c.get("role", "body"))
                          for c in H["sides"]["right"]["capsules"]]
        fing = [c for c in self.hand_caps if c[3].startswith("fingers")]
        self.fingertip_local = fing[0][1] if fing else np.array([0, 0, -0.27])

    def pose(self, qr, ql):
        return np.array(self.f_T(qr, ql))

    def ik(self, T_target, q0, ql, cfg: AvoidConfig, q_ref=None, point=None):
        """q_ref: null space 가 흘러가지 않게 당기는 기준 관절 (보통 정책의 원래 목표). 없으면 q0.
        point: link6 기준 점 (예: 손가락 끝). 주면 손목 원점 대신 그 점의 위치를 맞춘다 — 관절 한계 때문에 방향을 다 못 맞춰도
        그 점 (쥔 물체) 은 목표에 있게."""
        q = q0.copy()
        q_ref = q0 if q_ref is None else np.asarray(q_ref, float)
        w = np.r_[np.ones(3), np.full(9, cfg.ik_rot_weight)]
        pt = np.zeros(3) if point is None else np.asarray(point, float)
        tgt = np.r_[T_target[:3, :3] @ pt + T_target[:3, 3], T_target[:3, :3].reshape(-1, order="F")]
        for _ in range(cfg.ik_iters):
            f, J = self.f_feat_pt(q, ql, pt)
            e = (np.array(f).ravel() - tgt) * w
            Jw = np.array(J) * w[:, None]
            # 한계에 붙어 밖으로 밀리는 관절은 빼고 다시 푼다 (active set; clip 만 하면 나머지 관절이 보상하지 못한다)
            free = np.ones(7, bool)
            for _ in range(3):
                Jf = Jw * free[None, :]
                dq = -np.linalg.solve(Jf.T @ Jf + cfg.ik_damping * np.eye(7), Jf.T @ e)
                # null space 에서만 정책 관절 쪽으로 (손 위치 · 방향 목표와 다투지 않게)
                N = np.eye(7) - np.linalg.pinv(Jf, rcond=1e-4) @ Jf
                dq = (dq - cfg.ik_ref_weight * N @ (q - q_ref)) * free
                block = free & (((q >= self.hi - 1e-6) & (dq > 0)) | ((q <= self.lo + 1e-6) & (dq < 0)))
                if not block.any():
                    break
                free &= ~block
            q = np.clip(q + dq, self.lo, self.hi)
            if np.linalg.norm(dq) < 1e-6:
                break
        f, _ = self.f_feat_pt(q, ql, pt)
        f = np.array(f).ravel()
        pos_err = float(np.linalg.norm(f[:3] - tgt[:3]))
        self.last_rot_err = float(np.linalg.norm(f[3:] - tgt[3:]))   # 회전행렬 성분 차 (Frobenius, ~ rad)
        return q, pos_err

    def body_points(self, T, holding: bool, cfg: AvoidConfig):
        """손 capsule 축 위 점들과 반지름 (base 기준). 쥐고 있으면 손가락 끝 아래 물체 capsule 도."""
        pts, rad = [], []
        for a, b, r, _ in self.hand_caps:
            for t in np.linspace(0, 1, 7):
                pts.append(T[:3, :3] @ (a + t * (b - a)) + T[:3, 3])
                rad.append(r)
        if holding:
            tip = T[:3, :3] @ self.fingertip_local + T[:3, 3]
            for t in np.linspace(0, 1, 5):
                pts.append(tip - np.array([0, 0, cfg.held_len_m * t]))
                rad.append(cfg.held_radius_m)
        return np.array(pts), np.array(rad)


def modify_chunk(chunk: np.ndarray, state: np.ndarray, kin: RightArmKinematics, box: Box, cfg: AvoidConfig, active: bool | None = None):
    """chunk (H, 16) 정책 순서 절대 목표 -> 수정된 chunk, 정보.

    active: None 이면 예전 규칙 (only_when_holding: chunk 그리퍼가 닫힌 step 만). True 면 모든 step (잡기 뒤 · 놓은 뒤 단계),
    False 면 고치지 않는다. 쥔 물체 capsule 은 chunk 그리퍼가 닫힌 step 에만 붙인다.
    """
    H = min(len(chunk), cfg.modify_steps)
    ql = np.asarray(state[L_ARM], float)
    holding_mask = chunk[:H, R_GRIP] < cfg.grip_closed_below
    if active is None:
        allowed = holding_mask if cfg.only_when_holding else np.ones(H, bool)
    else:
        allowed = np.full(H, bool(active))
    info = {"hit_steps": 0, "max_lift_m": 0.0, "ik_pos_err_max_m": 0.0, "active": bool(allowed.any())}
    if not allowed.any():
        return chunk, info
    Ts = [kin.pose(chunk[k, R_ARM], ql) for k in range(H)]
    need = np.zeros(H)
    for k in range(H):
        if not allowed[k]:
            continue
        P, r = kin.body_points(Ts[k], bool(holding_mask[k]), cfg)
        hit = box.dist(P) < r + cfg.margin_m
        if hit.any():
            need[k] = min(cfg.max_lift_m, float(np.max((box.hi[2] + cfg.margin_m + r - (P[:, 2]))[hit])))
    info.update(hit_steps=int((need > 0).sum()), max_lift_m=float(need.max()) if H else 0.0)
    if not need.any():
        return chunk, info
    # 경사: lift[k] = max_j need[j] - rate * |k - j|  (step 당 변화 <= rate)
    k_idx = np.arange(H)
    lift = np.max(np.clip(need[None, :] - cfg.lift_rate_m * np.abs(k_idx[:, None] - k_idx[None, :]), 0, None), axis=1)
    # 첫 step: 지금 손 높이 (state) 에서 이어지게. 정책이 이미 올라간 손을 끌어내리려 하면 그 차이만큼은 바로 유지한다.
    z_now = kin.pose(np.asarray(state[R_ARM], float), ql)[2, 3]
    base = max(0.0, float(z_now - Ts[0][2, 3]))
    lift = np.minimum(lift, base + cfg.lift_rate_m * (k_idx + 1))
    lift[~allowed] = 0.0
    out = chunk.copy()
    q_prev = None
    errs = []
    for k in range(H):
        if lift[k] <= 0:
            q_prev = None
            continue
        Tt = Ts[k].copy()
        Tt[2, 3] += lift[k]
        # 시작값: 앞 step 의 해 + 정책 경로의 변화 (null space 를 이어 가게)
        q0 = chunk[k, R_ARM] if q_prev is None else q_prev + (chunk[k, R_ARM] - chunk[k - 1, R_ARM])
        q, err = kin.ik(Tt, np.asarray(q0, float), ql, cfg, q_ref=chunk[k, R_ARM])
        out[k, R_ARM] = q
        q_prev = q
        errs.append(err)
    info["ik_pos_err_max_m"] = float(max(errs)) if errs else 0.0
    info["lift0_m"] = float(lift[0])
    info["lift_m"] = lift.round(4).tolist()
    return out, info


def required_wrist_z(R, xy, z, kin: RightArmKinematics, box: Box, holding: bool, cfg: AvoidConfig) -> float:
    """손목 (link6) 이 (xy, z), 방향 R 일 때 몸 (손 capsule + 쥔 물체) 이 상자 위로 지나려면 필요한 손목 z.
    수평으로 상자 바닥면 (+ r + margin) 과 겹치는 점만 본다. 겹치는 점이 없으면 -inf."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [xy[0], xy[1], z]
    P, r = kin.body_points(T, holding, cfg)
    dxy = np.linalg.norm(np.maximum(np.maximum(box.lo[:2] - P[:, :2], 0), np.maximum(P[:, :2] - box.hi[:2], 0)), axis=1)
    over = dxy < r + cfg.margin_m
    if not over.any():
        return -np.inf
    return float(z + np.max((box.hi[2] + cfg.margin_m + r - P[:, 2])[over]))


def modify_chunk_climb(chunk: np.ndarray, state: np.ndarray, kin: RightArmKinematics, box: Box, cfg: AvoidConfig, active: bool):
    """'먼저 수직으로 올리고, 충분히 높아야 옆으로' (11-15 컵 시험). 손가락 끝 (쥔 물체 위치) 을 지금 (state) 에서 step 마다 굴린다.

    step k: 방향 R 은 정책 방향 쪽으로 step 당 rot_rate_deg 까지 (정책과 비슷한 자세 -> 관절 5 상한 1.92 rad 에 덜 걸린다;
    손목 방향을 고정한 채 20 cm 올리면 상한에 걸려 IK 가 방향을 놓친다, 11-15 재생).
    손가락 끝을 정책 손가락 끝 쪽으로 수평 이동한 후보 (xy_rate 상한) 에서 몸 (손 capsule + 쥔 물체) 이 상자 위로 지나는 데
    필요한 높이가 지금 높이 + climb_rate 안이면 그 xy 로 가고 높이 = max(정책, 필요) (내림은 descend_rate 상한).
    아니면 손가락 끝 xy 를 그대로 두고 climb_rate 만큼 올린다. 결과가 정책 목표와 같으면 원래 관절값을 그대로 쓴다.
    """
    from scipy.spatial.transform import Rotation as Rot
    H = min(len(chunk), cfg.modify_steps)
    info = {"hit_steps": 0, "max_lift_m": 0.0, "ik_pos_err_max_m": 0.0, "ik_rot_err_max": 0.0, "active": bool(active), "held_xy_steps": 0}
    if not active:
        return chunk, info
    ql = np.asarray(state[L_ARM], float)
    f = kin.fingertip_local
    T_now = kin.pose(np.asarray(state[R_ARM], float), ql)
    Rp = T_now[:3, :3].copy()
    p = Rp @ f + T_now[:3, 3]                      # 지금 손가락 끝
    max_rot = np.radians(cfg.rot_rate_deg)
    holding_mask = chunk[:H, R_GRIP] < cfg.grip_closed_below
    out = chunk.copy()
    q_prev = None
    errs, rerrs, lifts = [], [], []
    for k in range(H):
        Tk = kin.pose(chunk[k, R_ARM], ql)
        Rk = Tk[:3, :3]
        d = Rk @ f + Tk[:3, 3]                     # 정책 손가락 끝
        hold = bool(holding_mask[k])
        rv = Rot.from_matrix(Rp.T @ Rk).as_rotvec()
        ang = np.linalg.norm(rv)
        R = Rk if ang <= max_rot else Rp @ Rot.from_rotvec(rv * max_rot / ang).as_matrix()
        off = R @ f                                 # 손목 -> 손가락 끝
        dxy = d[:2] - p[:2]
        n = np.linalg.norm(dxy)
        cand = p[:2] + (dxy if n <= cfg.xy_rate_m else dxy * cfg.xy_rate_m / n)
        zr = required_wrist_z(R, cand - off[:2], d[2] - off[2], kin, box, hold, cfg) + off[2]   # 필요한 손가락 끝 높이
        if zr <= p[2] + cfg.climb_rate_m:
            z = float(np.clip(max(d[2], zr), p[2] - cfg.descend_rate_m, p[2] + cfg.climb_rate_m))
            new = np.r_[cand, max(z, zr)]
        else:
            new = np.r_[p[:2], p[2] + cfg.climb_rate_m]
            info["held_xy_steps"] += 1
        p, Rp = new, R
        lifts.append(float(new[2] - d[2]))
        rot_dev = np.degrees(np.linalg.norm(Rot.from_matrix(R.T @ Rk).as_rotvec()))
        if np.linalg.norm(new - d) < 1e-4 and rot_dev < 0.1:
            q_prev = None
            continue
        info["hit_steps"] += 1
        Tt = np.eye(4)
        Tt[:3, :3] = R
        Tt[:3, 3] = new - off
        q0 = chunk[k, R_ARM] if q_prev is None else q_prev + (chunk[k, R_ARM] - chunk[k - 1, R_ARM])
        q, err = kin.ik(Tt, np.asarray(q0, float), ql, cfg, q_ref=chunk[k, R_ARM], point=f)
        out[k, R_ARM] = q
        q_prev = q
        errs.append(err)
        rerrs.append(kin.last_rot_err)
    info["max_lift_m"] = float(max(lifts)) if lifts else 0.0
    info["ik_pos_err_max_m"] = float(max(errs)) if errs else 0.0
    info["ik_rot_err_max"] = float(max(rerrs)) if rerrs else 0.0
    info["lift_m"] = np.round(lifts, 4).tolist()
    return out, info


def arc_required_tip_z(xy, box: Box, cfg: AvoidConfig) -> float:
    """손가락 끝이 xy 에 있을 때 필요한 최소 높이 (언덕). 컵 (box 수평 원 근사) 위 = 윗면 + 여유 + 블록 아래 길이,
    테두리 (+ 블록 반 폭) 밖으로 수평 거리 d 만큼 떨어지면 arc_slope * d 만큼 낮아진다."""
    c = (box.lo[:2] + box.hi[:2]) / 2
    r_cup = float(np.min(box.hi[:2] - box.lo[:2])) / 2
    d = max(0.0, float(np.linalg.norm(np.asarray(xy)[:2] - c)) - r_cup - cfg.arc_block_half_m)
    return float(box.hi[2] + cfg.arc_margin_m + cfg.arc_block_below_tip_m - cfg.arc_slope * d)


def modify_chunk_arc(chunk: np.ndarray, state: np.ndarray, kin: RightArmKinematics, box: Box, cfg: AvoidConfig, active: bool):
    """쥔 뒤 운반을 컵 위로 넘어가는 호로 (발표 데모용). 손가락 끝을 state 에서 step 마다 굴린다.

    step k: 방향은 정책 쪽으로 rot_rate_deg/step. 정책 손가락 끝 쪽으로 수평 이동한 후보 (xy_rate) 에서 언덕 높이
    (arc_required_tip_z) 가 지금 + climb_rate 안이면 그 xy 로 가고 높이 = max(정책, 언덕) (내림 descend_rate),
    아니면 xy 를 두고 climb_rate 만큼 올린다 (언덕이 완만하면 거의 걸리지 않는다). 지나간 뒤에는 언덕이 낮아져
    정책 높이로 내려온다. 그리퍼는 정책 그대로 (바구니 위에서 놓기). IK 는 손가락 끝 점 + active set."""
    from scipy.spatial.transform import Rotation as Rot
    H = min(len(chunk), cfg.modify_steps)
    info = {"hit_steps": 0, "max_lift_m": 0.0, "ik_pos_err_max_m": 0.0, "ik_rot_err_max": 0.0, "active": bool(active), "held_xy_steps": 0}
    if not active:
        return chunk, info
    ql = np.asarray(state[L_ARM], float)
    f = kin.fingertip_local
    T_now = kin.pose(np.asarray(state[R_ARM], float), ql)
    Rp = T_now[:3, :3].copy()
    p = Rp @ f + T_now[:3, 3]
    max_rot = np.radians(cfg.rot_rate_deg)
    out = chunk.copy()
    q_prev = None
    errs, rerrs, lifts = [], [], []
    for k in range(H):
        Tk = kin.pose(chunk[k, R_ARM], ql)
        Rk = Tk[:3, :3]
        d = Rk @ f + Tk[:3, 3]
        rv = Rot.from_matrix(Rp.T @ Rk).as_rotvec()
        ang = np.linalg.norm(rv)
        R = Rk if ang <= max_rot else Rp @ Rot.from_rotvec(rv * max_rot / ang).as_matrix()
        dxy = d[:2] - p[:2]
        n = np.linalg.norm(dxy)
        cand = p[:2] + (dxy if n <= cfg.xy_rate_m else dxy * cfg.xy_rate_m / n)
        zr = arc_required_tip_z(cand, box, cfg)
        if zr <= p[2] + cfg.climb_rate_m:
            z = float(np.clip(max(d[2], zr), p[2] - cfg.descend_rate_m, p[2] + cfg.climb_rate_m))
            new = np.r_[cand, max(z, min(zr, p[2] + cfg.climb_rate_m))]
        else:
            new = np.r_[p[:2], p[2] + cfg.climb_rate_m]
            info["held_xy_steps"] += 1
        p, Rp = new, R
        lifts.append(float(new[2] - d[2]))
        rot_dev = np.degrees(np.linalg.norm(Rot.from_matrix(R.T @ Rk).as_rotvec()))
        if np.linalg.norm(new - d) < 1e-4 and rot_dev < 0.1:
            q_prev = None
            continue
        info["hit_steps"] += 1
        Tt = np.eye(4)
        Tt[:3, :3] = R
        Tt[:3, 3] = new - R @ f
        q0 = chunk[k, R_ARM] if q_prev is None else q_prev + (chunk[k, R_ARM] - chunk[k - 1, R_ARM])
        q, err = kin.ik(Tt, np.asarray(q0, float), ql, cfg, q_ref=chunk[k, R_ARM], point=f)
        out[k, R_ARM] = q
        q_prev = q
        errs.append(err)
        rerrs.append(kin.last_rot_err)
    info["max_lift_m"] = float(max(lifts)) if lifts else 0.0
    info["ik_pos_err_max_m"] = float(max(errs)) if errs else 0.0
    info["ik_rot_err_max"] = float(max(rerrs)) if rerrs else 0.0
    info["lift_m"] = np.round(lifts, 4).tolist()
    return out, info

