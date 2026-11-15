"""발표 데모용 장애물 회피 (과제 특화 · 논문에 쓰지 않음): 정책 action chunk 의 오른팔 경로를 장애물 상자 위로 들어 올린다.

방법
1. chunk (50, 16) 의 오른팔 관절 목표 -> FK -> 손목 link (link_right_arm_6) 자세.
2. 충돌 판정: 실물 손 capsule (hand_capsules_v1.json, link6 기준) + 그리퍼가 닫혀 있으면 손가락 아래 매달린 물체 capsule
   vs 장애물 상자 (base 기준 AABB, margin 만큼 키움).
3. 닿는 step 마다 손 전체가 상자 윗면 + margin 위로 가도록 필요한 z 증가량을 구하고, 앞뒤 ramp step 동안 완만하게 올리고 내린다.
4. 바뀐 손목 자세 (위치만 z 이동, 방향 그대로) 를 IK (damped least squares, 위치 + 회전행렬 9 성분) 로 관절 목표로.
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
    ramp_steps: int = 6             # 올리기 전 · 내린 뒤 완만하게 바꾸는 step 수 (15 Hz 에서 0.4 s)
    max_lift_m: float = 0.25
    held_len_m: float = 0.10        # 그리퍼를 닫았을 때 손가락 끝 아래로 매달린 물체 길이 (컵 높이 정도)
    held_radius_m: float = 0.045
    grip_closed_below: float = 0.5  # 정책 그리퍼 값 (1 = 열림) 이 이보다 작으면 물체를 쥔 것으로 본다
    ik_iters: int = 30
    ik_damping: float = 1e-3
    ik_rot_weight: float = 0.3      # 회전행렬 성분 가중 (m 단위 위치와 비슷하게)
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

    def ik(self, T_target, q0, ql, cfg: AvoidConfig):
        q = q0.copy()
        w = np.r_[np.ones(3), np.full(9, cfg.ik_rot_weight)]
        tgt = np.r_[T_target[:3, 3], T_target[:3, :3].reshape(-1, order="F")]
        for _ in range(cfg.ik_iters):
            f, J = self.f_feat(q, ql)
            e = (np.array(f).ravel() - tgt) * w
            Jw = np.array(J) * w[:, None]
            dq = -np.linalg.solve(Jw.T @ Jw + cfg.ik_damping * np.eye(7), Jw.T @ e)
            q = np.clip(q + dq, self.lo, self.hi)
            if np.linalg.norm(dq) < 1e-6:
                break
        f, _ = self.f_feat(q, ql)
        pos_err = float(np.linalg.norm(np.array(f).ravel()[:3] - tgt[:3]))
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


def modify_chunk(chunk: np.ndarray, state: np.ndarray, kin: RightArmKinematics, box: Box, cfg: AvoidConfig):
    """chunk (H, 16) 정책 순서 절대 목표 -> 수정된 chunk, 정보."""
    H = min(len(chunk), cfg.modify_steps)
    ql = np.asarray(state[L_ARM], float)
    Ts = [kin.pose(chunk[k, R_ARM], ql) for k in range(H)]
    need = np.zeros(H)
    holding_mask = chunk[:H, R_GRIP] < cfg.grip_closed_below
    # 이 chunk 를 시작할 때 이미 쥐고 있었는지 (state 의 그리퍼) 도 본다
    started_holding = state[R_GRIP] < cfg.grip_closed_below
    for k in range(H):
        holding = bool(holding_mask[k])
        if cfg.only_when_holding and not holding:
            continue
        P, r = kin.body_points(Ts[k], holding, cfg)
        hit = box.dist(P) < r + cfg.margin_m
        if hit.any():
            need[k] = min(cfg.max_lift_m, float(np.max((box.hi[2] + cfg.margin_m + r - (P[:, 2]))[hit])))
    info = {"hit_steps": int((need > 0).sum()), "max_lift_m": float(need.max()) if H else 0.0, "ik_pos_err_max_m": 0.0}
    if not need.any():
        return chunk, info
    # ramp: 각 step 의 올림 = max_j need[j] * (1 - |k-j|/(ramp+1))
    lift = np.zeros(H)
    allowed = holding_mask if cfg.only_when_holding else np.ones(H, bool)
    for j in np.nonzero(need)[0]:
        for k in range(max(0, j - cfg.ramp_steps), min(H, j + cfg.ramp_steps + 1)):
            if allowed[k]:
                lift[k] = max(lift[k], need[j] * (1 - abs(k - j) / (cfg.ramp_steps + 1)))
    out = chunk.copy()
    q_prev = None
    errs = []
    for k in range(H):
        if lift[k] <= 0:
            q_prev = None
            continue
        Tt = Ts[k].copy()
        Tt[2, 3] += lift[k]
        q0 = chunk[k, R_ARM] if q_prev is None else q_prev
        q, err = kin.ik(Tt, np.asarray(q0, float), ql, cfg)
        out[k, R_ARM] = q
        q_prev = q
        errs.append(err)
    info["ik_pos_err_max_m"] = float(max(errs)) if errs else 0.0
    info["lift_m"] = lift.round(4).tolist()
    return out, info
