"""P2 정합 확인: 세 카메라 depth 를 base 좌표 point cloud 로 올리고, 로봇 몸 (URDF 구 + 실물 손 v1.1 capsule) 을 지운 뒤 겹쳐 본다. CPU 만.

- head: ZED raw stereo (SGBM, 공장 calibration) -> T_base_headcam_left_eye.
- 손목: D435i color-aligned depth -> FK(link_<side>_arm_6) @ T_link_cam.
- 로봇 몸 지우기: AG3S 로봇 모델 (URDF 구, 손목 link 까지) + hand_capsules_v1.json (손목 아래).
판정 지표:
  (1) 테이블 면 높이: 카메라마다 테이블 영역 점의 z 중앙값 — 같아야 한다 (mm 차이).
  (2) 겹침: 두 카메라 point cloud 의 가장 가까운 점 거리 중앙값 (겹치는 영역, mm).
  (3) 로봇 몸 근처에 남은 점: 손목 원기둥 (반경 0.2 m) 안에 지우고 남은 점 수.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cv2  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import fit_hand_capsules as fh  # noqa: E402
import head_stereo_hand as hs  # noqa: E402


def wrist_points(cap, side, C):
    dimg = cv2.imread(str(cap / f"{side}_depth_aligned.png"), cv2.IMREAD_UNCHANGED)
    if dimg is None:
        return None
    sc = json.load(open(cap / "meta.json"))["depth_scale_m_per_unit"]
    sc = sc.get(side) if isinstance(sc, dict) else sc
    K = np.array(C["wrist_intrinsics"][side]["K"])
    z = dimg.astype(float) * float(sc)
    v, u = np.nonzero((z > 0.15) & (z < 2.0))
    v, u = v[::2], u[::2]
    zz = z[v, u]
    return np.stack([(u - K[0, 2]) * zz / K[0, 0], (v - K[1, 2]) * zz / K[1, 1], zz], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+", help="촬영 폴더들 (zed_raw.png · *_depth_aligned.png · meta.json)")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--hand", required=True)
    ap.add_argument("--conf", required=True, help="SN23282.conf")
    ap.add_argument("--table-z", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--robot-margin-mm", type=float, default=10.0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C = json.load(open(a.calib))
    Hm = json.load(open(a.hand))
    TH = np.array(C["T_base_headcam_left_eye"])
    S = hs.stereo_setup(a.conf, sign=-1.0)
    from AG3S.ag3s.robot_models.urdf_sphere_chain import load_rby1
    os.chdir(ROOT)
    caps = [pathlib.Path(c) for c in a.captures]
    names = [n for n in json.load(open(caps[0] / "meta.json"))["joint_names"] if not n.endswith("wheel")]
    chain = load_rby1(joint_names=names)
    marg = a.robot_margin_mm / 1000
    report = {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(caps), 2, figsize=(15, 6.5 * len(caps)), squeeze=False)
    cols = {"head": "#2a6f97", "right": "#c8553d", "left": "#3d8f5f"}
    for row, cap in enumerate(caps):
        m = json.load(open(cap / "meta.json"))
        q = dict(zip(m["joint_names"], m["q_before"]))
        qv = np.array([q[n] for n in names])
        clouds = {}
        raw = cv2.imread(str(cap / "zed_raw.png"))
        if raw is not None:
            d, _ = hs.disparity(raw, S)
            Pc = hs.points_cam(d, S, step=2)
            clouds["head"] = (TH[:3, :3] @ Pc.T).T + TH[:3, 3]
        for side in ("right", "left"):
            Pc = wrist_points(cap, side, C)
            if Pc is None:
                continue
            T = chain.link_pose(qv, f"link_{side}_arm_6") @ np.array(C[f"T_link_{side}_arm_6_cam"])
            clouds[side] = (T[:3, :3] @ Pc.T).T + T[:3, 3]
        # 로봇 몸 지우기
        C_, R_ = chain.sphere_centers_numeric(qv)
        R_ = R_ + marg
        tree_r = cKDTree(C_)
        hand_caps = []
        for side in ("right", "left"):
            Tl = chain.link_pose(qv, f"link_{side}_arm_6")
            for c in Hm["sides"][side]["capsules"]:
                hand_caps.append((Tl[:3, :3] @ np.array(c["a"]) + Tl[:3, 3], Tl[:3, :3] @ np.array(c["b"]) + Tl[:3, 3], c["radius"]))
        rep = {}
        kept = {}
        for k, P in clouds.items():
            inside = np.zeros(len(P), bool)
            for i, idx in enumerate(tree_r.query_ball_point(P, r=float(R_.max()))):
                if idx:
                    dd = np.linalg.norm(C_[idx] - P[i], axis=1)
                    inside[i] = bool(np.any(dd <= R_[idx]))
            for A_, B_, r in hand_caps:
                inside |= fh.seg_dist(P, A_, B_) <= r
            Pk = P[~inside]
            kept[k] = Pk
            tab = Pk[(np.abs(Pk[:, 2] - a.table_z) < 0.03)]
            near = 0
            for side in ("right", "left"):
                Tl = chain.link_pose(qv, f"link_{side}_arm_6")
                Pl = (Tl[:3, :3].T @ (Pk - Tl[:3, 3]).T).T
                near += int(((np.linalg.norm(Pl[:, :2], axis=1) < 0.2) & (Pl[:, 2] > -0.45) & (Pl[:, 2] < 0.06) &
                             (Pk[:, 2] > a.table_z + 0.02)).sum())
            rep[k] = {"points": int(len(P)), "removed_as_robot": int(inside.sum()),
                      "table_z_median_mm": float(np.median(tab[:, 2]) * 1000) if len(tab) > 50 else None,
                      "table_points": int(len(tab)), "left_near_wrists_above_table": near}
        # 겹침 (head 를 기준으로 손목 점의 가장 가까운 head 점 거리)
        if "head" in kept:
            th = cKDTree(kept["head"])
            for side in ("right", "left"):
                if side in kept and len(kept[side]):
                    dist, _ = th.query(kept[side], k=1, distance_upper_bound=0.05)
                    ok = np.isfinite(dist)
                    rep[side]["nn_to_head_mm_median"] = float(np.median(dist[ok]) * 1000) if ok.sum() > 50 else None
                    rep[side]["overlap_frac"] = float(ok.mean())
        report[cap.name] = rep
        print(cap.name, json.dumps(rep))
        for col, (i, j, lab) in enumerate(((0, 1, "top view x-y (m)"), (0, 2, "side view x-z (m)"))):
            axp = axs[row, col]
            for k, Pk in kept.items():
                sel = Pk[::max(1, len(Pk) // 30000)]
                axp.scatter(sel[:, i], sel[:, j], s=0.3, c=cols[k], alpha=0.35, label=f"{k} (kept {len(Pk)})")
            for side in ("right", "left"):
                p6 = chain.link_pose(qv, f"link_{side}_arm_6")[:3, 3]
                axp.plot(p6[i], p6[j], "k+", ms=12)
            axp.set_title(f"{cap.name}: {lab}, robot removed (URDF spheres + hand v1.1)", fontsize=9)
            axp.set_aspect("equal")
            if j == 2:
                axp.axhline(a.table_z, color="0.5", lw=0.8, ls="--")
                axp.set_ylim(a.table_z - 0.1, a.table_z + 0.6)
            axp.legend(fontsize=7, markerscale=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "registration_check.png", dpi=90)
    (out / "registration_check.json").write_text(json.dumps(report, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
