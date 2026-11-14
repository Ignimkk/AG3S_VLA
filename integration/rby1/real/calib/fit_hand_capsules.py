"""측정한 손 점 (head stereo, 손목에 붙어 반복해서 보이는 voxel) 에 capsule 을 맞춘다 — 실물 손목 · 그리퍼 근사 모델 v0.

입력: head_stereo_hand.py 가 남긴 손 voxel (다시 계산), 손목 depth 에서 본 손가락 끝 근처 점.
방법: 손 voxel 을 k-means (k=3) 로 나누고, 덩어리마다 주축 (PCA) 양 끝 (2–98 percentile) 을 잇는 capsule,
      반지름 = 축까지 거리 95 percentile + margin. 손가락 끝: 손목 depth 의 가까운 점 덩어리를 감싸는 capsule 1 개.
출력: link_*_arm_6 기준 capsule 목록 (JSON), 점 · capsule 그림, head 영상 overlay.
주의: 근사다. head 에서 보이지 않는 면 (아래 · 안쪽) 은 점이 없으므로 margin 으로만 덮는다.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cv2  # noqa: E402
from scipy.cluster.vq import kmeans2  # noqa: E402

import handeye_check as hc  # noqa: E402
import head_stereo_hand as hs  # noqa: E402


def capsule_from(P, margin):
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    ax = Vt[0]
    t = (P - c) @ ax
    a, b = c + np.percentile(t, 2) * ax, c + np.percentile(t, 98) * ax
    ab = b - a
    tt = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    d = np.linalg.norm(P - (a + tt[:, None] * ab), axis=1)
    return {"a": a.tolist(), "b": b.tolist(), "radius": float(np.percentile(d, 95) + margin), "n_points": int(len(P))}


def seg_dist(P, a, b):
    a, b = np.asarray(a), np.asarray(b)
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin-mm", type=float, default=10.0)
    a = ap.parse_args()
    D = pathlib.Path(a.capture_dir)
    out = pathlib.Path(a.out)
    C = json.load(open(a.calib))
    J = json.load(open(out / "joint_refine.json"))
    table_z = float(np.array(J["T_base_board"])[2, 3])
    TH = np.array(C["T_base_headcam_left_eye"])
    conf = sorted(D.glob("info_*/SN23282.conf"))[0]
    S = hs.stereo_setup(conf, sign=-1.0)
    from AG3S.ag3s.robot_models.urdf_sphere_chain import load_rby1
    os.chdir(ROOT)
    caps = sorted(p for p in D.iterdir() if p.is_dir() and p.name.startswith("A"))
    names = [n for n in json.load(open(caps[0] / "meta.json"))["joint_names"] if not n.endswith("wheel")]
    chain = load_rby1(joint_names=names)

    # 손 voxel (head stereo)
    vox = {"right": [], "left": []}
    for p in caps:
        raw = cv2.imread(str(p / "zed_raw.png"))
        if raw is None:
            continue
        m = json.load(open(p / "meta.json"))
        q = dict(zip(m["joint_names"], m["q_before"]))
        qv = np.array([q[n] for n in names])
        d, _ = hs.disparity(raw, S)
        Pb = (TH[:3, :3] @ hs.points_cam(d, S).T).T + TH[:3, 3]
        Pb = Pb[Pb[:, 2] > table_z + 0.015]
        for side in vox:
            Tl = chain.link_pose(qv, f"link_{side}_arm_6")
            Pl = (Tl[:3, :3].T @ (Pb - Tl[:3, 3]).T).T
            sel = (np.linalg.norm(Pl[:, :2], axis=1) < 0.15) & (Pl[:, 2] > -0.42) & (Pl[:, 2] < 0.03)
            if sel.sum() > 50:
                vox[side].append(np.unique(np.floor(Pl[sel] / 0.005).astype(int), axis=0))

    # 손가락 끝 근처 점 (손목 depth, 5–22 cm)
    tips = {"right": [], "left": []}
    for side, grp in (("right", "A1"), ("left", "A2")):
        K = np.array(C["wrist_intrinsics"][side]["K"])
        X = np.array(C[f"T_link_{side}_arm_6_cam"])
        for p in sorted(D.glob(f"{grp}_*")):
            dimg = cv2.imread(str(p / f"{side}_depth_aligned.png"), cv2.IMREAD_UNCHANGED)
            sc = json.load(open(p / "meta.json"))["depth_scale_m_per_unit"]
            sc = sc.get(side) if isinstance(sc, dict) else sc
            if dimg is None:
                continue
            z = dimg.astype(float) * float(sc)
            v, u = np.nonzero((z > 0.05) & (z < 0.22))
            if len(u) == 0:
                continue
            zz = z[v, u]
            Pc = np.stack([(u - K[0, 2]) * zz / K[0, 0], (v - K[1, 2]) * zz / K[1, 1], zz], 1)
            tips[side].append((X[:3, :3] @ Pc.T).T + X[:3, 3])

    margin = a.margin_mm / 1000
    model = {"frame": "link_<side>_arm_6 (URDF)", "margin_mm": a.margin_mm, "version": "v0 (approx, 2026-11-14)", "sides": {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for row, side in enumerate(("right", "left")):
        allv = np.concatenate(vox[side])
        u, cnt = np.unique(allv, axis=0, return_counts=True)
        thr = max(5, int(0.2 * len(vox[side])))
        P = (u[cnt >= thr] + 0.5) * 0.005
        cent, lab = kmeans2(P, 3, minit="++", seed=0)
        caps_ = [capsule_from(P[lab == k], margin) for k in range(3) if (lab == k).sum() > 20]
        T = np.concatenate(tips[side]) if tips[side] else np.zeros((0, 3))
        if len(T) > 50:
            # 손가락 끝: 손목 depth 점 중 손 voxel 덩어리에서 떨어진 아래쪽 (z 가장 낮은 30 %) 만
            Tlow = T[T[:, 2] < np.percentile(T[:, 2], 30)] if len(T) > 100 else T
            caps_.append(dict(capsule_from(Tlow, margin), role="fingertips (wrist depth)"))
        allP = np.concatenate([P, T]) if len(T) else P
        dmin = np.min([seg_dist(allP, c["a"], c["b"]) - c["radius"] for c in caps_], axis=0)
        model["sides"][side] = {"capsules": caps_, "coverage_of_points": float((dmin <= 0).mean()),
                                "n_hand_voxels": int(len(P)), "n_tip_points": int(len(T))}
        print(side, "capsules", [(np.round(np.array(c["a"]) * 1000).tolist(), np.round(np.array(c["b"]) * 1000).tolist(),
                                   round(c["radius"] * 1000)) for c in caps_], "coverage", round(model["sides"][side]["coverage_of_points"], 3))
        for k, (i, j, labn) in enumerate(((0, 1, "x-y"), (0, 2, "x-z"), (1, 2, "y-z"))):
            axp = axs[row, k]
            axp.scatter(P[:, i] * 1000, P[:, j] * 1000, s=1, c="#2a6f97", alpha=0.4, label="head stereo (rigid)")
            if len(T):
                axp.scatter(T[::5, i] * 1000, T[::5, j] * 1000, s=1, c="#3d8f5f", alpha=0.4, label="wrist depth (near)")
            for c in caps_:
                A_, B_ = np.array(c["a"]) * 1000, np.array(c["b"]) * 1000
                axp.plot([A_[i], B_[i]], [A_[j], B_[j]], color="#c8553d", lw=2)
                for e in (A_, B_):
                    axp.add_patch(plt.Circle((e[i], e[j]), c["radius"] * 1000, fill=False, color="#c8553d", lw=0.8))
            axp.plot(0, 0, "k+", ms=12)
            axp.set_aspect("equal")
            axp.set_title(f"{side} hand capsules v0 ({labn}, link6 frame, mm)", fontsize=8)
        axs[row, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"approximate real wrist/gripper envelope: k-means(3) capsules on head-stereo hand voxels + fingertip capsule from wrist depth, margin {a.margin_mm:.0f} mm", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "hand_capsules_v0.png", dpi=110)

    # head 영상 overlay (A5self + 손목 촬영 몇 장)
    KL, dL = hc.zed_left_hd(conf)
    tiles = []
    for name in ("A5self_001", "A1_060", "A2_022"):
        p = D / name
        m = json.load(open(p / "meta.json"))
        q = dict(zip(m["joint_names"], m["q_before"]))
        qv = np.array([q[n] for n in names])
        raw = cv2.imread(str(p / "zed_raw.png"))
        img = raw[:, : raw.shape[1] // 2].copy()
        Tcb = hc.inv(TH)
        for side in ("right", "left"):
            Tl = chain.link_pose(qv, f"link_{side}_arm_6")
            for c in model["sides"][side]["capsules"]:
                for t in np.linspace(0, 1, 9):
                    pt = np.array(c["a"]) + t * (np.array(c["b"]) - np.array(c["a"]))
                    pb = Tl[:3, :3] @ pt + Tl[:3, 3]
                    pc = Tcb[:3, :3] @ pb + Tcb[:3, 3]
                    uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), KL, dL)
                    r_px = int(KL[0, 0] * c["radius"] / pc[2])
                    cv2.circle(img, tuple(uv.reshape(2).astype(int)), r_px, (0, 200, 255), 1)
        cv2.putText(img, f"{name}: hand capsules v0 (orange) from calibration + head stereo", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        tiles.append(img)
    cv2.imwrite(str(out / "hand_capsules_v0_overlay.jpg"), np.vstack(tiles))
    res_path = ROOT / "integration/rby1/real/calib/results/hand_capsules_v0.json"
    res_path.write_text(json.dumps(model, indent=1))
    print("wrote", res_path)


if __name__ == "__main__":
    main()
