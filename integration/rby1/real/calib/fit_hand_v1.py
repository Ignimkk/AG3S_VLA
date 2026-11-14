"""손 모양 촬영 (H_right_* · H_left_* · H_bg_*) 으로 실물 손 (그리퍼 · bracket · 손목 카메라) 근사 capsule 을 만든다 — v1.

손 점 떼어 내기 (head ZED stereo, SGBM, 공장 calibration, 척도 30.22/30 mm 확인):
  1. 테이블 면 (calibration 보드 z) 보다 5 cm 이상 위.
  2. 배경 (H_bg: 빈 테이블, 양팔 준비 자세) 의 점이 있던 1 cm voxel (±1 voxel) 은 지운다 — 반대 팔 · 테이블 가장자리.
  3. 손목 (link_<side>_arm_6) 기준 원기둥 (반경 0.2 m, z ∈ [-0.45, 0.06] m) 안.
  4. 손목 기준 5 mm voxel 이 2 장 이상에서 보인 것.
capsule: k-means (k=4) 덩어리마다 주축 capsule, 반지름 = 축 거리 95 percentile + margin.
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
from scipy.cluster.vq import kmeans2  # noqa: E402

import fit_hand_capsules as fh  # noqa: E402
import handeye_check as hc  # noqa: E402
import head_stereo_hand as hs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hand_dir")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--table-z", type=float, required=True, help="base 기준 테이블 (보드) 면 높이 m")
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin-mm", type=float, default=10.0)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--overlay-extra", nargs="*", default=[], help="겹쳐 볼 다른 촬영 폴더 (zed_raw + meta)")
    a = ap.parse_args()
    D = pathlib.Path(a.hand_dir)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C = json.load(open(a.calib))
    TH = np.array(C["T_base_headcam_left_eye"])
    conf = sorted(D.glob("info_*/SN23282.conf"))[0]
    S = hs.stereo_setup(conf, sign=-1.0)
    from AG3S.ag3s.robot_models.urdf_sphere_chain import load_rby1
    os.chdir(ROOT)
    caps = sorted(p for p in D.iterdir() if p.is_dir() and p.name.startswith("H_"))
    names = [n for n in json.load(open(caps[0] / "meta.json"))["joint_names"] if not n.endswith("wheel")]
    chain = load_rby1(joint_names=names)

    def base_points(p):
        raw = cv2.imread(str(p / "zed_raw.png"))
        d, _ = hs.disparity(raw, S)
        Pc = hs.points_cam(d, S, step=2)
        return (TH[:3, :3] @ Pc.T).T + TH[:3, 3]

    def qvec(p):
        m = json.load(open(p / "meta.json"))
        q = dict(zip(m["joint_names"], m["q_before"]))
        return np.array([q[n] for n in names])

    # 배경 voxel (1 cm), ±1 voxel 팽창
    bg = set()
    for p in [c for c in caps if c.name.startswith("H_bg")]:
        for v in np.unique(np.floor(base_points(p) / 0.01).astype(int), axis=0):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        bg.add((v[0] + dx, v[1] + dy, v[2] + dz))
    print("background voxels (dilated):", len(bg))

    model = {"frame": "link_<side>_arm_6 (URDF; 로봇 export URDF 와 이 link 의 FK 는 같다)", "version": "v1 (2026-11-14, H 촬영)",
             "margin_mm": a.margin_mm, "method": __doc__.strip().splitlines()[0], "sides": {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for row, side in enumerate(("right", "left")):
        frames = [c for c in caps if c.name.startswith(f"H_{side}")]
        vox = []
        for p in frames:
            Pb = base_points(p)
            Pb = Pb[Pb[:, 2] > a.table_z + 0.05]
            keep = np.array([tuple(v) not in bg for v in np.floor(Pb / 0.01).astype(int)], bool) if len(Pb) else np.zeros(0, bool)
            Pb = Pb[keep]
            Tl = chain.link_pose(qvec(p), f"link_{side}_arm_6")
            Pl = (Tl[:3, :3].T @ (Pb - Tl[:3, 3]).T).T
            sel = (np.linalg.norm(Pl[:, :2], axis=1) < 0.20) & (Pl[:, 2] > -0.45) & (Pl[:, 2] < 0.06)
            vox.append(np.unique(np.floor(Pl[sel] / 0.005).astype(int), axis=0))
            print(f"  {p.name}: points above table & not background {len(Pb)}, near wrist {int(sel.sum())}")
        allv = np.concatenate(vox)
        u, cnt = np.unique(allv, axis=0, return_counts=True)
        P = (u[cnt >= 2] + 0.5) * 0.005
        _, lab = kmeans2(P, a.k, minit="++", seed=0)
        caps_ = [fh.capsule_from(P[lab == k], a.margin_mm / 1000) for k in range(a.k) if (lab == k).sum() > 20]
        dmin = np.min([fh.seg_dist(P, c["a"], c["b"]) - c["radius"] for c in caps_], axis=0)
        cam = np.array(C[f"T_link_{side}_arm_6_cam"])[:3, 3]
        model["sides"][side] = {"capsules": caps_, "coverage_of_points": float((dmin <= 0).mean()), "n_voxels": int(len(P)),
                                "n_frames": len(frames), "bbox_mm": (np.percentile(P, [1, 99], 0) * 1000).round(0).tolist(),
                                "wrist_camera_mm": (cam * 1000).round(1).tolist()}
        print(side, "voxels", len(P), "capsules (a, b, r) mm:",
              [(np.round(np.array(c["a"]) * 1000).tolist(), np.round(np.array(c["b"]) * 1000).tolist(), round(c["radius"] * 1000)) for c in caps_],
              "coverage", round(model["sides"][side]["coverage_of_points"], 3), "bbox", model["sides"][side]["bbox_mm"])
        for k, (i, j, labn) in enumerate(((0, 1, "x-y"), (0, 2, "x-z"), (1, 2, "y-z"))):
            axp = axs[row, k]
            axp.scatter(P[:, i] * 1000, P[:, j] * 1000, s=1, c="#2a6f97", alpha=0.4)
            for c in caps_:
                A_, B_ = np.array(c["a"]) * 1000, np.array(c["b"]) * 1000
                axp.plot([A_[i], B_[i]], [A_[j], B_[j]], color="#c8553d", lw=2)
                for e in (A_, B_):
                    axp.add_patch(plt.Circle((e[i], e[j]), c["radius"] * 1000, fill=False, color="#c8553d", lw=0.8))
            axp.plot(cam[i] * 1000, cam[j] * 1000, "rx", ms=10)
            axp.plot(0, 0, "k+", ms=12)
            axp.set_aspect("equal")
            axp.set_title(f"{side} hand v1 ({labn}, link6 frame, mm)", fontsize=8)
    fig.suptitle(f"real hand envelope v1 from H captures (head stereo, background removed), k={a.k} capsules, margin {a.margin_mm:.0f} mm; red x = wrist cam", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "hand_capsules_v1.png", dpi=110)

    # overlay
    KL, dL = hc.zed_left_hd(conf)
    tiles = []
    show = [c for c in caps if c.name in ("H_right_005", "H_right_008", "H_left_006", "H_left_007")] + [pathlib.Path(x) for x in a.overlay_extra]
    for p in show:
        raw = cv2.imread(str(p / "zed_raw.png"))
        img = raw[:, : raw.shape[1] // 2].copy()
        qv = qvec(p)
        Tcb = hc.inv(TH)
        for side in ("right", "left"):
            Tl = chain.link_pose(qv, f"link_{side}_arm_6")
            for c in model["sides"][side]["capsules"]:
                for t in np.linspace(0, 1, 9):
                    pt = np.array(c["a"]) + t * (np.array(c["b"]) - np.array(c["a"]))
                    pc = Tcb[:3, :3] @ (Tl[:3, :3] @ pt + Tl[:3, 3]) + Tcb[:3, 3]
                    uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), KL, dL)
                    cv2.circle(img, tuple(uv.reshape(2).astype(int)), max(1, int(KL[0, 0] * c["radius"] / pc[2])), (0, 200, 255), 1)
        cv2.putText(img, f"{p.name}: hand capsules v1", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        tiles.append(cv2.resize(img, (960, 540)))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out / "hand_capsules_v1_overlay.jpg"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
    res = ROOT / "integration/rby1/real/calib/results/hand_capsules_v1.json"
    res.write_text(json.dumps(model, indent=1, ensure_ascii=False))
    print("wrote", res)


if __name__ == "__main__":
    main()
