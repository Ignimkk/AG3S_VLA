"""head ZED raw stereo -> depth (SGBM, CPU) -> 손 (gripper · 손목 bracket · 카메라) 점을 link_*_arm_6 기준으로 모아 근사 모델 크기를 정한다.

1. 공장 calibration (SN23282.conf: LEFT/RIGHT_CAM_HD, STEREO baseline · TY · TZ · RX_HD · CV_HD · RZ_HD) 으로 rectify.
2. SGBM disparity -> Q 로 3D -> rectify 회전을 되돌려 원래 왼쪽 눈 카메라 좌표 -> calibration 의 T_base_headcam 으로 base.
3. 검증: 보드 corner 에서 stereo 거리와 PnP 거리 비교 (부호 규약도 이것으로 고른다).
4. 손 점: 각 촬영의 FK (link_*_arm_6) 로 옮겨 손목 축 주변 (반경 < 0.15 m, z ∈ [-0.42, 0.03] m) 만, 테이블 면 위만. 5 mm voxel, 2 장 이상에서 본 voxel 만.
5. 근사 모델: capsule A (손목 원점 -> 손가락 끝, 축 위), capsule B (손목 원점 -> 카메라). 점의 98 % 를 덮는 반지름.
"""
from __future__ import annotations

import argparse
import configparser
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

import handeye_check as hc  # noqa: E402


def stereo_setup(conf, size=(1280, 720), sign=1.0):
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
    T = sign * np.array([float(st["baseline"]), float(st["ty"]), float(st["tz"])]) / 1000.0
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(KL, dL, KR, dR, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    mL = cv2.initUndistortRectifyMap(KL, dL, R1, P1, size, cv2.CV_32FC1)
    mR = cv2.initUndistortRectifyMap(KR, dR, R2, P2, size, cv2.CV_32FC1)
    return dict(KL=KL, dL=dL, R1=R1, P1=P1, Q=Q, mL=mL, mR=mR)


def disparity(raw_bgr, S):
    w = raw_bgr.shape[1] // 2
    L = cv2.cvtColor(raw_bgr[:, :w], cv2.COLOR_BGR2GRAY)
    R = cv2.cvtColor(raw_bgr[:, w:], cv2.COLOR_BGR2GRAY)
    Lr = cv2.remap(L, *S["mL"], cv2.INTER_LINEAR)
    Rr = cv2.remap(R, *S["mR"], cv2.INTER_LINEAR)
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=192, blockSize=5, P1=8 * 25, P2=32 * 25,
                               disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                               mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = sg.compute(Lr, Rr).astype(np.float32) / 16.0
    return d, Lr


def points_cam(d, S, step=2):
    """rectified 왼쪽 -> 3D (원래 왼쪽 눈 카메라 좌표, OpenCV 축)."""
    P = cv2.reprojectImageTo3D(d, S["Q"])
    ok = d > 1.0
    ok[::step] &= True
    v, u = np.nonzero(ok)
    sel = (v % step == 0) & (u % step == 0)
    v, u = v[sel], u[sel]
    X = P[v, u]
    X = X[np.isfinite(X).all(1) & (X[:, 2] > 0.2) & (X[:, 2] < 2.5)]
    return (S["R1"].T @ X.T).T          # rectified -> 원래 왼쪽 눈


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = pathlib.Path(a.capture_dir)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C = json.load(open(a.calib))
    conf = sorted(D.glob("info_*/SN23282.conf"))[0]
    TH = np.array(C["T_base_headcam_left_eye"])

    # ---- stereo 규약 · 척도 검증: 두 눈에서 보드 corner 를 각각 찾아 삼각측량 (SGBM 은 체커보드 반복 무늬에서 실패하므로 쓰지 않는다)
    #      규약: R = Rodrigues(RX, CV, RZ) 그대로, T = -(baseline, TY, TZ) [m] (11-14 확인: 칸 간격 30.23 mm, PnP 와 z 0.7 %)
    sign = -1.0
    S = stereo_setup(conf, sign=sign)
    c = configparser.ConfigParser()
    c.read(conf)
    sR = c["RIGHT_CAM_HD"]
    KR = np.array([[float(sR["fx"]), 0, float(sR["cx"])], [0, float(sR["fy"]), float(sR["cy"])], [0, 0, 1]])
    dR = np.array([float(sR[k]) for k in ("k1", "k2", "p1", "p2", "k3")])
    st = c["STEREO"]
    Rm, _ = cv2.Rodrigues(np.array([float(st["rx_hd"]), float(st["cv_hd"]), float(st["rz_hd"])]))
    Tm = sign * np.array([float(st["baseline"]), float(st["ty"]), float(st["tz"])]) / 1000.0
    caps = sorted(p for p in D.iterdir() if p.is_dir() and p.name.startswith("A"))
    spacing, zrat = [], []
    for p in caps:
        raw = cv2.imread(str(p / "zed_raw.png"))
        if raw is None:
            continue
        w = raw.shape[1] // 2
        pl, cl = hc.detect(cv2.cvtColor(raw[:, :w], cv2.COLOR_BGR2GRAY))
        pr, cr = hc.detect(cv2.cvtColor(raw[:, w:], cv2.COLOR_BGR2GRAY))
        if pl is None or pr is None:
            continue
        nl = cv2.undistortPoints(cl.reshape(-1, 1, 2), S["KL"], S["dL"]).reshape(-1, 2)
        nr = cv2.undistortPoints(cr.reshape(-1, 1, 2), KR, dR).reshape(-1, 2)
        X = cv2.triangulatePoints(np.hstack([np.eye(3), np.zeros((3, 1))]), np.hstack([Rm, Tm.reshape(3, 1)]), nl.T, nr.T)
        X = (X[:3] / X[3]).T
        g = X.reshape(7, 6, 3)
        spacing.append(float(np.median(np.concatenate([np.linalg.norm(np.diff(g, axis=1), axis=2).ravel(),
                                                       np.linalg.norm(np.diff(g, axis=0), axis=2).ravel()])) * 1000))
        Tp, _, _ = hc.pnp(cl, pl, 0.03, S["KL"], S["dL"])
        zrat.append(float(np.median(X[:, 2]) / Tp[2, 3]))
    stereo_err_mm = float(abs(np.median(spacing) - 30.0)) if spacing else None
    errs = {"square_spacing_mm_median": float(np.median(spacing)) if spacing else None, "n": len(spacing),
            "z_stereo_over_pnp_median": float(np.median(zrat)) if zrat else None}
    print("stereo check (corner triangulation):", errs)

    # ---- 손 점 모으기
    from AG3S.ag3s.robot_models.urdf_sphere_chain import load_rby1
    os.chdir(ROOT)
    names = [n for n in json.load(open(caps[0] / "meta.json"))["joint_names"] if not n.endswith("wheel")]
    chain = load_rby1(joint_names=names)
    table_z = float(np.array(C.get("T_base_board", np.eye(4)) if "T_base_board" in C else np.eye(4))[2, 3])
    J = json.load(open(pathlib.Path(a.out) / "joint_refine.json")) if (pathlib.Path(a.out) / "joint_refine.json").exists() else None
    if J is not None:
        table_z = float(np.array(J["T_base_board"])[2, 3])
    print("table (board) z in base:", round(table_z, 4))
    hand = {"right": [], "left": []}
    for p in caps:
        raw = cv2.imread(str(p / "zed_raw.png"))
        if raw is None:
            continue
        m = json.load(open(p / "meta.json"))
        q = dict(zip(m["joint_names"], m["q_before"]))
        qv = np.array([q[n] for n in names])
        d, _ = disparity(raw, S)
        Pc = points_cam(d, S)
        Pb = (TH[:3, :3] @ Pc.T).T + TH[:3, 3]
        Pb = Pb[Pb[:, 2] > table_z + 0.015]                       # 테이블 · 보드 면 위만
        for side in ("right", "left"):
            Tl = chain.link_pose(qv, f"link_{side}_arm_6")
            Pl = (Tl[:3, :3].T @ (Pb - Tl[:3, 3]).T).T
            r = np.linalg.norm(Pl[:, :2], axis=1)
            sel = (r < 0.15) & (Pl[:, 2] > -0.42) & (Pl[:, 2] < 0.03)
            if sel.sum() > 50:
                vox = np.unique(np.floor(Pl[sel] / 0.005).astype(int), axis=0)
                hand[side].append(vox)
    res = {"stereo_check": errs, "stereo_convention": "R=Rodrigues(RX,CV,RZ), T=-(baseline,TY,TZ)", "sides": {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for row, side in enumerate(("right", "left")):
        if not hand[side]:
            continue
        allv = np.concatenate(hand[side])
        u, cnt = np.unique(allv, axis=0, return_counts=True)
        # 손은 손목과 함께 움직이므로 손목 기준 같은 voxel 에 여러 장에서 반복해 나타난다. 장면 (컵 · 테이블 물체 · 다른 팔) 은
        # 촬영마다 손목 기준 다른 곳에 떨어진다 -> 전체 장 수의 20 % 이상에서 본 voxel 만 남긴다.
        thr = max(5, int(0.2 * len(hand[side])))
        P = (u[cnt >= thr] + 0.5) * 0.005
        cam = np.array(C[f"T_link_{side}_arm_6_cam"])[:3, 3]
        tip = np.array([0, 0, np.percentile(P[:, 2], 2)])
        segs = {"A_axis_to_tip": (np.zeros(3), tip), "B_to_camera": (np.zeros(3), cam)}

        def seg_dist(P, a, b):
            ab = b - a
            t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
            return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        dA, dB = seg_dist(P, *segs["A_axis_to_tip"]), seg_dist(P, *segs["B_to_camera"])
        nearest = np.minimum(dA, dB)
        rad = {"A": float(np.percentile(dA[dA <= dB], 98)) if (dA <= dB).any() else None,
               "B": float(np.percentile(dB[dB < dA], 98)) if (dB < dA).any() else None}
        res["sides"][side] = {"frames": len(hand[side]), "voxels_kept": int(len(P)), "keep_threshold_frames": thr,
                              "tip_z_mm": float(tip[2] * 1000), "camera_mm": (cam * 1000).round(1).tolist(),
                              "radius_98pct_mm": {k: (None if v is None else round(v * 1000, 1)) for k, v in rad.items()},
                              "bbox_mm": (np.percentile(P, [1, 99], 0) * 1000).round(0).tolist(),
                              "frac_within_50mm": float((nearest < 0.05).mean())}
        for k, (i, j, lab) in enumerate(((0, 1, "x-y"), (0, 2, "x-z"), (1, 2, "y-z"))):
            ax[row, k].scatter(P[:, i] * 1000, P[:, j] * 1000, s=1, alpha=0.4, c="#2a6f97")
            for (a_, b_), col in ((segs["A_axis_to_tip"], "#c8553d"), (segs["B_to_camera"], "#e09f3e")):
                ax[row, k].plot([a_[i] * 1000, b_[i] * 1000], [a_[j] * 1000, b_[j] * 1000], color=col, lw=2)
            ax[row, k].plot(cam[i] * 1000, cam[j] * 1000, "rx", ms=10)
            ax[row, k].set_aspect("equal")
            ax[row, k].set_title(f"{side} hand (head stereo, link6 frame, mm) {lab}", fontsize=8)
        print(side, json.dumps(res["sides"][side]))
    fig.suptitle(f"hand points from head ZED stereo (SGBM), voxels seen in >=20% of frames (rigid with the wrist); red = wrist axis capsule A, orange = camera capsule B; "
                 f"stereo square spacing {errs['square_spacing_mm_median']:.2f} mm (true 30)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "hand_points_head_stereo.png", dpi=110)
    (out / "hand_envelope.json").write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
