"""수집 sidecar 로 head 카메라 위치를 손목 (= 로봇 FK) 기준에 맞춘다 (ICP, CPU).

배경: calibration v3 는 보드를 한 위치에서만 찍어 base 기준 head 수평 위치가 약 2 cm 덜 정해졌다.
손목 카메라는 FK 에 묶여 로봇 기준 약 4 mm 로 맞다. 그래서 같은 순간 head stereo 와 손목 depth 가 함께 본 물체 (컵 · 바구니 · 블록) 를
겹치게 하는 보정 ΔT (base 좌표, head 쪽에 곱함) 를 구한다.

- frame: sidecar 에서 이미지가 저장된 frame 중 로봇이 멈춘 것 (앞뒤 frame 과 관절 차 < 0.002 rad).
- head: head_left/right 흑백 -> 공장 calibration rectify -> SGBM -> base (v3 의 T_base_headcam).
- 손목: color-aligned depth 0.4–0.8 m -> FK(joints24) @ T_link_cam.
- 둘 다 로봇 몸 (URDF 구 + 손 v1.1) 을 지우고, 테이블 위 1–30 cm (물체) 만.
- ICP: point-to-point, 대응 거리 < 3 cm, 가까운 70 % 만 (trimmed), 모든 frame 을 한 ΔT 로.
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
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

import fit_hand_capsules as fh  # noqa: E402
import handeye_check as hc  # noqa: E402
import head_stereo_hand as hs  # noqa: E402


def head_points_gray(L, R, S, step=2):
    Lr = cv2.remap(L, *S["mL"], cv2.INTER_LINEAR)
    Rr = cv2.remap(R, *S["mR"], cv2.INTER_LINEAR)
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=192, blockSize=5, P1=8 * 25, P2=32 * 25, disp12MaxDiff=1,
                               uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = sg.compute(Lr, Rr).astype(np.float32) / 16.0
    return hs.points_cam(d, S, step=step)


def kabsch(P, Q):
    cp, cq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cq - R @ cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sidecar_root", help="episode 폴더들 (…/dataset/<ep>/sidecar/<ep>/)")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--hand", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--table-z", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-per-episode", type=int, default=6)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C = json.load(open(a.calib))
    Hm = json.load(open(a.hand))
    TH = np.array(C["T_base_headcam_left_eye"])
    S = hs.stereo_setup(a.conf, sign=-1.0)
    from AG3S.ag3s.robot_models.urdf_sphere_chain import load_rby1
    os.chdir(ROOT)
    sides = sorted(glob.glob(str(pathlib.Path(a.sidecar_root) / "*/sidecar/*")))
    m0 = json.load(open(pathlib.Path(sides[0]) / "meta.json"))
    names = [n for n in m0["joint_names"] if not n.endswith("wheel")]
    sel_idx = [m0["joint_names"].index(n) for n in names]
    chain = load_rby1(joint_names=names)

    def robot_mask(P, qv):
        C_, R_ = chain.sphere_centers_numeric(qv)
        dd, ii = cKDTree(C_).query(P, k=1)
        inside = dd <= R_[ii] + 0.01
        for side in ("right", "left"):
            Tl = chain.link_pose(qv, f"link_{side}_arm_6")
            for c in Hm["sides"][side]["capsules"]:
                inside |= fh.seg_dist(P, Tl[:3, :3] @ np.array(c["a"]) + Tl[:3, 3], Tl[:3, :3] @ np.array(c["b"]) + Tl[:3, 3]) <= c["radius"]
        return inside

    pairs = []
    for sd in sides:
        sd = pathlib.Path(sd)
        m = json.load(open(sd / "meta.json"))
        J = np.load(sd / "joints24.npy")
        sc = float(m["depth_scale_m_per_unit"]["right"] if isinstance(m["depth_scale_m_per_unit"], dict) else m["depth_scale_m_per_unit"])
        saved = sorted(int(f[:-4]) for f in os.listdir(sd / "head_left"))
        still = [f for f in saved if 0 < f < len(J) - 1 and np.abs(J[f + 1, sel_idx] - J[f - 1, sel_idx]).max() < 0.002]
        pick = still[:: max(1, len(still) // a.frames_per_episode)][: a.frames_per_episode]
        for f in pick:
            qv = J[f, sel_idx]
            L = cv2.imread(str(sd / f"head_left/{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
            R = cv2.imread(str(sd / f"head_right/{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
            Ph = (TH[:3, :3] @ head_points_gray(L, R, S).T).T + TH[:3, 3]
            W = []
            for side in ("right", "left"):
                dimg = cv2.imread(str(sd / f"{side}_depth/{f:06d}.png"), cv2.IMREAD_UNCHANGED)
                if dimg is None:
                    continue
                K = np.array(C["wrist_intrinsics"][side]["K"])
                z = dimg.astype(float) * sc * float(C.get("wrist_depth_scale", {}).get(side, 1.0))
                v, u = np.nonzero((z > 0.2) & (z < 0.8))
                v, u = v[::2], u[::2]
                zz = z[v, u]
                Pc = np.stack([(u - K[0, 2]) * zz / K[0, 0], (v - K[1, 2]) * zz / K[1, 1], zz], 1)
                T = chain.link_pose(qv, f"link_{side}_arm_6") @ np.array(C[f"T_link_{side}_arm_6_cam"])
                W.append((T[:3, :3] @ Pc.T).T + T[:3, 3])
            if not W:
                continue
            Pw = np.concatenate(W)
            obj = lambda P: P[(P[:, 2] > a.table_z + 0.01) & (P[:, 2] < a.table_z + 0.30)]
            Ph, Pw = obj(Ph), obj(Pw)
            Ph, Pw = Ph[~robot_mask(Ph, qv)], Pw[~robot_mask(Pw, qv)]
            if len(Ph) > 500 and len(Pw) > 500:
                pairs.append((sd.name, f, Ph[:: max(1, len(Ph) // 8000)], Pw))
                print(f"  {sd.name} f{f}: head obj pts {len(Ph)}, wrist obj pts {len(Pw)}")
    print("frames used", len(pairs))
    trees = [cKDTree(Pw) for _, _, _, Pw in pairs]

    def evaluate(dT):
        ds = []
        for (_, _, Ph, _), t in zip(pairs, trees):
            P = (dT[:3, :3] @ Ph.T).T + dT[:3, 3]
            d, _ = t.query(P, k=1, distance_upper_bound=0.03)
            ds.append(d[np.isfinite(d)])
        d = np.concatenate(ds)
        return float(np.median(d) * 1000), float(len(d))

    dT = np.eye(4)
    before = evaluate(dT)
    for it in range(30):
        src, dst = [], []
        for (_, _, Ph, Pw), t in zip(pairs, trees):
            P = (dT[:3, :3] @ Ph.T).T + dT[:3, 3]
            d, i = t.query(P, k=1, distance_upper_bound=0.03)
            ok = np.isfinite(d)
            if ok.sum() < 50:
                continue
            keep = ok & (d <= np.percentile(d[ok], 70))
            src.append(P[keep])
            dst.append(Pw[i[keep]])
        R, tt = kabsch(np.concatenate(src), np.concatenate(dst))
        step = hc.T_from(R, tt)
        dT = step @ dT
        if np.linalg.norm(tt) < 1e-4 and np.degrees(Rot.from_matrix(R).magnitude()) < 0.01:
            break
    after = evaluate(dT)
    TH2 = dT @ TH
    res = {"frames_used": len(pairs), "iterations": it + 1,
           "nn_median_mm_before": before[0], "nn_median_mm_after": after[0], "matched_points_before": before[1], "matched_points_after": after[1],
           "delta_translation_mm": (dT[:3, 3] * 1000).round(1).tolist(), "delta_rotation_deg": float(np.degrees(Rot.from_matrix(dT[:3, :3]).magnitude())),
           "T_base_headcam_refined": TH2.tolist(), "head_position_v3_m": TH[:3, 3].round(4).tolist(), "head_position_refined_m": TH2[:3, 3].round(4).tolist()}
    (out / "head_icp_refine.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "T_base_headcam_refined"}, indent=1))


if __name__ == "__main__":
    main()
