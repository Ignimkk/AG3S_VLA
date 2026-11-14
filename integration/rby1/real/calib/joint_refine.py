"""손목 2 대 + head 카메라 + 보드 (하나, 고정) 를 함께 맞추는 공동 최적화 (bundle adjustment, CPU).

미지수: X_R = T_link_right_arm_6_cam, X_L = T_link_left_arm_6_cam, T_base_head (head · torso 고정), T_base_board.
관측: 보드 corner 화소 (A1 오른 손목, A2 왼 손목, 보드가 고정이던 동안의 head 원본 왼쪽 눈).
잔차: corner 재투영 오차 (px). 초기값: handeye_check.py 의 따로 푼 결과.
진단: 공동으로 맞춘 뒤에도 카메라별 잔차가 작으면 두 손목의 불일치는 hand-eye 자체의 불확실성,
      크게 남으면 로봇 모델 (FK) 이 두 팔 사이에서 어긋났다는 뜻이다.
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
from scipy.optimize import least_squares  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

import handeye_check as hc  # noqa: E402


def to_vec(T):
    return np.concatenate([Rot.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def to_T(v):
    return hc.T_from(Rot.from_rotvec(v[:3]).as_matrix(), v[3:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir")
    ap.add_argument("--report", required=True, help="handeye_check.py 의 report.json / captures.json 이 있는 폴더")
    ap.add_argument("--head-tol-mm", type=float, default=15.0)
    ap.add_argument("--plane-sigma-mm", type=float, default=0.0,
                    help=">0 이면 손목 depth 의 테이블 점이 하나의 수평면 (z = 미지수 하나, 두 손목 공통) 에 있게 하는 잔차를 더한다")
    ap.add_argument("--tag", default="", help="결과 파일 이름 꼬리 (joint_refine<tag>.json)")
    ap.add_argument("--plane-range", type=float, nargs=2, default=(0.2, 0.9), help="테이블 점으로 쓸 카메라 거리 (m)")
    ap.add_argument("--extra-sidecar", default=None,
                    help="수집 sidecar 폴더 (…/dataset): 로봇이 멈춘 frame 의 손목 depth 테이블 점을 평면 관측으로 더한다")
    ap.add_argument("--depth-scale", action="store_true", help="손목 카메라별 depth 척도 보정 (1 + s) 을 미지수로 더한다")
    ap.add_argument("--plane-ref-board-mm", type=float, default=None,
                    help="주면 테이블 면 = 보드 윗면 - 이 값 (mm) 으로 고정 (미지수 없음). 안 주면 테이블 높이를 미지수로")
    a = ap.parse_args()
    D = pathlib.Path(a.capture_dir)
    O = pathlib.Path(a.report)
    R = json.load(open(O / "report.json"))
    caps = {c["name"]: c for c in json.load(open(O / "captures.json"))}
    infos = sorted(i for i in D.glob("info_*") if (i / "camera_info.json").exists() and (i / "SN23282.conf").exists())
    ci = json.load(open(infos[-1] / "camera_info.json"))
    sq = R["square_m"]
    K = {"right": hc.realsense_K(ci, "right")[:2], "left": hc.realsense_K(ci, "left")[:2],
         "head": hc.zed_left_hd(infos[-1] / "SN23282.conf")}

    from AG3S.ag3s.robot_models.urdf_sphere_chain import load_rby1
    os.chdir(ROOT)
    names24 = json.load(open(next(D.glob("A1_*")) / "meta.json"))["joint_names"]
    use = [n for n in names24 if not n.endswith("wheel")]
    chain = load_rby1(joint_names=use)

    obs = []   # (kind, T_base_link or None, corners (N,2), objpts (N,3) board-centered)
    pat = (6, 7)
    obj = hc.obj_points(pat, sq) - np.array([(pat[0] - 1) * sq / 2, (pat[1] - 1) * sq / 2, 0])
    head_ref = None
    hs = [np.array(c["cams"]["front_raw_left"]["T_cam_board"])[:3, 3] for n, c in caps.items()
          if n.startswith(("A1", "A2", "A3")) and c["cams"].get("front_raw_left", {}).get("found")]
    head_ref = np.median(hs, axis=0) if hs else None
    for name, c in sorted(caps.items()):
        g = name.split("_")[0]
        m = json.load(open(D / name / "meta.json"))
        q = dict(zip(m["joint_names"], m["q_before"]))
        qv = np.array([q[n] for n in use])
        for cam, kind, link, fn in (("right", "right", "link_right_arm_6", "right_color.png"),
                                     ("left", "left", "link_left_arm_6", "left_color.png")):
            if (g, cam) not in (("A1", "right"), ("A2", "left")) or not c["cams"].get(cam, {}).get("found"):
                continue
            gray = cv2.imread(str(D / name / fn), cv2.IMREAD_GRAYSCALE)
            p, corners = hc.detect(gray)
            obs.append((kind, chain.link_pose(qv, link), corners, name))
        hcam = c["cams"].get("front_raw_left", {})
        if g in ("A1", "A2", "A3") and hcam.get("found") and head_ref is not None and \
                np.linalg.norm(np.array(hcam["T_cam_board"])[:3, 3] - head_ref) * 1000 < a.head_tol_mm:
            raw = cv2.imread(str(D / name / "zed_raw.png"), cv2.IMREAD_GRAYSCALE)
            p, corners = hc.detect(raw[:, : raw.shape[1] // 2])
            obs.append(("head", None, corners, name))
    print("observations", {k: sum(o[0] == k for o in obs) for k in ("right", "left", "head")})

    he = R["handeye"]
    XR = np.array(he["A1"]["methods"][he["A1"]["best"]]["T_link_cam"])
    XL = np.array(he["A2"]["methods"][he["A2"]["best"]]["T_link_cam"])
    TB = hc.mean_T([np.array(he["A1"]["methods"][he["A1"]["best"]]["T_base_board"]),
                    np.array(he["A2"]["methods"][he["A2"]["best"]]["T_base_board"])])
    hs_T = [np.array(c["cams"]["front_raw_left"]["T_cam_board"]) for n, c in caps.items()
            if c["cams"].get("front_raw_left", {}).get("found") and
            np.linalg.norm(np.array(c["cams"]["front_raw_left"]["T_cam_board"])[:3, 3] - head_ref) * 1000 < a.head_tol_mm]
    TH = TB @ hc.inv(hc.mean_T(hs_T))
    x0 = np.concatenate([to_vec(XR), to_vec(XL), to_vec(TH), to_vec(TB)])

    # 손목 depth 의 테이블 점 (카메라 좌표). 초기 X 로 base 에 올려 테이블 높이 ±4 cm 안의 점만 골라 고정한다.
    plane_obs = []
    if a.plane_sigma_mm > 0:
        z0 = TB[2, 3]
        rng = np.random.default_rng(0)
        for name in sorted(caps):
            m = json.load(open(D / name / "meta.json"))
            q = dict(zip(m["joint_names"], m["q_before"]))
            qv = np.array([q[n] for n in use])
            for side, X0 in (("right", XR), ("left", XL)):
                dimg = cv2.imread(str(D / name / f"{side}_depth_aligned.png"), cv2.IMREAD_UNCHANGED)
                if dimg is None:
                    continue
                sc = m["depth_scale_m_per_unit"]
                sc = sc.get(side) if isinstance(sc, dict) else sc
                Kd = K[side][0]
                z = dimg.astype(float) * float(sc)
                v, u = np.nonzero((z > a.plane_range[0]) & (z < a.plane_range[1]))
                if len(u) < 500:
                    continue
                zz = z[v, u]
                Pc = np.stack([(u - Kd[0, 2]) * zz / Kd[0, 0], (v - Kd[1, 2]) * zz / Kd[1, 1], zz], 1)
                Tl = chain.link_pose(qv, f"link_{side}_arm_6")
                Pb = ((Tl @ X0)[:3, :3] @ Pc.T).T + (Tl @ X0)[:3, 3]
                sel = np.nonzero(np.abs(Pb[:, 2] - z0) < 0.04)[0]
                if len(sel) < 200:
                    continue
                sel = rng.choice(sel, 150, replace=False)
                plane_obs.append((side, Tl, Pc[sel], name))
        if a.extra_sidecar:
            import glob as _g
            for sd in sorted(_g.glob(str(pathlib.Path(a.extra_sidecar) / "*/sidecar/*"))):
                sd = pathlib.Path(sd)
                m = json.load(open(sd / "meta.json"))
                Jq = np.load(sd / "joints24.npy")
                ix = [m["joint_names"].index(n) for n in use]
                saved = sorted(int(f[:-4]) for f in os.listdir(sd / "right_depth"))
                still = [f for f in saved if 0 < f < len(Jq) - 1 and np.abs(Jq[f + 1, ix] - Jq[f - 1, ix]).max() < 0.002]
                for f in still[:: max(1, len(still) // 6)][:6]:
                    qv = Jq[f, ix]
                    for side, X0 in (("right", XR), ("left", XL)):
                        dimg = cv2.imread(str(sd / f"{side}_depth/{f:06d}.png"), cv2.IMREAD_UNCHANGED)
                        if dimg is None:
                            continue
                        Kd = K[side][0]
                        z = dimg.astype(float) * 0.001
                        v, u = np.nonzero((z > a.plane_range[0]) & (z < a.plane_range[1]))
                        if len(u) < 500:
                            continue
                        zz = z[v, u]
                        Pc = np.stack([(u - Kd[0, 2]) * zz / Kd[0, 0], (v - Kd[1, 2]) * zz / Kd[1, 1], zz], 1)
                        Tl = chain.link_pose(qv, f"link_{side}_arm_6")
                        Pb = ((Tl @ X0)[:3, :3] @ Pc.T).T + (Tl @ X0)[:3, 3]
                        sel = np.nonzero(np.abs(Pb[:, 2] - z0) < 0.02)[0]
                        if len(sel) < 200:
                            continue
                        plane_obs.append((side, Tl, Pc[rng.choice(sel, 150, replace=False)], "sc:" + sd.name + f":{f}"))
        print("plane observations", {k: sum(o[0] == k for o in plane_obs) for k in ("right", "left")})
        if a.plane_ref_board_mm is None:
            x0 = np.concatenate([x0, [TB[2, 3] - 0.002]])
    n_base = len(x0)
    if a.depth_scale:
        x0 = np.concatenate([x0, [0.0, 0.0]])   # 오른 · 왼 손목 depth 척도 s (Pc * (1 + s))

    def residuals(x, per=False):
        XR, XL, TH, TB = (to_T(x[i * 6:(i + 1) * 6]) for i in range(4))
        out, per_kind, seq = [], {"right": [], "left": [], "head": []}, []
        for kind, Tl, corners, _ in obs:
            if kind == "head":
                T_cam_base = hc.inv(TH)
                Kk, dk = K["head"]
            else:
                X = XR if kind == "right" else XL
                T_cam_base = hc.inv(Tl @ X)
                Kk, dk = K[kind]
            T = T_cam_base @ TB
            pts = (T[:3, :3] @ obj.T).T + T[:3, 3]
            uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), Kk, dk)
            r = (uv.reshape(-1, 2) - corners).ravel()
            out.append(r)
            e = float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2, axis=0).sum()))
            per_kind[kind].append(e)
            seq.append(e)
        if plane_obs:
            zt = x[24] if a.plane_ref_board_mm is None else TB[2, 3] - a.plane_ref_board_mm / 1000.0
            pz = {"right": [], "left": []}
            for side, Tl, Pc, _ in plane_obs:
                T = Tl @ (XR if side == "right" else XL)
                if a.depth_scale:
                    Pc = Pc * (1.0 + x[n_base + (0 if side == "right" else 1)])
                zb = (T[:3, :3] @ Pc.T).T[:, 2] + T[2, 3]
                r = (zb - zt) / (a.plane_sigma_mm / 1000.0) / np.sqrt(len(Pc) / 42.0)   # 한 장의 무게를 보드 한 장 (42 corner) 과 비슷하게
                out.append(r)
                pz[side].append(float(np.median(zb - zt) * 1000))
            if per:
                per_kind["plane_offset_mm_right"] = pz["right"]
                per_kind["plane_offset_mm_left"] = pz["left"]
        return (per_kind, seq) if per else np.concatenate(out)

    before, _ = residuals(x0, per=True)
    sol = least_squares(residuals, x0, loss="huber", f_scale=2.0)
    after, after_seq = residuals(sol.x, per=True)
    XR2, XL2, TH2, TB2 = (to_T(sol.x[i * 6:(i + 1) * 6]) for i in range(4))
    summ = lambda d: {k: {"n": len(v), "median": float(np.median(v)) if v else None,
                          "max_abs": float(np.max(np.abs(v))) if v else None} for k, v in d.items()}
    res = {"before": summ(before), "after": summ(after),
           "T_link_right_arm_6_cam": XR2.tolist(), "T_link_left_arm_6_cam": XL2.tolist(),
           "T_base_headcam": TH2.tolist(), "T_base_board": TB2.tolist(),
           "change_from_separate_mm": {"X_R": float(np.linalg.norm(XR2[:3, 3] - XR[:3, 3]) * 1000),
                                       "X_L": float(np.linalg.norm(XL2[:3, 3] - XL[:3, 3]) * 1000),
                                       "T_base_head": float(np.linalg.norm(TH2[:3, 3] - TH[:3, 3]) * 1000)},
           "per_capture_after": [{"kind": o[0], "name": o[3], "rms_px": r} for o, r in zip(obs, after_seq)]}
    if a.depth_scale:
        res["depth_scale_right"] = float(1 + sol.x[n_base]); res["depth_scale_left"] = float(1 + sol.x[n_base + 1])
    if plane_obs:
        res["table_z_m"] = float(sol.x[24]) if a.plane_ref_board_mm is None else float(TB2[2, 3] - a.plane_ref_board_mm / 1000.0)
    (O / f"joint_refine{a.tag}.json").write_text(json.dumps(res, indent=1))
    print("before", json.dumps(res["before"]))
    print("after ", json.dumps(res["after"]))
    print("change from separate (mm)", res["change_from_separate_mm"])
    print("T_base_headcam pos", np.round(TH2[:3, 3], 4).tolist())


if __name__ == "__main__":
    main()
