"""실물 RB-Y1 calibration 촬영 검사 · hand-eye 계산 (CPU 만).

입력: UPC 촬영 폴더 (DATA_REQUEST_CALIB_AND_COLLECTION_KO.md A4 형식): A1_* (오른 손목), A2_* (왼 손목), A3_p<k>_head_* (head),
      info_*/{camera_info.json, board.json, SN23282.conf}.
출력: <out>/report.json, 그림 (검출 overlay, 위치 일관성, 재투영 오차).

방법
- 보드: inner corners 와 칸 크기는 board.json 이 세션마다 다를 수 있어 (6,7) · (7,8) 을 모두 시도해 실제로 검출되는 것을 쓴다.
- PnP (cv2.solvePnP, 공장 intrinsics + distortion) -> T_cam_board.
- FK: AG3S 서버와 같은 URDF (`load_rby1`), 관절은 meta 의 24 개 (SDK 이름) 중 URDF 에 있는 것.
- 손목 hand-eye (eye-in-hand): cv2.calibrateHandEye (Tsai · Park · Daniilidis) -> T_link6_cam.
  품질: (a) 촬영마다 구한 T_base_board 의 흩어짐 (보드는 고정이므로 0 이어야 함),
        (b) 평균 T_base_board 를 FK · hand-eye 를 거쳐 각 영상에 투영했을 때 corner 화소 오차.
- head: T_base_head = T_base_board(손목에서 구한 평균) @ inv(T_headcam_board). head 는 고정 자세.
- CAD 비교: MJCF sensors/wrist_cam_body.xml · zed_body.xml 의 장착값 (MuJoCo 카메라 축 -> OpenCV 축).
- D435i depth 확인: aligned depth 를 board corner 화소에서 읽어 PnP 로 구한 z 와 비교.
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

import cv2  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

PATTERNS = [(6, 7)]   # Zivid ZVD-CB01 "7 x 8 - 30 mm" = 칸 7x8 -> 안쪽 corner 6x7 (영상으로 확인, 11-14)
CAMS = {"right": "right_color.png", "left": "left_color.png", "front": "front_color.png"}
LINK_FOR = {"A1": ("right", "link_right_arm_6"), "A2": ("left", "link_left_arm_6")}


# ---------------------------------------------------------------- helpers
def T_from(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return T_from(R.T, -R.T @ t)


def rot_deg(R):
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(R).as_rotvec())))


def mean_T(Ts):
    p = np.mean([T[:3, 3] for T in Ts], axis=0)
    R = Rot.from_matrix([T[:3, :3] for T in Ts]).mean().as_matrix()
    return T_from(R, p)


def spread(Ts, ref):
    dp = [np.linalg.norm(T[:3, 3] - ref[:3, 3]) * 1000 for T in Ts]
    dr = [rot_deg(ref[:3, :3].T @ T[:3, :3]) for T in Ts]
    return dp, dr


def mj_quat(w, x, y, z):
    return Rot.from_quat([x, y, z, w]).as_matrix()


# ---------------------------------------------------------------- intrinsics
def realsense_K(ci, cam):
    """camera_info.json 에서 color stream intrinsics 를 찾는다 (키 이름이 조금 달라도 되게 재귀 탐색)."""
    node = ci["cameras"][cam]

    def find(d, path=()):
        if isinstance(d, dict):
            if {"fx", "fy"} <= set(d) and ("ppx" in d or "cx" in d):
                yield path, d
            for k, v in d.items():
                yield from find(v, path + (k,))
    cands = list(find(node))
    pick = [c for c in cands if any("color" in str(p).lower() for p in c[0])] or cands
    path, d = pick[0]
    K = np.array([[d["fx"], 0, d.get("ppx", d.get("cx"))], [0, d["fy"], d.get("ppy", d.get("cy"))], [0, 0, 1]], float)
    coeffs = d.get("coeffs", d.get("dist", [0, 0, 0, 0, 0]))
    model = d.get("model", "")
    return K, np.array(coeffs, float), "/".join(path), str(model)


def zed_left_hd(conf_path):
    c = configparser.ConfigParser()
    c.read(conf_path)
    s = c["LEFT_CAM_HD"]
    K = np.array([[float(s["fx"]), 0, float(s["cx"])], [0, float(s["fy"]), float(s["cy"])], [0, 0, 1]])
    dist = np.array([float(s.get(k, 0)) for k in ("k1", "k2", "p1", "p2", "k3")])
    return K, dist


def zed_crop_K(K_hd):
    """수집 crop: 왼쪽 눈 1280x720 -> x∈[160,1120) -> 640x480 (배율 2/3), 화소 중심 규약 x' = (x-160+0.5)*2/3-0.5."""
    s = 2.0 / 3.0
    K = K_hd.copy()
    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] = (K_hd[0, 2] - 160 + 0.5) * s - 0.5
    K[1, 2] = (K_hd[1, 2] + 0.5) * s - 0.5
    return K


# ---------------------------------------------------------------- detection
def _quad_mean(gray, c, idx):
    poly = c[list(idx)].astype(np.int32).reshape(-1, 1, 2)
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(m, poly, 1)
    return float(gray[m > 0].mean()) if m.any() else 0.0


def detect(gray, prefer=None):
    """(6,7) 검출 + 180° 모호성 제거: 첫 corner 옆 칸 (corner 0,1,7,6 사이) 이 **검은 칸**이 되게 순서를 맞춘다.
    칸 7x8 보드에서 그 칸과 반대편 칸 (corner 41,40,34,35 사이) 은 색이 다르므로 원점이 유일해진다."""
    order = ([prefer] if prefer else []) + [p for p in PATTERNS if p != prefer]
    for pat in order:
        ok, corners = cv2.findChessboardCornersSB(gray, pat, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            c = corners.reshape(-1, 2)
            cols = pat[0]
            first = _quad_mean(gray, c, (0, 1, cols + 1, cols))
            nb = _quad_mean(gray, c, (1, 2, cols + 2, cols + 1))
            if first > nb:          # 첫 칸이 흰 칸이면 뒤집는다
                c = c[::-1].copy()
            return pat, c
    return None, None


def obj_points(pat, square_m):
    cols, rows = pat
    g = np.zeros((cols * rows, 3))
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return g


def pnp(corners, pat, square_m, K, dist):
    obj = obj_points(pat, square_m)
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - corners, axis=1)
    return T_from(cv2.Rodrigues(rvec)[0], tvec), float(err.mean()), float(err.max())


def canonical(T_cam_board, pat, square_m):
    """보드는 (6,7) 과 (7,6) 처럼 corner 순서가 바뀌면 원점 · 축이 달라진다. 보드 중심을 원점으로, 축 방향을 고정해
    촬영끼리 비교할 수 있게 한다 (z 는 카메라 쪽 반대로, x 는 긴 변)."""
    cols, rows = pat
    c = np.array([(cols - 1) * square_m / 2, (rows - 1) * square_m / 2, 0])
    T = T_cam_board @ T_from(np.eye(3), c)
    return T


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = pathlib.Path(a.capture_dir)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    infos = sorted(i for i in D.glob("info_*")
                   if (i / "camera_info.json").exists() and (i / "board.json").exists() and (i / "SN23282.conf").exists())
    ci = json.load(open(infos[-1] / "camera_info.json"))
    boards = {i.name: json.load(open(i / "board.json")) for i in infos}
    square_m = {b["square_mm"] for b in boards.values()}
    assert len(square_m) == 1, square_m
    square_m = square_m.pop() / 1000.0

    Kd = {}
    for cam in ("right", "left"):
        K, dist, path, model = realsense_K(ci, cam)
        Kd[cam] = (K, dist)
        print(f"{cam}: K from {path} model={model} fx={K[0,0]:.1f} cx={K[0,2]:.1f} dist={np.round(dist,4).tolist()}")
    K_hd, dist_hd = zed_left_hd(infos[-1] / "SN23282.conf")
    Kd["front_crop"] = (zed_crop_K(K_hd), dist_hd)   # crop 이 distortion 에도 같은 배율로 들어간다고 보고 계수 그대로
    Kd["front_raw_left"] = (K_hd, dist_hd)
    print("zed HD left K", np.round(K_hd, 2).tolist(), "crop K", np.round(Kd["front_crop"][0], 2).tolist())

    from AG3S.ag3s.robot_models.urdf_sphere_chain import load_rby1  # noqa: E402
    os.chdir(ROOT)
    caps = sorted(p for p in D.iterdir() if p.is_dir() and p.name.startswith("A"))
    meta0 = json.load(open(caps[0] / "meta.json"))
    names24 = meta0["joint_names"]
    chain = load_rby1(joint_names=[n for n in names24 if not n.endswith("wheel")])
    use_names = [n for n in names24 if not n.endswith("wheel")]

    def q_of(meta):
        q = dict(zip(meta["joint_names"], meta["q_before"]))
        return np.array([q[n] for n in use_names])

    rows = []
    det_imgs = []
    for cap in caps:
        m = json.load(open(cap / "meta.json"))
        g = m["group"] if m.get("group") else cap.name.split("_")[0]
        q = q_of(m)
        rec = {"name": cap.name, "group": g, "board_position": m.get("board_position"),
               "moved": bool(m.get("moved_during_capture")), "max_abs_dq_rad": m.get("max_abs_dq_rad"), "cams": {}}
        for cam, fn in CAMS.items():
            img = cv2.imread(str(cap / fn), cv2.IMREAD_COLOR)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            pat, corners = detect(gray)
            K, dist = Kd["front_crop"] if cam == "front" else Kd[cam]
            r = {"found": pat is not None}
            if pat is not None:
                T, e_mean, e_max = pnp(corners, pat, square_m, K, dist)
                r.update(pattern=pat, reproj_px_mean=e_mean, reproj_px_max=e_max,
                         T_cam_board=canonical(T, pat, square_m).tolist(), dist_m=float(np.linalg.norm(T[:3, 3])))
                if cam == "front" or (cam == "right" and g == "A1") or (cam == "left" and g == "A2"):
                    vis = img.copy()
                    cv2.drawChessboardCorners(vis, pat, corners.reshape(-1, 1, 2).astype(np.float32), True)
                    det_imgs.append((f"{cap.name}:{cam}", cv2.resize(vis, (320, 240))))
            rec["cams"][cam] = r
        # head (front) 은 raw 왼쪽 눈 원본에서도 시도
        raw = cv2.imread(str(cap / "zed_raw.png"), cv2.IMREAD_COLOR)
        if raw is not None:
            left = raw[:, : raw.shape[1] // 2]
            pat, corners = detect(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY))
            r = {"found": pat is not None}
            if pat is not None:
                T, e_mean, e_max = pnp(corners, pat, square_m, *Kd["front_raw_left"])
                r.update(pattern=pat, reproj_px_mean=e_mean, reproj_px_max=e_max,
                         T_cam_board=canonical(T, pat, square_m).tolist(), dist_m=float(np.linalg.norm(T[:3, 3])))
            rec["cams"]["front_raw_left"] = r
        rec["T_base_link"] = {lk: chain.link_pose(q, lk).tolist() for lk in ("link_right_arm_6", "link_left_arm_6", "link_head_2")}
        rows.append(rec)

    # ---- 검출 요약
    summary = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g]
        summary[g] = {"n": len(rs), "moved": sum(r["moved"] for r in rs),
                      **{f"found_{c}": sum(r["cams"].get(c, {}).get("found", False) for r in rs)
                         for c in ("right", "left", "front", "front_raw_left")},
                      "patterns": sorted({str(tuple(r["cams"][c]["pattern"])) for r in rs for c in r["cams"]
                                          if r["cams"][c].get("found")})}
    print("detection", json.dumps(summary, indent=1))

    # ---- 손목 hand-eye
    result = {"summary": summary, "square_m": square_m, "handeye": {}, "head": {}}
    T_base_board_all = {}
    for g, (cam, link) in LINK_FOR.items():
        rs = [r for r in rows if r["group"] == g and r["cams"].get(cam, {}).get("found") and not r["moved"]]
        if len(rs) < 3:
            print(g, "too few", len(rs))
            continue
        Tg = [np.array(r["T_base_link"][link]) for r in rs]
        Tc = [np.array(r["cams"][cam]["T_cam_board"]) for r in rs]
        res = {}
        for mname, meth in (("tsai", cv2.CALIB_HAND_EYE_TSAI), ("park", cv2.CALIB_HAND_EYE_PARK),
                            ("daniilidis", cv2.CALIB_HAND_EYE_DANIILIDIS)):
            R, t = cv2.calibrateHandEye([T[:3, :3] for T in Tg], [T[:3, 3] for T in Tg],
                                        [T[:3, :3] for T in Tc], [T[:3, 3] for T in Tc], method=meth)
            X = T_from(R, t)   # T_link_cam
            if np.linalg.det(R) < 0.5:   # 퇴화 (반사 행렬) — 자세 다양성이 부족하면 나온다
                res[mname] = {"improper_rotation": True, "det": float(np.linalg.det(R))}
                continue
            Tb = [Tg[i] @ X @ Tc[i] for i in range(len(rs))]
            Tm = mean_T(Tb)
            dp, dr = spread(Tb, Tm)
            # chain 재투영: 평균 보드를 각 영상에 투영
            K, dist = Kd[cam]
            errs = []
            for i, r in enumerate(rs):
                pat = tuple(r["cams"][cam]["pattern"])
                cols, rows_ = pat
                obj = obj_points(pat, square_m) - np.array([(cols - 1) * square_m / 2, (rows_ - 1) * square_m / 2, 0])
                T_cb = inv(X) @ inv(Tg[i]) @ Tm
                pts = (T_cb[:3, :3] @ obj.T).T + T_cb[:3, 3]
                proj, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, dist)
                T_direct = np.array(r["cams"][cam]["T_cam_board"])
                pts_d = (T_direct[:3, :3] @ obj.T).T + T_direct[:3, 3]
                proj_d, _ = cv2.projectPoints(pts_d, np.zeros(3), np.zeros(3), K, dist)
                errs.append(float(np.linalg.norm(proj.reshape(-1, 2) - proj_d.reshape(-1, 2), axis=1).mean()))
            res[mname] = {"T_link_cam": X.tolist(), "board_pos_spread_mm_median": float(np.median(dp)),
                          "board_pos_spread_mm_max": float(np.max(dp)), "board_rot_spread_deg_median": float(np.median(dr)),
                          "board_rot_spread_deg_max": float(np.max(dr)), "chain_reproj_px_median": float(np.median(errs)),
                          "chain_reproj_px_max": float(np.max(errs)), "T_base_board": Tm.tolist(),
                          "per_capture": [{"name": r["name"], "pos_mm": dp[i], "rot_deg": dr[i], "chain_px": errs[i]}
                                          for i, r in enumerate(rs)]}
        okm = [k for k in res if not res[k].get("improper_rotation")]
        if not okm:
            print(g, "all hand-eye methods degenerate", res)
            result["handeye"][g] = {"camera": cam, "link": link, "n_used": len(rs), "methods": res}
            continue
        best = min(okm, key=lambda k: res[k]["chain_reproj_px_median"])
        result["handeye"][g] = {"camera": cam, "link": link, "n_used": len(rs), "best": best, "methods": res}
        T_base_board_all[g] = np.array(res[best]["T_base_board"])
        print(g, cam, "n", len(rs), {k: ("degenerate" if v.get("improper_rotation") else
                                          (round(v["board_pos_spread_mm_median"], 1), round(v["board_rot_spread_deg_median"], 2),
                                           round(v["chain_reproj_px_median"], 2))) for k, v in res.items()}, "best", best)

    # ---- A1 · A2 의 보드 위치 일치 (보드가 안 움직였다면 같아야 함)
    if {"A1", "A2"} <= set(T_base_board_all):
        a, b = T_base_board_all["A1"], T_base_board_all["A2"]
        result["board_A1_vs_A2"] = {"pos_mm": float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000),
                                    "rot_deg": rot_deg(a[:3, :3].T @ b[:3, :3])}
        print("board A1 vs A2", result["board_A1_vs_A2"])

    # ---- CAD 장착값과 비교 (MJCF, MuJoCo 카메라 축 -> OpenCV: diag(1,-1,-1))
    flip = np.diag([1.0, -1.0, -1.0])
    T_cad_wrist = T_from(mj_quat(0.5, -0.5, -0.5, -0.5), [0, 0, -0.1548]) @ T_from(mj_quat(0.5, 0.5, 0.5, 0.5) @ flip, [-0.025055, 0, 0.0725])
    for g in [g for g in result["handeye"] if "best" in result["handeye"][g]]:
        X = np.array(result["handeye"][g]["methods"][result["handeye"][g]["best"]]["T_link_cam"])
        result["handeye"][g]["vs_cad"] = {"pos_mm": float(np.linalg.norm(X[:3, 3] - T_cad_wrist[:3, 3]) * 1000),
                                          "rot_deg": rot_deg(T_cad_wrist[:3, :3].T @ X[:3, :3]),
                                          "T_cad": T_cad_wrist.tolist()}
        print(g, "vs CAD", result["handeye"][g]["vs_cad"]["pos_mm"], result["handeye"][g]["vs_cad"]["rot_deg"])

    # ---- head: 보드 위치 1 (A1 · A2 와 같은 위치) 에서
    Tbb = T_base_board_all.get("A1", T_base_board_all.get("A2"))
    head_rows = [r for r in rows if r["group"].startswith("A3") or r["name"].startswith("A3")]
    for key in ("front_raw_left", "front"):
        Ts = []
        for r in head_rows:
            c = r["cams"].get(key, {})
            if c.get("found") and Tbb is not None:
                Ts.append(Tbb @ inv(np.array(c["T_cam_board"])))
        if Ts:
            Tm = mean_T(Ts)
            dp, dr = spread(Ts, Tm)
            T_head2 = np.array(head_rows[0]["T_base_link"]["link_head_2"])
            T_cad_head = T_from(np.eye(3), [0.02, 0, 0.065]) @ T_from(np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).astype(float) @ flip, [0.02, 0.06, 0])   # xyaxes="0 -1 0 0 0 1"
            Tcad = T_head2 @ T_cad_head
            result["head"][key] = {"n": len(Ts), "T_base_headcam": Tm.tolist(), "spread_pos_mm_max": float(max(dp)),
                                   "spread_rot_deg_max": float(max(dr)),
                                   "vs_cad_pos_mm": float(np.linalg.norm(Tm[:3, 3] - Tcad[:3, 3]) * 1000),
                                   "vs_cad_rot_deg": rot_deg(Tcad[:3, :3].T @ Tm[:3, :3]),
                                   "dist_to_board_m": [r["cams"][key]["dist_m"] for r in head_rows if r["cams"].get(key, {}).get("found")]}
            print("head", key, {k: v for k, v in result["head"][key].items() if k != "T_base_headcam"})

    # ---- D435i depth 확인 (aligned depth 를 corner 에서 읽어 PnP z 와 비교)
    depth_err = {}
    for g, (cam, _) in LINK_FOR.items():
        errs = []
        for r in rows:
            c = r["cams"].get(cam, {})
            if r["group"] != g or not c.get("found"):
                continue
            dimg = cv2.imread(str(D / r["name"] / f"{cam}_depth_aligned.png"), cv2.IMREAD_UNCHANGED)
            meta = json.load(open(D / r["name"] / "meta.json"))
            scale = meta.get("depth_scale_m_per_unit")
            if isinstance(scale, dict):
                scale = scale.get(cam)
            if dimg is None or scale is None:
                continue
            img = cv2.imread(str(D / r["name"] / CAMS[cam]), cv2.IMREAD_GRAYSCALE)
            pat, corners = detect(img, tuple(c["pattern"]))
            T = np.array(c["T_cam_board"])
            cols, rows_ = pat
            obj = obj_points(pat, square_m) - np.array([(cols - 1) * square_m / 2, (rows_ - 1) * square_m / 2, 0])
            z_pnp = ((T[:3, :3] @ obj.T).T + T[:3, 3])[:, 2]
            u = np.clip(np.round(corners[:, 0]).astype(int), 0, dimg.shape[1] - 1)
            v = np.clip(np.round(corners[:, 1]).astype(int), 0, dimg.shape[0] - 1)
            z_d = dimg[v, u].astype(float) * float(scale)
            ok = z_d > 0
            if ok.sum() > 5:
                errs.append(float(np.median((z_d[ok] - z_pnp[ok]) * 1000)))
        if errs:
            depth_err[cam] = {"n": len(errs), "median_bias_mm": float(np.median(errs)), "per_capture_mm": errs}
    result["depth_check"] = depth_err
    print("depth bias (depth - pnp), mm:", {k: (v["n"], round(v["median_bias_mm"], 1)) for k, v in depth_err.items()})

    (out / "report.json").write_text(json.dumps(result, indent=1, default=float))
    # 검출 overlay 모음
    if det_imgs:
        n = len(det_imgs)
        cols = 6
        rows_n = (n + cols - 1) // cols
        canvas = np.full((rows_n * 260, cols * 320, 3), 255, np.uint8)
        for i, (lab, im) in enumerate(det_imgs):
            y, x = (i // cols) * 260, (i % cols) * 320
            canvas[y + 20:y + 260, x:x + 320] = im
            cv2.putText(canvas, lab, (x + 4, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imwrite(str(out / "detections.jpg"), canvas)
    rows_dump = [{k: v for k, v in r.items() if k != "T_base_link"} for r in rows]
    (out / "captures.json").write_text(json.dumps(rows_dump, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
