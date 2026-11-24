"""head 카메라 이미지에서 장애물 상자 (base 기준 AABB) 를 정한다 — 회피 proxy 의 --box 입력.

두 방법
- mono (기본): 왼쪽 눈 이미지 한 장 + 장애물을 감싸는 사각형 (화소) + 장애물 높이 (m, 자로 잰 값).
  사각형 아래 두 모서리는 테이블 면 (z = table_z) 에, 위 두 모서리는 장애물 윗면 (z = table_z + h) 에 있다고 보고
  calibration v4 의 head 자세로 광선을 쏴 교점을 구한다. 교점들을 감싸는 상자 (보수적으로 조금 크다).
- stereo (--right 가 있으면): 좌우 흑백 원본 (1280x720) 으로 SGBM depth, 사각형 안 테이블 위 점의 2–98 percentile 상자.

이미지 종류 (--cam): crop640 = 정책 입력 front 640x480 (client 의 frames_full · LeRobot 영상), raw1280 = ZED 왼쪽 눈 원본 1280x720.
출력: box JSON (min · max · 방법 · 입력) 과 확인 그림 (상자 모서리를 이미지에 다시 투영).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "integration/rby1/real/calib"))
import cv2  # noqa: E402

import handeye_check as hc  # noqa: E402
import head_stereo_hand as hs  # noqa: E402


def ray_plane(uv, K, dist, T_base_cam, z):
    n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d_cam = np.c_[n, np.ones(len(n))]
    d = (T_base_cam[:3, :3] @ d_cam.T).T
    o = T_base_cam[:3, 3]
    t = (z - o[2]) / d[:, 2]
    return o + t[:, None] * d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="왼쪽 눈 이미지 (컬러 또는 흑백)")
    ap.add_argument("--cam", choices=("crop640", "raw1280"), default="crop640")
    ap.add_argument("--roi", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"), help="장애물을 감싸는 사각형 (화소)")
    ap.add_argument("--height-m", type=float, help="mono: 장애물 높이 (테이블 면부터)")
    ap.add_argument("--right", help="stereo: 오른쪽 눈 흑백 원본 (1280x720). 주면 --cam raw1280 로 본다")
    ap.add_argument("--calib", default=str(ROOT / "integration/rby1/real/calib/results/calib_board1_1114_v4.json"))
    ap.add_argument("--conf", default=None, help="SN23282.conf (stereo · raw K). 기본: calib 촬영의 것")
    ap.add_argument("--pad-m", type=float, default=0.01)
    ap.add_argument("--out", required=True, help="box JSON 경로 (확인 그림은 같은 이름 .jpg)")
    a = ap.parse_args()
    C = json.load(open(a.calib))
    T = np.array(C["T_base_headcam_left_eye"])
    tz = float(C["table_z_m"])
    conf = a.conf or sorted((ROOT / "outputs/calib_raw/board1_1114_v2/calib_board1_1114").glob("info_*/SN23282.conf"))[0]
    K_raw, dist = hc.zed_left_hd(conf)
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    x0, y0, x1, y1 = a.roi
    if a.right:
        S = hs.stereo_setup(conf, sign=-1.0)
        L = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
        R = cv2.imread(a.right, cv2.IMREAD_GRAYSCALE)
        Lr, Rr = cv2.remap(L, *S["mL"], cv2.INTER_LINEAR), cv2.remap(R, *S["mR"], cv2.INTER_LINEAR)
        sg = cv2.StereoSGBM_create(0, 192, 5, P1=200, P2=800, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                   mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        d = sg.compute(Lr, Rr).astype(np.float32) / 16
        P3 = cv2.reprojectImageTo3D(d, S["Q"])
        # ROI (원본 왼쪽 눈 화소) -> rectified 화소 사각형으로 옮겨 그 안의 점
        corners = cv2.undistortPoints(np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], np.float64).reshape(-1, 1, 2), K_raw, dist,
                                      R=S["R1"], P=S["P1"]).reshape(-1, 2)
        rx0, ry0 = corners.min(0).astype(int)
        rx1, ry1 = corners.max(0).astype(int)
        sub = P3[ry0:ry1, rx0:rx1].reshape(-1, 3)
        ok = (d[ry0:ry1, rx0:rx1].reshape(-1) > 1) & np.isfinite(sub).all(1)
        Pc = (S["R1"].T @ sub[ok].T).T
        Pb = (T[:3, :3] @ Pc.T).T + T[:3, 3]
        Pb = Pb[(Pb[:, 2] > tz + 0.01) & (Pb[:, 2] < tz + 0.6)]
        if len(Pb) < 50:
            raise SystemExit(f"사각형 안 테이블 위 stereo 점이 적다 ({len(Pb)})")
        lo, hi = np.percentile(Pb, 2, axis=0), np.percentile(Pb, 98, axis=0)
        lo[2] = tz
        method, K_img = "stereo", K_raw
    else:
        if a.height_m is None:
            raise SystemExit("mono 는 --height-m 이 필요하다")
        K_img = hc.zed_crop_K(K_raw) if a.cam == "crop640" else K_raw
        bottom = ray_plane([[x0, y1], [x1, y1]], K_img, dist, T, tz)
        top = ray_plane([[x0, y0], [x1, y0]], K_img, dist, T, tz + a.height_m)
        allp = np.r_[bottom, top]
        lo = allp.min(0)
        hi = allp.max(0)
        lo[2], hi[2] = tz, tz + a.height_m
        method = "mono"
    lo, hi = lo - [a.pad_m, a.pad_m, 0], hi + [a.pad_m, a.pad_m, 0]
    box = {"min": lo.round(4).tolist(), "max": hi.round(4).tolist(), "method": method, "image": a.image, "cam": a.cam if not a.right else "raw1280",
           "roi": a.roi, "height_m": a.height_m, "calib": a.calib, "table_z_m": tz, "pad_m": a.pad_m,
           "note": "발표 데모용 회피 proxy 입력 (과제 특화, 논문 미사용)"}
    pathlib.Path(a.out).write_text(json.dumps(box, indent=1, ensure_ascii=False))
    # 확인 그림: 상자 8 모서리를 이미지에 투영
    Tcb = hc.inv(T)
    cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pc = (Tcb[:3, :3] @ cs.T).T + Tcb[:3, 3]
    uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K_img, dist)
    uv = uv.reshape(-1, 2).astype(int)
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                cv2.line(img, tuple(uv[i]), tuple(uv[j]), (0, 0, 255), 2)
    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 1)
    cv2.imwrite(str(pathlib.Path(a.out).with_suffix(".jpg")), img)
    print(json.dumps({k: box[k] for k in ("min", "max", "method")}))


if __name__ == "__main__":
    main()
