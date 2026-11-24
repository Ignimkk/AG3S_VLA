"""obs_bridge 검증 (CPU 만): sidecar frame -> ag3s dict -> 서버와 같은 역투영 (`reconstruction.backproject`) -> base 점군.

그림 (규칙 A)
  fused_<tag>.png  — 세 카메라 base 점군 top (x-y) · side (x-z), 테이블 면 z = table_z, 손 capsule (hand_capsules_v1, link6).
  headalign_<tag>.png — 정책 crop 640x480 (왜곡 있음, letterbox) | 보낸 head depth | 왜곡 푼 crop + depth 윤곽 | 왜곡 이동 (attention 어긋남).
  timing.png — 요청당 단계 시간 (full vs half SGBM).
숫자: 같은 이름 .json, 그리고 summary.json.

usage: python integration/rby1/real/ag3s/bridge_check.py --out outputs/2026-11-15_rby1_real_ag3s/bridge_check \
          --frames <episode_dir>:<frame> ... [--timing-frames 12]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import obs_bridge as ob  # noqa: E402  (ROOT · calib 경로를 sys.path 에 넣는다)
import cv2  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = ob.ROOT
HAND = ROOT / "integration/rby1/real/calib/results/hand_capsules_v1.json"


def clouds_from_packed(packed: dict) -> dict:
    """서버 경로 그대로: wire.strip_request -> unpack 과 같은 값 -> reconstruction.backproject (PointCloudConfig 기본)."""
    from AG3S.ag3s.config import PointCloudConfig
    from AG3S.ag3s.stages.reconstruction import backproject
    from AG3S.trajopt import wire

    _, scene = wire.strip_request(packed)
    out = {}
    for cam in scene["cameras"]:
        pc = backproject(np.asarray(scene[f"depth/{cam}"], np.float64) / wire.DEPTH_SCALE_MM,
                         scene[f"K/{cam}"], scene[f"T_base_cam/{cam}"], PointCloudConfig())
        out[cam] = np.asarray(pc.points)
    return out


def robot_mask(P, q20, chain, hand, margin=0.01):
    """URDF 구 + 손 capsule (link6) 안의 점 (registration_check.py 와 같은 방법)."""
    sys.path.insert(0, str(ROOT / "integration/rby1/real/calib"))
    import fit_hand_capsules as fh
    C_, R_ = chain.sphere_centers_numeric(q20)
    R_ = R_ + margin
    inside = np.zeros(len(P), bool)
    tree = cKDTree(C_)
    for i, idx in enumerate(tree.query_ball_point(P, r=float(R_.max()))):
        if idx:
            inside[i] = bool(np.any(np.linalg.norm(C_[idx] - P[i], axis=1) <= R_[idx]))
    caps = hand_caps_base(q20, chain, hand)
    for a, b, r in caps:
        inside |= fh.seg_dist(P, a, b) <= r + margin
    return inside


def hand_caps_base(q20, chain, hand):
    out = []
    for side in ("right", "left"):
        Tl = chain.link_pose(q20, f"link_{side}_arm_6")
        for c in hand["sides"][side]["capsules"]:
            out.append((Tl[:3, :3] @ np.array(c["a"]) + Tl[:3, 3], Tl[:3, :3] @ np.array(c["b"]) + Tl[:3, 3], float(c["radius"])))
    return out


def table_metrics(kept: dict, table_z: float) -> dict:
    rep = {}
    tab = {}
    for cam, P in kept.items():
        t = P[np.abs(P[:, 2] - table_z) < 0.03]
        tab[cam] = t
        rep[cam] = {"points": int(len(P)), "table_points": int(len(t)),
                    "table_z_median_mm_minus_ref": float((np.median(t[:, 2]) - table_z) * 1000) if len(t) > 100 else None,
                    "table_z_iqr_mm": float(np.subtract(*np.percentile(t[:, 2], [75, 25])) * 1000) if len(t) > 100 else None}
    head = tab.get(ob.CAM_HEAD)
    if head is not None and len(head) > 100:
        tr = cKDTree(head[:, :2])
        for cam in (ob.CAM_LEFT, ob.CAM_RIGHT):
            t = tab.get(cam)
            if t is None or len(t) < 100:
                continue
            d, j = tr.query(t[:, :2], k=1, distance_upper_bound=0.01)
            ok = np.isfinite(d)
            if ok.sum() > 100:
                dz = (t[ok, 2] - head[j[ok], 2]) * 1000
                rep[cam]["table_dz_vs_head_mm_median"] = float(np.median(dz))
                rep[cam]["table_dz_vs_head_mm_iqr"] = float(np.subtract(*np.percentile(dz, [75, 25])))
                rep[cam]["table_overlap_pts"] = int(ok.sum())
        # 3D 겹침: 손목 점 (테이블 위 물체 포함) -> head 최근접
        th = cKDTree(kept[ob.CAM_HEAD])
        for cam in (ob.CAM_LEFT, ob.CAM_RIGHT):
            P = kept.get(cam)
            if P is None or len(P) < 100:
                continue
            d, _ = th.query(P[::3], k=1, distance_upper_bound=0.05)
            ok = np.isfinite(d)
            rep[cam]["nn_to_head_mm_median"] = float(np.median(d[ok]) * 1000) if ok.sum() > 100 else None
            rep[cam]["nn_overlap_frac"] = float(ok.mean())
    return rep


def draw_capsule(ax, a, b, r, i, j, color):
    import matplotlib.patches as mp
    pa, pb = np.array([a[i], a[j]]), np.array([b[i], b[j]])
    d = pb - pa
    n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9) * r
    poly = np.array([pa + n, pb + n, pb - n, pa - n])
    ax.add_patch(mp.Polygon(poly, closed=True, fill=False, ec=color, lw=0.8))
    for p in (pa, pb):
        ax.add_patch(mp.Circle(p, r, fill=False, ec=color, lw=0.8))


def fig_fused(tag, clouds, kept, q20, cfg, hand, rep, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from AG3S.ag3s.experiments.common import figstyle as fs
    col = {ob.CAM_HEAD: fs.CATEGORICAL[0], ob.CAM_LEFT: fs.CATEGORICAL[2], ob.CAM_RIGHT: fs.CATEGORICAL[1]}
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.5))
    caps = hand_caps_base(q20, cfg.chain, hand)
    for ax, (i, j, lab) in zip(axs, ((0, 1, "top view  x-y (m)"), (0, 2, "side view  x-z (m)"))):
        for cam, P in clouds.items():
            sel = P[:: max(1, len(P) // 40000)]
            ax.scatter(sel[:, i], sel[:, j], s=0.25, c=col[cam], alpha=0.35, lw=0,
                       label=f"{cam} ({len(P)} pts, {len(kept[cam])} after robot removal)")
        for a, b, r in caps:
            draw_capsule(ax, a, b, r, i, j, fs.CATEGORICAL[7])
        for side in ("right", "left"):
            p6 = cfg.chain.link_pose(q20, f"link_{side}_arm_6")[:3, 3]
            ax.plot(p6[i], p6[j], "k+", ms=12)
        for cam in clouds:
            if cam == ob.CAM_HEAD:
                Tc = cfg.T_base_head
            else:
                side = "left" if cam == ob.CAM_LEFT else "right"
                Tc = cfg.chain.link_pose(q20, f"link_{side}_arm_6") @ cfg.T_link_cam[side]
            o, zax = Tc[:3, 3], Tc[:3, 2] * 0.12
            ax.annotate("", xy=(o[i] + zax[i], o[j] + zax[j]), xytext=(o[i], o[j]),
                        arrowprops=dict(arrowstyle="->", color=col[cam], lw=1.8))
        if j == 2:
            ax.axhline(cfg.table_z, color="0.3", lw=0.9, ls="--", label=f"table z = {cfg.table_z:.4f} m (calib v4)")
            ax.set_ylim(cfg.table_z - 0.15, cfg.table_z + 0.75)
        else:
            ax.set_ylim(-0.6, 0.6)
        ax.set_xlim(-0.05, 1.35)
        ax.set_aspect("equal")
        ax.set_title(f"{tag}: {lab}; red = hand capsules v1.1 (link6 FK), + = link_*_arm_6, arrow = camera +z", fontsize=9)
        ax.grid(color=fs.GRID_INK, lw=0.5)
        ax.legend(fontsize=7, markerscale=12, loc="upper right")
    txt = "  ".join(f"{c}: table dz vs head {rep[c].get('table_dz_vs_head_mm_median', float('nan')):+.1f} mm"
                    for c in (ob.CAM_LEFT, ob.CAM_RIGHT) if c in rep)
    fig.suptitle(f"obs_bridge fused base-frame cloud (server back-projection path)   {txt}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"fused_{tag}.png", dpi=90)
    plt.close(fig)


def policy_crop(L1280):
    """수집 crop: x∈[160,1120) -> 640x480 (2/3). 정책 front 와 같은 기하 (gray)."""
    return cv2.resize(L1280[:, 160:1120], (640, 480), interpolation=cv2.INTER_AREA)


def fig_headalign(tag, L, depth_head, cfg, shift, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pad = ob.LB_PAD if cfg.letterbox else 0
    crop = policy_crop(L)
    K = np.array(cfg.calib["head_intrinsics"]["policy_crop_640x480"]["K"])
    und = cv2.undistort(crop, K, cfg.dist_head, None, K)
    lb = lambda im: np.pad(im, ((pad, pad), (0, 0))) if pad else im  # noqa: E731
    d = depth_head
    dv = np.where(d > 0, d, np.nan)
    # 윤곽: depth 불연속 (> 3 cm) 과 영상 edge
    dd = np.nan_to_num(d)
    gx = np.abs(np.diff(dd, axis=1, prepend=0)) > 0.03
    gy = np.abs(np.diff(dd, axis=0, prepend=0)) > 0.03
    edge = (gx | gy) & (d > 0)
    fig, axs = plt.subplots(1, 4, figsize=(22, 6.2))
    axs[0].imshow(lb(crop), cmap="gray")
    axs[0].set_title("policy front geometry: ZED left crop 640x480 (distorted) + letterbox", fontsize=9)
    im = axs[1].imshow(dv, cmap="viridis", vmin=0.5, vmax=1.6)
    plt.colorbar(im, ax=axs[1], fraction=0.04, label="z (m)")
    axs[1].set_title(f"ag3s/depth/zed_left sent ({d.shape[1]}x{d.shape[0]}, pinhole K, valid {np.mean(d > 0):.0%})", fontsize=9)
    rgb = np.dstack([lb(und)] * 3).astype(float) / 255
    rgb[edge] = [1, 0.1, 0.1]
    axs[2].imshow(rgb)
    axs[2].set_title("undistorted crop (same K) + depth discontinuities (red)", fontsize=9)
    im = axs[3].imshow(lb(shift), cmap="magma", vmin=0, vmax=max(1.0, float(shift.max())))
    cs = axs[3].contour(lb(shift), levels=[5, 10, 20, 40], colors="w", linewidths=0.7)
    axs[3].clabel(cs, fmt="%d px", fontsize=7)
    plt.colorbar(im, ax=axs[3], fraction=0.04, label="px (640 scale); attention cell = 40 px")
    axs[3].set_title("distorted -> pinhole pixel shift (attention misalignment)", fontsize=9)
    for a in axs:
        a.set_xticks([]), a.set_yticks([])
    fig.suptitle(f"{tag}: head depth is placed in the policy crop frame (pinhole, letterboxed like resize_with_pad)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"headalign_{tag}.png", dpi=80)
    plt.close(fig)


def edge_agreement(L, depth_head, cfg):
    """정합 수치: depth 불연속 화소에서 가장 가까운 영상 edge (Canny, 왜곡 푼 crop) 까지 거리 (px) 의 중앙값."""
    pad = ob.LB_PAD if cfg.letterbox else 0
    crop = policy_crop(L)
    K = np.array(cfg.calib["head_intrinsics"]["policy_crop_640x480"]["K"])
    und = cv2.undistort(crop, K, cfg.dist_head, None, K)
    ed = cv2.Canny(cv2.GaussianBlur(und, (5, 5), 0), 30, 90) > 0
    ed = np.pad(ed, ((pad, pad), (0, 0)))
    dist = cv2.distanceTransform((~ed).astype(np.uint8), cv2.DIST_L2, 3)
    dd = depth_head
    gx = np.abs(np.diff(dd, axis=1, prepend=0)) > 0.03
    gy = np.abs(np.diff(dd, axis=0, prepend=0)) > 0.03
    m = (gx | gy) & (dd > 0) & (np.roll(dd, 1, 1) > 0) & (np.roll(dd, 1, 0) > 0)
    # 비교: 같은 depth 윤곽을 왜곡된 (정책) crop 의 edge 에 대면 (= 왜곡을 무시했을 때)
    ed2 = np.pad(cv2.Canny(cv2.GaussianBlur(crop, (5, 5), 0), 30, 90) > 0, ((pad, pad), (0, 0)))
    dist2 = cv2.distanceTransform((~ed2).astype(np.uint8), cv2.DIST_L2, 3)
    return {"n_depth_edge_px": int(m.sum()), "median_px_to_undistorted_edge": float(np.median(dist[m])) if m.any() else None,
            "median_px_to_distorted_policy_edge": float(np.median(dist2[m])) if m.any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", nargs="+", required=True, help="<episode_dir>:<frame>")
    ap.add_argument("--timing-episode", default=None)
    ap.add_argument("--timing-frames", type=int, default=12)
    ap.add_argument("--cv-threads", type=int, default=2)
    a = ap.parse_args()
    cv2.setNumThreads(a.cv_threads)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hand = json.load(open(HAND))
    cfg = ob.load_config()
    cfg_half = ob.load_config(sgbm_scale=0.5)
    shift = ob.distortion_shift_px(cfg)
    summary = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "calib": cfg.calib_path, "conf": cfg.conf_path,
               "letterbox": cfg.letterbox, "cv_threads": a.cv_threads,
               "distortion_shift_px": {"median": float(np.median(shift)), "p90": float(np.percentile(shift, 90)),
                                       "max": float(shift.max()),
                                       "center_half_box_max": float(shift[120:360, 160:480].max())},
               "frames": {}}
    for spec in a.frames:
        ep, fr = spec.rsplit(":", 1)
        fr = int(fr)
        sd = ob.sidecar_dir(ep)
        tag = f"{sd.name.split('_')[-1]}_f{fr:04d}"
        raw = ob.raw_from_sidecar(sd, fr)
        rec = {"episode": sd.name, "frame": fr}
        for name, c in (("full", cfg), ("half", cfg_half)):
            diag = {}
            packed = ob.raw_to_ag3s(raw, c, diag=diag)
            clouds = clouds_from_packed(packed)
            q20 = diag["q20"]
            kept = {cam: P[~robot_mask(P, q20, c.chain, hand)] for cam, P in clouds.items()}
            rep = table_metrics(kept, c.table_z)
            rec[name] = {"timing_ms": diag["timing_ms"], "valid_frac": diag["valid_frac"], "table": rep,
                         "stamp_skew_ms": diag["stamp_skew_ms"], "robot_minus_cam_ms": diag["robot_minus_cam_ms"],
                         "head_pose_dev_deg": diag["head_pose_dev_deg"]}
            if name == "full":
                fig_fused(tag, clouds, kept, q20, c, hand, rep, out)
                fig_headalign(tag, diag["head_left"], diag["depth_m"][ob.CAM_HEAD], c, shift, out)
                rec["full"]["head_edge_alignment"] = edge_agreement(diag["head_left"], diag["depth_m"][ob.CAM_HEAD], c)
                d_full = diag["depth_m"][ob.CAM_HEAD]
                (out / f"fused_{tag}.json").write_text(json.dumps(rec["full"], indent=1))
            else:
                d_half = diag["depth_m"][ob.CAM_HEAD]
                both = (d_full > 0) & (d_half > 0)
                dz = (d_half[both] - d_full[both]) * 1000
                rec["half_vs_full_head_depth"] = {
                    "valid_full": float((d_full > 0).mean()), "valid_half": float((d_half > 0).mean()),
                    "both": float(both.mean()), "dz_median_mm": float(np.median(dz)),
                    "abs_dz_median_mm": float(np.median(np.abs(dz))), "abs_dz_p90_mm": float(np.percentile(np.abs(dz), 90)),
                    "frac_abs_dz_gt_20mm": float(np.mean(np.abs(dz) > 20))}
        summary["frames"][tag] = rec
        print(tag, json.dumps({k: rec[k] for k in rec if k not in ("episode",)}, default=str)[:1500])

    # timing: 한 episode 의 저장 frame 여러 장, full / half
    if a.timing_episode:
        sd = ob.sidecar_dir(a.timing_episode)
        frames = sorted(int(p.stem) for p in (sd / "head_left").glob("*.png"))
        frames = frames[:: max(1, len(frames) // a.timing_frames)][: a.timing_frames]
        tim = {"full": [], "half": []}
        for fr in frames:
            raw = ob.raw_from_sidecar(sd, fr)
            for name, c in (("full", cfg), ("half", cfg_half)):
                d = {}
                ob.raw_to_ag3s(raw, c, diag=d)
                tim[name].append(d["timing_ms"])
        summary["timing"] = {"episode": sd.name, "frames": frames, "per_request": tim,
                             "median": {n: {k: float(np.median([t[k] for t in v])) for k in v[0]} for n, v in tim.items()},
                             "max": {n: {k: float(np.max([t[k] for t in v])) for k in v[0]} for n, v in tim.items()}}
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from AG3S.ag3s.experiments.common import figstyle as fs
        keys = ["decode_ms", "rectify_ms", "sgbm_ms", "reproject_ms", "wrist_fk_ms", "pack_ms"]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for k_i, (n, v) in enumerate(tim.items()):
            bottom = 0.0
            for s_i, k in enumerate(keys):
                med = float(np.median([t[k] for t in v]))
                ax.barh(k_i, med, left=bottom, color=fs.CATEGORICAL[s_i], label=k if k_i == 0 else None)
                bottom += med
            tot = [t["total_ms"] for t in v]
            ax.text(bottom + 2, k_i, f"total median {np.median(tot):.0f} ms (max {np.max(tot):.0f})", va="center", fontsize=9)
        ax.set_yticks(range(len(tim)), [f"SGBM {n} res" for n in tim])
        ax.axvline(150, color="0.3", ls="--", lw=0.8)
        ax.set_xlabel(f"ms per request (median of {len(frames)} frames, {a.cv_threads} cv threads, CPU)")
        ax.set_xlim(0, 260)
        ax.legend(fontsize=8, ncol=3, loc="lower right")
        ax.set_title("obs_bridge CPU time per request (decode + rectify + SGBM + reprojection + FK + pack)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "timing.png", dpi=100)
        plt.close(fig)
        (out / "timing.json").write_text(json.dumps(summary["timing"], indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
