#!/usr/bin/env python3
"""Supplement item A3 -- the same axis-aligned slice of d_t and of the target-removed field, with the ownership classes.

CPU only, recorded arrays only (no field is rebuilt, nothing is interpolated: one voxel layer of the recorded 5 mm grids).

Reads one request of a recorded evaluation run:
  <run>/episodes.jsonl                              request offsets (calls per episode)
  <run>/server_constraints/run_0000/chunk_*.npz     esdf_distance (fine tier of the main field, d_t),
                                                    esdf_free_distance (fine target-removed tier, d_t^{\\X}),
                                                    target_free_{removed,nontarget_kept,ambiguous}_ijk, summary_json
  <run>/episodes/<stem>{.npz,_geom.npz,_calls.npz}  RGB frame, K, T_base_cam of the same request (layout panel only)

Writes into --out-dir:  <tag>.png (300 dpi), <tag>.pdf, slice_<tag>.npz (every array drawn), slice_<tag>.json (numbers).
No run folder name, host or absolute path is written into any output.

usage (run dir from --run-dir, or the newest match of $AG3S_STORAGE_ROOT/results/benchmark/<--run-glob>):
  a3_ownership_slice.py --run-glob '<pattern of the LIBERO-Spatial AG3S run>' --task 9 --episode 16 --request 8 --axis x \
      --tag fig_a3_slice_on_cabinet --out-dir OUT --label "bowl (target),-0.265,0.288" --label "cabinet top (neighbour),-0.275,0.166"
  a3_ownership_slice.py --run-glob '<same>' --task 5 --episode 17 --request 6 --axis y \
      --tag fig_a3_slice_on_ramekin --out-dir OUT --label "bowl,0.475,0.108" --label $'ramekin\nwall,0.556,0.030'
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# categorical slots (fixed order; the first three validate for scattered marks), ink and surface
C_KEPT, C_REMOVED, C_AMBIG = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, SURFACE, SEED_GREY = "#0b0b0b", "#52514e", "#fcfcfb", "#b9b8b2"
AXES = {"x": 0, "y": 1, "z": 2}


def find_run(args) -> str:
    if args.run_dir:
        return args.run_dir
    root = os.environ.get("AG3S_STORAGE_ROOT")
    if not root or not args.run_glob:
        raise SystemExit("give --run-dir, or --run-glob with AG3S_STORAGE_ROOT set")
    hits = [d for d in sorted(glob.glob(os.path.join(root, "results", "benchmark", args.run_glob)))
            if not os.path.exists(os.path.join(d, "INTERRUPTED.txt"))]
    if not hits:
        raise SystemExit(f"no run matches {args.run_glob}")
    return hits[-1]


def locate(run: str, task: int, episode: int, request: int):
    """Chunk index of (task, episode init id, request) = sum of the earlier episodes' requests + request."""
    off = 0
    with open(os.path.join(run, "episodes.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            if (int(e["task_id"]), int(e["episode_idx"])) == (task, episode):
                return off + request, e
            off += int(e["safe_client"]["calls"])
    raise SystemExit(f"task {task} episode {episode} not in the run")


def as_dict(v):
    """The recorder stores some stats as a Python-literal string."""
    if isinstance(v, str):
        import ast
        return ast.literal_eval(v)
    return v


def project(P, K, T_base_cam):
    Pc = (np.linalg.inv(T_base_cam) @ np.c_[P, np.ones(len(P))].T).T[:, :3]
    uv = (K @ Pc.T).T
    return uv[:, :2] / uv[:, 2:3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--run-glob", default=None, help="folder pattern under $AG3S_STORAGE_ROOT/results/benchmark")
    ap.add_argument("--stem", default="libero_spatial", help="episode file stem prefix: <stem>_t<task>_e<episode>")
    ap.add_argument("--suite-label", default="LIBERO-Spatial")
    ap.add_argument("--batch-label", default="libero_panda_ag3s", help="config batch name written into the sidecar")
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--episode", type=int, required=True, help="init state id")
    ap.add_argument("--request", type=int, required=True)
    ap.add_argument("--axis", choices=("x", "y"), default="y", help="slice normal (base frame); the slice is vertical")
    ap.add_argument("--pos", type=float, default=None, help="slice coordinate (m); default: the target ball centre")
    ap.add_argument("--half", type=float, default=0.11, help="half width of the drawn window (m)")
    ap.add_argument("--z-range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    ap.add_argument("--label", action="append", default=[], metavar="TEXT,H,Z",
                    help="text label on the class panel at (horizontal m, z m); read off the RGB frame by the author")
    ap.add_argument("--tag", required=True, help="ASCII output stem")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    run = find_run(args)
    ci, ep = locate(run, args.task, args.episode, args.request)
    z = np.load(os.path.join(run, "server_constraints", "run_0000", f"chunk_{ci:05d}.npz"), allow_pickle=True)
    assert int(z["t_step"]) == args.request, (int(z["t_step"]), args.request)
    D = np.asarray(z["esdf_distance"], np.float32)           # d_t, fine tier (m)
    F = np.asarray(z["esdf_free_distance"], np.float32)      # d_t^{\X}, fine target-removed tier (m)
    origin = np.asarray(z["esdf_origin"], np.float64)        # centre of voxel (0, 0, 0)
    vs = float(z["esdf_voxel_size"])
    assert np.allclose(origin, z["esdf_free_origin"]) and D.shape == F.shape
    assert np.allclose(origin, z["target_free_trace_origin"]) and abs(vs - float(z["target_free_trace_voxel_size"])) < 1e-12
    cls = {k: np.asarray(z[f"target_free_{k}_ijk"], np.int64).reshape(-1, 3)
           for k in ("removed", "nontarget_kept", "ambiguous")}
    summary = json.loads(str(z["summary_json"]))
    tf = as_dict(summary["esdf_stats"]["target_free"])
    ball = tf["ball"]
    centre = np.asarray(ball["centre_m"], np.float64)
    radius, z_min = float(ball["radius_mm"]) / 1e3, float(ball["z_min_m"])
    tp = np.asarray(z["target_points"], np.float64).reshape(-1, 3) if "target_points" in z.files else np.zeros((0, 3))

    # non-target samples of this request, rebuilt from the recorded cloud with the pipeline rule
    # (cloud - support inliers - points within one fine voxel of a target sample); used only if the count matches.
    nt, nt_ok = np.zeros((0, 3)), False
    ntrec = (summary.get("target_exclusion") or {}).get("nontarget") or {}
    if len(tp) and "filtered_cloud" in z.files and "support_mask" in z.files and ntrec.get("source") == "proximity":
        from scipy.spatial import cKDTree
        cloud = np.asarray(z["filtered_cloud"], np.float64).reshape(-1, 3)
        keep = ~np.asarray(z["support_mask"], bool)
        keep &= cKDTree(tp).query(cloud, k=1)[0] > vs
        nt = cloud[keep]
        nt_ok = len(nt) == int(ntrec.get("n_points_owned", ntrec.get("n_points", -1)))
        if not nt_ok:
            nt = np.zeros((0, 3))

    a = AXES[args.axis]                 # slice normal
    h = 1 - a                           # horizontal axis of the slice (x for a y-slice, y for an x-slice)
    pos = float(centre[a]) if args.pos is None else float(args.pos)
    n = int(round((pos - origin[a]) / vs))
    assert 0 <= n < D.shape[a]
    pos_n = origin[a] + n * vs          # the layer actually drawn (voxel centres)
    take = (lambda A: A[:, n, :]) if a == 1 else (lambda A: A[n, :, :])
    d2, f2 = take(D), take(F)           # (horizontal index, z index)

    hc = np.arange(D.shape[h]) * vs + origin[h]
    zc = np.arange(D.shape[2]) * vs + origin[2]
    zlo, zhi = args.z_range if args.z_range else (max(z_min - 0.035, centre[2] - radius - 0.03), centre[2] + radius + 0.02)
    hi = np.flatnonzero((hc >= centre[h] - args.half) & (hc <= centre[h] + args.half))
    zi = np.flatnonzero((zc >= zlo) & (zc <= zhi))
    sl = np.ix_(hi, zi)
    d2c, f2c = d2[sl], f2[sl]
    ext = [hc[hi[0]] - vs / 2, hc[hi[-1]] + vs / 2, zc[zi[0]] - vs / 2, zc[zi[-1]] + vs / 2]

    def mask2(ijk):
        m = np.zeros(d2.shape, bool)
        s = ijk[ijk[:, a] == n]
        m[s[:, h], s[:, 2]] = True
        return m[sl]

    m_rem, m_kept, m_amb = mask2(cls["removed"]), mask2(cls["nontarget_kept"]), mask2(cls["ambiguous"])
    seed_main, seed_free = d2c == 0.0, f2c == 0.0     # distance-transform sites carry exactly 0

    # ---- layout: the drawn slice rectangle on the third-person frame of this request ----
    stem = f"{args.stem}_t{args.task}_e{args.episode}"
    oi = int(np.load(os.path.join(run, "episodes", f"{stem}_calls.npz"))["call_obs_index"][args.request])
    g = np.load(os.path.join(run, "episodes", f"{stem}_geom.npz"), allow_pickle=True)
    img = np.load(os.path.join(run, "episodes", f"{stem}.npz"))["obs_agentview_image"][oi][::-1]   # OpenCV rows
    K, T = np.asarray(g["K/head"][oi], np.float64), np.asarray(g["T_base_cam/head"][oi], np.float64)
    corners = np.zeros((4, 3))
    corners[:, a] = pos_n
    corners[:, h] = [ext[0], ext[1], ext[1], ext[0]]
    corners[:, 2] = [ext[2], ext[2], ext[3], ext[3]]
    uv = project(corners, K, T)
    uv_c = project(centre[None, :], K, T)[0]

    # ---- figure ----
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "font.family": "DejaVu Sans", "axes.unicode_minus": True})
    aspect = (ext[3] - ext[2]) / (ext[1] - ext[0])
    W, wf, wa = 7.1, 1.39, 1.25                           # figure width, field panel width, layout panel width (in)
    hf = wf * aspect
    top, leg = 0.27, 0.42                                 # title band, legend band (in)
    H = top + max(hf + 0.34, wa + 0.56) + leg
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    y0 = (H - top - hf) / H
    def axes_in(x, w, h=hf, y=None):
        return fig.add_axes([x / W, (y0 if y is None else y), w / W, h / H])
    x_d = 0.14 + wa + 0.50
    x_f = x_d + wf + 0.10
    x_cb = x_f + wf + 0.07
    x_c = x_cb + 0.08 + 0.72
    ax_l = axes_in(0.14, wa, wa, (H - top - wa) / H)
    ax_d, ax_f, ax_cb, ax_c = axes_in(x_d, wf), axes_in(x_f, wf), axes_in(x_cb, 0.08), axes_in(x_c, wf)

    ax_l.imshow(img)
    ax_l.add_patch(plt.Polygon(uv, closed=True, fc=C_REMOVED, ec=C_REMOVED, alpha=0.14, lw=0))
    ax_l.add_patch(plt.Polygon(uv, closed=True, fill=False, ec="#ffffff", lw=1.6))
    ax_l.add_patch(plt.Polygon(uv, closed=True, fill=False, ec=C_REMOVED, lw=0.9))
    ax_l.plot(*uv_c, marker="+", ms=5, mew=0.9, c="#ffffff")
    ax_l.set_xlim(0, img.shape[1]); ax_l.set_ylim(img.shape[0], 0)
    ax_l.set_xticks([]); ax_l.set_yticks([])
    look = "+y" if a == 1 else "−x"
    ax_l.set_title("(a) slice location")
    ax_l.set_xlabel(f"third-person view; vertical\nplane {args.axis} = {pos_n:.3f} m (robot\nbase frame), seen along {look};\n+ = exclusion ball centre",
                    fontsize=6.3, color=INK_2)

    lo_mm, hi_mm = -20.0, 60.0
    norm = TwoSlopeNorm(vmin=lo_mm, vcenter=0.0, vmax=hi_mm)
    hh, zz = np.meshgrid(hc[hi], zc[zi], indexing="ij")
    th = np.linspace(0, 2 * np.pi, 400)
    r_s = np.sqrt(max(radius ** 2 - (pos_n - centre[a]) ** 2, 0.0))      # ball ∩ slice plane
    for ax, fld, title in ((ax_d, d2c, r"(b) $d_t$ (all surfaces)"),
                           (ax_f, f2c, r"(c) $d_t^{\setminus\mathcal{X}}$ (target seeds removed)")):
        im = ax.imshow(1e3 * fld.T, origin="lower", extent=ext, cmap="RdBu", norm=norm, interpolation="nearest")
        ax.contour(hh, zz, 1e3 * fld, levels=[10, 20, 30, 40, 50], colors=INK_2, linewidths=0.3, alpha=0.55)
        # 0 level: the boundary of {d <= 0} (the sites are exactly 0, so a plain level-0 contour is degenerate there)
        ax.contour(hh, zz, (fld <= 0).astype(float), levels=[0.5], colors=INK, linewidths=0.9)
        ax.set_title(title)
    for ax in (ax_d, ax_f, ax_c):
        bx, bz = centre[h] + r_s * np.cos(th), centre[2] + r_s * np.sin(th)
        keep = bz >= z_min
        ax.plot(np.where(keep, bx, np.nan), np.where(keep, bz, np.nan), ls=(0, (3, 2)), lw=0.7, c=INK_2)
        ax.plot([centre[h] - np.sqrt(max(r_s ** 2 - (z_min - centre[2]) ** 2, 0)),
                 centre[h] + np.sqrt(max(r_s ** 2 - (z_min - centre[2]) ** 2, 0))], [z_min, z_min],
                ls=(0, (3, 2)), lw=0.7, c=INK_2)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
        ax.set_xlabel(f"{'x' if h == 0 else 'y'} (m)")
        ax.tick_params(length=2, width=0.5)
        for s in ax.spines.values():
            s.set_linewidth(0.5)
    ax_d.set_ylabel("z (m)")
    ax_f.set_yticklabels([])
    cb = fig.colorbar(im, cax=ax_cb, ticks=[-20, -10, 0, 20, 40, 60])
    cb.set_label("signed distance (mm)", fontsize=6.5)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(length=2, width=0.5)

    ax_c.set_facecolor("#ffffff")
    ms = 72.0 * wf * vs / (ext[1] - ext[0]) * 0.80        # marker edge ~ 0.8 voxel, in points
    def pts(m):
        i, j = np.nonzero(m)
        return hc[hi][i], zc[zi][j]
    other = seed_free & ~m_kept & ~m_amb
    ax_c.plot(*pts(other), ls="", marker="s", ms=ms, mfc=SEED_GREY, mec="none")
    ax_c.plot(*pts(m_rem), ls="", marker="s", ms=ms, mfc=C_REMOVED, mec="none")
    ax_c.plot(*pts(m_kept), ls="", marker="D", ms=ms * 0.85, mfc=C_KEPT, mec="none")
    ax_c.plot(*pts(m_amb), ls="", marker="^", ms=ms, mfc=C_AMBIG, mec="none")
    near = tp[np.abs(tp[:, a] - pos_n) <= vs] if len(tp) else tp
    if len(near):
        ax_c.plot(near[:, h], near[:, 2], ls="", marker="o", ms=1.3, mfc=INK, mec="none")
    near_nt = nt[np.abs(nt[:, a] - pos_n) <= vs] if len(nt) else nt
    if len(near_nt):
        ax_c.plot(near_nt[:, h], near_nt[:, 2], ls="", marker="o", ms=2.0, mfc="none", mec=INK, mew=0.4)
    ax_c.set_title("(d) seed voxels, this slice")
    for lab in args.label:
        t, lh, lz = lab.rsplit(",", 2)
        ax_c.text(float(lh), float(lz), t, fontsize=6.3, color=INK, ha="center", va="center",
                  bbox=dict(fc="#ffffff", ec="none", alpha=0.8, pad=0.8))
    handles = [
        Line2D([], [], ls="", marker="s", ms=4.5, mfc=C_REMOVED, mec="none", label=r"removed seed ($\mathcal{X}$)"),
        Line2D([], [], ls="", marker="D", ms=4.0, mfc=C_KEPT, mec="none", label="kept: non-target sample nearer"),
        Line2D([], [], ls="", marker="^", ms=4.5, mfc=C_AMBIG, mec="none", label="kept: ambiguous (tie)"),
        Line2D([], [], ls="", marker="s", ms=4.5, mfc=SEED_GREY, mec="none", label="remaining seeds, not classified"),
        Line2D([], [], ls="", marker="o", ms=2.4, mfc=INK, mec="none", label=r"target samples ($\pm$1 voxel of plane)"),
        Line2D([], [], ls="", marker="o", ms=3.0, mfc="none", mec=INK, mew=0.5, label=r"non-target samples ($\pm$1 voxel)"),
        Line2D([], [], ls=(0, (3, 2)), lw=0.7, c=INK_2, label="exclusion ball and its floor"),
        Line2D([], [], ls="-", lw=0.9, c=INK, label=r"0 level; thin lines: every 10 mm"),
    ]
    if not len(near_nt):
        handles.pop(5)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.02 / H),
               handletextpad=0.5, columnspacing=1.4, labelspacing=0.45)

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, args.tag)
    fig.savefig(out + ".png", dpi=300, facecolor=SURFACE, metadata={"Software": None})
    fig.savefig(out + ".pdf", facecolor=SURFACE,
                metadata={"Creator": None, "Producer": None, "CreationDate": None, "Title": "A3 ownership slice"})
    plt.close(fig)

    # ---- numbers: what the figure shows, and the same checks over the whole 3-D record ----
    at = lambda A, ijk: A[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    mm = lambda v: None if v is None else round(float(v) * 1e3, 3)
    def stat(A, ijk):
        if not len(ijk):
            return None
        v = at(A, ijk)
        return {"n": int(len(v)), "min_mm": mm(v.min()), "median_mm": mm(np.median(v)), "max_mm": mm(v.max()),
                "n_zero": int((v == 0).sum()), "n_negative": int((v < 0).sum())}
    in_ball = (np.linalg.norm(np.stack(np.meshgrid(np.arange(D.shape[0]) * vs + origin[0],
                                                   np.arange(D.shape[1]) * vs + origin[1],
                                                   np.arange(D.shape[2]) * vs + origin[2], indexing="ij"), -1)
                              - centre, axis=-1) <= radius)
    ex = summary.get("target_exclusion", {})
    rec = {
        "source": {"batch": args.batch_label, "suite": args.suite_label, "task_id": args.task, "init_id": args.episode,
                   "request": args.request, "seed": ep.get("seed"), "instruction": ep.get("task_description"),
                   "grasp_state": (summary.get("grasp") or {}).get("state"),
                   "episode_task_success": ep.get("official_success")},
        "grid": {"voxel_m": vs, "shape": list(D.shape), "first_voxel_centre_m": origin.tolist(),
                 "arrays": "fine tier of the main field (d_t) and fine target-removed tier, float16 as recorded"},
        "slice": {"normal_axis": args.axis, "index": n, "position_m": float(pos_n), "horizontal_axis": "xyz"[h],
                  "viewed_along": look, "extent_m": [float(v) for v in ext], "colour_scale_mm": [lo_mm, hi_mm]},
        "ball": {"centre_m": centre.tolist(), "radius_mm": ball["radius_mm"], "z_min_m": z_min,
                 "pad_mm": ball.get("pad_mm"), "support_plane_z_m": ball.get("support_plane_z_m"),
                 "centre_method": ball.get("centre_method")},
        "ownership_record": {k: ex.get(k) for k in ("exclusion_method", "n_seeds_in_ball", "n_removed", "n_target_owned",
                                                     "n_kept_nontarget", "n_ambiguous", "n_unowned_removed",
                                                     "n_unowned_kept", "owned")},
        "nontarget_evidence_record": (ex.get("nontarget") or {}),
        "nontarget_samples_rebuilt": {"count_matches_record": bool(nt_ok), "n": int(len(nt))},
        "in_slice_counts": {"removed": int(m_rem.sum()), "kept_nontarget": int(m_kept.sum()),
                            "ambiguous": int(m_amb.sum()), "seeds_d_t": int(seed_main.sum()),
                            "seeds_d_free": int(seed_free.sum())},
        "check_slice": {
            "removed_d_t_mm": [mm(d2c[m_rem].min()), mm(d2c[m_rem].max())] if m_rem.any() else None,
            "removed_d_free_min_median_max_mm": ([mm(f2c[m_rem].min()), mm(np.median(f2c[m_rem])), mm(f2c[m_rem].max())]
                                                 if m_rem.any() else None),
            "removed_n_d_free_positive": int((f2c[m_rem] > 0).sum()), "removed_n_d_free_negative": int((f2c[m_rem] < 0).sum()),
            "kept_and_ambiguous_n_d_free_zero": int((f2c[m_kept | m_amb] == 0).sum()),
            "kept_and_ambiguous_n": int((m_kept | m_amb).sum()),
            "n_cells_d_t_le_0": int((d2c <= 0).sum()), "n_cells_d_free_le_0": int((f2c <= 0).sum()),
        },
        "check_3d": {
            "removed_voxels_d_t": stat(D, cls["removed"]), "removed_voxels_d_free": stat(F, cls["removed"]),
            "kept_nontarget_d_free": stat(F, cls["nontarget_kept"]), "ambiguous_d_free": stat(F, cls["ambiguous"]),
            "n_voxels_d_free_gt_d_t_by_1mm": int((F - D > 1e-3).sum()),
            "n_voxels_d_free_lt_d_t_by_1mm": int((F - D < -1e-3).sum()),
            "max_gain_mm": mm((F - D).max()), "min_gain_mm": mm((F - D).min()),
            "seeds_outside_ball_changed": int(((D == 0) != (F == 0))[~in_ball].sum()),
            "n_seeds_d_t": int((D == 0).sum()), "n_seeds_d_free": int((F == 0).sum()),
        },
    }
    with open(os.path.join(args.out_dir, f"slice_{args.tag}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    np.savez_compressed(
        os.path.join(args.out_dir, f"slice_{args.tag}.npz"),
        d_t_m=d2c, d_free_m=f2c, horizontal_m=hc[hi], z_m=zc[zi], horizontal_axis="xyz"[h], normal_axis=args.axis,
        slice_position_m=pos_n, slice_index=n, removed=m_rem, kept_nontarget=m_kept, ambiguous=m_amb,
        seed_d_t=seed_main, seed_d_free=seed_free, ball_centre_m=centre, ball_radius_m=radius, ball_z_min_m=z_min,
        target_points_near_plane_m=near, nontarget_points_near_plane_m=near_nt, layout_rgb=img, layout_slice_corners_uv=uv, layout_ball_centre_uv=uv_c,
        camera_K=K, camera_T_base_cam=T, voxel_m=vs)
    print(json.dumps({k: rec[k] for k in ("slice", "in_slice_counts", "check_slice", "check_3d")}, indent=1))
    print("chunk index (for the report, not written to outputs):", ci)


if __name__ == "__main__":
    main()
