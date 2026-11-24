#!/usr/bin/env python
"""Supplementary item A1 -- collision sphere model: tables (CSV) and figures.

CPU only. Run from the repository root:

    source scripts/setup/env.sh
    CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv-ag3s/bin/python supplyment/tools/a1_spheres.py \
        --panda-run <evaluation run dir> --episode safelibero_spatial_t0_e13 --open-chunk 78 --held-chunk 92 \
        [--stats-runs <run dir> ...] [--rby1-real-run <real-robot run dir>] \
        --out supplyment/supp_handoff/items/A1

What it reads
* the Panda constraint model exactly as the evaluated server builds it (`AG3S.adapters.panda.model.build_panda_models`,
  links "arms", palm shell on) -> link-frame spheres; checked against the per-request record (`sphere_radii`,
  `sphere_link_names`, FK of `sphere_centres`);
* the RB-Y1 constraint model as `serve_safe` builds it for `--links gripper --finger-cover both --palm-shell on`
  (`grounding_report.build_constraint_robot_model`), plus the real-robot trim rule (`--constraint-sphere-trim`),
  checked against a real-robot request record when `--rby1-real-run` is given;
* per-request records `server_constraints/run_0000/chunk_*.npz` (robot spheres, held-object spheres) and the episode
  geometry (`episodes/*_geom.npz`: K, T_base_cam) of the same run.

Nothing here writes outside `--out`. No run folder name, host name or absolute path goes into any output file.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import logging
import os
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# project palette (AG3S/ag3s/experiments/common/figstyle.py CATEGORICAL, slot order)
C_ARM, C_PALM, C_FINGER, C_TRIM, C_HELD = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"
C_PALM_AXIS = "#a8431a"      # darker shade of the palm slot: palm spheres that are not shell spheres
C_CONTEXT = "#c9c8c3"
INK = "#0b0b0b"

PANDA_SOURCE = {"collision": "cuRobo franka.yml collision_spheres", "palm_shell": "palm shell (fitted to hand mesh)"}
RBY1_SOURCE = {"collision": "palm axis chain (gap-filling capsules x 0.05)", "palm_shell": "palm shell (fitted to hand mesh)",
               "finger_body": "finger body spheres (fitted to finger mesh)"}


# ----------------------------------------------------------------------------------------------- helpers
def stats_rows(robot, config, names, roles, radii, group_of, source_of):
    """One row per (link, source) in model order, plus a per-link total when a link has more than one source."""
    by = collections.OrderedDict()
    for i, (n, ro) in enumerate(zip(names, roles)):
        by.setdefault((n, ro), []).append(i)
    rows = []
    links = list(collections.OrderedDict.fromkeys(names))
    for link in links:
        keys = [k for k in by if k[0] == link]
        for k in keys:
            r = np.asarray(radii)[by[k]] * 1e3
            rows.append([robot, config, link, group_of(link), source_of[k[1]], len(r),
                         f"{r.min():.2f}", f"{np.median(r):.2f}", f"{r.max():.2f}"])
        if len(keys) > 1:
            idx = [i for k in keys for i in by[k]]
            r = np.asarray(radii)[idx] * 1e3
            rows.append([robot, config, link, group_of(link), "all sources (link total)", len(r),
                         f"{r.min():.2f}", f"{np.median(r):.2f}", f"{r.max():.2f}"])
    return rows


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def view_matrix(azim_deg, elev_deg):
    """Rows = (right, up, toward viewer) for an orthographic view from azimuth/elevation (z up)."""
    a, e = np.deg2rad(azim_deg), np.deg2rad(elev_deg)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross([0.0, 0.0, 1.0], d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    return np.stack([right, up, d])


def frame_matrix(right, up):
    right = np.asarray(right, float) / np.linalg.norm(right)
    up = np.asarray(up, float) - right * float(np.dot(up, right))
    up /= np.linalg.norm(up)
    return np.stack([right, up, np.cross(right, up)])


def draw_spheres(ax, centres, radii, colours, V, *, alpha=0.92, lw=0.25, edge=INK, hatch=None, fill=True, scale=1.0):
    """Orthographic sphere render: circles of the true radius, painted far to near."""
    from matplotlib.patches import Circle

    Q = np.asarray(centres, float) @ V.T * scale
    for i in np.argsort(Q[:, 2], kind="stable"):
        ax.add_patch(Circle((Q[i, 0], Q[i, 1]), float(radii[i]) * scale,
                            facecolor=colours[i] if fill else "none", edgecolor=edge, linewidth=lw,
                            alpha=alpha, hatch=hatch))
    return Q


def fit_axes(ax, Q, radii, pad=0.02):
    r = np.asarray(radii, float)
    ax.set_xlim(float((Q[:, 0] - r).min()) - pad, float((Q[:, 0] + r).max()) + pad)
    ax.set_ylim(float((Q[:, 1] - r).min()) - pad, float((Q[:, 1] + r).max()) + pad)
    ax.set_aspect("equal")


def scale_bar(ax, length, label, *, loc=(0.06, 0.05)):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x, y = x0 + loc[0] * (x1 - x0), y0 + loc[1] * (y1 - y0)
    ax.plot([x, x + length], [y, y], color=INK, lw=1.6, solid_capstyle="butt")
    ax.text(x + length / 2, y + 0.012 * (y1 - y0), label, ha="center", va="bottom", fontsize=7, color=INK)


TITLES = True     # --no-titles: figures without panel titles (captions carry them, 2026-11-23)


def _set_title_opt(ax, *a, **k):
    if TITLES:
        ax.set_title(*a, **k)


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, out, stem):
    fig.savefig(out / f"{stem}.png", dpi=300, metadata={"Software": None})
    fig.savefig(out / f"{stem}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})


def legend(fig, items, **kw):
    """Figure-level legend strip (kept out of the drawing area)."""
    from matplotlib.lines import Line2D

    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=7, markerfacecolor=c,
                      markeredgecolor=INK, markeredgewidth=0.5, label=lab) for lab, c in items]
    kw = {"loc": "lower center", "ncol": len(items), "bbox_to_anchor": (0.5, 0.0), **kw}
    fig.legend(handles=handles, fontsize=7.5, frameon=False, handletextpad=0.2, columnspacing=1.4, **kw)


def load_summary(path):
    z = np.load(path, allow_pickle=True)
    return z, json.loads(str(z["summary_json"]))


def open_finger_joints(model):
    """{finger joint: value at the open limit} from the model's own gripper pairs."""
    return {j: float(pair["open"][j]) for pair in model.gripper_joint_pairs() for j in pair["joints"]}


def palm_frame(model, palm):
    """(u, half, tip, fingers) of the open-finger channel in the palm frame (the palm-shell rule's own definition)."""
    from AG3S.ag3s.experiments.sources.gripper_cover import _palm_channel

    return _palm_channel(model, palm)


def hand_local(model, q, palm, fingers):
    """Spheres of palm + fingers in the palm frame at `q` (finger joints at the model's current parameters)."""
    C, R = model.sphere_centers_numeric(q)
    T = np.linalg.inv(np.asarray(model.link_pose(q, palm), float))
    names, roles = list(model.sphere_link_names), list(model.sphere_roles)
    idx = [i for i, n in enumerate(names) if n == palm or n in fingers]
    P = C[idx] @ T[:3, :3].T + T[:3, 3]
    return idx, P, R[idx], [names[i] for i in idx], [roles[i] for i in idx]


def keep_out_entry(P, R, u, half, tip, z_bot):
    """Support-plane depth (m) by which each sphere enters {|u.p| <= half, tip.p >= z_bot} (> 0 = enters); the same
    measure as `gripper_cover.palm_shell_spheres` (`keep_out_max_entry_mm`)."""
    A = np.stack([u, -u, -tip])
    b = np.array([-half, -half, z_bot])
    return R - np.max(P @ A.T + b, axis=1)


# ----------------------------------------------------------------------------------------------- Panda
def panda_part(args, out, report):
    import matplotlib.pyplot as plt
    from AG3S.adapters.panda import model as pm

    models = pm.build_panda_models("arms", palm_shell={"hands": "both", "overflow": 0.005, "face_cos": 0.5})
    model = models.constraint
    names, roles = list(model.sphere_link_names), list(model.sphere_roles)
    local = list(model._local_spheres)
    radii = np.asarray([r for _, _, r in local])

    def group(link):
        return ("contact: palm" if link in pm.PANDA_PALM_LINKS else
                "contact: finger" if link in pm.PANDA_FINGER_LINKS else "arm")

    # --- check against the evaluated run's request record (fingers open) -------------------------
    run = pathlib.Path(args.panda_run)
    zo, so = load_summary(run / "server_constraints" / "run_0000" / f"chunk_{args.open_chunk:05d}.npz")
    rec_names = list(so["sphere_link_names"])
    assert rec_names == names, "recorded link order differs from the rebuilt model"
    assert np.allclose(zo["sphere_radii"], radii, atol=1e-6), "recorded radii differ from the rebuilt model"
    task, init = [int(x[1:]) for x in args.episode.split("_")[-2:]]
    seed = int(so["policy_seed"]["episode"])
    assert (seed // 1000) % 100 == task and seed % 1000 == init, (seed, task, init)
    seq_open = int(zo["t_step"])
    geom = np.load(run / "episodes" / f"{args.episode}_geom.npz", allow_pickle=True)
    calls = [json.loads(line) for line in open(run / "episodes" / f"{args.episode}_calls.jsonl")]
    obs_open = int(calls[seq_open]["obs_index"])
    fj = so["finger_joints"]["joints"]
    model.set_joint_parameters({k: float(v) for k, v in fj.items()})
    # the record's centres are the model at the first row of the request's reference joint chunk
    fk, _ = model.sphere_centers_numeric(np.asarray(zo["reference_chunk"][0][:7], float))
    fk_err = float(np.abs(fk - zo["sphere_centres"]).max())
    fk_obs, _ = model.sphere_centers_numeric(np.asarray(geom["robot_state/head"][obs_open][:7], float))
    report["panda"] = {
        "n_spheres": int(model.n_spheres), "fk_vs_record_max_abs_mm": fk_err * 1e3,
        "record_vs_observed_state_max_abs_mm": float(np.abs(fk_obs - zo["sphere_centres"]).max() * 1e3), "open_request_seq": seq_open,
        "open_request_obs_index": obs_open, "finger_joints_open_request": fj,
        "gripper_max_opening_mm": so["gripper_max_opening"]["value_mm"],
        "per_link": {n: int(c) for n, c in collections.Counter(names).items()},
    }

    # --- tables ----------------------------------------------------------------------------------
    hdr = ["robot", "config", "link", "group", "source", "n_spheres", "radius_min_mm", "radius_median_mm", "radius_max_mm"]
    write_csv(out / "spheres_panda.csv", hdr,
              stats_rows("Panda", "LIBERO / SafeLIBERO evaluation", names, roles, radii, group, PANDA_SOURCE))
    write_csv(out / "spheres_panda_all.csv",
              ["index", "link", "group", "source", "x_m", "y_m", "z_m", "radius_m"],
              [[i, n, group(n), PANDA_SOURCE[ro], *(f"{v:.6f}" for v in c), f"{r:.6f}"]
               for i, ((n, c, r), ro) in enumerate(zip(local, roles))])

    # --- grasp channel numbers (palm frame, fingers at the open limit) ---------------------------
    lim = open_finger_joints(model)
    model.set_joint_parameters(lim)
    u, half, tip, fingers = palm_frame(model, "panda_hand")
    shell_doc = json.load(open(REPO / "AG3S/adapters/panda/panda_palm_shell.json"))["report"]["panda_hand"]
    z_bot = float(shell_doc["bottom_mm"]) * 1e-3
    idx, P, R, hn, hr = hand_local(model, np.zeros(model.nq), "panda_hand", fingers)
    entry = keep_out_entry(P, R, u, half, tip, z_bot)
    is_shell = np.array([r == "palm_shell" for r in hr])
    is_palm_axis = np.array([n == "panda_hand" and r != "palm_shell" for n, r in zip(hn, hr)])
    is_finger = np.array([n in fingers for n in hn])
    report["panda"]["channel"] = {
        "open_finger_joints_m": lim, "closing_axis_palm_frame": u.round(6).tolist(), "tip_axis_palm_frame": tip.round(6).tolist(),
        "half_width_mm": half * 1e3, "inner_gap_mm": 2 * half * 1e3, "palm_bottom_face_mm": z_bot * 1e3,
        "shell_max_entry_mm": float(entry[is_shell].max() * 1e3),
        "palm_axis_max_entry_mm": float(entry[is_palm_axis].max() * 1e3),
        "palm_axis_n_entering": int((entry[is_palm_axis] > 1e-9).sum()),
        "finger_max_entry_mm": float(entry[is_finger].max() * 1e3),
        "finger_inner_face_abs_u_mm": float(np.min(np.abs(P[is_finger] @ u) - R[is_finger]) * 1e3),
        "shell_report": {k: shell_doc[k] for k in ("n_targets", "n_targets_excluded_by_mask", "n_grasp_face", "n_hidden",
                                                    "channel_half_width_mm", "face_cos", "keep_out_max_entry_mm",
                                                    "overflow_mm", "overflow_sampled_mm", "n_uncovered", "max_gap_mm")},
    }

    # --- figure (a) ------------------------------------------------------------------------------
    col = np.array([C_ARM if group(n) == "arm" else C_FINGER if group(n) == "contact: finger" else
                    (C_PALM if ro == "palm_shell" else C_PALM_AXIS) for n, ro in zip(names, roles)])
    Cw = np.asarray(zo["sphere_centres"], float)
    fig = plt.figure(figsize=(7.2, 4.1))
    ax = fig.add_axes([0.01, 0.09, 0.47, 0.83])
    V = view_matrix(-62, 14)
    Q = draw_spheres(ax, Cw, radii, col, V)
    fit_axes(ax, Q, radii)
    clean(ax)
    scale_bar(ax, 0.10, "100 mm")
    _set_title_opt(ax, f"(a) Panda: {len(radii)} spheres on {len(set(names))} links", fontsize=8.5, loc="left")
    legend(fig, [("arm links 1-7 (37 spheres)", C_ARM), ("palm: 18 axis spheres", C_PALM_AXIS),
                 ("palm: 111 shell spheres", C_PALM), ("fingers: 2 spheres each", C_FINGER)])

    ax2 = fig.add_axes([0.50, 0.09, 0.49, 0.83])
    F = frame_matrix(u, tip)                              # horizontal = closing axis, vertical = toward fingertips
    hcol = np.array([C_FINGER if f else (C_PALM if s else C_PALM_AXIS) for f, s in zip(is_finger, is_shell)])
    Qh = draw_spheres(ax2, P, R, hcol, F, scale=1e3, alpha=0.85)
    top = float((Qh[:, 1] + R * 1e3).max())
    from matplotlib.patches import Rectangle
    ax2.add_patch(Rectangle((-half * 1e3, z_bot * 1e3), 2 * half * 1e3, top - z_bot * 1e3 + 6, facecolor="none",
                            edgecolor=C_HELD, linewidth=1.0, linestyle="--", zorder=5))
    ax2.annotate("", xy=(-half * 1e3, top + 1), xytext=(half * 1e3, top + 1),
                 arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8), zorder=6)
    ax2.text(0, top + 7.5, f"{2 * half * 1e3:.0f} mm", ha="center", va="bottom", fontsize=7.5, zorder=6)
    ax2.text(0, z_bot * 1e3 + 0.5 * (top - z_bot * 1e3), "grasp space:\nno palm-shell sphere", ha="center", va="center",
             fontsize=7.5, color=C_HELD, zorder=6)
    fit_axes(ax2, Qh, R * 1e3, pad=12)
    clean(ax2)
    scale_bar(ax2, 20, "20 mm", loc=(0.04, 0.03))
    _set_title_opt(ax2, "(b) Hand in the palm frame, fingers at the open limit", fontsize=8.5, loc="left")
    save(fig, out, "fig_a1_panda_spheres")
    plt.close(fig)
    write_csv(out / "fig_a1_panda_spheres_data.csv",
              ["panel", "index", "link", "group", "source", "x_m", "y_m", "z_m", "radius_m", "frame"],
              [["a", i, n, group(n), PANDA_SOURCE[ro], *(f"{v:.6f}" for v in c), f"{r:.6f}", "robot base"]
               for i, (n, ro, c, r) in enumerate(zip(names, roles, Cw, radii))]
              + [["b", idx[k], hn[k], group(hn[k]), PANDA_SOURCE[hr[k]], *(f"{v:.6f}" for v in P[k]), f"{R[k]:.6f}",
                  "panda_hand, finger joints 0.04 m"] for k in range(len(idx))])
    return model, group, col


def geom_state(run, episode, obs):
    g = np.load(pathlib.Path(run) / "episodes" / f"{episode}_geom.npz", allow_pickle=True)
    return g["robot_state/head"][obs][:7]


def held_part(args, out, report, model, group, col):
    import matplotlib.pyplot as plt

    run = pathlib.Path(args.panda_run)
    z, s = load_summary(run / "server_constraints" / "run_0000" / f"chunk_{args.held_chunk:05d}.npz")
    seq = int(z["t_step"])
    calls = [json.loads(line) for line in open(run / "episodes" / f"{args.episode}_calls.jsonl")]
    assert calls[seq]["grasp"]["state"] == "held" and s["grasp"]["state"] == "held"
    obs = int(calls[seq]["obs_index"])
    names = list(s["sphere_link_names"])
    Cw, radii = np.asarray(z["sphere_centres"], float), np.asarray(z["sphere_radii"], float)
    held = np.asarray(z["attached_query_spheres"], float)            # base frame at the request state
    held_local = np.asarray(z["held_local_spheres"], float)          # parent (palm) frame
    parent = str(z["attached_parent_link"])
    model.set_joint_parameters({k: float(v) for k, v in s["finger_joints"]["joints"].items()})
    fk_ref = model.sphere_centers_numeric(np.asarray(z["reference_chunk"][0][:7], float))[0]
    fk_obs = model.sphere_centers_numeric(np.asarray(geom_state(run, args.episode, obs), float))[0]
    att = s["grasp"]["attached"]
    pm_rec = ((att.get("held") or {}).get("body_cover") or {}).get("point_model")
    report["held_example"] = {
        "request_seq": seq, "obs_index": obs, "parent_link": parent,
        "fk_vs_record_max_abs_mm": float(np.abs(fk_ref - Cw).max() * 1e3),
        "record_vs_observed_state_max_abs_mm": float(np.abs(fk_obs - Cw).max() * 1e3),
        "finger_joints": s["finger_joints"]["joints"], "n_spheres": int(len(held)),
        "radius_mm": sorted({round(float(r) * 1e3, 3) for r in held[:, 3]}), "point_model_record": pm_rec,
        "n_target_points": att.get("n_points"), "manipulated_last_seen_frame": (s.get("manipulated") or {}).get("last_seen_frame"),
        "body_cover_spheres_recorded": int(len(z["held_capture_spheres"])),
        "body_cover_radius_mm": [round(float(r) * 1e3, 2) for r in np.asarray(z["held_capture_spheres"])[:, 3]],
    }
    write_csv(out / "held_spheres_panda_example.csv",
              ["index", "parent_link", "x_parent_m", "y_parent_m", "z_parent_m", "x_base_m", "y_base_m", "z_base_m", "radius_m"],
              [[i, parent, *(f"{v:.6f}" for v in held_local[i, :3]), *(f"{v:.6f}" for v in held[i, :3]), f"{held[i, 3]:.6f}"]
               for i in range(len(held))])

    geom = np.load(run / "episodes" / f"{args.episode}_geom.npz", allow_pickle=True)
    ep = np.load(run / "episodes" / f"{args.episode}.npz", allow_pickle=True)
    K = np.asarray(geom["K/head"][obs], float)
    T_cam_base = np.linalg.inv(np.asarray(geom["T_base_cam/head"][obs], float))
    img = np.asarray(ep["obs_agentview_image"][obs])
    if args.image_flip == "ud":
        img = img[::-1]
    elif args.image_flip == "udlr":
        img = img[::-1, ::-1]

    def project(P, r):
        pc = P @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
        uv = pc @ K.T
        return uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2], K[0, 0] * r / pc[:, 2], pc[:, 2]

    fig = plt.figure(figsize=(7.2, 3.9))
    ax = fig.add_axes([0.01, 0.09, 0.47, 0.83])
    V = view_matrix(args.held_azim, args.held_elev)
    allC = np.vstack([Cw, held[:, :3]])
    allR = np.concatenate([radii, held[:, 3]])
    allcol = np.concatenate([col, np.full(len(held), C_HELD)])
    Q = draw_spheres(ax, allC, allR, allcol, V, alpha=0.9)
    fit_axes(ax, Q, allR)
    clean(ax)
    scale_bar(ax, 0.10, "100 mm")
    _set_title_opt(ax, f"(a) Robot spheres + {len(held)} held-object spheres (r = {held[0, 3] * 1e3:.1f} mm)", fontsize=8.5, loc="left")
    legend(fig, [("arm links", C_ARM), ("palm: axis spheres", C_PALM_AXIS), ("palm: shell spheres", C_PALM), ("fingers", C_FINGER),
                 ("held object (attached to the palm link)", C_HELD)])

    ax2 = fig.add_axes([0.50, 0.09, 0.49, 0.83])
    ax2.imshow(img, interpolation="nearest")
    from matplotlib.patches import Circle
    rows = []
    # panel (b): the same link-frame spheres placed at the joint state the image shows (`robot_state/head`), because
    # the record's centres are for the first row of the reference chunk (a few mm ahead while the arm moves)
    T_par = np.asarray(model.link_pose(np.asarray(geom_state(run, args.episode, obs), float), parent), float)
    held_obs = held_local[:, :3] @ T_par[:3, :3].T + T_par[:3, 3]
    for P, r, cc, kind in ((fk_obs, radii, col, "robot"), (held_obs, held[:, 3], np.full(len(held), C_HELD), "held object")):
        uu, vv, rp, depth = project(P, r)
        for i in np.argsort(-depth):
            ax2.add_patch(Circle((uu[i], vv[i]), rp[i], facecolor="none", edgecolor=cc[i], linewidth=0.55, alpha=0.95))
            rows.append([kind, i, names[i] if kind == "robot" else f"held:{parent}", f"{uu[i]:.2f}", f"{vv[i]:.2f}",
                         f"{rp[i]:.2f}", f"{depth[i]:.4f}"])
    x0, x1, y0, y1 = args.image_crop
    ax2.set_xlim(x0 - 0.5, x1 - 0.5)
    ax2.set_ylim(y1 - 0.5, y0 - 0.5)
    clean(ax2)
    _set_title_opt(ax2, "(b) Same request, projected into the third-person image", fontsize=8.5, loc="left")
    save(fig, out, "fig_a1_held_object")
    plt.close(fig)
    write_csv(out / "fig_a1_held_object_data.csv",
              ["panel", "kind", "index", "link", "x_base_m", "y_base_m", "z_base_m", "radius_m", "u_px", "v_px", "radius_px", "depth_m"],
              [["a", "robot", i, names[i], *(f"{v:.6f}" for v in Cw[i]), f"{radii[i]:.6f}", "", "", "", ""] for i in range(len(Cw))]
              + [["a", "held object", i, f"held:{parent}", *(f"{v:.6f}" for v in held[i, :3]), f"{held[i, 3]:.6f}", "", "", "", ""]
                 for i in range(len(held))]
              + [["b", k, i, link, "", "", "", "", u_, v_, r_, d_] for k, i, link, u_, v_, r_, d_ in rows])


def held_stats(args, out, report):
    """One row per attach event in the given runs: number and radius of the held-object query spheres."""
    rows, counts = [], []
    for run in args.stats_runs or [args.panda_run]:
        man = json.load(open(pathlib.Path(run) / "run_manifest.json"))
        rid = str(man.get("run_id", ""))
        level = "II" if "-LII-" in rid else "I" if "-LI-" in rid else "?"
        suite = next((sname for sname in ("spatial", "object", "goal", "long") if f"-sl-{sname}-" in rid), "?")
        prev = None
        for f in sorted(glob.glob(str(pathlib.Path(run) / "server_constraints" / "run_0000" / "chunk_*.npz"))):
            z = np.load(f, allow_pickle=True)
            if "held_local_spheres" not in z.files:
                prev = None
                continue
            hl = np.asarray(z["held_local_spheres"], float)
            seed = int(json.loads(str(z["summary_json"]))["policy_seed"]["episode"])
            key = (seed, len(hl))          # one row per contiguous held segment with the same sphere count
            if key == prev:
                continue
            prev = key
            rad = sorted({round(float(r) * 1e3, 3) for r in hl[:, 3]})
            rows.append([f"safelibero_{suite}", level, (seed // 1000) % 100, seed % 1000, int(z["t_step"]),
                         str(z["attached_parent_link"]), len(hl), ";".join(f"{r:.3f}" for r in rad)])
            counts.append(len(hl))
    write_csv(out / "held_spheres_panda_stats.csv",
              ["suite", "level", "task_id", "init_id", "request_seq_first", "parent_link", "n_spheres", "radius_mm"], rows)
    report["held_stats"] = {"n_attach_events": len(rows), "n_spheres_min": int(min(counts)), "n_spheres_median": float(np.median(counts)),
                            "n_spheres_max": int(max(counts)), "radius_mm_values": sorted({r[-1] for r in rows})}


# ----------------------------------------------------------------------------------------------- RB-Y1
def rby1_part(args, out, report):
    import matplotlib.pyplot as plt
    import mujoco
    from AG3S.ag3s.experiments.reports.grounding_report import (
        FINGER_LINKS, GRIPPER_LINKS, PALM_LINKS, build_constraint_robot_model, build_robot_model)
    from AG3S.ag3s.experiments.sources.mujoco_source import TransportScene, set_finger_joints_from_scene

    xml = REPO / "robots/rby1/description/models/rby1a/mujoco/model_transport.xml"
    mj = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(mj)
    scene = TransportScene.attach(mj, data)
    kid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_KEY, "teleop")
    if kid >= 0:
        mujoco.mj_resetDataKeyframe(mj, data, kid)
    mujoco.mj_forward(mj, data)
    opts = {"capsule_radius_scale": 0.05, "sphere_spacing": 0.4, "max_spheres_per_capsule": 32}
    rob = build_constraint_robot_model(scene, link_filter=GRIPPER_LINKS, sphere_options=opts,
                                       finger_cover={"hands": "both"}, palm_shell={"hands": "both"})
    names, roles = list(rob.sphere_link_names), list(rob.sphere_roles)
    local = list(rob._local_spheres)
    radii = np.asarray([r for _, _, r in local])
    trim = {"ee_finger_r1": -0.0402, "ee_finger_r2": -0.0402}     # real-robot server flag --constraint-sphere-trim
    keep = np.array([not (link in trim and float(c[2]) - float(r) < trim[link]) for link, c, r in local])

    def group(link):
        return "contact: palm" if link in PALM_LINKS else "contact: finger" if link in FINGER_LINKS else "arm"

    rep = {"n_spheres_sim": int(len(local)), "n_spheres_real": int(keep.sum()), "trim_m": trim,
           "per_link_sim": dict(collections.Counter(names)),
           "per_link_real": dict(collections.Counter(n for n, k in zip(names, keep) if k)),
           "finger_cover_report": {k: {kk: vv for kk, vv in v.items() if kk in ("n_spheres", "radius_mm", "overflow_mm", "overflow_sampled_mm", "n_uncovered", "n_targets")}
                                   for k, v in (getattr(rob, "finger_cover_report", {}) or {}).get("links", {}).items()},
           "palm_shell_report": {k: {kk: vv for kk, vv in v.items() if kk in ("n_spheres", "radius_mm", "overflow_mm", "overflow_sampled_mm", "n_uncovered", "n_targets", "n_grasp_face", "n_hidden", "channel_half_width_mm", "bottom_mm", "face_cos", "keep_out_max_entry_mm", "n_targets_excluded_by_mask")}
                                 for k, v in (getattr(rob, "palm_shell_report", {}) or {}).get("links", {}).items()}}
    if args.rby1_real_run:
        fs = sorted(glob.glob(str(pathlib.Path(args.rby1_real_run) / "constraints" / "run_0000" / "chunk_*.npz")))
        z, s = load_summary(fs[0])
        real_names = [n for n, k in zip(names, keep) if k]
        rep["real_record_check"] = {
            "n_request_records": len(fs), "n_spheres_recorded": int(len(z["sphere_radii"])),
            "link_order_equal": list(s["sphere_link_names"]) == real_names,
            "radii_equal": bool(len(z["sphere_radii"]) == int(keep.sum()) and np.allclose(z["sphere_radii"], radii[keep], atol=1e-6))}
        held = collections.Counter()
        for f in fs:
            zz = np.load(f, allow_pickle=True)
            if "attached_query_spheres" in zz.files:
                a = np.asarray(zz["attached_query_spheres"], float)
                held[(str(zz["attached_parent_link"]), len(a), tuple(round(float(r) * 1e3, 1) for r in a[:, 3]))] += 1
        rep["real_held_query_spheres"] = [{"parent_link": k[0], "n_spheres": k[1], "radius_mm": list(k[2]), "n_requests": v}
                                          for k, v in held.most_common()]
    report["rby1"] = rep

    hdr = ["robot", "config", "link", "group", "source", "n_spheres", "radius_min_mm", "radius_median_mm", "radius_max_mm"]
    rows = stats_rows("RB-Y1", "simulation (606 spheres)", names, roles, radii, group, RBY1_SOURCE)
    kn = [n for n, k in zip(names, keep) if k]
    kr = [r for r, k in zip(roles, keep) if k]
    rows += stats_rows("RB-Y1", "real robot (568 spheres)", kn, kr, radii[keep], group, RBY1_SOURCE)
    write_csv(out / "spheres_rby1.csv", hdr, rows)
    write_csv(out / "spheres_rby1_all.csv",
              ["index_sim", "link", "group", "source", "x_m", "y_m", "z_m", "radius_m", "in_real_robot_config"],
              [[i, n, group(n), RBY1_SOURCE[ro], *(f"{v:.6f}" for v in c), f"{r:.6f}", int(k)]
               for i, ((n, c, r), ro, k) in enumerate(zip(local, roles, keep))])

    # --- figure (b): whole body (self-filter spheres as grey context) + right hand close-up -------
    body = build_robot_model(scene)
    set_finger_joints_from_scene(scene, body)
    scene_fingers = dict(rob.joint_parameters)
    rob.set_joint_parameters(open_finger_joints(rob))            # constraint spheres drawn with the fingers at the open limit
    body.set_joint_parameters({k: v for k, v in open_finger_joints(body).items()} or None)
    q = scene.robot_state()
    Cb, Rb = body.sphere_centers_numeric(q)
    Cc, Rc = rob.sphere_centers_numeric(q)
    rep["figure_pose"] = {"keyframe": "teleop" if kid >= 0 else "model default", "n_context_spheres": int(len(Rb)),
                          "finger_parameters_drawn": {k: float(v) for k, v in rob.joint_parameters.items()},
                          "finger_parameters_keyframe": {k: float(v) for k, v in scene_fingers.items()}}
    ccol = np.array([C_FINGER if group(n) == "contact: finger" else (C_PALM if ro == "palm_shell" else C_PALM_AXIS)
                     for n, ro in zip(names, roles)])
    fig = plt.figure(figsize=(7.2, 4.5))
    ax = fig.add_axes([0.01, 0.13, 0.43, 0.80])
    V = view_matrix(args.rby1_azim, args.rby1_elev)
    Qb = draw_spheres(ax, Cb, Rb, np.full(len(Rb), C_CONTEXT), V, alpha=0.55, lw=0.15, edge="#8a8984")
    draw_spheres(ax, Cc, Rc, ccol, V, lw=0.15)
    fit_axes(ax, Qb, Rb)
    clean(ax)
    scale_bar(ax, 0.20, "200 mm")
    _set_title_opt(ax, f"(a) RB-Y1: {len(radii)} spheres, hands only", fontsize=8.5, loc="left")
    legend(fig, [("palm: 23 axis spheres", C_PALM_AXIS), ("palm: 168 shell spheres", C_PALM),
                 ("fingers: 56 spheres each", C_FINGER), (f"fingertip spheres removed on the real robot ({int((~keep).sum())})", C_TRIM),
                 ("body and arms: not constrained", C_CONTEXT)], ncol=3)

    ax2 = fig.add_axes([0.46, 0.13, 0.53, 0.80])
    palm = "ee_right"
    u, half, tip, fingers = palm_frame(rob, palm)
    idx, P, R, hn, hr = hand_local(rob, q, palm, fingers)
    F = frame_matrix(u, tip)
    kk = keep[idx]
    hcol = np.array([C_FINGER if n in fingers else (C_PALM if r == "palm_shell" else C_PALM_AXIS) for n, r in zip(hn, hr)])
    Qh = draw_spheres(ax2, P[kk], R[kk], hcol[kk], F, scale=1e3, alpha=0.85)
    Qt = draw_spheres(ax2, P[~kk], R[~kk], np.full(int((~kk).sum()), C_TRIM), F, scale=1e3, alpha=0.9)
    z_bot = float(rob.palm_shell_report["links"][palm]["bottom_mm"]) * 1e-3
    entry = keep_out_entry(P, R, u, half, tip, z_bot)
    is_shell = np.array([r == "palm_shell" for r in hr])
    is_axis = np.array([n == palm and r != "palm_shell" for n, r in zip(hn, hr)])
    is_f = np.array([n in fingers for n in hn])
    rep["channel_ee_right"] = {
        "half_width_mm": half * 1e3, "inner_gap_mm": 2 * half * 1e3, "palm_bottom_face_mm": z_bot * 1e3,
        "shell_max_entry_mm": float(entry[is_shell].max() * 1e3), "palm_axis_max_entry_mm": float(entry[is_axis].max() * 1e3),
        "palm_axis_n_entering": int((entry[is_axis] > 1e-9).sum()),
        "finger_max_entry_mm": float(entry[is_f].max() * 1e3), "finger_n_entering": int((entry[is_f] > 1e-9).sum()),
        "finger_inner_face_abs_u_mm": float(np.min(np.abs(P[is_f] @ u) - R[is_f]) * 1e3),
        "n_trimmed_shown": int((~kk).sum())}
    allQ = np.vstack([Qh, Qt])
    allRr = np.concatenate([R[kk], R[~kk]]) * 1e3
    top = float((allQ[:, 1] + allRr).max())
    from matplotlib.patches import Rectangle
    ax2.add_patch(Rectangle((-half * 1e3, z_bot * 1e3), 2 * half * 1e3, top - z_bot * 1e3 + 6, facecolor="none",
                            edgecolor=C_HELD, linewidth=1.0, linestyle="--", zorder=5))
    ax2.annotate("", xy=(-half * 1e3, top + 1), xytext=(half * 1e3, top + 1),
                 arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8), zorder=6)
    ax2.text(0, top + 7.5, f"{2 * half * 1e3:.0f} mm", ha="center", va="bottom", fontsize=7.5, zorder=6)
    ax2.text(0, z_bot * 1e3 + 0.5 * (top - z_bot * 1e3), "grasp space:\nno palm-shell\nsphere", ha="center", va="center",
             fontsize=7.5, color=C_HELD, zorder=6)
    fit_axes(ax2, allQ, allRr, pad=12)
    clean(ax2)
    scale_bar(ax2, 20, "20 mm", loc=(0.04, 0.03))
    _set_title_opt(ax2, "(b) Right hand in the palm frame, fingers at the open limit", fontsize=8.5, loc="left")
    save(fig, out, "fig_a1_rby1_spheres")
    plt.close(fig)
    write_csv(out / "fig_a1_rby1_spheres_data.csv",
              ["panel", "kind", "index", "link", "source", "x_m", "y_m", "z_m", "radius_m", "frame", "in_real_robot_config"],
              [["a", "context (self-filter model, not a constraint)", i, n, "", *(f"{v:.6f}" for v in Cb[i]), f"{Rb[i]:.6f}", "robot base", ""]
               for i, n in enumerate(body.sphere_link_names)]
              + [["a", "constraint", i, names[i], RBY1_SOURCE[roles[i]], *(f"{v:.6f}" for v in Cc[i]), f"{Rc[i]:.6f}", "robot base", int(keep[i])]
                 for i in range(len(Rc))]
              + [["b", "constraint", idx[k], hn[k], RBY1_SOURCE[hr[k]], *(f"{v:.6f}" for v in P[k]), f"{R[k]:.6f}", palm, int(kk[k])]
                 for k in range(len(idx))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panda-run", required=True)
    ap.add_argument("--episode", default="safelibero_spatial_t0_e13")
    ap.add_argument("--open-chunk", type=int, required=True, help="request record with open fingers (figure a)")
    ap.add_argument("--held-chunk", type=int, required=True, help="request record with grasp state 'held' (figure c)")
    ap.add_argument("--stats-runs", nargs="*", default=None, help="runs scanned for held-sphere counts (default: --panda-run)")
    ap.add_argument("--rby1-real-run", default=None)
    ap.add_argument("--skip-rby1", action="store_true")
    ap.add_argument("--image-flip", choices=("none", "ud", "udlr"), default="ud")
    ap.add_argument("--image-crop", type=int, nargs=4, default=(96, 256, 56, 216), metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--held-azim", type=float, default=-40.0)
    ap.add_argument("--held-elev", type=float, default=10.0)
    ap.add_argument("--rby1-azim", type=float, default=-25.0)
    ap.add_argument("--rby1-elev", type=float, default=12.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-titles", action="store_true", help="no panel titles (captions carry them)")
    args = ap.parse_args()
    global TITLES
    TITLES = not args.no_titles
    logging.disable(logging.CRITICAL)
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.facecolor": "white"})
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    model, group, col = panda_part(args, out, report)
    held_part(args, out, report, model, group, col)
    held_stats(args, out, report)
    if not args.skip_rby1:
        rby1_part(args, out, report)
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
