#!/usr/bin/env python
"""Supplementary item A1 -- RB-Y1 collision spheres on both whole arms (2026-11-23, same drawing as `a1_spheres.py` panel (a)/(b)).

Panel (a): RB-Y1 whole body. Constrained spheres:
  * arm links 0-6 of both arms + FT sensors: the constraint model as `serve_safe` builds it for `--links arms`
    (`grounding_report.build_constraint_robot_model`, URDF capsule chains, default sphere options) with the wrist shapes
    replaced by the MJCF collision-mesh body spheres (`wrist_cover={"hands": "both"}`, the URDF arm_5 capsule of 75 mm
    radius would swallow the hand);
  * palm + fingers: exactly the model of `a1_spheres.py` (`--links gripper --finger-cover both --palm-shell on`).
  Grey = the rest of the body (self-filter model: torso, head, base), not constrained.
Panel (b): unchanged from `a1_spheres.py` (right hand in the palm frame, fingers at the open limit).

CPU only, run from the repository root:
    source scripts/setup/env.sh
    CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv-ag3s/bin/python supplyment/tools/a1_rby1_arms.py \
        --out supplyment/supp_handoff/items/A1
Writes fig_a1_rby1_spheres_arms.{png,pdf}, fig_a1_rby1_spheres_arms_data.csv, spheres_rby1_arms.csv.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a1_spheres as A   # noqa: E402  (helpers, palette, REPO on sys.path)

ARM_ONLY = tuple(f"link_{s}_arm_{i}" for s in ("left", "right") for i in range(7)) + ("FT_sensor_L", "FT_sensor_R")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--azim", type=float, default=-25.0)
    ap.add_argument("--elev", type=float, default=12.0)
    args = ap.parse_args()
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.facecolor": "white"})
    import matplotlib.pyplot as plt
    import mujoco
    from matplotlib.patches import Rectangle
    from AG3S.ag3s.experiments.reports.grounding_report import (
        FINGER_LINKS, GRIPPER_LINKS, PALM_LINKS, build_constraint_robot_model, build_robot_model)
    from AG3S.ag3s.experiments.sources.mujoco_source import TransportScene, set_finger_joints_from_scene

    xml = A.REPO / "robots/rby1/description/models/rby1a/mujoco/model_transport.xml"
    mj = mujoco.MjModel.from_xml_path(str(xml)); data = mujoco.MjData(mj)
    scene = TransportScene.attach(mj, data)
    kid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_KEY, "teleop")
    if kid >= 0:
        mujoco.mj_resetDataKeyframe(mj, data, kid)
    mujoco.mj_forward(mj, data)

    # hands: identical to a1_spheres.rby1_part
    opts = {"capsule_radius_scale": 0.05, "sphere_spacing": 0.4, "max_spheres_per_capsule": 32}
    hand = build_constraint_robot_model(scene, link_filter=GRIPPER_LINKS, sphere_options=opts,
                                        finger_cover={"hands": "both"}, palm_shell={"hands": "both"})
    hn, hro = list(hand.sphere_link_names), list(hand.sphere_roles)
    trim = {"ee_finger_r1": -0.0402, "ee_finger_r2": -0.0402}
    # arms: URDF capsule chains (default sphere options) + wrist body spheres
    arm = build_constraint_robot_model(scene, link_filter=ARM_ONLY, wrist_cover={"hands": "both"})
    an = list(arm.sphere_link_names)

    body = build_robot_model(scene)
    set_finger_joints_from_scene(scene, body)
    hand.set_joint_parameters(A.open_finger_joints(hand))
    body.set_joint_parameters({k: v for k, v in A.open_finger_joints(body).items()} or None)
    q = scene.robot_state()
    Cb, Rb = body.sphere_centers_numeric(q); Cb, Rb = np.asarray(Cb), np.asarray(Rb)
    bn = np.asarray(body.sphere_link_names)
    ctx = ~np.isin(bn, list(ARM_ONLY) + list(GRIPPER_LINKS))           # grey: torso, head, base only
    Ch, Rh = hand.sphere_centers_numeric(q); Ch, Rh = np.asarray(Ch), np.asarray(Rh)
    Ca, Ra = arm.sphere_centers_numeric(q); Ca, Ra = np.asarray(Ca), np.asarray(Ra)

    def hgroup(n):
        return "contact: palm" if n in PALM_LINKS else "contact: finger" if n in FINGER_LINKS else "arm"
    hcol = np.array([A.C_FINGER if hgroup(n) == "contact: finger" else (A.C_PALM if ro == "palm_shell" else A.C_PALM_AXIS)
                     for n, ro in zip(hn, hro)])

    fig = plt.figure(figsize=(7.2, 4.5))
    ax = fig.add_axes([0.01, 0.13, 0.43, 0.80])
    V = A.view_matrix(args.azim, args.elev)
    Qb = A.draw_spheres(ax, Cb[ctx], Rb[ctx], np.full(int(ctx.sum()), A.C_CONTEXT), V, alpha=0.55, lw=0.15, edge="#8a8984")
    # arms and hands painted together far-to-near so the depth order is right
    C = np.vstack([Ca, Ch]); R = np.concatenate([Ra, Rh]); col = np.concatenate([np.full(len(Ra), A.C_ARM), hcol])
    Qc = A.draw_spheres(ax, C, R, col, V, lw=0.15)
    A.fit_axes(ax, np.vstack([Qb, Qc]), np.concatenate([Rb[ctx], R]))
    A.clean(ax)
    A.scale_bar(ax, 0.20, "200 mm")
    n_arm = len(Ra)
    A.legend(fig, [(f"arm links: {n_arm} spheres", A.C_ARM), ("palm: 23 axis spheres", A.C_PALM_AXIS),
                   ("palm: 168 shell spheres", A.C_PALM), ("fingers: 56 spheres each", A.C_FINGER),
                   ("torso, head, base: not constrained", A.C_CONTEXT)], ncol=3)

    # panel (b): the right hand, as in a1_spheres.rby1_part
    ax2 = fig.add_axes([0.46, 0.13, 0.53, 0.80])
    local = list(hand._local_spheres)
    keep = np.array([not (link in trim and float(c[2]) - float(r) < trim[link]) for link, c, r in local])
    palm = "ee_right"
    u, half, tip, fingers = A.palm_frame(hand, palm)
    idx, P, Rr, pn, pr = A.hand_local(hand, q, palm, fingers)
    F = A.frame_matrix(u, tip)
    kk = keep[idx]
    pcol = np.array([A.C_FINGER if n in fingers else (A.C_PALM if r == "palm_shell" else A.C_PALM_AXIS) for n, r in zip(pn, pr)])
    Qh = A.draw_spheres(ax2, P[kk], Rr[kk], pcol[kk], F, scale=1e3, alpha=0.85)
    Qt = A.draw_spheres(ax2, P[~kk], Rr[~kk], np.full(int((~kk).sum()), A.C_TRIM), F, scale=1e3, alpha=0.9)
    z_bot = float(hand.palm_shell_report["links"][palm]["bottom_mm"]) * 1e-3
    allQ = np.vstack([Qh, Qt]); allR = np.concatenate([Rr[kk], Rr[~kk]]) * 1e3
    top = float((allQ[:, 1] + allR).max())
    ax2.add_patch(Rectangle((-half * 1e3, z_bot * 1e3), 2 * half * 1e3, top - z_bot * 1e3 + 6, facecolor="none",
                            edgecolor=A.C_HELD, linewidth=1.0, linestyle="--", zorder=5))
    ax2.annotate("", xy=(-half * 1e3, top + 1), xytext=(half * 1e3, top + 1), arrowprops=dict(arrowstyle="<->", color=A.INK, lw=0.8), zorder=6)
    ax2.text(0, top + 7.5, f"{2 * half * 1e3:.0f} mm", ha="center", va="bottom", fontsize=7.5, zorder=6)
    ax2.text(0, z_bot * 1e3 + 0.5 * (top - z_bot * 1e3), "grasp space:\nno palm-shell\nsphere", ha="center", va="center",
             fontsize=7.5, color=A.C_HELD, zorder=6)
    A.fit_axes(ax2, allQ, allR, pad=12)
    A.clean(ax2)
    A.scale_bar(ax2, 20, "20 mm", loc=(0.04, 0.03))
    from matplotlib.lines import Line2D      # panel (b) also shows the fingertip trim colour
    fig.legend(handles=[Line2D([0], [0], marker="o", linestyle="", markersize=7, markerfacecolor=A.C_TRIM, markeredgecolor=A.INK,
                               markeredgewidth=0.5, label=f"fingertip spheres removed on the real robot ({int((~keep).sum())})")],
               fontsize=7.5, frameon=False, loc="lower right", bbox_to_anchor=(0.99, 0.0), handletextpad=0.2)
    A.save(fig, out, "fig_a1_rby1_spheres_arms")
    plt.close(fig)

    per = collections.Counter(an)
    A.write_csv(out / "spheres_rby1_arms.csv", ["link", "n_spheres", "radius_min_mm", "radius_median_mm", "radius_max_mm"],
                [[l, per[l], *(f"{v:.2f}" for v in np.percentile(1e3 * Ra[np.asarray(an) == l], [0, 50, 100]))] for l in per])
    A.write_csv(out / "fig_a1_rby1_spheres_arms_data.csv", ["kind", "link", "x_m", "y_m", "z_m", "radius_m"],
                [["arm", n, *(f"{v:.6f}" for v in Ca[i]), f"{Ra[i]:.6f}"] for i, n in enumerate(an)]
                + [["hand", n, *(f"{v:.6f}" for v in Ch[i]), f"{Rh[i]:.6f}"] for i, n in enumerate(hn)]
                + [["context", str(bn[i]), *(f"{v:.6f}" for v in Cb[i]), f"{Rb[i]:.6f}"] for i in np.nonzero(ctx)[0]])
    print(json.dumps({"n_arm": n_arm, "n_hand": len(Rh), "n_total": n_arm + len(Rh), "per_arm_link": dict(per),
                      "arm_radius_mm": [round(float(x), 1) for x in np.percentile(1e3 * Ra, [0, 50, 100])]}, indent=1))


if __name__ == "__main__":
    main()
