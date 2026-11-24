"""Figure + CSV for the A.6 SQP demo (reads results_<tag>.json and req_<tag>_*.npz written by demo_sqp.py)."""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "paper"
R = json.load(open(f"{out}/results_{tag}.json"))["records"]
REF, OUT, INK, GRID = "#8a8f98", "#2a6fdb", "#222222", "#e4e6ea"
TITLE = {"palm": "palm (panda_hand)", "finger": "finger", "arm": "arm link"}

fig, axes = plt.subplots(len(R), 4, figsize=(15, 3.1 * len(R)), gridspec_kw={"width_ratios": [1.1, 1.2, 1.2, 1.0]})
rows = []
for i, r in enumerate(R):
    z = np.load(f"{out}/req_{tag}_{r['cls']}_{r['cell']}_{r['chunk']}.npz")
    H = z["Qref"].shape[1]
    k = np.arange(H)
    ax = axes[i, 0]
    tp = z["target_points"]
    if tp.size:
        ax.scatter(tp[:, 0], tp[:, 1], s=2, c="#e08a2c", alpha=0.35, lw=0, label="target points")
    ax.plot(z["hand_ref"][:, 0], z["hand_ref"][:, 1], "-o", ms=3, c=REF, lw=1.2, label="Q^ref")
    ax.plot(z["hand_out"][:, 0], z["hand_out"][:, 1], "-o", ms=3, c=OUT, lw=1.2, label="refined")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"{TITLE[r['cls']]} — {r['cell'].split('-')[0]} {r['cell'].split('-')[1]}, req {r['call']}", fontsize=9)
    if i == 0:
        ax.legend(fontsize=7, loc="best")
    ax = axes[i, 1]
    ax.axhline(0, c=INK, lw=0.8)
    ax.axhline(5, c=INK, lw=0.6, ls=":")
    ax.plot(k, 1000 * z["obstacle_rows_min_ref"], "-o", ms=3, c=REF, label="Q^ref")
    ax.plot(k, 1000 * z["obstacle_rows_min_out"], "-o", ms=3, c=OUT, label="refined")
    ax.axvspan(-0.5, 4.5, color=GRID, alpha=0.6, lw=0)
    ax.set_xlabel("waypoint k (shaded = executed)"); ax.set_ylabel("min_i h_ik (mm)")
    ax.set_title("worst clearance per waypoint (dotted = backoff 5 mm)", fontsize=9)
    ax = axes[i, 2]
    dev = np.degrees(z["Qout"] - z["Qref"])
    for j in range(dev.shape[0]):
        ax.plot(k, dev[j], lw=1.1, label=f"q{j + 1}")
    ax.axhline(0, c=INK, lw=0.6)
    ax.set_xlabel("waypoint k"); ax.set_ylabel("Q − Q^ref (deg)")
    ax.set_title("joint change", fontsize=9)
    if i == 0:
        ax.legend(fontsize=6, ncol=4)
    ax = axes[i, 3]
    ax.axis("off")
    c = (r.get("candidates") or [])
    lines = [f"clearance check: {'pass' if not c and r['returned'] == 'initial' else 'fail'}",
             f"SQP iterations: {r['sqp_iterations']} (deadline hit: {r['time_budget_hit']})"]
    for cand in c:
        lines.append(f" it {cand['iteration']}: trust {cand['trust_radius_rad']:.2f} rad, step {cand['step_size_rad']:.3f} rad,")
        lines.append(f"   merit {cand['merit']:.4f}, accepted {cand['accepted']}")
    lines += [f"min h: {r['ref_min_clearance_mm']:+.1f} → {r['out_min_clearance_mm']:+.1f} mm",
              f"violating rows (all k): {r['ref_rows_violating']} → {r['out_rows_violating']}",
              f"max joint change: {r['max_joint_dev_deg']:.2f}°",
              f"final check: {r['final_check']}"]
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=8.5, family="monospace", transform=ax.transAxes)
    for a in axes[i, :3]:
        a.grid(c=GRID, lw=0.5)
        a.tick_params(labelsize=7)
    rows.append({k2: r[k2] for k2 in ("cls", "cell", "chunk", "stem", "call", "grasp", "status", "sqp_iterations", "returned",
                                       "time_budget_hit", "ref_min_clearance_mm", "out_min_clearance_mm", "ref_rows_violating",
                                       "out_rows_violating", "max_joint_dev_deg", "final_check", "wall_ms")})
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{out}/fig_sqp_{tag}.{ext}", dpi=300)
with open(f"{out}/sqp_{tag}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("ok", len(rows))
