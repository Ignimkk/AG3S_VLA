#!/usr/bin/env python3
"""Figure for the stage-veto replay (reads demo_stage_veto.py outputs + close_runs.json)."""
import csv, json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path("/mnt/dev/AG3S_VLA/supplyment/report/demos/stage_veto")
RUNS = json.load(open("/mnt/dev/AG3S_VLA/outputs/2026-11-10_HSR6_gripper_재생/close_runs.json"))
PH = ("approach", "grasp", "lift", "transport", "placement")
LATCH = ("searching", "latched", "closing", "held", "placed")
COL = ("#7f7f7f", "#d62728", "#ff7f0e", "#1f77b4", "#2ca02c")
PICK = [("LII", "safelibero_spatial_t2_e4"), ("LII", "safelibero_spatial_t1_e4")]

eps = {(e["level"], e["stem"]): e for e in np.load(OUT / "_eps.npy", allow_pickle=True)}
att = list(csv.DictReader(open(OUT / "attempts.csv")))
fig, axes = plt.subplots(4, len(PICK), figsize=(6.2 * len(PICK), 7.2), sharex="col",
                         gridspec_kw={"height_ratios": [1.2, 1.2, 0.8, 0.5]})
for k, key in enumerate(PICK):
    e = eps[key]
    x = np.array(e["obs"])
    P = np.nan_to_num(np.array(e["p"]), nan=0.0)
    B = np.array(e["b"])
    ax = axes[0, k]
    for i in range(5):
        ax.plot(x, P[:, i], color=COL[i], lw=1.2, label=PH[i])
    ax.set_ylabel("probe $p_t(s)$")
    ax.set_title(f"{key[0]} {key[1].replace('safelibero_spatial_', 'Spatial ')} (episode {'success' if e['success'] else 'failure'})", fontsize=9)
    ax = axes[1, k]
    for i in range(5):
        ax.plot(x, B[:, i], color=COL[i], lw=1.2)
    s = B.argmax(1)
    ax.scatter(x, np.full(len(x), 1.06), c=[COL[i] for i in s], s=6, marker="s", clip_on=False)
    ax.set_ylabel("filtered $b_t(s)$\n(top: $\\hat{s}_t$)")
    ax = axes[2, k]
    z = [LATCH.index(v) if v in LATCH else -1 for v in e["z"]]
    ax.step(x, z, where="post", color="k", lw=1.2)
    ax.set_yticks(range(5)); ax.set_yticklabels(LATCH, fontsize=7)
    ax.set_ylabel("grasp state $z_t$")
    ax = axes[3, k]
    for r in RUNS:
        if r["stem"] == key[1] and r["level"] == key[0]:
            c = {"HELD": "#2ca02c", "EMPTY": "#d62728", "PARTIAL": "#ff7f0e"}[r["outcome"]]
            ax.axvspan(r["start"], r["end"], color=c, alpha=0.35)
            ax.text((r["start"] + r["end"]) / 2, 0.5, r["outcome"], ha="center", va="center", fontsize=6)
    ax.set_yticks([]); ax.set_ylabel("recorded\nclose run", fontsize=8)
    ax.set_xlabel("observation index")
    for a in att:
        if a["level"] == key[0] and a["stem"] == key[1]:
            for R, ls in (("R1", "-"), ("R2", ":")):
                if a[f"veto_{R}_obs"]:
                    for row in range(4):
                        axes[row, k].axvline(int(a[f"veto_{R}_obs"]), color="m", ls=ls, lw=1.4)
axes[0, 0].legend(fontsize=7, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.32))
fig.text(0.5, 0.005, "magenta solid: veto R1 (filtered stage returned to approach within a closing attempt); magenta dotted: veto R2 (approach on 2 consecutive closing requests)",
         ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.02, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_stage_veto.{ext}", dpi=300)
print("ok")
