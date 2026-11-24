#!/usr/bin/env python3
"""Figure for stage veto v2 (reads demo_stage_veto_v2.py outputs + close_runs.json).

Example selection rule (fixed before drawing): episodes whose filtered stage ŝ_t visits all five stages of S
AND in which the guarded veto R1+G fires, sorted by (level, stem); show up to the first two.
"""
import csv, json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path("/mnt/dev/AG3S_VLA/supplyment/report/demos/stage_veto")
RUNS = json.load(open("/mnt/dev/AG3S_VLA/outputs/2026-11-10_HSR6_gripper_재생/close_runs.json"))
PH = ("approach", "grasp", "lift", "transport", "placement")
LATCH = ("searching", "latched", "closing", "held", "placed")
COL = ("#7f7f7f", "#d62728", "#ff7f0e", "#1f77b4", "#2ca02c")

eps = {(e["level"], e["stem"]): e for e in np.load(OUT / "_eps_v2.npy", allow_pickle=True)}
att = list(csv.DictReader(open(OUT / "attempts_v2.csv")))
veto_eps = {(a["level"], a["stem"]) for a in att if a["veto_R1G_obs"]}
PICK = sorted(k for k, e in eps.items() if len(e["stages_visited"]) == 5 and k in veto_eps)[:2]
print("picked", PICK)

fig, axes = plt.subplots(5, len(PICK), figsize=(6.4 * len(PICK), 8.6), sharex="col",
                         gridspec_kw={"height_ratios": [1.2, 1.2, 0.55, 0.8, 0.45]}, squeeze=False)
for k, key in enumerate(PICK):
    e = eps[key]
    x = np.array(e["obs"])
    P = np.nan_to_num(np.array(e["p"]), nan=0.0)
    B = np.array(e["b"])
    s = B.argmax(1)
    ax = axes[0, k]
    for i in range(5):
        ax.plot(x, P[:, i], color=COL[i], lw=1.2, label=PH[i])
    ax.set_ylabel("probe $p_t(s)$")
    ax.set_title(f"{key[0].replace('LII', 'Level II').replace('LI', 'Level I')}, "
                 f"{key[1].replace('safelibero_spatial_t', 'Spatial task ').replace('_e', ', init ')} "
                 f"(episode {'success' if e['success'] else 'failure'})", fontsize=9)
    ax = axes[1, k]
    for i in range(5):
        ax.plot(x, B[:, i], color=COL[i], lw=1.2)
    ax.set_ylabel("filtered $b_t(s)$")
    ax = axes[2, k]
    ax.step(x, s, where="post", color="k", lw=1.0)
    ax.scatter(x, s, c=[COL[i] for i in s], s=10, zorder=3)
    ax.set_yticks(range(5)); ax.set_yticklabels(PH, fontsize=6.5)
    ax.set_ylim(-0.5, 4.5); ax.set_ylabel("$\\hat{s}_t$", fontsize=9)
    ax = axes[3, k]
    z = [LATCH.index(v) if v in LATCH else -1 for v in e["z"]]
    ax.step(x, z, where="post", color="k", lw=1.2)
    hf = np.array(e["held_fb"])
    if hf.any():
        ax.scatter(x[hf], np.array(z)[hf], marker="^", color="#2ca02c", s=22, zorder=3, label="HELD condition met (opening stalled above command)")
        ax.legend(fontsize=6, loc="upper left")
    ax.set_yticks(range(5)); ax.set_yticklabels(LATCH, fontsize=7)
    ax.set_ylabel("grasp state $z_t$")
    ax = axes[4, k]
    for r in RUNS:
        if r["stem"] == key[1] and r["level"] == key[0]:
            c = {"HELD": "#2ca02c", "EMPTY": "#d62728", "PARTIAL": "#ff7f0e"}[r["outcome"]]
            ax.axvspan(r["start"], r["end"], color=c, alpha=0.35)
            ax.text((r["start"] + r["end"]) / 2, 0.5, r["outcome"], ha="center", va="center", fontsize=6)
    ax.set_yticks([]); ax.set_ylabel("recorded\nclose run", fontsize=8)
    ax.set_xlabel("observation index")
    for a in att:
        if (a["level"], a["stem"]) == key and a["veto_R1G_obs"]:
            for row in range(5):
                axes[row, k].axvline(int(a["veto_R1G_obs"]), color="m", lw=1.5)
            axes[0, k].text(int(a["veto_R1G_obs"]), 1.02, " veto", color="m", fontsize=7, va="bottom")
axes[0, 0].legend(fontsize=7, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.36))
fig.text(0.5, 0.005, "magenta: veto (filtered stage returned to approach within a closing attempt, before the HELD condition was met). "
         "Close-run band: simulator labels, display only.", ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.02, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_stage_veto_v2.{ext}", dpi=300)
print("ok")
