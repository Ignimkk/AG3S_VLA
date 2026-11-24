"""Real RB-Y1 figures (CPU, 2026-11-23) from the 2026-11-21 final-configuration AG3S trials (records only).

fig_real_clearance_pairs.png : every request in which the policy chunk would move the held cup into an obstacle of the field
    (held-cup clearance < 0 over the 8 executed rows): clearance of the policy chunk vs the chunk AG3S executed.
fig_real_avoid_<trial>_<seq>.png : one such request -- head camera at the request | side view (y-z) of the head cloud in a
    slice around the hand with the TCP rows and the held-cup spheres at the deepest row (policy vs AG3S) | clearance per row.
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I fig_avoid.py [trial:seq ...]
"""
import csv, glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "..", "figures")
sys.path.insert(0, HERE); import requests_table as RT          # noqa: E402  (re-runs the table; cheap)
D = RT.D; TZ = RT.TZ
POL, AG, INK, MUT, GRID = "#eb6834", "#2a78d6", "#0b0b0b", "#6b6a64", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUT, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
R = list(csv.DictReader(open(os.path.join(RT.OUT, "ag3s_requests_final.csv"))))
V = [r for r in R if r["held"] == "1" and float(r["held_clear_policy_mm"]) < 0]
V.sort(key=lambda r: float(r["held_clear_policy_mm"]))
# --- pairs
fig, ax = plt.subplots(figsize=(7.2, 3.4))
x = np.arange(len(V))
p = np.array([float(r["held_clear_policy_mm"]) for r in V]); a = np.array([float(r["held_clear_ag3s_mm"]) for r in V])
hold = np.array([r["safe"] == "0" for r in V])
for i in range(len(V)):
    ax.plot([i, i], [p[i], a[i]], color=GRID, lw=2, zorder=1)
ax.scatter(x, p, s=28, color=POL, zorder=3, label="policy chunk (π0.5)", edgecolor="#fcfcfb", linewidth=1.5)
ax.scatter(x[~hold], a[~hold], s=28, color=AG, zorder=3, label="executed chunk (AG3S-VLA)", edgecolor="#fcfcfb", linewidth=1.5)
ax.scatter(x[hold], a[hold], s=36, marker="s", facecolor="none", edgecolor=AG, zorder=3, label="AG3S-VLA HOLD (not executed)")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xlabel("requests in which the policy chunk drives the held cup into an obstacle (sorted)")
ax.set_ylabel("held-cup clearance (mm)")
ax.set_xticks([]); ax.legend(frameon=False, loc="lower right", fontsize=8)
ntr = len({r["trial"] for r in V}); nall = len({r["trial"] for r in R})
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_real_clearance_pairs.png"), dpi=160); plt.close(fig)
print("pairs", len(V), "AG3S >= -1 mm executed", int(((a >= -1) & ~hold).sum()), "HOLD", int(hold.sum()), "policy median", np.median(p))

# --- one request
fs = RT.fs
FR = "/mnt/dev/AG3S_VLA-rby1real/rollout/basket_left_full_on_fix_e8"


def one(trial, seq):
    ep, a0, b0 = RT.TRIALS[trial]
    z = np.load(fs[seq - 1], allow_pickle=True)
    q0 = np.asarray(np.load(f"{RT.BL}/ep{ep:03d}_requests/req{seq:05d}.npz")["raw__joints24"], float)[D.keep]
    ref, fin = z["reference_chunk"][:RT.EXEC, :7].astype(float), z["refined_chunk"][:RT.EXEC, :7].astype(float)
    H = z["held_local_spheres"]; cl, rr = H[:, :3], H[:, 3]
    def path(rows):
        T, S = [], []
        for k in range(len(rows)):
            q = q0.copy(); q[RT.L] = rows[k]; t, M = RT.tcp_and_T(q); T.append(t); S.append((M[:3, :3] @ cl.T).T + M[:3, 3])
        return np.array(T), np.array(S)
    Tr, Sr = path(ref); Tf, Sf = path(fin)
    er = RT.esdf_at(z, Sr) - rr[None]; ef = RT.esdf_at(z, Sf) - rr[None]
    k = int(np.argmin(er.min(1)))
    # frame: k-th executed request of this trial (HOLD requests have no frame)
    rows_t = [r for r in R if r["trial"] == trial and int(r["seq"]) <= seq]
    fi = sum(r["safe"] == "1" for r in rows_t) - 1
    img = Image.open(f"{FR}/{trial}/frames_full/{fi:04d}_cam_high.jpg")
    fig = plt.figure(figsize=(11.5, 3.6)); gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 1.0])
    a1 = fig.add_subplot(gs[0]); a1.imshow(img.crop((0, 70, 640, 480))); a1.axis("off")
    a2 = fig.add_subplot(gs[1])
    P = z["raw_cloud"][:, :3]; xs = float(Sr[k, :, 0].mean())
    m = (np.abs(P[:, 0] - xs) < 0.04) & (P[:, 2] > TZ - 0.01)
    a2.scatter(P[m, 1], P[m, 2] - TZ, s=1, color="#b9b8b0", lw=0, label="head point cloud (|x - x_cup| < 4 cm)")
    a2.plot(Tr[:, 1], Tr[:, 2] - TZ, "-o", color=POL, ms=3, lw=2, label="TCP, policy chunk")
    a2.plot(Tf[:, 1], Tf[:, 2] - TZ, "-o", color=AG, ms=3, lw=2, label="TCP, AG3S-VLA")
    for S, c in ((Sr[k], POL), (Sf[k], AG)):
        for cc, r_ in zip(S, rr):
            a2.add_patch(plt.Circle((cc[1], cc[2] - TZ), r_, fill=False, color=c, lw=1.2))
    a2.set_aspect("equal"); a2.invert_xaxis(); a2.set_xlabel("y (m, robot base; left = larger)"); a2.set_ylabel("height above table (m)")
    a2.legend(frameon=False, fontsize=7, loc="upper right", markerscale=3)
    a3 = fig.add_subplot(gs[2])
    a3.plot(np.arange(RT.EXEC), 1000 * er.min(1), "-o", color=POL, ms=4, lw=2, label="policy chunk")
    a3.plot(np.arange(RT.EXEC), 1000 * ef.min(1), "-o", color=AG, ms=4, lw=2, label="AG3S-VLA (executed)")
    a3.axhline(0, color=INK, lw=0.8); a3.set_xlabel("chunk row (executed rows 0-7)"); a3.set_ylabel("held-cup clearance (mm)")
    a3.legend(frameon=False, fontsize=8)
    fig.tight_layout(); out = os.path.join(FIG, f"fig_real_avoid_{trial}_{seq}.png"); fig.savefig(out, dpi=160); plt.close(fig)
    print(out, "row", k, "policy", round(1000 * er.min(), 1), "AG3S", round(1000 * ef.min(), 1), "TCP lift", round(100 * float((Tf[:, 2] - Tr[:, 2]).max()), 1), "frame", fi)


for arg in (sys.argv[1:] or ["20261121_074342:233", "20261121_073934:191", "20261121_073505:154"]):
    t, s = arg.split(":"); one(t, int(s))
