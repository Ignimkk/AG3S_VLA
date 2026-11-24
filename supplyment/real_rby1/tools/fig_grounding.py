"""Real RB-Y1 grounding (CPU, 2026-11-23): at a pre-grasp request of an AG3S-VLA trial, the head camera, the scene cloud coloured by
the VLA attention to 'cup' (noun_target L10H7) and the result: target cup points (excluded from the collision field) vs every
other surface (obstacles, incl. the bottle). Server record of 2026-11-21 (final configuration).
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I fig_grounding.py [trial:seq ...]"""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "..", "figures")
RUN = "/mnt/dev/AG3S_VLA-storage/results/benchmark/20261121T161755+0900_77c8da7b2221_rby1real-ag3s-basket_left_full-on-sdm/constraints/run_0000"
FR = "/mnt/dev/AG3S_VLA-rby1real/rollout/basket_left_full_on_fix_e8"
FIRST = {"20261121_072751": 41, "20261121_074342": 221, "20261121_073934": 179}
TZ = 0.7131; INK, MUT, GRID, TGT = "#0b0b0b", "#6b6a64", "#e4e3df", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUT, "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True, "grid.color": GRID,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
fs = sorted(glob.glob(RUN + "/chunk_*.npz"))
for arg in (sys.argv[1:] or ["20261121_072751:41"]):
    trial, seq = arg.split(":"); seq = int(seq)
    z = np.load(fs[seq - 1], allow_pickle=True); s = json.loads(str(z["summary_json"]))
    P = z["attention_cloud"][:, :3]; A = z["attention_values"].astype(float); T = z["target_points"][:, :3]
    keep = (P[:, 2] > TZ + 0.005) & (P[:, 0] < 0.95)
    P, A = P[keep], A[keep]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax[0].imshow(Image.open(f"{FR}/{trial}/frames_full/{seq - FIRST[trial]:04d}_cam_high.jpg").crop((0, 70, 640, 480))); ax[0].axis("off")
    o = np.argsort(A)
    sc = ax[1].scatter(P[o, 1], P[o, 0], c=A[o], cmap="Blues", s=3, lw=0, vmin=0, vmax=np.percentile(A, 99.5))
    fig.colorbar(sc, ax=ax[1], fraction=0.04, pad=0.02)
    ax[2].scatter(P[:, 1], P[:, 0], s=2, lw=0, color="#b9b8b0", label="obstacle surfaces (kept in the field)")
    ax[2].scatter(T[:, 1], T[:, 0], s=6, lw=0, color=TGT, label="target cup (removed from the field)")
    ax[2].legend(frameon=False, fontsize=7, loc="lower left", markerscale=3)
    for a in ax[1:]:
        a.set_aspect("equal"); a.invert_xaxis(); a.set_xlabel("y (m)"); a.set_ylabel("x (m, forward)")
        a.set_xlim(0.55, -0.35); a.set_ylim(0.35, 0.95)
    fig.tight_layout(); out = os.path.join(FIG, f"fig_real_grounding_{trial}_{seq}.png"); fig.savefig(out, dpi=160); plt.close(fig)
    print(out, "attention score", s.get("target_attention_score"), "target pts", len(T))
