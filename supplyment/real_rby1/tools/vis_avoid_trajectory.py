"""V3 (CPU, 2026-11-23): collision-avoiding carry over a whole real trial. For every request of the trial: the TCP over the 8 executed
rows of the policy chunk (what pi0.5 proposed) and of the chunk AG3S-VLA executed, drawn over the head cloud (side view y-z and top
view x-y; bottle in dark), plus per request the held-cup clearance of both chunks in the fine ESDF and the TCP height.
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I vis_avoid_trajectory.py trial [scene_seq]"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vis_common as V   # noqa: E402
V.style(plt)
trial = sys.argv[1]; ep, a, b = V.TRIALS[trial]; scene = int(sys.argv[2]) if len(sys.argv) > 2 else a
E = 8
zs, s0 = V.rec(scene); P = zs["filtered_cloud"][:, :3]
mb = (P[:, 2] > V.TZ + 0.17) & (P[:, 2] < V.TZ + 0.26) & (P[:, 1] > 0.15) & (P[:, 1] < 0.27) & (P[:, 0] > 0.55) & (P[:, 0] < 0.75)
bot = np.median(P[mb, :2], 0)
isb = (np.linalg.norm(P[:, :2] - bot, axis=1) < 0.045) & (P[:, 2] > V.TZ + 0.01)
seqs, R, F, clr, held = [], [], [], [], []
for seq in range(a, b + 1):
    z, s = V.rec(seq); q0 = V.q_full(seq)
    ref, fin = z["reference_chunk"][:E, :7].astype(float), z["refined_chunk"][:E, :7].astype(float)
    hold = any(r.get("action") == "hold" for r in (s.get("verdict") or {}).get("reasons", []))
    tr, tf, cr, cf = [], [], np.inf, np.inf
    Hs = z["held_local_spheres"] if "held_local_spheres" in z.files and z["held_local_spheres"].size else None
    G, o, vs = z["esdf_distance"].astype(np.float32), z["esdf_origin"], float(z["esdf_voxel_size"])
    for k in range(E):
        for rows, acc, which in ((ref, tr, "r"), (fin, tf, "f")):
            q = q0.copy(); q[V.L] = rows[k]; t, T = V.tcp(q); acc.append(t)
            if Hs is not None:
                S = (T[:3, :3] @ Hs[:, :3].T).T + T[:3, 3]; c = float((V.esdf_lookup(G, o, vs, S) - Hs[:, 3]).min())
                if which == "r": cr = min(cr, c)
                else: cf = min(cf, c)
    seqs.append(seq); R.append(np.array(tr)); F.append(None if hold else np.array(tf)); clr.append((cr, cf if not hold else np.nan)); held.append(Hs is not None)
fig = plt.figure(figsize=(13, 7.4)); gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
for j, (ix, iy, xl, yl, ttl) in enumerate(((1, 2, "y (m)", "height above table (m)", "side view"), (1, 0, "y (m)", "x (m)", "top view"))):
    ax = fig.add_subplot(gs[0, j])
    zoff = V.TZ if iy == 2 else 0
    m = (P[:, 2] > V.TZ + 0.005) & ~isb & (np.abs(P[:, 0] - bot[0]) < 0.12 if iy == 2 else True)
    ax.scatter(P[m, ix], P[m, iy] - zoff, s=1, color="#c9c8c0", lw=0)
    ax.scatter(P[isb, ix], P[isb, iy] - zoff, s=3, color="#3d3c38", lw=0, label="bottle")
    for i, (r, f) in enumerate(zip(R, F)):
        ax.plot(r[:, ix], r[:, iy] - zoff, color=V.C["pol"], lw=1.6, alpha=0.9, label="policy chunk (8 rows)" if i == 0 else None)
        if f is not None:
            ax.plot(f[:, ix], f[:, iy] - zoff, color=V.C["ag"], lw=1.6, alpha=0.9, label="executed by AG3S-VLA" if i == 0 else None)
    ax.set_aspect("equal"); ax.invert_xaxis(); ax.set_xlabel(xl); ax.set_ylabel(yl)
    if iy == 2:
        ax.set_ylim(-0.02, 0.42)
    else:
        ax.set_ylim(0.45, 0.9)
    ax.set_xlim(0.55, -0.25); ax.legend(frameon=False, fontsize=7, loc="upper right", markerscale=3)
ax = fig.add_subplot(gs[1, 0]); c = np.array(clr) * 1000; x = np.array(seqs) - a
hm = np.array(held)
ax.plot(x[hm], c[hm, 0], "-o", color=V.C["pol"], ms=3, lw=1.6, label="policy chunk"); ax.plot(x[hm], c[hm, 1], "-o", color=V.C["ag"], ms=3, lw=1.6, label="executed by AG3S-VLA")
ax.axhline(0, color=V.C["ink"], lw=0.8); ax.set_xlabel("request in the trial"); ax.set_ylabel("held-cup clearance (mm)")
ax.legend(frameon=False, fontsize=8)
ax = fig.add_subplot(gs[1, 1])
ax.plot(x, [100 * (r[:, 2].max() - V.TZ) for r in R], "-o", color=V.C["pol"], ms=3, lw=1.6, label="policy chunk")
ax.plot(x, [np.nan if f is None else 100 * (f[:, 2].max() - V.TZ) for f in F], "-o", color=V.C["ag"], ms=3, lw=1.6, label="executed by AG3S-VLA")
ax.set_xlabel("request in the trial"); ax.set_ylabel("max TCP height above table (cm)"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); out = os.path.join(V.FIG, f"v3_avoid_trajectory_{trial[-6:]}.png"); fig.savefig(out, dpi=150); plt.close(fig)
print(out, "bottle", np.round(bot, 3), "bottle pts", int(isb.sum()))
