"""V4 (CPU, 2026-11-23): 3D scene at one carrying request -- fused cloud (obstacles gray, bottle dark), the robot's hand constraint
spheres, and the held-cup spheres over the 8 executed rows of the policy chunk (orange) and of the AG3S-VLA chunk (blue), each
sphere coloured by whether it penetrates the fine ESDF.
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I vis_scene_3d.py seq [elev azim]"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vis_common as V   # noqa: E402
V.style(plt)
seq = int(sys.argv[1]); el, az = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (18, -125)
z, s = V.rec(seq); q0 = V.q_full(seq); E = 8
P = z["filtered_cloud"][:, :3]; Hs = z["held_local_spheres"]
G, o, vs = z["esdf_distance"].astype(np.float32), z["esdf_origin"], float(z["esdf_voxel_size"])
names = np.array(s["sphere_link_names"]); hand = np.isin(names, ["ee_left", "ee_finger_l1", "ee_finger_l2"])
def spheres(rows):
    out = []
    for k in range(E):
        q = q0.copy(); q[V.L] = rows[k]; _, T = V.tcp(q); S = (T[:3, :3] @ Hs[:, :3].T).T + T[:3, 3]
        out.append((S, V.esdf_lookup(G, o, vs, S) - Hs[:, 3]))
    return out
pol = spheres(z["reference_chunk"][:E, :7].astype(float)); ag = spheres(z["refined_chunk"][:E, :7].astype(float))
c = np.r_[pol[-1][0].mean(0)]
m = (np.linalg.norm(P[:, :2] - c[:2], axis=1) < 0.28) & (P[:, 2] > V.TZ + 0.005)
fig = plt.figure(figsize=(11, 5.2))
for j, (title, sets) in enumerate((("policy chunk (π0.5)", pol), ("executed chunk (AG3S-VLA)", ag))):
    ax = fig.add_subplot(1, 2, j + 1, projection="3d")
    mb = (P[:, 2] > V.TZ + 0.17) & (P[:, 2] < V.TZ + 0.26) & (P[:, 1] > 0.15) & (P[:, 1] < 0.27) & (P[:, 0] > 0.55) & (P[:, 0] < 0.75)
    isb = (np.linalg.norm(P[:, :2] - np.median(P[mb, :2], 0), axis=1) < 0.045) & (P[:, 2] > V.TZ + 0.01) if mb.sum() > 10 else np.zeros(len(P), bool)
    ax.scatter(P[m & ~isb, 0], P[m & ~isb, 1], P[m & ~isb, 2] - V.TZ, s=1.2, color="#b9b8b0", alpha=0.55, lw=0)
    ax.scatter(P[isb, 0], P[isb, 1], P[isb, 2] - V.TZ, s=3, color="#3d3c38", alpha=0.9, lw=0)
    u, v = np.mgrid[0:2 * np.pi:12j, 0:np.pi:7j]
    for k, (S, cl) in enumerate(sets):
        for cc, rr, d in zip(S, Hs[:, 3], cl):
            col = "#d62728" if d < -0.001 else (V.C["pol"] if j == 0 else V.C["ag"])
            ax.plot_wireframe(cc[0] + rr * np.cos(u) * np.sin(v), cc[1] + rr * np.sin(u) * np.sin(v), cc[2] - V.TZ + rr * np.cos(v),
                              color=col, lw=0.35, alpha=0.25 + 0.6 * (k == E - 1))
    hc = z["sphere_centres"][hand]
    ax.scatter(hc[:, 0], hc[:, 1], hc[:, 2] - V.TZ, s=4, color=V.C["ink"], alpha=0.6)
    n_pen = sum(int((cl < -0.001).sum()) for _, cl in sets)
    ax.view_init(el, az); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("height above table (m)")
    ax.set_xlim(c[0] - 0.2, c[0] + 0.2); ax.set_ylim(c[1] - 0.2, c[1] + 0.2); ax.set_zlim(0, 0.4); ax.set_box_aspect((1, 1, 1))
fig.tight_layout(); out = os.path.join(V.FIG, f"v4_scene_3d_{seq}.png"); fig.savefig(out, dpi=150); plt.close(fig); print(out)
