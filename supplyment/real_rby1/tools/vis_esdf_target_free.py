"""V2 (CPU, 2026-11-23): target-removed distance field among similar cups. One request before the grasp: the fine ESDF (5 mm) the server
built from the fused cloud (all surfaces) and the target-free layer it uses for the grasping hand (target cup's voxels removed,
neighbouring cups kept), as horizontal slices at cup height, with the removed / kept voxels the server recorded
(`target_free_removed_ijk` / `target_free_nontarget_kept_ijk`) and a 3D view of the cloud by role.
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I vis_esdf_target_free.py seq [z_above_table_cm]"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vis_common as V   # noqa: E402
V.style(plt)
seq = int(sys.argv[1]); zc = float(sys.argv[2]) / 100 if len(sys.argv) > 2 else 0.06
z, s = V.rec(seq)
o, vs = z["esdf_origin"], float(z["esdf_voxel_size"]); G = z["esdf_distance"].astype(np.float32); Gf = z["esdf_free_distance"].astype(np.float32)
k = int(round((V.TZ + zc - o[2]) / vs))
T = z["target_points"][:, :3]; tc = T.mean(0)
rem = z["target_free_removed_ijk"].astype(int); kept = z["target_free_nontarget_kept_ijk"].astype(int)
to = z["target_free_trace_origin"]; tv = float(z["target_free_trace_voxel_size"])
pr = rem * tv + to + tv / 2; pk = kept * tv + to + tv / 2
x0, x1, y0, y1 = tc[0] - 0.16, tc[0] + 0.16, tc[1] - 0.20, tc[1] + 0.12
ext = (o[1], o[1] + G.shape[1] * vs, o[0], o[0] + G.shape[0] * vs)       # imshow: rows = x, cols = y
fig = plt.figure(figsize=(13.5, 4.3)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.06, 1.25])
vmax = 0.08
for i, (F, ttl) in enumerate(((G, "full field (all surfaces)"), (Gf, "target-free field (for the grasping hand)"))):
    a = fig.add_subplot(gs[i]); sl = F[:, :, k]
    im = a.imshow(np.clip(sl, 0, vmax), origin="lower", extent=ext, cmap="Blues_r", vmin=0, vmax=vmax, aspect="equal")
    a.contour(np.linspace(ext[0], ext[1], sl.shape[1]), np.linspace(ext[2], ext[3], sl.shape[0]), sl, levels=[0.0025], colors=V.C["ink"], linewidths=0.8)
    if i == 1:   # occupied in the full field, free in the target-free layer, at this slice
        gone = (G[:, :, k] <= 0.0025) & (Gf[:, :, k] > 0.0025)
        ii, jj = np.nonzero(gone)
        a.scatter(o[1] + (jj + 0.5) * vs, o[0] + (ii + 0.5) * vs, s=7, marker="s", color=V.C["tgt"], lw=0, label="target cup surface removed")
        a.legend(frameon=False, fontsize=7, loc="lower left", markerscale=2)
    a.set_xlim(y1, y0); a.set_ylim(x0, x1); a.set_xlabel("y (m)"); a.set_ylabel("x (m)"); a.grid(False)
cb = fig.colorbar(im, cax=fig.add_subplot(gs[2])); cb.set_label("distance (m)")
a = fig.add_subplot(gs[3], projection="3d")
P = z["filtered_cloud"][:, :3]; near = (np.abs(P[:, 0] - tc[0]) < 0.25) & (P[:, 1] > tc[1] - 0.35) & (P[:, 1] < tc[1] + 0.15) & (P[:, 2] > V.TZ + 0.005)
a.scatter(P[near, 0], P[near, 1], P[near, 2] - V.TZ, s=1, color=V.C["obs"], alpha=0.5, label="obstacle surfaces")
a.scatter(T[:, 0], T[:, 1], T[:, 2] - V.TZ, s=4, color=V.C["tgt"], label="target cup (selected by attention)")
a.set_xlabel("x (m)"); a.set_ylabel("y (m)"); a.set_zlabel("height above table (m)"); a.view_init(28, -150); a.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(); out = os.path.join(V.FIG, f"v2_esdf_target_free_{seq}.png"); fig.savefig(out, dpi=150); plt.close(fig)
print(out, "slice k", k, "removed", len(pr), "kept", len(pk), "target pts", len(T), "min full", float(G[:, :, k].min()), "diff voxels", int((np.abs(G - Gf) > 1e-4).sum()))
