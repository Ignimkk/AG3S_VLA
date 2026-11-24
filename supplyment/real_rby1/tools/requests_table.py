"""Real RB-Y1 AG3S-VLA (cup -> basket, 500 ml bottle on the carry path), 2026-11-21 final configuration:
per request of every AG3S trial, what the policy chunk would do and what AG3S executed (CPU, records only).

Per request (server record `constraints/run_0000/chunk_<seq-1>.npz`, bridge request `ep<k>_requests/req<seq>.npz`):
  safe (False = HOLD), grasp state, deflection = max |refined - reference| over the executed rows (rad),
  TCP (ee_left - 10 cm) lift = max over executed rows of refined z - reference z (cm),
  held-object clearance to the field: min over executed rows of fine ESDF at the held spheres - r, for the policy chunk (reference) and
  for the executed chunk (refined); held spheres = the attached spheres in the hand frame (`held_local_spheres`) moved with ee_left,
  bottle: centre from the head cloud of the first request (points 17-25 cm above the table left of the basket).
usage: /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -I requests_table.py
"""
import csv, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "data")
WT = "/mnt/dev/AG3S_VLA-rby1real"
sys.path.insert(0, WT + "/outputs/2026-11-20_rby1_real_basket_left_ag3s")
import depth_candidates as D
TZ = 0.7131
RUN = "/mnt/dev/AG3S_VLA-storage/results/benchmark/20261121T161755+0900_77c8da7b2221_rby1real-ag3s-basket_left_full-on-sdm/constraints/run_0000"
BL = WT + "/outputs/2026-11-21_rby1_real_basket_left_live2/bridge_logs"
EXEC = 8
#: client rollout -> bridge episode (start times, KST = folder UTC + 9 h) and its seq range (bridge_20261121_161916.jsonl)
TRIALS = {"20261121_072751": (4, 41, 67), "20261121_072958": (5, 68, 90), "20261121_073149": (6, 91, 114),
          "20261121_073505": (8, 131, 159), "20261121_073934": (10, 179, 198), "20261121_074153": (11, 199, 220),
          "20261121_074342": (12, 221, 238), "20261121_074518": (13, 239, 261)}
L = [D.names.index(f"left_arm_{k}") for k in range(7)]
fs = sorted(glob.glob(RUN + "/chunk_*.npz"))


def esdf_at(z, S):
    G = z["esdf_distance"].astype(np.float32); o = z["esdf_origin"]; vs = float(z["esdf_voxel_size"])
    ijk = np.floor((S - o) / vs).astype(int); ok = np.all((ijk >= 0) & (ijk < np.array(G.shape)), -1)
    out = np.full(S.shape[:-1], np.inf); out[ok] = G[tuple(ijk[ok].T)]; return out


def tcp_and_T(q):
    T = D.chain.link_pose(q, "ee_left"); return (T @ np.array([0, 0, -0.10, 1.0]))[:3], T


rows = []
for trial, (ep, a, b) in TRIALS.items():
    P0 = np.load(fs[a - 1], allow_pickle=True)["raw_cloud"][:, :3]
    mb = (P0[:, 2] > TZ + 0.17) & (P0[:, 2] < TZ + 0.25) & (P0[:, 1] > 0.15) & (P0[:, 1] < 0.27) & (P0[:, 0] > 0.55) & (P0[:, 0] < 0.75)
    bot = np.median(P0[mb, :2], 0) if mb.sum() > 10 else np.array([np.nan, np.nan])
    for seq in range(a, b + 1):
        z = np.load(fs[seq - 1], allow_pickle=True); s = json.loads(str(z["summary_json"]))
        rq = f"{BL}/ep{ep:03d}_requests/req{seq:05d}.npz"
        q0 = np.asarray(np.load(rq)["raw__joints24"], float)[D.keep]
        ref, fin = z["reference_chunk"][:EXEC, :7].astype(float), z["refined_chunk"][:EXEC, :7].astype(float)
        v = s.get("verdict") or {}; safe = not any(r.get("action") == "hold" for r in v.get("reasons", []))
        kinds = "|".join(r.get("kind", "") for r in v.get("reasons", []))
        Tr, Tf, Rr, Rf = [], [], [], []
        for k in range(EXEC):
            qa = q0.copy(); qa[L] = ref[k]; t, T = tcp_and_T(qa); Tr.append(t); Rr.append(T)
            qb = q0.copy(); qb[L] = fin[k]; t, T = tcp_and_T(qb); Tf.append(t); Rf.append(T)
        Tr, Tf = np.array(Tr), np.array(Tf)
        cl_ref = cl_fin = worst_xy_to_bottle = worst_z = np.nan
        if "held_local_spheres" in z.files and z["held_local_spheres"].size:
            H = z["held_local_spheres"]; c_loc, r = H[:, :3], H[:, 3]
            Sr = np.array([(T[:3, :3] @ c_loc.T).T + T[:3, 3] for T in Rr]); Sf = np.array([(T[:3, :3] @ c_loc.T).T + T[:3, 3] for T in Rf])
            er = esdf_at(z, Sr) - r[None]; cl_ref = float(er.min()); cl_fin = float((esdf_at(z, Sf) - r[None]).min())
            kk, jj = np.unravel_index(np.argmin(er), er.shape)          # where the policy chunk's held object is deepest
            worst_xy_to_bottle = float(np.linalg.norm(Sr[kk, jj, :2] - bot)) if np.isfinite(bot).all() else np.nan
            worst_z = float(Sr[kk, jj, 2] - TZ)
        dbot = float(np.min(np.linalg.norm(Tf[:, :2] - bot, axis=1))) if np.isfinite(bot).all() else np.nan
        rows.append(dict(trial=trial, bridge_ep=ep, seq=seq, safe=int(safe), reasons=kinds,
                         grasp=(s.get("grasp") or {}).get("state"), held=int("held_local_spheres" in z.files and z["held_local_spheres"].size > 0),
                         deflect_rad=round(float(np.abs(fin - ref).max()), 4), tcp_lift_cm=round(100 * float((Tf[:, 2] - Tr[:, 2]).max()), 2),
                         tcp_shift_cm=round(100 * float(np.linalg.norm(Tf - Tr, axis=1).max()), 2),
                         held_clear_policy_mm=round(1000 * cl_ref, 1), held_clear_ag3s_mm=round(1000 * cl_fin, 1),
                         policy_worst_sphere_to_bottle_axis_cm=round(100 * worst_xy_to_bottle, 1), policy_worst_sphere_z_cm=round(100 * worst_z, 1),
                         tcp_to_bottle_xy_cm=round(100 * dbot, 1), tcp_z_above_table_cm=round(100 * float(Tf[:, 2].max() - TZ), 1),
                         bottle_x=round(float(bot[0]), 3), bottle_y=round(float(bot[1]), 3)))
with open(os.path.join(OUT, "ag3s_requests_final.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "requests")
for t in TRIALS:
    R = [r for r in rows if r["trial"] == t]
    hit = [r for r in R if r["held"] and r["held_clear_policy_mm"] < 0 and r["policy_worst_sphere_to_bottle_axis_cm"] < 10]
    print(t, f"req {len(R)} HOLD {sum(1 - r['safe'] for r in R)} | held reqs {sum(r['held'] for r in R)}, policy chunk into the bottle {len(hit)}, "
          f"of which AG3S cleared {sum(r['safe'] and r['held_clear_ag3s_mm'] >= -1 for r in hit)} | max lift {max(r['tcp_lift_cm'] for r in R):.1f} cm, max shift {max(r['tcp_shift_cm'] for r in R):.1f} cm")
