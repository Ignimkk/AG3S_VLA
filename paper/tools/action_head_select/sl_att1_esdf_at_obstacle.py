#!/usr/bin/env python3
"""At the last server chunk before collide_t: ESDF distance at the SafeLIBERO obstacle's position and the nearest robot/held
sphere clearance -- was the obstacle in the collision world, and how close did the plan say it would pass? (CPU, read-only)"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from sl_att1_manip_vs_obstacle import RUNS, run_dirs  # noqa: E402


def esdf_at(z, p_base):
    o, n, v = z["esdf_origin"], z["esdf_shape"], float(z["esdf_voxel_size"])
    idx = np.floor((p_base - o) / v).astype(int)
    if np.any(idx < 0) or np.any(idx >= n):
        return None
    return float(z["esdf_distance"][tuple(idx)])


rows = []
for arm, ps in RUNS.items():
    for d in run_dirs(ps):
        chunks = {}
        for f in sorted((d / "server_constraints").glob("run_*/chunk_*.npz")):
            z = np.load(f, allow_pickle=True)
            s = json.loads(str(z["summary_json"]))
            chunks.setdefault((s.get("policy_seed") or {}).get("episode"), []).append((s["t_step"], f))
        for l in filter(str.strip, open(d / "episodes.jsonl")):
            r = json.loads(l)
            sl = r.get("safelibero") or {}
            if not sl.get("collided"):
                continue
            stem = f"{r['suite']}_t{r['task_id']}_e{r['episode_idx']}"
            calls = [json.loads(c) for c in filter(str.strip, open(d / "episodes" / f"{stem}_calls.jsonl"))]
            code = next(c["policy_seed"] for c in calls if c.get("policy_seed") is not None)
            seq2obs = {c["seq"]: c["obs_index"] for c in calls}
            Twb = np.load(d / "episodes" / f"{stem}_calls.npz")["T_world_base"]
            cand = [(seq2obs[t], f, t) for t, f in chunks.get(code, []) if t in seq2obs and seq2obs[t] <= sl["collide_t"]]
            obs, f, t = max(cand)
            k = sorted(seq2obs).index(t)
            p_base = (np.linalg.inv(Twb[k]) @ np.r_[np.asarray(sl["obstacle_initial_pos"], float), 1.0])[:3]
            z = np.load(f, allow_pickle=True)
            s = json.loads(str(z["summary_json"]))
            # nearest planned sphere to the obstacle centre, over the 10 planned rows (sphere centres of row 0 + clearance)
            sc = z["sphere_centres"]
            dmin = float(np.min(np.linalg.norm(sc - p_base, axis=1)))
            rows.append({"arm": arm, "stem": stem, "collide_t": sl["collide_t"], "chunk_obs": obs, "obstacle": sl["obstacle"],
                         "esdf_at_obstacle_m": esdf_at(z, p_base), "esdf_max": s.get("esdf_max_distance"),
                         "clearance_min_mm": s.get("clearance_min_mm"), "nearest_sphere_to_obstacle_centre_m": dmin,
                         "verdict": s.get("verdict") if not isinstance(s.get("verdict"), dict) else s["verdict"].get("kind")})
out = pathlib.Path(sys.argv[1]); (out / "esdf_at_obstacle.json").write_text(json.dumps(rows, indent=1, default=float))
for r in rows:
    e = r["esdf_at_obstacle_m"]
    print(f"{r['arm']:12s} {r['stem']:28s} coll@{r['collide_t']:>3} chunk@{r['chunk_obs']:>3} esdf@obst {e if e is None else round(e,3)} "
          f"clear_min {r['clearance_min_mm']} near_sphere {round(r['nearest_sphere_to_obstacle_centre_m'],3)} {r['obstacle']}")
