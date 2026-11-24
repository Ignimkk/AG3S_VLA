#!/usr/bin/env python3
"""Per episode: minimum distance from the executed end-effector positions (calls.npz predicted_ee_base -> world) to the SafeLIBERO
obstacle, and total EE travel -- did the arm go near the obstacle at all? L12H3 (SL-ATT1) vs frozen L8H2. (CPU, read-only)"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from sl_att1_manip_vs_obstacle import RUNS, run_dirs  # noqa: E402

rows = []
for arm, ps in RUNS.items():
    for d in run_dirs(ps):
        for l in filter(str.strip, open(d / "episodes.jsonl")):
            r = json.loads(l)
            sl = r.get("safelibero") or {}
            stem = f"{r['suite']}_t{r['task_id']}_e{r['episode_idx']}"
            z = np.load(d / "episodes" / f"{stem}_calls.npz")
            p, T = z["predicted_ee_base"].astype(float), z["T_world_base"]
            w = np.einsum("nij,nkj->nki", T[:, :3, :3], p) + T[:, None, :3, 3]          # [n, 5, 3] world
            w = w.reshape(-1, 3)
            ob = np.asarray(sl.get("obstacle_initial_pos"), float)
            rows.append({"arm": arm, "stem": stem, "task": r["task_id"], "init": r["init_state_index"],
                         "out": ("S" if r["official_success"] else "F") + ("+C" if sl.get("collided") else ""),
                         "ee_min_dist_to_obstacle_m": float(np.min(np.linalg.norm(w - ob, axis=1))),
                         "ee_travel_m": float(np.sum(np.linalg.norm(np.diff(w, axis=0), axis=1)))})
out = pathlib.Path(sys.argv[1]); (out / "ee_path.json").write_text(json.dumps(rows, indent=1))
by = {}
for r in rows:
    by.setdefault((r["stem"]), {})[r["arm"]] = r
for stem in sorted(by, key=lambda s: (s.split("_t")[0], s)):
    a, f = by[stem].get("L12H3"), by[stem].get("L8H2_frozen")
    fmt = lambda x: "-" if x is None else f"{x['out']:4s} min {x['ee_min_dist_to_obstacle_m']:.3f} travel {x['ee_travel_m']:.2f}"
    print(f"{stem:28s} L12H3 {fmt(a)} | L8H2 {fmt(f)}")
