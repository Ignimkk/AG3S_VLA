#!/usr/bin/env python3
"""Did TrajOpt's own plan predict the arm-link contact? For each collided episode: over the server chunks in the 20 env steps before
collide_t, the minimum planned clearance (clearance[10 rows, spheres], mm in the record -> here as stored) of the spheres on the link
that touched the obstacle (contacts json), plus the plan status. (CPU, read-only)"""
import glob, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from sl_att1_manip_vs_obstacle import RUNS, run_dirs  # noqa: E402
OUT = pathlib.Path(sys.argv[1])
touch = {}
for f in glob.glob(str(OUT / "contacts_*.json")) + [str(OUT / "contacts.json")]:
    if pathlib.Path(f).exists():
        for e in json.loads(pathlib.Path(f).read_text()):
            links = sorted({h["other"] for fr in e["frames"] for h in fr["contacts"] if h["other"].startswith(("robot0_", "gripper0_"))})
            touch[(e["run"].split("/")[-1][:15], e["stem"])] = links
rows = []
for arm, ps in RUNS.items():
    for d in run_dirs(ps):
        chunks = {}
        for f in sorted((d / "server_constraints").glob("run_*/chunk_*.npz")):
            z = np.load(f, allow_pickle=True)
            s = json.loads(str(z["summary_json"]))
            chunks.setdefault((s.get("policy_seed") or {}).get("episode"), []).append((s["t_step"], f))
        for l in filter(str.strip, open(d / "episodes.jsonl")):
            r = json.loads(l); sl = r.get("safelibero") or {}
            if not sl.get("collided"):
                continue
            stem = f"{r['suite']}_t{r['task_id']}_e{r['episode_idx']}"
            links = touch.get((d.name[:15], stem))
            calls = [json.loads(c) for c in filter(str.strip, open(d / "episodes" / f"{stem}_calls.jsonl"))]
            code = next(c["policy_seed"] for c in calls if c.get("policy_seed") is not None)
            s2o = {c["seq"]: c["obs_index"] for c in calls}
            want = [f for t, f in chunks.get(code, []) if t in s2o and sl["collide_t"] - 20 <= s2o[t] <= sl["collide_t"]]
            best, stat = None, []
            for f in want:
                z = np.load(f, allow_pickle=True); s = json.loads(str(z["summary_json"]))
                names = [str(x) for x in s.get("sphere_link_names") or []]
                cl = z["clearance"]
                sel = [i for i, n in enumerate(names) if links and any(n.replace("panda_", "") in L.replace("robot0_", "") for L in links)]
                if sel:
                    v = float(np.min(cl[:, sel])); best = v if best is None else min(best, v)
                stat.append((s.get("to") or {}).get("status") if isinstance(s.get("to"), dict) else None)
            rows.append({"arm": arm, "stem": stem, "collide_t": sl["collide_t"], "touched": links,
                         "min_planned_clearance_touched_link": best, "n_chunks": len(want), "to_status": stat})
(OUT / "link_clearance.json").write_text(json.dumps(rows, indent=1))
for r in rows:
    print(f"{r['arm']:12s} {r['stem']:28s} coll@{r['collide_t']:>3} touched {r['touched']} planned_min_clear {r['min_planned_clearance_touched_link']} status {r['to_status']}")
