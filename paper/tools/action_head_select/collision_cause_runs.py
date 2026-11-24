#!/usr/bin/env python3
"""Frozen-version collision causes over a list of run dirs (CPU, read-only). Needs contacts_<ts>.json (gtto_collision_contacts.py) in OUT.
Per collided episode: what touched the obstacle (robot link / gripper / held object / nothing), the touched link's minimum planned
clearance in the server chunks of the 20 env steps before collide_t, TrajOpt status, and whether AG3S's manipulated object sat on the
obstacle (<= 8 cm) -- i.e. exempted it.
usage: .venv-ag3s/bin/python collision_cause_runs.py OUT RUN_DIR_LIST_FILE"""
import json, pathlib, sys, collections
import numpy as np
OUT, LST = pathlib.Path(sys.argv[1]), sys.argv[2]
runs = [pathlib.Path(l.strip()) for l in open(LST) if l.strip()]
rows = []
for d in runs:
    cj = OUT / f"contacts_{d.name[:15]}.json"
    touch = {}
    if cj.exists():
        for e in json.loads(cj.read_text()):
            touch[e["stem"]] = sorted({h["other"] for fr in e["frames"] for h in fr["contacts"]})
    chunks = {}
    for f in sorted((d / "server_constraints").glob("run_*/chunk_*.npz")):
        s = json.loads(str(np.load(f, allow_pickle=True)["summary_json"]))
        chunks.setdefault((s.get("policy_seed") or {}).get("episode"), []).append((s["t_step"], f))
    for l in filter(str.strip, open(d / "episodes.jsonl")):
        r = json.loads(l); sl = r.get("safelibero") or {}
        if not sl.get("collided"):
            continue
        stem = f"{r['suite']}_t{r['task_id']}_e{r['episode_idx']}"
        calls = [json.loads(c) for c in filter(str.strip, open(d / "episodes" / f"{stem}_calls.jsonl"))]
        code = next((c["policy_seed"] for c in calls if c.get("policy_seed") is not None), None)
        s2o = {c["seq"]: c["obs_index"] for c in calls}
        Twb = np.load(d / "episodes" / f"{stem}_calls.npz")["T_world_base"]
        obst = np.asarray(sl.get("obstacle_initial_pos"), float)
        others = touch.get(stem)
        links = [o for o in (others or []) if o.startswith("robot0_link")]
        grip = [o for o in (others or []) if o.startswith("gripper0_")]
        held = [o for o in (others or []) if not o.startswith(("robot0_", "gripper0_", "mount0_", "table")) and o != "table"]
        kind = ("not replayed" if others is None else "robot link" if links else "gripper" if grip else
                "object" if held else "no contact")
        want = [(s2o[t], f) for t, f in chunks.get(code, []) if t in s2o and sl["collide_t"] - 20 <= s2o[t] <= sl["collide_t"]]
        best, stat, mdist = None, [], []
        for obs, f in want:
            z = np.load(f, allow_pickle=True); s = json.loads(str(z["summary_json"]))
            names = [str(x) for x in s.get("sphere_link_names") or []]
            sel = [i for i, n in enumerate(names) if any(n.replace("panda_", "") == L.replace("robot0_", "") for L in links)]
            if sel:
                v = float(np.min(z["clearance"][:, sel])); best = v if best is None else min(best, v)
            stat.append((s.get("to") or {}).get("status") if isinstance(s.get("to"), dict) else None)
            c = (s.get("manipulated") or {}).get("centroid")
            if c is not None:
                k = sorted(s2o).index(next(t for t in s2o if s2o[t] == obs))
                w = Twb[k] @ np.r_[np.asarray(c, float), 1.0]
                mdist.append(float(np.linalg.norm(w[:3] - obst)))
        rows.append({"run": d.name[:15], "stem": stem, "collide_t": sl["collide_t"], "disp_mm": 1000 * float(sl.get("max_displacement_m") or 0),
                     "touched": others, "kind": kind, "min_planned_clearance_touched_link_m": best, "to_status": stat,
                     "manip_min_dist_to_obstacle_m": min(mdist) if mdist else None})
(OUT / "frozen_collision_cause.json").write_text(json.dumps(rows, indent=1))
print(len(rows), "collided episodes")
print(collections.Counter(r["kind"] for r in rows))
lk = [r for r in rows if r["kind"] == "robot link"]
neg = [r for r in lk if r["min_planned_clearance_touched_link_m"] is not None and r["min_planned_clearance_touched_link_m"] < 0]
print(f"robot-link contacts {len(lk)}: planned clearance of touched link < 0 in {len(neg)}; "
      f"exempted (manip <= 8 cm of obstacle) {sum(1 for r in rows if r['manip_min_dist_to_obstacle_m'] is not None and r['manip_min_dist_to_obstacle_m'] <= 0.08)}")
for r in rows:
    m = r["min_planned_clearance_touched_link_m"]
    print(f"{r['run']} {r['stem']:28s} coll@{r['collide_t']:>3} {r['disp_mm']:6.1f}mm {r['kind']:11s} {r['touched']} "
          f"clear {None if m is None else round(m, 3)} manip {None if r['manip_min_dist_to_obstacle_m'] is None else round(r['manip_min_dist_to_obstacle_m'], 3)}")
