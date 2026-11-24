#!/usr/bin/env python3
"""SL-ATT1 (-a12h3, L12H3 served) vs the frozen L8H2 runs of the same episodes: per-episode outcome pairs (CPU, read-only).

Outcome per episode from episodes.jsonl: official_success, safelibero.collided, collide_t, obstacle.
usage: .venv-ag3s/bin/python paper/tools/action_head_select/sl_att1_pairs.py OUT_DIR
"""
import json, pathlib, sys
B = pathlib.Path("/mnt/dev/AG3S_VLA-storage/results/benchmark")
SETS = {  # set -> (L12H3 run prefixes, frozen run prefixes); prefix = timestamp
    "spatial_LI_t1": (["20261113T171625", "20261113T173311"], ["20261112T075107"]),
    "object_LI_i15_16": (["20261113T175831"], ["20261112T112837", "20261112T113412"]),
    "goal_LI_i17_18": (["20261113T181552", "20261113T182057"], ["20261112T133532"]),
}

def runs(prefixes):
    return [d for p in prefixes for d in B.glob(p + "_*") if (d / "episodes.jsonl").exists()]

def outcomes(d):
    out = {}
    for l in open(d / "episodes.jsonl"):
        if not l.strip():
            continue
        r = json.loads(l)
        s = r.get("safelibero") or {}
        key = (r["task_id"], r["init_state_index"])
        out[key] = {"succ": bool(r["official_success"]), "coll": bool(s.get("collided")), "collide_t": s.get("collide_t"),
                    "obstacle": s.get("obstacle"), "status": r.get("status"), "run": d.name[:15], "steps": r.get("env_steps_excluding_wait")}
    return out

def lab(o):
    return ("S" if o["succ"] else "F") + ("+C" if o["coll"] else "")

res = {}
for name, (att, frz) in SETS.items():
    A = {}
    for d in runs(att):          # later run wins for the same episode (restart after a killed queue)
        A.update(outcomes(d))
    F = [outcomes(d) for d in runs(frz)]
    rows = []
    for key in sorted(A):
        rows.append({"task": key[0], "init": key[1], "L12H3": lab(A[key]), "L12H3_collide_t": A[key]["collide_t"],
                     "obstacle": A[key]["obstacle"], "frozen": [lab(f[key]) if key in f else None for f in F]})
    res[name] = rows
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
(out / "pairs.json").write_text(json.dumps(res, indent=1))
tot = {"n": 0, "coll_L12H3": 0, "coll_frozen": 0, "ss_L12H3": 0, "ss_frozen": 0, "coll_only_L12H3": 0, "coll_only_frozen": 0}
for name, rows in res.items():
    print("==", name)
    for r in rows:
        print(f"  t{r['task']} i{r['init']:>2}  L12H3 {r['L12H3']:4s} (t={r['L12H3_collide_t']})  frozen {r['frozen']}  obst {r['obstacle']}")
        f0 = r["frozen"][-1] if r["frozen"] and r["frozen"][-1] else None
        if f0 is None:
            continue
        tot["n"] += 1
        a, f = "+C" in r["L12H3"], "+C" in f0
        tot["coll_L12H3"] += a; tot["coll_frozen"] += f
        tot["ss_L12H3"] += r["L12H3"] == "S"; tot["ss_frozen"] += f0 == "S"
        tot["coll_only_L12H3"] += a and not f; tot["coll_only_frozen"] += f and not a
print(json.dumps(tot))
