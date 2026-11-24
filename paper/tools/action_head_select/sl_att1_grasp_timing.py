#!/usr/bin/env python3
"""Per episode: first obs_index with grasp state 'latched', collide_t, outcome -- L12H3 (SL-ATT1) vs frozen (CPU, read-only)."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from sl_att1_pairs import SETS, runs, B  # noqa: E402

def ep_info(d):
    out = {}
    for l in open(d / "episodes.jsonl"):
        if not l.strip():
            continue
        r = json.loads(l)
        stem = f"{r['suite']}_t{r['task_id']}_e{r['episode_idx']}"
        f = d / "episodes" / f"{stem}_calls.jsonl"
        latch, states = None, []
        if f.exists():
            for c in map(json.loads, filter(str.strip, open(f))):
                st = (c.get("grasp") or {}).get("state")
                states.append(st)
                if st == "latched" and latch is None:
                    latch = c["obs_index"]
        s = r.get("safelibero") or {}
        out[(r["task_id"], r["init_state_index"])] = {
            "out": ("S" if r["official_success"] else "F") + ("+C" if s.get("collided") else ""),
            "collide_t": s.get("collide_t"), "first_latch": latch, "n_calls": len(states),
            "steps": r.get("env_steps_excluding_wait")}
    return out

res = {}
for name, (att, frz) in SETS.items():
    A, F = {}, {}
    for d in runs(att):
        A.update(ep_info(d))
    for d in runs(frz):
        F.update(ep_info(d))
    res[name] = [{"task": k[0], "init": k[1], "L12H3": A[k], "frozen": F.get(k)} for k in sorted(A)]
    print("==", name)
    for r in res[name]:
        a, f = r["L12H3"], r["frozen"] or {}
        print(f"  t{r['task']} i{r['init']:>2}  L12H3 {a['out']:4s} latch@{a['first_latch']} coll@{a['collide_t']} steps {a['steps']}"
              f"   | frozen {f.get('out','-'):4s} latch@{f.get('first_latch')} coll@{f.get('collide_t')} steps {f.get('steps')}")
out = pathlib.Path(sys.argv[1]); (out / "grasp_timing.json").write_text(json.dumps(res, indent=1, default=str))
