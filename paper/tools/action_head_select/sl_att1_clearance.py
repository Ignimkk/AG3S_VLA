#!/usr/bin/env python3
"""Per episode: fraction of server chunks whose planned clearance_min < 0 (TrajOpt's own plan penetrates the ESDF), split by
SafeLIBERO collision outcome and arm. (CPU, read-only)"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from sl_att1_manip_vs_obstacle import RUNS, run_dirs  # noqa: E402

rows = []
for arm, ps in RUNS.items():
    for d in run_dirs(ps):
        cl = {}
        for f in sorted((d / "server_constraints").glob("run_*/chunk_*.npz")):
            s = json.loads(str(np.load(f, allow_pickle=True)["summary_json"]))
            v = s.get("clearance_min_mm")
            if v is not None:
                cl.setdefault((s.get("policy_seed") or {}).get("episode"), []).append(float(v))
        for l in filter(str.strip, open(d / "episodes.jsonl")):
            r = json.loads(l)
            stem = f"{r['suite']}_t{r['task_id']}_e{r['episode_idx']}"
            code = next(json.loads(c)["policy_seed"] for c in filter(str.strip, open(d / "episodes" / f"{stem}_calls.jsonl"))
                        if json.loads(c).get("policy_seed") is not None)
            v = np.asarray(cl.get(code, []))
            rows.append({"arm": arm, "stem": stem, "collided": bool((r.get("safelibero") or {}).get("collided")),
                         "n": int(v.size), "frac_neg": float((v < 0).mean()) if v.size else None,
                         "frac_below_m20mm": float((v < -20).mean()) if v.size else None,
                         "min_mm": float(v.min()) if v.size else None})
out = pathlib.Path(sys.argv[1]); (out / "clearance.json").write_text(json.dumps(rows, indent=1))
for arm in RUNS:
    for c in (True, False):
        g = [r for r in rows if r["arm"] == arm and r["collided"] == c and r["n"]]
        if g:
            print(f"{arm:12s} collided={c!s:5s} eps {len(g):2d}  mean frac(clear<0) {np.mean([r['frac_neg'] for r in g]):.2f}  "
                  f"mean frac(clear<-20mm) {np.mean([r['frac_below_m20mm'] for r in g]):.2f}  median min {np.median([r['min_mm'] for r in g]):.0f} mm")
