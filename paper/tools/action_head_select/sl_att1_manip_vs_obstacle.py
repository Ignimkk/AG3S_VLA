#!/usr/bin/env python3
"""For every SafeLIBERO-collided episode of the SL-ATT1 (L12H3) and frozen (L8H2) runs: in the server records up to collide_t,
how far was AG3S's manipulated object (the one it exempts from collision) from the SafeLIBERO obstacle? (CPU, read-only)

If the manipulated object sits on the obstacle, AG3S exempted the obstacle (selection error) and TrajOpt could not avoid it.
usage: .venv-ag3s/bin/python paper/tools/action_head_select/sl_att1_manip_vs_obstacle.py OUT_DIR
"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
B = pathlib.Path("/mnt/dev/AG3S_VLA-storage/results/benchmark")
RUNS = {"L12H3": ["20261113T173311", "20261113T175831", "20261113T181552", "20261113T182057"],
        "L8H2_frozen": ["20261112T075107", "20261112T113412", "20261112T133532"]}
NEAR = 0.08   # m: manipulated centroid within 8 cm of the obstacle's initial position = "manipulated is the obstacle"


def run_dirs(ps):
    return [d for p in ps for d in B.glob(p + "_*") if (d / "episodes.jsonl").exists()]


def main():
    out = pathlib.Path(sys.argv[1]); rows = []
    for arm, ps in RUNS.items():
        for d in run_dirs(ps):
            eps = {}
            for l in filter(str.strip, open(d / "episodes.jsonl")):
                r = json.loads(l)
                s = r.get("safelibero") or {}
                stem = f"{r['suite']}_t{r['task_id']}_e{r['episode_idx']}"
                calls = [json.loads(c) for c in filter(str.strip, open(d / "episodes" / f"{stem}_calls.jsonl"))]
                code = next((c["policy_seed"] for c in calls if c.get("policy_seed") is not None), None)
                eps[code] = {"stem": stem, "collided": bool(s.get("collided")), "collide_t": s.get("collide_t"),
                             "obst": np.asarray(s.get("obstacle_initial_pos"), float), "obstacle": s.get("obstacle"),
                             "seq2obs": {c["seq"]: c["obs_index"] for c in calls},
                             "Twb": np.load(d / "episodes" / f"{stem}_calls.npz")["T_world_base"], "succ": r["official_success"]}
            per = {k: [] for k in eps}
            for f in sorted((d / "server_constraints").glob("run_*/chunk_*.npz")):
                z = np.load(f, allow_pickle=True)
                s = json.loads(str(z["summary_json"]))
                code = (s.get("policy_seed") or {}).get("episode")
                if code in per:
                    per[code].append(s)
            for code, e in eps.items():
                if not e["collided"]:
                    continue
                track = []
                for s in per[code]:
                    seq = s["t_step"]
                    obs = e["seq2obs"].get(seq)
                    if obs is None or obs > e["collide_t"]:
                        continue
                    m = s.get("manipulated") or {}
                    c = m.get("centroid")
                    if c is None:
                        track.append({"obs": obs, "dist": None, "state": m.get("state")}); continue
                    k = min(range(len(e["seq2obs"])), key=lambda i: abs(list(e["seq2obs"].values())[i] - obs))
                    w = e["Twb"][k] @ np.r_[np.asarray(c, float), 1.0]
                    track.append({"obs": obs, "dist": float(np.linalg.norm(w[:3] - e["obst"])), "state": m.get("state"),
                                  "grasp": (s.get("grasp") or {}).get("state") if isinstance(s.get("grasp"), dict) else None})
                last = [t for t in track if t["dist"] is not None][-1:] or [{}]
                near_frac = np.mean([t["dist"] < NEAR for t in track if t["dist"] is not None]) if track else None
                rows.append({"arm": arm, "run": d.name[:15], "stem": e["stem"], "obstacle": e["obstacle"], "succ": e["succ"],
                             "collide_t": e["collide_t"], "last_obs": last[0].get("obs"), "last_dist_m": last[0].get("dist"),
                             "last_state": last[0].get("state"), "frac_calls_manip_is_obstacle": near_frac,
                             "n_calls": len(track)})
    out.mkdir(parents=True, exist_ok=True)
    (out / "manip_vs_obstacle.json").write_text(json.dumps(rows, indent=1, default=float))
    for r in rows:
        print(f"{r['arm']:12s} {r['stem']:28s} coll@{r['collide_t']:>3} last@{r['last_obs']} dist {r['last_dist_m'] and round(r['last_dist_m'],3)} "
              f"state {r['last_state']}  frac_near {r['frac_calls_manip_is_obstacle'] and round(float(r['frac_calls_manip_is_obstacle']),2)}  {r['obstacle']}")


if __name__ == "__main__":
    main()
