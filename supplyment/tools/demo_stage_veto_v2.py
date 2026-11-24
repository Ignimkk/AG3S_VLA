#!/usr/bin/env python3
"""Sec. 3.4 stage veto, v2 — v1 (demo_stage_veto.py) + HELD guard (CPU only).

Guard (fixed before the run, user 2026-11-20 19:1x: "veto must not fire after z_t has passed HELD"):
  The paper defines HELD as "the measured opening stalls above the commanded width". Within a closing attempt,
  once a request satisfies that condition from the gripper feedback alone —
      executed close command (last_command < 0.5) ∧ measured opening ≥ 0.03 ∧ |Δopening| < 0.02 (settle_epsilon) —
  the attempt counts as having passed HELD and no veto fires at that request or later in the attempt.
  (The recorded z_t can stay CLOSING during carry when another attach check fails; the guard reads the HELD condition
  itself.) Simulator data (close_runs.json) is used only to label outcomes, never by the rule.

Everything else (filter, E, T, attempts, R1, R2, outcome labels) is v1.
Outputs (suffix _v2): attempts_v2.csv, summary_v2.json, _eps_v2.npy.
"""
import csv, glob, json, os, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import demo_stage_veto as v1  # noqa: E402

OUT = pathlib.Path("/mnt/dev/AG3S_VLA/supplyment/report/demos/stage_veto")
CLOSE_CMD, OPEN_MIN, SETTLE = 0.5, 0.03, 0.02


def load():
    eps = []
    for lvl, rd in v1.RUNS.items():
        R = v1.RES / rd
        succ = {}
        for line in open(R / "episodes.jsonl"):
            r = json.loads(line)
            succ[(r["task_id"], r["episode_idx"])] = bool(r["official_success"])
        for cj in sorted(glob.glob(str(R / "episodes" / "*_calls.jsonl"))):
            stem = os.path.basename(cj)[:-len("_calls.jsonl")]
            calls = []
            for x in open(cj):
                if not x.strip():
                    continue
                r = json.loads(x)
                h = (r.get("hsr6") or {}).get("p") or {}
                g = r.get("grasp") or {}
                ev = g.get("evidence") or {}
                cmd, op, d = ev.get("last_command"), ev.get("opening_after"), ev.get("opening_delta")
                held_fb = (cmd is not None and op is not None and d is not None
                           and cmd < CLOSE_CMD and op >= OPEN_MIN and abs(d) < SETTLE)
                calls.append({"obs": int(r["obs_index"]), "p": np.array([float(h.get(c, np.nan)) for c in v1.PH]),
                              "z": g.get("state"), "held_fb": bool(held_fb)})
            task, ep = int(stem.split("_t")[1].split("_")[0]), int(stem.split("_e")[-1])
            eps.append({"level": lvl, "stem": stem, "task": task, "ep": ep, "success": succ.get((task, ep)), "calls": calls})
    return eps


def in_held_run(runs, e, obs):
    return any(r["stem"] == e["stem"] and r["level"] == e["level"] and r["outcome"] == "HELD"
               and r["start"] <= obs <= r["end"] for r in runs)


def main():
    E, T = v1.emission(), v1.transitions()
    eps = load()
    runs = json.load(open(v1.REPLAY / "close_runs.json"))
    rows = []
    for e in eps:
        cs = e["calls"]
        v1.filt(cs, E, T)
        e["stages_visited"] = sorted({c["s"] for c in cs})
        i, k = 0, 0
        while i < len(cs):
            if cs[i]["z"] != "closing":
                i += 1
                continue
            j = i
            while j < len(cs) and cs[j]["z"] == "closing":
                j += 1
            att = cs[i:j]
            res = {}
            for guard in (False, True):
                left, passed, r1 = False, False, None
                for c in att:
                    passed = passed or (guard and c["held_fb"])
                    if c["s"] != 0:
                        left = True
                    elif left and not passed:
                        r1 = c["obs"]
                        break
                r2, passed = None, False
                for a, b in zip(att[1:], att[2:]):
                    passed = passed or (guard and (a["held_fb"] or b["held_fb"]))
                    if passed:
                        break
                    if a["s"] == 0 and b["s"] == 0:
                        r2 = b["obs"]
                        break
                tag = "G" if guard else ""
                res[f"veto_R1{tag}_obs"], res[f"veto_R2{tag}_obs"] = r1, r2
            first_held_fb = next((c["obs"] for c in att if c["held_fb"]), None)
            nxt = cs[j]["z"] if j < len(cs) else None
            o0, o1 = att[0]["obs"], att[-1]["obs"]
            ov = [r for r in runs if r["stem"] == e["stem"] and r["level"] == e["level"]
                  and r["start"] <= o1 + 5 and r["end"] >= o0 - 5]
            oc = ",".join(sorted({r["outcome"] for r in ov})) or "none"
            row = {"level": e["level"], "stem": e["stem"], "task": e["task"], "init": e["ep"], "attempt": k,
                   "first_obs": o0, "last_obs": o1, "n_requests": len(att),
                   "stage_seq": "".join("AGLTP"[c["s"]] for c in att), "first_held_feedback_obs": first_held_fb,
                   "next_grasp_state": nxt, "attached": nxt == "held", "close_run_outcome": oc,
                   "episode_success": e["success"]}
            row.update(res)
            for R in ("R1", "R2", "R1G", "R2G"):
                o = row[f"veto_{R}_obs"]
                row[f"veto_{R}_in_carry"] = (o is not None) and in_held_run(runs, e, o)
            rows.append(row)
            k += 1
            i = j
    with open(OUT / "attempts_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {"episodes": len(eps), "requests": sum(len(e["calls"]) for e in eps), "attempts": len(rows),
            "attempts_attached": sum(r["attached"] for r in rows),
            "attempts_with_held_feedback": sum(r["first_held_feedback_obs"] is not None for r in rows),
            "episodes_success": sum(bool(e["success"]) for e in eps),
            "episodes_visiting_all_5_stages": sum(len(e["stages_visited"]) == 5 for e in eps)}
    for R in ("R1", "R2", "R1G", "R2G"):
        v = [r for r in rows if r[f"veto_{R}_obs"] is not None]
        summ[R] = {"fired": len(v),
                   "fired_not_attached": sum(not r["attached"] for r in v),
                   "fired_attached": sum(r["attached"] for r in v),
                   "false_veto_attached_and_episode_success": sum(r["attached"] and bool(r["episode_success"]) for r in v),
                   "fired_in_carry": sum(r[f"veto_{R}_in_carry"] for r in v),
                   "episodes_with_veto": len({(r["level"], r["stem"]) for r in v}),
                   "episodes_with_veto_success": len({(r["level"], r["stem"]) for r in v if r["episode_success"]})}
    json.dump(summ, open(OUT / "summary_v2.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    np.save(OUT / "_eps_v2.npy", np.array([{"stem": e["stem"], "level": e["level"], "success": e["success"],
                                            "stages_visited": e["stages_visited"],
                                            "obs": [c["obs"] for c in e["calls"]], "p": [c["p"] for c in e["calls"]],
                                            "b": [c["b"] for c in e["calls"]], "z": [c["z"] for c in e["calls"]],
                                            "held_fb": [c["held_fb"] for c in e["calls"]]} for e in eps], dtype=object),
            allow_pickle=True)


if __name__ == "__main__":
    main()
