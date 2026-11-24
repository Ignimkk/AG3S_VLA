#!/usr/bin/env python3
"""Sec. 3.4 stage veto — offline replay on recorded requests (CPU only).

Paper: "Grasp state controls attachment; the filtered stage can veto a closing attempt that has returned to approach."

Inputs (recorded, read only):
  runs nb1104-ag3s-final-LI / -LII (SafeLIBERO-Spatial task 0-3 x init 0-4, seed 7, 40 episodes, 2,172 requests):
    episodes/*_calls.jsonl  per request: hsr6.p (5-stage probe posterior), grasp.state (z_t)
    episodes.jsonl          official_success
  outputs/2026-11-10_HSR6_gripper_재생/replay.json   latch_vs_truth (E counts, 40 episodes)
  outputs/2026-11-10_HSR6_gripper_재생/close_runs.json  close-run outcome per recorded gripper close run (HELD / EMPTY / PARTIAL)

Filter (A.4.3): b_t ∝ p_t(s) E(z_t|s) Σ T b_{t-1}; E = latch_vs_truth + 1 (pooled; per-request truth is not on this
server, so leave-one-task-out is not possible), T as A.4.3, start in approach.

Rules (fixed before the first run):
  attempt  = maximal run of consecutive requests with z_t = closing
  R1 veto  = first request of an attempt with ŝ_t = approach after ŝ ≠ approach at an earlier request of the same attempt
  R2 veto  = first request of an attempt where ŝ_t = approach on two consecutive closing requests
             (attempt's own first request excluded: the close command has just started)
  outcome  = latch: the request right after the attempt is held (attached) or not;
             recorded close run overlapping the attempt (HELD / EMPTY / PARTIAL);
             episode official_success.
  false veto = veto on an attempt that attached (next z = held) in an episode that succeeded.
"""
import csv, glob, json, os, pathlib, sys
import numpy as np

RES = pathlib.Path("/mnt/dev/AG3S_VLA-storage/results/benchmark")
RUNS = {"LI": "20261104T070028_fe3abf215dc4_nb1104-ag3s-final-LI-LI-vla_v11ab-AG3S-final-panda-v3-e0to-C",
        "LII": "20261104T082420_fe3abf215dc4_nb1104-ag3s-final-LII-LII-vla_v11ab-AG3S-final-panda-v3-e0to-C"}
REPLAY = pathlib.Path("/mnt/dev/AG3S_VLA/outputs/2026-11-10_HSR6_gripper_재생")
PH = ("approach", "grasp", "lift", "transport", "placement")
LATCH = ("searching", "latched", "closing", "held", "placed")
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/dev/AG3S_VLA/supplyment/report/demos/stage_veto")


def transitions():
    T = np.zeros((5, 5))
    for i in range(5):
        T[i, i] = 0.85
        if i < 4:
            T[i, i + 1] = 0.10
        if i > 0:
            T[i, 0] += 0.05
    T[4, 3] += 0.03
    return T / T.sum(1, keepdims=True)


def emission():
    lv = json.load(open(REPLAY / "replay.json"))["latch_vs_truth"]
    cnt = np.ones((5, 5))  # [stage, latch]
    for j, z in enumerate(LATCH):
        for i, s in enumerate(PH):
            cnt[i, j] += lv[z][s]
    return cnt / cnt.sum(1, keepdims=True)


def load():
    eps = []
    for lvl, rd in RUNS.items():
        R = RES / rd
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
                p = np.array([float(h.get(c, np.nan)) for c in PH])
                calls.append({"obs": int(r["obs_index"]), "p": p, "z": (r.get("grasp") or {}).get("state")})
            task, ep = int(stem.split("_t")[1].split("_")[0]), int(stem.split("_e")[-1])
            eps.append({"level": lvl, "stem": stem, "task": task, "ep": ep, "success": succ.get((task, ep)), "calls": calls})
    return eps


def filt(calls, E, T):
    b = np.array([1.0, 0, 0, 0, 0])
    for c in calls:
        lik = np.nan_to_num(c["p"], nan=0.2) + 1e-6
        if c["z"] in LATCH:
            lik = lik * E[:, LATCH.index(c["z"])]
        b = (b @ T) * lik
        b /= b.sum()
        c["b"] = b.copy()
        c["s"] = int(np.argmax(b))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    E, T = emission(), transitions()
    eps = load()
    runs = json.load(open(REPLAY / "close_runs.json"))
    rows = []
    for e in eps:
        cs = e["calls"]
        filt(cs, E, T)
        i, k = 0, 0
        while i < len(cs):
            if cs[i]["z"] != "closing":
                i += 1
                continue
            j = i
            while j < len(cs) and cs[j]["z"] == "closing":
                j += 1
            att = cs[i:j]
            r1 = None
            left = False
            for c in att:
                if c["s"] != 0:
                    left = True
                elif left:
                    r1 = c["obs"]
                    break
            r2 = None
            for a, b in zip(att[1:], att[2:]):
                if a["s"] == 0 and b["s"] == 0:
                    r2 = b["obs"]
                    break
            nxt = cs[j]["z"] if j < len(cs) else None
            o0, o1 = att[0]["obs"], att[-1]["obs"]
            ov = [r for r in runs if r["stem"] == e["stem"] and r["level"] == e["level"]
                  and r["start"] <= o1 + 5 and r["end"] >= o0 - 5]
            oc = ",".join(sorted({r["outcome"] for r in ov})) or "none"
            rows.append({"level": e["level"], "stem": e["stem"], "task": e["task"], "init": e["ep"],
                         "attempt": k, "first_obs": o0, "last_obs": o1, "n_requests": len(att),
                         "stage_seq": "".join("AGLTP"[c["s"]] for c in att),
                         "next_grasp_state": nxt, "attached": nxt == "held", "close_run_outcome": oc,
                         "episode_success": e["success"], "veto_R1_obs": r1, "veto_R2_obs": r2})
            k += 1
            i = j
    with open(OUT / "attempts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {"episodes": len(eps), "requests": sum(len(e["calls"]) for e in eps), "attempts": len(rows),
            "attempts_attached": sum(r["attached"] for r in rows)}
    for R in ("R1", "R2"):
        v = [r for r in rows if r[f"veto_{R}_obs"] is not None]
        nv = [r for r in rows if r[f"veto_{R}_obs"] is None]
        summ[R] = {"fired": len(v),
                   "fired_attached": sum(r["attached"] for r in v),
                   "fired_not_attached": sum(not r["attached"] for r in v),
                   "false_veto_attached_and_episode_success": sum(r["attached"] and bool(r["episode_success"]) for r in v),
                   "fired_close_run_outcome": {o: sum(r["close_run_outcome"] == o for r in v) for o in sorted({r["close_run_outcome"] for r in rows})},
                   "not_fired_attached": sum(r["attached"] for r in nv),
                   "not_fired_not_attached": sum(not r["attached"] for r in nv)}
    summ["close_run_outcome_all"] = {o: sum(r["close_run_outcome"] == o for r in rows) for o in sorted({r["close_run_outcome"] for r in rows})}
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    pickle_path = OUT / "_eps.npy"
    np.save(pickle_path, np.array([{"stem": e["stem"], "level": e["level"], "success": e["success"],
                                     "obs": [c["obs"] for c in e["calls"]], "p": [c["p"] for c in e["calls"]],
                                     "b": [c["b"] for c in e["calls"]], "z": [c["z"] for c in e["calls"]]} for e in eps],
                                   dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
