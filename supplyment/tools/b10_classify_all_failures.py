#!/usr/bin/env python3
"""B10: one primary cause for every AG3S-VLA episode that fails the task in the Tab. 1 runs (SafeLIBERO and LIBERO),
using the existing classifier of outputs/2026-11-15_Tab1_실패원인/ unchanged (imported, not copied).

The existing analysis covered only the "lost" episodes (pi0.5 alone succeeds, AG3S fails). Here the same rule runs on
all AG3S task failures; the CPU replays it needs already exist for all of them (replay/, replay_voxel/).
Collisions are reported next to the cause (SafeLIBERO does not end an episode on a collision).

usage: python3 supplyment/tools/b10_classify_all_failures.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys

SRC = "/mnt/dev/AG3S_VLA/outputs/2026-11-15_Tab1_실패원인"
OUT = "/mnt/dev/AG3S_VLA/supplyment/supp_handoff/items/B10"
sys.path.insert(0, SRC)
os.environ.setdefault("OMP_NUM_THREADS", "1")
import classify_lost as cl  # noqa: E402
import select_runs  # noqa: E402


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for rid, suite, lvl, a, p, A, P in select_runs.pairs():
        for k in sorted(A):
            e = A[k]
            if e["official_success"]:
                continue
            stem = os.path.splitext(os.path.basename(e["npz"]))[0]
            calls = os.path.join(a, "episodes", e["safe_client"]["calls_log"])
            cnt = cl.count_episode((a, e["suite"].replace("safelibero_", ""), lvl, k[0], k[1], e, None, None))
            extra, rej, _ = cl.episode_extra(calls)
            rp = os.path.join(SRC, "replay", os.path.basename(a)[:15], stem + ".json")
            rep = json.load(open(rp)) if os.path.isfile(rp) else None
            scene = cl.Scene(rep, e["suite"], e["task_description"]) if rep else None
            vp = os.path.join(SRC, "replay_voxel", os.path.basename(a)[:15], stem + ".json")
            vox = {c["seq"]: c for c in json.load(open(vp))["calls"]} if os.path.isfile(vp) else None
            res = cl.classify(e, cnt, extra, rej, rep, scene, vox) if rep else {"cause": "?", "flags": ["no replay"]}
            sl = e.get("safelibero") or {}
            rows.append(collections.OrderedDict(
                benchmark="safelibero" if e["suite"].startswith("safelibero") else "libero",
                suite=e["suite"], level="" if lvl == "-" else lvl, task_id=k[0], init_id=k[1], seed=e["seed"],
                instruction=e["task_description"],
                pi05_alone_task_success=int(bool(P[k]["official_success"])),
                collision="" if not e["suite"].startswith("safelibero") else int(bool(sl.get("collided"))),
                primary_cause=res["cause"], primary_cause_name=cl.CAUSE_NAMES.get(res["cause"], ""),
                ever_grasped=int(extra["attach"] > 0), n_hold_requests=extra["hold_calls"],
                secondary_flags=";".join(res.get("flags", []))))
    with open(f"{OUT}/ag3s_failures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tab = collections.defaultdict(collections.Counter)
    for r in rows:
        tab[(r["primary_cause"], r["primary_cause_name"])][r["benchmark"] + (" L-" + r["level"] if r["level"] else "")] += 1
    cols = ["safelibero L-I", "safelibero L-II", "libero"]
    print("cause".ljust(70), *[c.rjust(15) for c in cols], "total".rjust(6))
    for c in sorted(tab, key=lambda c: -sum(tab[c].values())):
        print(f"{c[0]} {c[1]}"[:70].ljust(70), *[str(tab[c][x]).rjust(15) for x in cols], str(sum(tab[c].values())).rjust(6))
    print("failures", len(rows), "no replay", sum(1 for r in rows if r["primary_cause"] == "?"))
    json.dump({"rule": "outputs/2026-11-15_Tab1_실패원인/classify_lost.py classify(), applied to every AG3S task failure",
               "cause_names": cl.CAUSE_NAMES,
               "table": {f"{c[0]} {c[1]}": dict(v) for c, v in tab.items()}},
              open(f"{OUT}/cause_table.json", "w"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
