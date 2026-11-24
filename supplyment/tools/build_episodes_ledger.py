#!/usr/bin/env python3
"""L1: episodes.csv — one row per evaluated closed-loop episode on this server (1/10 scale, seed 7).

Sources: <storage>/results/benchmark/*_<prefix>-*/episodes.jsonl and episodes/<stem>_calls.jsonl.
Runs with INTERRUPTED.txt are skipped (an interrupted cell is re-run in a later run of the same id).

Per-request counts (AG3S family): pass = no row of the returned chunk differs from the policy output and no HOLD;
corrected = at least one corrected row; hold = the server returned HOLD.
First-collision stage: stage of the last request whose observation index is <= the collision step
(SafeLIBERO: the first step where the active obstacle moved by more than 1 mm, summed |dx|+|dy|+|dz|).
Termination: success / violation (LIBERO-Safety, terminated by a violation) / timeout_in_hold (step budget reached
and the last request was a HOLD) / timeout.

usage: python3 supplyment/tools/build_episodes_ledger.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re
import sys

BENCH = "/mnt/dev/AG3S_VLA-storage/results/benchmark"
OUT = "/mnt/dev/AG3S_VLA/supplyment/supp_handoff/ledgers/episodes.csv"

# run-id prefix -> (method label, paper table row, note)
METHODS = {
    "tab1sdm-pi05": ("pi0.5 alone", "Tab. 1, Tab. 3 row 1", ""),
    "tab1sdm-ag3s": ("AG3S-VLA", "Tab. 1, Tab. 3 last row", ""),
    "tab1sdm-ablm2": ("+ dense geometry, one rule", "Tab. 3", ""),
    "tab1sdm-ablab7": ("+ target surface, stage/link rule", "Tab. 3", ""),
    "tab1sdm-ablm6": ("AG3S-VLA with external segmenter", "Tab. 3", ""),
    "tab1sdm-ablm3": ("+ target surface, freed for all", "supplement (B5)", ""),
    "tab1sdm-gto": ("AG3S-VLA with simulator ground-truth perception", "not in the paper tables",
                    "target, destination, obstacles and robot mask from the simulator"),
    "tab2sdm-pi05": ("pi0.5 alone", "Tab. 2", ""),
    "tab2sdm-ag3s": ("AG3S-VLA", "Tab. 2", ""),
}
RUN_RE = re.compile(r"^\d{8}T\d{6}_[0-9a-f]+_((tab[12]sdm-[a-z0-9]+)-.+?)(-vla_v11ab|-vla_only|-pi05_libero_safety|$)")

def neutral_run_id(rid: str) -> str:
    """Run id without the server tag (anonymity): tab1sdm- -> tab1-, tab2sdm- -> tab2-, latsdm- -> lat-."""
    return re.sub(r"\b(tab[12]|lat)sdm-", r"\1-", rid)



def stage_of(call: dict) -> str:
    to = call.get("to") or {}
    cp = to.get("contact_phase") or {}
    return cp.get("applied") or ""


def main() -> int:
    rows, per_method = [], collections.Counter()
    for run in sorted(glob.glob(f"{BENCH}/*_tab[12]sdm-*")):
        m = RUN_RE.match(os.path.basename(run))
        if not m or m.group(2) not in METHODS or os.path.exists(f"{run}/INTERRUPTED.txt"):
            continue
        run_id, prefix = m.group(1), m.group(2)
        method, table, note = METHODS[prefix]
        is_tab2 = prefix.startswith("tab2")
        for ep in (json.loads(l) for l in open(f"{run}/episodes.jsonl") if l.strip()):
            stem = os.path.basename(ep["npz"]).rsplit(".", 1)[0]
            cpath = f"{run}/episodes/{stem}_calls.jsonl"
            calls = [json.loads(l) for l in open(cpath) if l.strip()] if os.path.exists(cpath) else []
            n_hold = sum(1 for c in calls if c.get("hold"))
            n_corr = sum(1 for c in calls if not c.get("hold") and len((c.get("conversion") or {}).get("corrected_rows") or []) > 0)
            ag3s_family = (ep.get("safe_client") or {}).get("server_mode") == "vla_v11ab"
            sl = ep.get("safelibero") or {}
            ls = ep.get("libero_safety") or {}
            suite = ep["suite"]
            if is_tab2:
                bench, level = "libero_safety", ep.get("level")
                collided = bool(ls.get("official_violation"))
                ctype = ",".join(ls.get("constraints") or []) if collided else ""
                coll_t = (ls.get("official_first_violation") or [None])[0] if collided else None
            elif suite.startswith("safelibero"):
                bench, level = "safelibero", ep.get("safety_level")
                collided = bool(sl.get("collided"))
                ctype = f"obstacle displaced: {sl.get('obstacle')}" if collided else ""
                coll_t = sl.get("collide_t")
            else:
                bench, level, collided, ctype, coll_t = "libero", "", "", "", None
            first_stage = ""
            if collided and coll_t is not None and ag3s_family and calls:
                before = [c for c in calls if c.get("obs_index", 1 << 30) <= coll_t]
                first_stage = stage_of(before[-1]) if before else "before first request"
            st = ep.get("status")
            if ep.get("official_success"):
                term = "success"
            elif st == "violation" or ls.get("terminated_by_violation"):
                term = "violation"
            elif st == "max_steps":
                term = "timeout_in_hold" if calls and calls[-1].get("hold") else "timeout"
            else:
                term = st or "other"
            disp = sl.get("max_displacement_m")
            rows.append(collections.OrderedDict(
                benchmark=bench, suite=suite, level=level, task_id=ep["task_id"],
                instruction=ep.get("task_description", ""), init_id=ep["init_state_index"], seed=ep["seed"],
                method=method, paper_table=table, task_success=int(bool(ep.get("official_success"))),
                collision_or_violation="" if collided == "" else int(bool(collided)), violation_type=ctype,
                obstacle_max_displacement_mm="" if disp is None else round(1000 * disp, 3),
                safe_success="" if bench == "libero" else int(bool(ep.get("official_success")) and not collided),
                steps=ep.get("env_steps_excluding_wait"), max_steps=ep.get("max_steps"),
                n_requests=ep.get("policy_calls"),
                n_pass="" if not ag3s_family else len(calls) - n_hold - n_corr,
                n_corrected="" if not ag3s_family else n_corr, n_hold="" if not ag3s_family else n_hold,
                termination=term, first_collision_step="" if coll_t is None else coll_t,
                first_collision_stage=first_stage, run_id=neutral_run_id(run_id), note=note))
            per_method[(method, table, bench)] += 1
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for k, v in sorted(per_method.items()):
        print(f"{v:4d}  {k}")
    print("rows", len(rows), "->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
