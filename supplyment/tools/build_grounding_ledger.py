#!/usr/bin/env python3
"""L3: grounding_frames.csv — one row per (recorded request, method) of the offline grounding evaluation (Tab. 4).

Source: outputs/2026-11-16_grounding_offline/score/{A,B,C}_p{1,2}_frames.jsonl and *_segments.jsonl
  A = AG3S-VLA (closed-loop server output as recorded), B = AG3S-VLA without object memory (open-loop replay),
  C = Grounded-SAM-2 per frame (instruction-noun prompt). p1 / p2 = the two halves of the 8 cells.
All requests of the 160 SafeLIBERO AG3S episodes are kept; `in_main_table` marks the frames of the main table
(before the grasp, target visible, scored). Occlusion intervals come from *_segments.jsonl (start/end request).

usage: python3 supplyment/tools/build_grounding_ledger.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import sys

SRC = "/mnt/dev/AG3S_VLA/outputs/2026-11-16_grounding_offline/score"
OUT = "/mnt/dev/AG3S_VLA/supplyment/supp_handoff/ledgers/grounding_frames.csv"
METHOD = {"A": "AG3S-VLA", "B": "AG3S-VLA without object memory", "C": "Grounded-SAM-2 (instruction noun)"}


def main() -> int:
    rows = []
    stats = collections.Counter()
    for arm in ("A", "B", "C"):
        seg_of = {}
        for f in sorted(glob.glob(f"{SRC}/{arm}_p?_segments.jsonl")):
            for i, s in enumerate(json.loads(l) for l in open(f) if l.strip()):
                sid = f"{s['cell']}/{s['stem']}#{s['start']}"     # SafeLIBERO stems omit the level
                for c in range(s["start"], s["end"] + 1):
                    seg_of[(s["cell"], s["stem"], c)] = (sid, s["switches"])
        for f in sorted(glob.glob(f"{SRC}/{arm}_p?_frames.jsonl")):
            for r in (json.loads(l) for l in open(f) if l.strip()):
                suite_level, stem = r["cell"], r["stem"]
                suite, level = suite_level.split("-")
                parts = stem.split("_")          # safelibero_<suite>_t<task>_e<init>
                sid, sw = seg_of.get((r["cell"], stem, r["call"]), ("", ""))
                main_table = bool(r.get("scored")) and not r.get("held")
                rows.append(collections.OrderedDict(
                    method=METHOD[arm], suite=f"safelibero_{suite}", level=level.replace("L", ""),
                    task_id=int(parts[-2][1:]), init_id=int(parts[-1][1:]), seed=7, request_idx=r["call"],
                    obs_index=r["obs_index"], target_held=int(bool(r.get("held"))), scored=int(bool(r.get("scored"))),
                    in_main_table=int(main_table), soft_iou=r.get("iou"), precision=r.get("prec"), recall=r.get("rec"),
                    id_correct="" if r.get("id_ok") is None else int(bool(r["id_ok"])),
                    robot_occluded_fraction=r.get("occ"), occluded=int(bool(r.get("occluded"))),
                    occlusion_interval=sid, interval_switches=sw,
                    similar_object_visible=int(bool(r.get("similar_visible"))), touching=int(bool(r.get("touching"))),
                    single_target=int(bool(r.get("single"))), n_pred_voxels=r.get("n_pred"), gt_mass=r.get("gt_mass")))
                stats[(arm, "rows")] += 1
                stats[(arm, "main")] += int(main_table)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(dict(stats), "->", OUT, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
