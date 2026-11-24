#!/usr/bin/env python3
"""L4: stage_frames.csv — one row per policy request of the offline stage-estimation replay (Sec. 4.4).

The existing replay experiments/segmentation/hsr6_gripper_replay.py is imported unchanged (load / evaluate);
evaluate() writes the per-request true label y, the HMM fusion H and the rule fusion R into each call, and this tool
writes them out with the five probe probabilities, the grasp state, the grasp-state-only reading and the probe argmax.
Checks the 3- and 5-class accuracies against the recorded outputs/2026-11-10_HSR6_gripper_재생/replay.json.

usage: CUDA_VISIBLE_DEVICES= python3 supplyment/tools/build_stage_ledger.py   (numpy only, CPU)
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys

import numpy as np

REPO = "/mnt/dev/AG3S_VLA"
OUT = f"{REPO}/supplyment/supp_handoff/ledgers/stage_frames.csv"
REF = f"{REPO}/outputs/2026-11-10_HSR6_gripper_재생/replay.json"

spec = importlib.util.spec_from_file_location("hsr6_replay", f"{REPO}/experiments/segmentation/hsr6_gripper_replay.py")
hr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hr)
PH = hr.PH
L_NAMES = {0: "approach", 1: "grasp", 4: "placement", 5: "carry (lift | transport | placement)"}


def to3(k: int) -> str:
    return ("approach", "grasp", "carry")[min(int(k), 2)]


def main() -> int:
    eps = hr.load()
    res = hr.evaluate(eps)
    rows = []
    for e in eps:
        for i, c in enumerate(e["calls"]):
            p = c["p"]
            P = int(np.nanargmax(p)) if np.isfinite(p).any() else 0
            L = hr.read_L(c)
            rows.append({
                "suite": "safelibero_spatial", "level": e["level"].replace("L", ""), "task_id": e["task"],
                "init_id": e["ep"], "seed": 7, "request_idx": i, "obs_index": c["obs"],
                "episode_success": int(bool(e["success"])), "true_stage": PH[c["y"]], "true_stage_3": to3(c["y"]),
                **{f"p_{n}": (None if not np.isfinite(p[k]) else round(float(p[k]), 6)) for k, n in enumerate(PH)},
                "grasp_state": c["latch"], "pred_probe": PH[P], "pred_grasp_state_only": L_NAMES[L],
                "pred_grasp_state_only_3": "carry" if L in (4, 5) else to3(L),
                "pred_fused": PH[c["H"]], "pred_rule_fusion": PH[c["R"]]})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ref = json.load(open(REF))["readers"]
    y3 = np.array([r["true_stage_3"] for r in rows]); y5 = np.array([r["true_stage"] for r in rows])
    acc = {
        "probe acc3": float(np.mean([to3(PH.index(r["pred_probe"])) == r["true_stage_3"] for r in rows])),
        "probe acc5": float(np.mean(np.array([r["pred_probe"] for r in rows]) == y5)),
        "grasp-state acc3": float(np.mean(np.array([r["pred_grasp_state_only_3"] for r in rows]) == y3)),
        "fused acc3": float(np.mean([to3(PH.index(r["pred_fused"])) == r["true_stage_3"] for r in rows])),
        "fused acc5": float(np.mean(np.array([r["pred_fused"] for r in rows]) == y5)),
    }
    refv = {"probe acc3": ref["P probe"]["acc3"], "probe acc5": ref["P probe"]["acc5"],
            "grasp-state acc3": ref["L latch"]["acc3"], "fused acc3": ref["H HMM fusion"]["acc3"],
            "fused acc5": ref["H HMM fusion"]["acc5"]}
    ok = True
    for k in acc:
        same = abs(acc[k] - refv[k]) < 1e-9
        ok &= same
        print(f"{k:18s} {acc[k]:.4f}  recorded {refv[k]:.4f}  {'OK' if same else 'MISMATCH'}")
    print("rows", len(rows), "episodes", len(eps), "->", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
