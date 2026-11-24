"""Merge and summarise the grounding GT (``render_gt.py`` output). Python 3.11, ``.venv-ag3s``.

Reads ``GT/tags/<cell>.jsonl`` + ``GT/reports/<cell>.json``; writes (exclusive) ``GT/tags.jsonl`` (all calls, cell order
below), ``GT/summary.json`` (validation + counts) and ``GT/summary_tags.png`` (+ ``summary_tags.json`` sidecar): tag counts per cell and
the distributions of the raw quantities behind the thresholds.

usage: summarize_gt.py --gt GT_DIR [--occluded 0.3] [--touch-mm 5]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from AG3S.ag3s.experiments.common import figstyle  # noqa: E402

CELLS = ["spatial-LI", "object-LI", "goal-LI", "long-LI", "spatial-LII", "object-LII", "goal-LII", "long-LII"]
TAGS = ("occluded", "touching", "similar", "single")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--occluded", type=float, default=0.3)
    ap.add_argument("--touch-mm", type=float, default=5.0)
    a = ap.parse_args()
    gt = pathlib.Path(a.gt)
    for name in ("tags.jsonl", "summary.json", "summary_tags.png"):
        if (gt / name).exists():
            raise SystemExit("refusing to overwrite {}".format(gt / name))
    rows, reports = [], {}
    for cell in CELLS:
        p = gt / "tags" / (cell + ".jsonl")
        if p.exists():
            rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        r = gt / "reports" / (cell + ".json")
        if r.exists():
            reports[cell] = json.loads(r.read_text())
    with open(gt / "tags.jsonl", "x") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    def retag(r):
        occ = r["occ_frac_combined"] is not None and r["occ_frac_combined"] >= a.occluded
        tch = r["vis_touch_mm"] is not None and r["vis_touch_mm"] <= a.touch_mm
        return {"occluded": occ, "touching": tch, "similar": r["similar"],
                "single": not (occ or tch or r["similar"])}

    val = {"episodes": 0, "episodes_valid": 0, "errors": [], "calls": 0,
           "rgb_equal_calls": collections.Counter(), "depth_equal_calls": collections.Counter(), "invalid": [],
           "seconds_per_cell": {}}
    for cell, rep in reports.items():
        val["errors"] += [dict(e, cell=cell) for e in rep["errors"]]
        val["seconds_per_cell"][cell] = rep["seconds"]
        for ep in rep["episodes"]:
            ch = ep["checks"]
            val["episodes"] += 1
            val["episodes_valid"] += int(ch["valid"])
            val["calls"] += ch["calls"]
            for cam, n in ch["rgb_equal_calls"].items():
                val["rgb_equal_calls"][cam] += n
            for cam, n in ch["depth_equal_calls"].items():
                val["depth_equal_calls"][cam] += n
            if not ch["valid"]:
                val["invalid"].append({"cell": cell, "stem": ep["stem"], "checks": ch})
    val["rgb_match_rate"] = {c: n / max(val["calls"], 1) for c, n in val["rgb_equal_calls"].items()}
    val["depth_match_rate"] = {c: n / max(val["calls"], 1) for c, n in val["depth_equal_calls"].items()}

    per_cell = {}
    for cell in CELLS + ["all"]:
        rs = [r for r in rows if cell == "all" or r["cell"] == cell]
        if not rs:
            continue
        c = collections.Counter()
        for r in rs:
            t = retag(r)
            for k in TAGS:
                c[k] += int(t[k])
            c["similar_visible"] += int(r["similar_visible"])
            c["similar_loose"] += int(r["similar_loose"])
            c["target_visible"] += int(r["target_visible"])
            c["target_not_visible"] += int(not r["target_visible"])
            c["target_out_of_view_norobot"] += int(not r["target_in_view_norobot"])
            c["target_held"] += int(r["target_held"])
            c["occluded_and_touching"] += int(t["occluded"] and t["touching"])
        per_cell[cell] = {"episodes": len(set((r["cell"], r["stem"]) for r in rs)), "calls": len(rs), **dict(c)}
    touch_nb = collections.Counter(r["vis_touch_neighbour"] for r in rows if retag(r)["touching"])
    out = {"thresholds": {"occluded_occ_frac_combined_ge": a.occluded, "touching_vis_touch_mm_le": a.touch_mm},
           "validation": {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in val.items()},
           "counts": per_cell, "touching_neighbours": dict(touch_nb.most_common())}
    (gt / "summary.json").write_text(json.dumps(out, indent=1) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    cells = [c for c in CELLS if c in per_cell]
    x = np.arange(len(cells))
    w = 0.2
    for j, k in enumerate(TAGS):
        axes[0].bar(x + (j - 1.5) * w, [per_cell[c][k] / per_cell[c]["calls"] for c in cells], w,
                    color=figstyle.CATEGORICAL[j], label=k)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cells, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("fraction of policy calls")
    axes[0].set_title("situation tags per cell (tags overlap)")
    axes[0].legend(fontsize=8)
    occ = np.array([r["occ_frac_combined"] for r in rows if r["occ_frac_combined"] is not None])
    axes[1].hist(occ, bins=40, color=figstyle.SEQ_BLUE[6])
    axes[1].axvline(a.occluded, color=figstyle.INK, lw=1, ls="--")
    axes[1].set_xlabel("occ_frac_combined = 1 - px(robot) / px(robot hidden)")
    axes[1].set_ylabel("calls")
    axes[1].set_title("robot occlusion of the target ({} calls with target in view)".format(len(occ)))
    tch = np.array([r["vis_touch_mm"] for r in rows if r["vis_touch_mm"] is not None])
    axes[2].hist(np.clip(tch, 0, 40), bins=80, color=figstyle.SEQ_BLUE[6])
    axes[2].axvline(a.touch_mm, color=figstyle.INK, lw=1, ls="--")
    axes[2].set_xlabel("vis_touch_mm (visible surfaces, clipped at 40)")
    axes[2].set_title("target to nearest non-robot non-support instance")
    figstyle.style_axes(fig, axes)
    fig.tight_layout()
    fig.savefig(gt / "summary_tags.png", dpi=110)
    side = {"per_cell": per_cell, "occ_hist": np.histogram(occ, bins=40, range=(0, 1))[0].tolist(),
            "touch_hist_0_40mm": np.histogram(np.clip(tch, 0, 40), bins=80, range=(0, 40))[0].tolist(),
            "thresholds": out["thresholds"]}
    (gt / "summary_tags.json").write_text(json.dumps(side, indent=1) + "\n")
    print(json.dumps({"validation": {k: out["validation"][k] for k in ("episodes", "episodes_valid", "calls",
                                                                     "rgb_match_rate", "depth_match_rate")},
                      "all": per_cell.get("all"), "errors": len(val["errors"])}, indent=1))


if __name__ == "__main__":
    main()
