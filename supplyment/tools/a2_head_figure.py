#!/usr/bin/env python3
"""Supplement A2: action-query attention of the selected unit vs the all-head mean vs the inherited unit (CPU only).

Frame rule (fixed before drawing):
  * pool L held-out episodes (LIBERO-Spatial task 4, 6-9; init 0; run seeds 7, 8, 9) that have a carried grasp event;
  * eligible requests: pre-grasp policy calls (t < t_c) with phase segmentation, >= MIN_PX (64) target pixels in the head
    view (224 px, same test as analyze.gt_terms), the projected later grasp point p_c inside the head view and not
    occluded (same test as the R4 score), and present in the attention features;
  * numpy default_rng(20261117): draw 5 distinct episodes (sorted by seed, task, init) without replacement, then one
    eligible request uniformly in each drawn episode. No success filter.

Maps: head-camera block (tokens 0..255), normalized to sum 1 inside the block (analyze.attn_maps).
  selected  = last:L12H3 (R4 rule)
  mean      = mean over the 18 x 8 normalized last-pooling maps
  inherited = last:L8H2 (unit used by the evaluated system)
Layer / head indices are 0-based, as in analyze.UNITS.

usage: CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv-ag3s/bin/python supplyment/tools/a2_head_figure.py
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
AHS = ROOT / "paper" / "tools" / "action_head_select"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(AHS))
import analyze as A  # noqa: E402
import geometry as G  # noqa: E402

from AG3S.ag3s.experiments.common import figstyle as fs  # noqa: E402

FEAT = A.RESULTS / "20261113_110ae677_sdm-action-head-attn"
OUT = ROOT / "supplyment" / "supp_handoff" / "items" / "A2"
SCORES_IN = ROOT / "paper" / "figures" / "supp_action_head" / "unit_scores.csv"
SEED = 20261117
N_FRAMES = 5
SELECTED, INHERITED = ("last", 12, 3), ("last", 8, 2)
EXCLUDED: list = []
COLS = (("selected", "selected unit L12H3"), ("mean", "mean of all 144 heads"), ("inherited", "inherited unit L8H2"))


def load_eval_episodes():
    """analyze.load_pool restricted to the held-out tasks (reads only those episodes' files)."""
    eps = []
    for pre in A.POOL_L:
        run = A.run_dir(pre)
        tag = run.name.split("_", 2)[2]
        seed = int(re.search(r"libero9s(\d+)", tag).group(1))
        for stem, r in sorted(A.episodes_meta(run).items()):
            if int(r["task_id"]) in A.L_CAL_TASKS:
                continue
            fa = FEAT / tag / f"{stem}.npz"
            if not fa.exists():
                continue
            ep, gz = run / "episodes" / f"{stem}.npz", run / "episodes" / f"{stem}_geom.npz"
            calls, ev = G.episode_targets(ep, gz)
            if ev["t_c"] is None:
                EXCLUDED.append({"task": int(r["task_id"]), "init": int(r["init_state_index"]), "seed": seed,
                                 "reason": "no carried grasp event"})
                continue
            sz = np.load(A.SEG / f"s{seed}" / f"phase_{stem}.npz", allow_pickle=False)
            g = np.load(gz, allow_pickle=False)
            bodies = [str(b) for b in g["model_body_names"]]
            geom_label = {gi: A.label_of_body(bodies[int(b)]) for gi, b in enumerate(g["model_geom_bodyid"])}
            tg = {geom_label[int(x)] for x in sz["target_geoms"]}
            assert len(tg) == 1, (stem, tg)
            target = tg.pop()
            cf = [int(x) for x in sz["call_frames"]]
            with np.load(fa) as z:
                obs = [int(x) for x in z["obs_index"]]
            elig = []
            for c in calls:
                if c["t"] not in cf or c["t"] not in obs:
                    continue
                p = c["patch"].get("head")
                if p is None or c["occluded"].get("head", False):
                    continue
                counts = A.patch_label_counts(sz["segP/head"][cf.index(c["t"])], geom_label)
                if counts.get(target, np.zeros(1)).sum() < A.MIN_PX:
                    continue
                elig.append({**c, "counts": counts})
            if not elig:
                EXCLUDED.append({"task": int(r["task_id"]), "init": int(r["init_state_index"]), "seed": seed,
                                 "reason": "no eligible pre-grasp request"})
            if elig:
                eps.append({"run": run, "attn": fa, "stem": stem, "task": int(r["task_id"]),
                            "init": int(r["init_state_index"]), "seed": seed, "success": bool(r["official_success"]),
                            "t_c": ev["t_c"], "target": target, "calls": elig})
    eps.sort(key=lambda e: (e["seed"], e["task"], e["init"]))
    return eps


def mass3(m: np.ndarray, r: int, c: int):
    """raw attention mass in the (clipped) 3 x 3 patch neighbourhood, and the same as a ratio over a uniform map."""
    rs, cs = range(max(r - 1, 0), min(r + 2, 16)), range(max(c - 1, 0), min(c + 2, 16))
    idx = [rr * 16 + cc for rr in rs for cc in cs]
    raw = float(m[idx].sum())
    return raw, raw * 256.0 / len(idx)


def patch_label(counts: dict, target: str, idx: int) -> str:
    names = sorted(counts)
    lab = names[int(np.argmax([counts[n][idx] for n in names]))]
    if lab == target:
        return "target"
    if lab.startswith("akita_black_bowl"):
        return "same-looking bowl"
    return lab if lab in ("robot", "other") else f"object:{lab}"


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    eps = load_eval_episodes()
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(eps), N_FRAMES, replace=False).tolist())
    frames = []
    for i in pick:
        e = eps[i]
        c = e["calls"][int(rng.integers(len(e["calls"])))]
        frames.append((e, c))

    rows = []
    for e, c in frames:
        with np.load(e["attn"]) as z:
            obs = [int(x) for x in z["obs_index"]]
            last = z["last"][obs.index(c["t"])].astype(np.float64)       # [18, 8, 768]
        blk = last[..., 0:256]
        blk = blk / np.maximum(blk.sum(-1, keepdims=True), 1e-30)          # analyze.attn_maps normalization
        maps = {"selected": blk[SELECTED[1], SELECTED[2]], "mean": blk.mean((0, 1)),
                "inherited": blk[INHERITED[1], INHERITED[2]]}
        with np.load(e["run"] / "episodes" / f"{e['stem']}.npz") as z:
            raw = z["obs_agentview_image"][c["t"]]
        img = np.asarray(Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((224, 224), Image.BILINEAR))
        rows.append({"e": e, "c": c, "maps": maps, "img": img})

    cbs = []
    vmax = {k: max(float(r["maps"][k].max()) for r in rows) for k, _ in COLS}
    cmap = fs.sequential_cmap()
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(8.0, 2.05 * n + 0.6), gridspec_kw={"hspace": 0.12, "wspace": 0.04})
    fs.style_axes(fig, axes.ravel().tolist())
    up = np.ones((14, 14))
    data = {"description": "A2: action-query attention (head camera, last action token, denoise step 0) of the selected "
                           "unit, the mean over all heads, and the inherited unit on held-out pre-grasp requests",
            "frame_rule": __doc__.split("Frame rule (fixed before drawing):")[1].split("Maps:")[0].strip(),
            "units": {"selected": "last:L12H3", "mean": "mean over last:L0-17 H0-7 (144 maps)",
                      "inherited": "last:L8H2"},
            "index_convention": "layer and head 0-based; patch (row, col) on the 16 x 16 head-camera grid in policy "
                                "image orientation (row 0 = top, col 0 = left as displayed)",
            "mass_3x3": "sum of the block-normalized map over the 3 x 3 patch neighbourhood of the grasp patch "
                        "(uniform map = 9/256 = 0.0352); ratio_over_uniform = mass * 256 / |N|",
            "color_scale": {k: [0.0, vmax[k]] for k, _ in COLS},
            "eligible_episodes": len(eps), "eligible_requests": int(sum(len(e["calls"]) for e in eps)),
            "excluded_heldout_episodes": EXCLUDED,
            "frames": []}
    for ri, r in enumerate(rows):
        e, c, img = r["e"], r["c"], r["img"]
        pr, pc = c["patch"]["head"]
        u, v, _ = c["uvz"]["head"]
        x, y = ((G.W - 1 - u) + 0.5) * 224 / G.W - 0.5, (v + 0.5) * 224 / G.W - 0.5
        tpx = c["counts"][e["target"]].reshape(16, 16) > 0
        twins = [k for k in c["counts"] if k.startswith("akita_black_bowl") and k != e["target"]]
        ax = axes[ri, 0]
        ax.imshow(img)
        ax.contour(np.kron(tpx, up), levels=[0.5], colors=[fs.CATEGORICAL[0]], linewidths=1.1)
        for tw in twins:
            ax.contour(np.kron(c["counts"][tw].reshape(16, 16) > 0, up), levels=[0.5], colors=[fs.CATEGORICAL[1]],
                       linewidths=0.9, linestyles="dashed")
        ax.add_patch(plt.Rectangle((pc * 14 - 0.5, pr * 14 - 0.5), 14, 14, fill=False, ec="red", lw=1.1))
        ax.plot([x], [y], marker="+", color="red", ms=7, mew=1.3)
        ax.set_ylabel(f"task {e['task']}, seed {e['seed']}\nrequest {c['k']} (step {c['t']})", fontsize=6.5)
        fr = {"task": e["task"], "init": e["init"], "seed": e["seed"], "request_index": c["k"], "env_step": c["t"],
              "grasp_step": e["t_c"], "episode_success": e["success"], "grasp_patch": [pr, pc],
              "grasp_pixel_224": [round(x, 2), round(y, 2)], "target_pixels_224": int(c["counts"][e["target"]].sum()),
              "cells": {}}
        for ci, (k, title) in enumerate(COLS, start=1):
            m = r["maps"][k]
            ax = axes[ri, ci]
            ax.imshow(img, alpha=0.35)
            im = ax.imshow(np.kron(m.reshape(16, 16), up), cmap=cmap, alpha=0.7, vmin=0.0, vmax=vmax[k])
            ax.contour(np.kron(tpx, up), levels=[0.5], colors=[fs.CATEGORICAL[0]], linewidths=0.8)
            ax.add_patch(plt.Rectangle(((pc - 1) * 14 - 0.5, (pr - 1) * 14 - 0.5), 42, 42, fill=False, ec="red", lw=1.0))
            top = int(m.argmax())
            ax.add_patch(plt.Rectangle(((top % 16) * 14 - 0.5, (top // 16) * 14 - 0.5), 14, 14, fill=False, ec="white",
                                       lw=1.0, ls="--"))
            raw3, ratio = mass3(m, pr, pc)
            ax.text(4, 218, f"3x3: {raw3:.3f}", fontsize=6.5, color=fs.INK, va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
            fr["cells"][k] = {"mass_3x3": raw3, "ratio_over_uniform": ratio, "top_patch": [top // 16, top % 16],
                              "top_patch_label": patch_label(c["counts"], e["target"], top),
                              "map_max": float(m.max())}
            if ri == 0:
                ax.set_title(title, fontsize=8, color=fs.INK)
            if ri == n - 1:
                cb = fig.colorbar(im, ax=axes[:, ci].tolist(), orientation="horizontal", fraction=0.025, pad=0.02,
                                  aspect=25)
                cb.ax.tick_params(labelsize=6)
                cb.set_label("attention weight", fontsize=6)
                cbs.append(cb)
        data["frames"].append(fr)
    axes[0, 0].set_title("head camera", fontsize=8, color=fs.INK)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.canvas.draw()
    y0 = min(cb.ax.get_position().y0 for cb in cbs) - 0.035
    fig.text(0.5, y0,"blue: target; orange dashed: same-looking bowl; red +: projected later grasp point, red box: "
             "its patch (RGB) /\n3x3 neighbourhood (maps); white dashed: top patch; 3x3 = attention mass in the red box "
             "(uniform map: 0.035);\nattention weights sum to 1 over the 256 head-camera patches; color scale shared within each column", ha="center", va="top", fontsize=6, color=fs.INK)
    fig.savefig(OUT / "fig_head_vs_mean.png", dpi=300, bbox_inches="tight", facecolor=fs.SURFACE)
    fig.savefig(OUT / "fig_head_vs_mean.pdf", bbox_inches="tight", facecolor=fs.SURFACE,
                metadata={"Creator": None, "Producer": None})
    plt.close(fig)
    (OUT / "fig_head_vs_mean.json").write_text(json.dumps(data, indent=1))

    # unit score table
    ren = {"pool": "pooling", "layer": "layer", "head": "head", "R4_cal": "score_libero_cal",
           "R4S_cal": "score_safelibero_cal", "E1_eval": "target_identification_eval"}
    with open(SCORES_IN) as f:
        src = list(csv.DictReader(f))
    assert len(src) == 288, len(src)
    with open(OUT / "unit_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(ren.values()))
        for row in src:
            w.writerow([row[k] for k in ren])

    print(json.dumps({"eligible_episodes": data["eligible_episodes"], "eligible_requests": data["eligible_requests"],
                      "vmax": vmax, "frames": [{k: v for k, v in fr.items() if k != "cells"} | {
                          "cells": {kk: (round(vv["mass_3x3"], 4), vv["top_patch"], vv["top_patch_label"])
                                    for kk, vv in fr["cells"].items()}} for fr in data["frames"]]}, indent=1))


if __name__ == "__main__":
    main()
