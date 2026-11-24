#!/usr/bin/env python3
"""Figures of the action-head selection experiment (each PNG has a same-name .json sidecar with the numbers it draws).

F1 ahs-identity-bars   held-out GT identity (E1) and same-looking-bowl confusion (E2) per rule, 95 % episode-bootstrap CI
F2 ahs-rank-scatter    all 288 units: label-free score R4 (x) vs GT identity score R2 (y) on calibration episodes
F3 ahs-layer-head      layer x head maps (last pooling): R4 on LIBERO cal, R4 on SafeLIBERO cal, held-out E1
F4 ahs-example         attention of R0 vs the selected unit on a held-out request, with the projected grasp point and the
                       target outline (example rule fixed before looking: first eval episode in sort order, its first
                       pre-grasp call whose target has >= 64 px in the head view)
F5 ahs-external        R4 (last, 144 cells) vs independent GT target mass on 40 pi0.5-only dev episodes (E5)

usage: .venv-ag3s/bin/python paper/tools/action_head_select/figures.py FEAT OUT
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path("/mnt/dev/AG3S_VLA")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import geometry as G  # noqa: E402

from AG3S.ag3s.experiments.common import figstyle as fs  # noqa: E402

RULES = ("R0", "R1", "R2", "R3", "R4", "R4S")
NAMES = {"R0": "current\nL8H2", "R1": "KNOWS-style\nGT mass", "R2": "GT identity", "R3": "Kang-style\nentropy",
         "R4": "ours\n(LIBERO)", "R4S": "ours\n(SafeLIBERO)"}


def save(fig, out, name, data):
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight", facecolor=fs.SURFACE)
    (out / f"{name}.json").write_text(json.dumps(data, indent=1, default=float))


def parse(u):
    p, rest = u.split(":")
    l, h = rest[1:].split("H")
    return p, int(l), int(h)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    feat, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    S = json.loads((out / "summary.json").read_text())
    sc = np.load(out / "scores.npz")
    res = S["results"]

    # F1
    fig, ax = plt.subplots(figsize=(8, 3.2))
    fs.style_axes(fig, ax)
    x = np.arange(len(RULES))
    for j, (key, ci, lab) in enumerate((("E1_identity", "E1_ci95", "target identified (top patch on target)"),
                                         ("E2_twin", "E2_ci95", "top patch on the same-looking bowl"))):
        mu = np.array([res[r][key] for r in RULES])
        c = np.array([res[r][ci] for r in RULES])
        xx = x + (j - 0.5) * 0.36
        ax.bar(xx, mu, 0.36, color=fs.CATEGORICAL[j], label=lab)
        ax.errorbar(xx, mu, yerr=[mu - c[:, 0], c[:, 1] - mu], fmt="none", ecolor=fs.INK_2, lw=0.8)
    ax.set_xticks(x, [f"{NAMES[r]}\n{res[r]['unit']}" for r in RULES], fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of held-out pre-grasp views")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"Held-out LIBERO spatial ({S['counts']['L_eval_eps_with_gt']} episodes, "
                 f"{S['counts']['L_eval_calls_cams']} views)", fontsize=9, color=fs.INK)
    save(fig, figdir, "ahs-identity-bars", {r: {k: res[r][k] for k in ("unit", "E1_identity", "E1_ci95", "E2_twin",
                                                                      "E2_ci95", "minus_R0", "minus_R2")} for r in RULES})
    plt.close(fig)

    # F2
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    fs.style_axes(fig, ax)
    r4, r2 = sc["R4"].ravel(), sc["R2"].ravel()
    pools = np.repeat([0, 1], A.NL * A.NH)
    for p, name in enumerate(A.POOLS):
        m = pools == p
        ax.scatter(r4[m], r2[m], s=9, color=fs.CATEGORICAL[p], alpha=0.7, label=f"pooling: {name}", lw=0)
    for r, mk in (("R0", "s"), ("R2", "^"), ("R4", "*")):
        p, l, h = parse(res[r]["unit"])
        i = A.POOLS.index(p) * A.NL * A.NH + l * A.NH + h
        ax.scatter(r4[i], r2[i], s=90, marker=mk, facecolor="none", edgecolor=fs.INK, lw=1.1)
        ax.annotate(f"{r} {res[r]['unit']}", (r4[i], r2[i]), xytext=(4, -10), textcoords="offset points", fontsize=6)
    ax.set_xlabel("label-free score R4 (nats over uniform)")
    ax.set_ylabel("GT identity R2 (calibration)")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.set_title(f"288 units, Spearman ρ = {S['E4']['rho_R4_R2_cal']:.2f}", fontsize=9, color=fs.INK)
    save(fig, figdir, "ahs-rank-scatter", {"rho": S["E4"]["rho_R4_R2_cal"], "R4": r4.tolist(), "R2": r2.tolist(),
                                           "units": [f"{p}:L{l}H{h}" for p, l, h in A.UNITS]})
    plt.close(fig)

    # F3
    import csv

    E1 = np.zeros((2, A.NL, A.NH))
    with open(out / "unit_scores.csv") as f:
        for row in csv.DictReader(f):
            E1[A.POOLS.index(row["pool"]), int(row["layer"]), int(row["head"])] = float(row["E1_eval"])
    panels = (("R4 score, LIBERO cal (no labels)", sc["R4"][0]), ("R4 score, SafeLIBERO cal (no labels)", sc["R4S"][0]),
              ("held-out GT identity E1", E1[0]))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    fs.style_axes(fig, axes)
    for ax, (t, M) in zip(axes, panels):
        im = ax.imshow(M, cmap=fs.sequential_cmap(), aspect="auto")
        ax.set_title(t, fontsize=8, color=fs.INK)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_xticks(range(A.NH))
        for (l, h), mk in (((8, 2), "s"), ((12, 3), "*")):
            ax.scatter(h, l, marker=mk, s=60, facecolor="none", edgecolor="red", lw=1.0)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02).ax.tick_params(labelsize=6)
    fig.suptitle("action-query attention, last action token, denoise step 0 (square = L8H2, star = L12H3)", fontsize=8)
    save(fig, figdir, "ahs-layer-head", {"R4_L_last": sc["R4"][0].tolist(), "R4_S_last": sc["R4S"][0].tolist(),
                                         "E1_last": E1[0].tolist()})
    plt.close(fig)

    # F4
    L = A.load_pool(feat, A.POOL_L, with_gt=True)
    ev = sorted([e for e in L if e["task"] not in A.L_CAL_TASKS], key=lambda e: (e["tag"], e["stem"]))
    e = ev[0]
    obs, M, _ = A.attn_maps(e)
    call = next(c for c in e["intent"] if c["t"] in e["gt"] and c["t"] in obs
                and e["gt"][c["t"]]["head"].get(e["target"], np.zeros(1)).sum() >= A.MIN_PX)
    run = A.run_dir(e["tag"])
    with np.load(run / "episodes" / f"{e['stem']}.npz") as z:
        raw = z["obs_agentview_image"][call["t"]]
    img = np.asarray(Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((224, 224), Image.BILINEAR))
    tpx = e["gt"][call["t"]]["head"][e["target"]].reshape(16, 16) > 0
    twin = [n for n in e["twins"] if n in e["gt"][call["t"]]["head"]]
    show = (("R0", res["R0"]["unit"]), ("R4", res["R4"]["unit"]))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
    fs.style_axes(fig, axes)
    axes[0].imshow(img)
    axes[0].contour(np.kron(tpx, np.ones((14, 14))), levels=[0.5], colors=[fs.CATEGORICAL[0]], linewidths=1.2)
    if twin:
        wpx = e["gt"][call["t"]]["head"][twin[0]].reshape(16, 16) > 0
        axes[0].contour(np.kron(wpx, np.ones((14, 14))), levels=[0.5], colors=[fs.CATEGORICAL[1]], linewidths=1.2)
    pr, pc = call["patch"]["head"]
    axes[0].add_patch(plt.Rectangle((pc * 14 - 0.5, pr * 14 - 0.5), 14, 14, fill=False, ec="red", lw=1.4))
    axes[0].set_title(f"{e['stem']} ({e['tag'][15:25]}) t={call['t']}\nblue target, orange same-looking bowl, "
                      f"red = later grasp", fontsize=7)
    data = {"episode": f"{e['tag']}/{e['stem']}", "t": call["t"], "grasp_patch": [pr, pc], "rule": __doc__.split("F4")[1]
            .split("F5")[0].strip()}
    i = obs.index(call["t"])
    for ax, (r, u) in zip(axes[1:], show):
        p, l, h = parse(u)
        m = M[i, A.POOLS.index(p), l, h, 0].reshape(16, 16)
        ax.imshow(img, alpha=0.35)
        im = ax.imshow(np.kron(m, np.ones((14, 14))), cmap=fs.sequential_cmap(), alpha=0.75)
        ax.add_patch(plt.Rectangle((pc * 14 - 0.5, pr * 14 - 0.5), 14, 14, fill=False, ec="red", lw=1.4))
        top = int(m.argmax())
        ax.add_patch(plt.Rectangle(((top % 16) * 14 - 0.5, (top // 16) * 14 - 0.5), 14, 14, fill=False, ec="white",
                                   lw=1.2, ls="--"))
        ax.set_title(f"{r} {u}: top patch (dashed)\nmass in 3x3 of grasp = {A.neigh_mass(m.ravel(), pr, pc) * 9 / 256:.2f}",
                     fontsize=7)
        data[r] = {"unit": u, "top_patch": [top // 16, top % 16],
                   "mass_3x3_grasp": float(A.neigh_mass(m.ravel(), pr, pc) * 9 / 256)}
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    save(fig, figdir, "ahs-example", data)
    plt.close(fig)

    # F5
    ex = np.load(out / "e5_external_scores.npz")
    E5 = json.loads((out / "e5_external.json").read_text())
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    fs.style_axes(fig, ax)
    ax.scatter(sc["R4"][0].ravel(), ex["mass_target"].ravel(), s=10, color=fs.CATEGORICAL[0], lw=0)
    for (l, h), lab in (((8, 2), "L8H2"), ((12, 3), "L12H3")):
        ax.scatter(sc["R4"][0][l, h], ex["mass_target"][l, h], s=80, facecolor="none", edgecolor=fs.INK)
        ax.annotate(lab, (sc["R4"][0][l, h], ex["mass_target"][l, h]), xytext=(4, -10), textcoords="offset points",
                    fontsize=7)
    ax.set_xlabel("label-free score R4 on LIBERO cal (last, 144 cells)")
    ax.set_ylabel("GT target mass, 40 dev episodes")
    ax.set_title(f"independent GT, Spearman ρ = {E5['all_cells']['rho_R4L_vs_mass_target']:.2f}", fontsize=9,
                 color=fs.INK)
    save(fig, figdir, "ahs-external", E5)
    plt.close(fig)


if __name__ == "__main__":
    main()
