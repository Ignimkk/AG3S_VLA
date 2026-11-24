#!/usr/bin/env python3
"""Figures of the identity-centering experiment (each PNG has a same-name .json sidecar with the numbers it draws).

F1 idc-reid-bars        eval M1 / M1-hard / M2 per variant at the main layer, mean and 95 % episode-bootstrap CI
F2 idc-cos-dist         eval cosine to the first-frame memory: target vs same-looking bowl vs other objects (V0, V1, best)
F3 idc-scene-similarity real scene: policy image, object masks, per-patch similarity to the memory for V0 / V1 / best
                        (example rule fixed before looking: the first eval episode, its first request with both bowls valid)
F4 idc-layers           eval M1 per variant and layer

usage: .venv-ag3s/bin/python paper/tools/identity_centering/figures.py FEAT SEG OUT
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path("/mnt/dev/AG3S_VLA")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyze as A  # noqa: E402

from AG3S.ag3s.experiments.common import figstyle as fs  # noqa: E402


def save(fig, out, name, data):
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight", facecolor=fs.SURFACE)
    (out / f"{name}.json").write_text(json.dumps(data, indent=1, default=float))


def best_variant(lay):
    v = max(A.VARIANTS, key=lambda k: lay["variants"][k]["eval"]["M1"]["mean"])
    return v


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    feat, seg, out = (pathlib.Path(x) for x in sys.argv[1:4])
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    S = json.loads((out / "summary.json").read_text())
    L = str(A.MAIN_LAYER)
    lay = S["layers"][L]
    best = best_variant(lay)
    labels = [f"{v}\n{A.NAMES[v]}" + (f"\nD={lay['variants'][v]['D']}" if lay["variants"][v]["D"] else "") for v in A.VARIANTS]

    # F1
    fig, ax = plt.subplots(figsize=(9, 3.4))
    fs.style_axes(fig, ax)
    metrics = (("M1", "first-frame memory"), ("M1_hard", "same-looking bowl visible"), ("M2", "chain memory"))
    w = 0.26
    data = {}
    for j, (m, name) in enumerate(metrics):
        mu = [lay["variants"][v]["eval"][m]["mean"] for v in A.VARIANTS]
        ci = np.array([lay["variants"][v]["eval"][m]["ci95"] for v in A.VARIANTS])
        x = np.arange(len(A.VARIANTS)) + (j - 1) * w
        ax.bar(x, mu, w, color=fs.CATEGORICAL[j], label=name)
        ax.errorbar(x, mu, yerr=[np.array(mu) - ci[:, 0], ci[:, 1] - np.array(mu)], fmt="none", ecolor=fs.INK_2, lw=0.8)
        data[m] = {v: lay["variants"][v]["eval"][m] for v in A.VARIANTS}
    ax.set_xticks(np.arange(len(A.VARIANTS)), labels, fontsize=7)
    ax.set_ylabel("re-identification top-1 (eval episodes)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower right")
    ax.set_title(f"Layer {L}: which object is the remembered target? (LIBERO spatial, {lay['variants']['V1']['eval']['M1']['n']} eval episodes)",
                 fontsize=9, color=fs.INK)
    save(fig, figdir, "idc-reid-bars", {"layer": A.MAIN_LAYER, "metrics": data,
                                        "vs_V1": {v: lay["variants"][v]["vs_V1"] for v in A.VARIANTS}})
    plt.close(fig)

    # F2
    cos = np.load(out / "eval_cos.npz")
    show = ["V0", "V1"] + ([best] if best not in ("V0", "V1") else [])
    fig, axes = plt.subplots(1, len(show), figsize=(3.2 * len(show), 3), sharey=False)
    fs.style_axes(fig, axes)
    data = {}
    for ax, v in zip(np.atleast_1d(axes), show):
        groups = [("target", f"L{L}_{v}_target_cos", fs.CATEGORICAL[0]), ("same-looking bowl", f"L{L}_{v}_twin_cos", fs.CATEGORICAL[1]),
                  ("other objects", f"L{L}_{v}_other_cos", fs.CATEGORICAL[2])]
        lo = min(float(cos[k].min()) for _, k, _ in groups if cos[k].size)
        hi = max(float(cos[k].max()) for _, k, _ in groups if cos[k].size)
        bins = np.linspace(lo, hi, 40)
        data[v] = {}
        for name, k, c in groups:
            if cos[k].size:
                ax.hist(cos[k], bins=bins, histtype="step", color=c, lw=1.4, density=True, label=name)
                data[v][name] = {"n": int(cos[k].size), "median": float(np.median(cos[k])),
                                 "q10": float(np.percentile(cos[k], 10)), "q90": float(np.percentile(cos[k], 90))}
        ax.set_title(f"{v} {A.NAMES[v]}", fontsize=8, color=fs.INK)
        ax.set_xlabel("cosine to first-frame target memory")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7)
    save(fig, figdir, "idc-cos-dist", {"layer": A.MAIN_LAYER, "groups": data})
    plt.close(fig)

    # F3
    from benchmark.runners.attention_audit import client_images

    eps = A.load_episodes(feat, seg)
    ev = [e for e in eps if e["split"] == "eval"]
    pick = None
    for e in ev:
        valid = [{o: c for o, c in r["regions"].items() if c.sum() >= A.MIN_PX} for r in e["reqs"]]
        ref = next((i for i, v in enumerate(valid) if e["target"] in v), None)
        if ref is None:
            continue
        nxt = next((i for i, v in enumerate(valid) if i > ref and e["target"] in v
                    and any(o != e["target"] and o.startswith("akita_black_bowl") for o in v)), None)
        if nxt is not None:
            pick = (e, ref, nxt)
            break
    if pick is not None:
        e, ref, nxt = pick
        cal = A.calibrate(eps, A.MAIN_LAYER)
        H = np.load(e["feat"])[f"h{A.MAIN_LAYER}"]
        run = sorted(A.RESULTS.glob(f"*_{e['feat'].parent.name}"))[0]
        ez = np.load(run / "episodes" / f"{e['stem']}.npz")
        img, _ = client_images(ez["obs_agentview_image"][e["reqs"][nxt]["t"]], ez["obs_robot0_eye_in_hand_image"][e["reqs"][nxt]["t"]], 224)
        twin = [o for o in e["reqs"][nxt]["regions"] if o != e["target"] and o.startswith("akita_black_bowl")][0]
        fig, axes = plt.subplots(1, 1 + len(show), figsize=(3.1 * (1 + len(show)), 3.3))
        fs.style_axes(fig, axes)
        axes[0].imshow(img)
        for k, (o, c) in enumerate(((e["target"], fs.CATEGORICAL[0]), (twin, fs.CATEGORICAL[1]))):
            m = e["reqs"][nxt]["regions"][o].reshape(16, 16) > 0
            axes[0].contour(np.kron(m, np.ones((14, 14))), levels=[0.5], colors=[c], linewidths=1.2)
        axes[0].set_title(f"{e['stem']} s{e['seed']} t={e['reqs'][nxt]['t']}\nblue: target, orange: same-looking bowl", fontsize=7)
        data = {"episode": f"{e['stem']}_s{e['seed']}", "memory_request_t": e["reqs"][ref]["t"], "shown_request_t": e["reqs"][nxt]["t"],
                "target": e["target"], "twin": twin, "rule": "first eval episode, first request after the memory with both bowls valid"}
        for ax, v in zip(axes[1:], show):
            X = A.token_features(H, v, cal, lay["variants"][v]["D"])
            g = A.region_desc(X[e["reqs"][ref]["i"]], e["reqs"][ref]["regions"][e["target"]])
            sim = (X[e["reqs"][nxt]["i"]] @ g).reshape(16, 16)
            ax.imshow(img, alpha=0.35)
            im = ax.imshow(np.kron(sim, np.ones((14, 14))), cmap=fs.sequential_cmap(), alpha=0.75)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
            ct = float(A.region_desc(X[e["reqs"][nxt]["i"]], e["reqs"][nxt]["regions"][e["target"]]) @ g)
            cw = float(A.region_desc(X[e["reqs"][nxt]["i"]], e["reqs"][nxt]["regions"][twin]) @ g)
            ax.set_title(f"{v} {A.NAMES[v]}\ncos target {ct:.3f} / twin {cw:.3f}", fontsize=7)
            data[v] = {"cos_target": ct, "cos_twin": cw, "patch_sim_min": float(sim.min()), "patch_sim_max": float(sim.max())}
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        save(fig, figdir, "idc-scene-similarity", data)
        plt.close(fig)

    # F4
    fig, ax = plt.subplots(figsize=(5, 3))
    fs.style_axes(fig, ax)
    data = {}
    for j, v in enumerate(A.VARIANTS):
        ys = [S["layers"][str(l)]["variants"][v]["eval"]["M1"]["mean"] for l in A.LAYERS]
        ax.plot(A.LAYERS, ys, marker="o", color=fs.CATEGORICAL[j], label=f"{v} {A.NAMES[v]}")
        data[v] = dict(zip(map(str, A.LAYERS), ys))
    ax.set_xticks(A.LAYERS)
    ax.set_xlabel("layer (residual stream entering)")
    ax.set_ylabel("eval M1")
    ax.legend(frameon=False, fontsize=6)
    save(fig, figdir, "idc-layers", data)
    plt.close(fig)

    # F5 before vs after the lift (pre-registered as "report only"), eval requests pooled, main layer
    rows = [json.loads(l) for l in open(out / "per_request.jsonl")]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    fs.style_axes(fig, ax)
    data = {}
    for j, (name, lifted) in enumerate((("before lift", False), ("bowl lifted in the gripper", True))):
        ys, ns, tw = [], [], []
        for v in A.VARIANTS:
            R = [r for r in rows if r["layer"] == A.MAIN_LAYER and r["variant"] == v and r["split"] == "eval" and r["lifted"] == lifted]
            ys.append(float(np.mean([r["first_ok"] for r in R])) if R else np.nan)
            ns.append(len(R))
            wrong = [r for r in R if not r["first_ok"]]
            tw.append(sum(1 for r in wrong if r["cos_twin"] is not None
                          and (r["cos_other_max"] is None or r["cos_twin"] >= r["cos_other_max"])))
        ax.bar(np.arange(len(A.VARIANTS)) + (j - 0.5) * 0.38, ys, 0.38, color=fs.CATEGORICAL[j], label=f"{name} (n={ns[0]})")
        data[name] = {v: {"acc": y, "n": n, "wrong_won_by_twin": t, "wrong": int(round(n * (1 - y)))}
                      for v, y, n, t in zip(A.VARIANTS, ys, ns, tw)}
    ax.set_xticks(np.arange(len(A.VARIANTS)), [f"{v}\n{A.NAMES[v]}" for v in A.VARIANTS], fontsize=7)
    ax.set_ylabel(f"re-identification top-1 (layer {A.MAIN_LAYER})")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    save(fig, figdir, "idc-lift-split", {"layer": A.MAIN_LAYER, "pooled_eval_requests": data})
    plt.close(fig)


if __name__ == "__main__":
    main()
