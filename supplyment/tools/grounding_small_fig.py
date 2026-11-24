#!/usr/bin/env python3
"""Figure for the small paired grounding comparison (grounding_small.py output). CPU only.

(a) per-frame precision, AG3S (v3 setting) vs Grounded-SAM-2, frames where both have an output;
(b) means with paired episode-bootstrap 95 % CI of the difference for precision / recall / IoU, and ID;
(c) 4 example frames. Selection rule (fixed before drawing): among the random-40 frames where both methods have an
    output, sort by (AG3S precision - Grounded-SAM-2 precision) and take the frames at the 12.5 / 37.5 / 62.5 / 87.5 %
    quantiles of that order (representative, not best-case). Head camera; orange = AG3S region R_t,
    blue = Grounded-SAM-2 mask, white = simulator target (scoring only).

  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=.:supplyment/tools:experiments/segmentation/grounding_eval \
      .venv-ag3s/bin/python supplyment/tools/grounding_small_fig.py OUT_DIR
"""
import csv, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ""); os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import demo_surface_graph as D
import demo_surface_graph_v2 as V
import grounding_small as GS

out = sys.argv[1]
tag = "lam0.01"
rows = list(csv.DictReader(open(f"{out}/frames_random40_{tag}.csv")))
S = json.load(open(f"{out}/summary_{tag}.json"))["random40"]
f = lambda x: float(x) if x not in ("", "None") else None
both = [r for r in rows if f(r["ag3s_prec"]) is not None and f(r["gsam2_prec"]) is not None]
both.sort(key=lambda r: (f(r["ag3s_prec"]) - f(r["gsam2_prec"]), r["cell"], r["stem"], int(r["call"])))
qs = [0.125, 0.375, 0.625, 0.875]
ex = [both[min(len(both) - 1, int(q * len(both)))] for q in qs]
json.dump([{k: r[k] for k in ("cell", "stem", "call", "ag3s_prec", "gsam2_prec", "ag3s_iou", "gsam2_iou")} for r in ex],
          open(f"{out}/examples.json", "w"), indent=1)

# images for the examples
GS.setup({"lam": 0.01})
pool = {(t["cell"], t["stem"], t["call"]): t for t in V.pool()[:40]}
panels = []
for r in ex:
    t = pool[(r["cell"], r["stem"], int(r["call"]))]
    _, imgs = D.run_one(dict(t, _cat="ex", _n=0), "x")
    im = [i for i in imgs if i["cam"] == "head"][0]
    pz = np.load(GS.GSAM / r["cell"] / f"{r['stem']}.npz", allow_pickle=True)
    gm = np.unpackbits(pz["packed_head"], axis=-1)[..., : int(pz["shape_head"][-1])].astype(bool)[int(r["call"])]
    panels.append((r, im, gm))

fig = plt.figure(figsize=(11.0, 6.2))
gsp = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.05], hspace=0.35, wspace=0.25)
a = fig.add_subplot(gsp[0, 0:2])
x = np.array([f(r["gsam2_prec"]) for r in both]); y = np.array([f(r["ag3s_prec"]) for r in both])
a.scatter(x, y, s=18, c="tab:orange", edgecolor="k", lw=0.4)
a.plot([0, 1], [0, 1], color="0.5", ls="--", lw=0.8)
a.set_xlim(-0.02, 1.02); a.set_ylim(-0.02, 1.02); a.set_aspect("equal")
a.set_xlabel("Grounded-SAM-2 precision"); a.set_ylabel("AG3S-VLA precision")
a.set_title(f"(a) per-frame precision, {len(both)} frames with both outputs\nabove diagonal: {int((y > x).sum())}, below: {int((y < x).sum())}", fontsize=9)
a = fig.add_subplot(gsp[0, 2:4])
mets = [("precision", "prec_frames_both_output", "prec"), ("recall", "rec", "rec"), ("IoU", "iou", "iou"), ("ID", "id", None)]
w = 0.38
for j, (lab, key, bk) in enumerate(mets):
    va = S["ag3s"][key][0] if isinstance(S["ag3s"][key], list) else S["ag3s"][key]
    vb = S["gsam2"][key][0] if isinstance(S["gsam2"][key], list) else S["gsam2"][key]
    a.bar(j - w / 2, va, w, color="tab:orange", label="AG3S-VLA" if j == 0 else None)
    a.bar(j + w / 2, vb, w, color="tab:blue", label="Grounded-SAM-2" if j == 0 else None)
    a.text(j - w / 2, va + 0.02, f"{va:.2f}", ha="center", fontsize=7); a.text(j + w / 2, vb + 0.02, f"{vb:.2f}", ha="center", fontsize=7)
labs = []
for lab, key, bk in mets:
    if bk:
        b = S["boot"][bk]
        labs.append(f"{lab}\nΔ {b['diff']:+.2f}\n[{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]")
    else:
        labs.append(lab)
a.set_xticks(range(len(mets))); a.set_xticklabels(labs, fontsize=7.5); a.set_ylim(0, 1.0)
a.legend(fontsize=7, loc="upper right")
a.set_title(f"(b) means, random {S['n']} pre-grasp requests (precision: frames with both outputs)\n"
            "Δ = AG3S − GSAM2, paired episode bootstrap 95 % CI", fontsize=9)
for j, (r, im, gm) in enumerate(panels):
    a = fig.add_subplot(gsp[1, j])
    H, W = im["gt"].shape
    a.imshow(im["rgb"])
    ov = np.zeros((H, W, 4)); ov[gm] = (0.1, 0.35, 1.0, 0.45); ov[im["R"]] = (1.0, 0.45, 0.0, 0.6); a.imshow(ov)
    a.contour(im["gt"].astype(float), levels=[0.5], colors="white", linewidths=0.8)
    a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{r['cell']} {r['stem'].replace('safelibero_', '')} req {r['call']}\n"
                f"P: AG3S {f(r['ag3s_prec']):.2f} / GSAM2 {f(r['gsam2_prec']):.2f}", fontsize=7.5)
fig.text(0.5, 0.02, "(c) examples at the 12.5 / 37.5 / 62.5 / 87.5 % quantiles of the precision difference (head camera). "
         "orange = AG3S-VLA R_t, blue = Grounded-SAM-2 mask, white = target (simulator, scoring only)", ha="center", fontsize=8)
fig.savefig(f"{out}/fig_grounding_small.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{out}/fig_grounding_small.pdf", bbox_inches="tight")
print("done", [(r["stem"], r["call"]) for r in ex])
