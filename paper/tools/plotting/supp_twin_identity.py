#!/usr/bin/env python3
"""Supplementary figure: telling identical objects apart (two identical black bowls, LIBERO-Spatial held-out).

Panels
  (a) head view of one held-out pre-grasp call: target (blue), identical twin (orange), and the patch where the
      policy later closes its gripper (red square; proprioception + calibration, no labels)
  (b) attention of the inherited unit (last:L8H2) on the same view, dashed = top patch
  (c) attention of the unit selected by the grasp-location score (last:L12H3), dashed = top patch
  (d) held-out rates per selection rule: top patch on the target / on the twin (95 % episode bootstrap CI)
  (e) appearance descriptors (hidden-state region features, layer 8): AUROC of target vs other objects and target vs
      twin, raw vs frame-mean centred -> centring separates other objects, not the twin

Example rule (stated in the caption): among held-out pre-grasp head views where both bowls have >= 64 px, the first
in (tag, stem, t) order whose inherited-unit top patch lies on the twin and selected-unit top patch on the target.
The counts of both directions are written to the sidecar.

All numbers are read from existing records; nothing is re-measured here.
usage: .venv-ag3s/bin/python paper/tools/plotting/supp_twin_identity.py [--list]
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path("/mnt/dev/AG3S_VLA")
AHS = ROOT / "paper/tools/action_head_select"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(AHS))
import analyze as A  # noqa: E402

from AG3S.ag3s.experiments.common import figstyle as fs  # noqa: E402

FEAT = pathlib.Path("/mnt/dev/AG3S_VLA-storage/results/benchmark/20261113_110ae677_sdm-action-head-attn")
AHS_OUT = ROOT / "outputs/2026-11-13_action_head_intent_selection"
IDC_OUT = ROOT / "outputs/2026-11-13_identity_centering_offline"
OUT = ROOT / "paper/figures/supp_twin_identity"
UNITS = {"inherited": ("last", 8, 2), "selected": ("last", 12, 3)}
RULES = (("R0", "inherited\n(L8H2)"), ("R3", "entropy\n[Kang]"), ("R2", "GT-identity\nselection"),
         ("R4", "grasp score\n(ours, L12H3)"))
CROP = (190, 175, 30)  # display crop of the 224 px view: (bottom row, right col, top row) - bowls are in the left half
BLUE, ORANGE, RED = fs.CATEGORICAL[0], fs.CATEGORICAL[1], "#e34948"


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def views():
    """Yield held-out pre-grasp head views with both bowls visible: dict with episode, t, maps, label grids."""
    for e in sorted((e for e in A.load_pool(FEAT, A.POOL_L, with_gt=True) if e["task"] not in A.L_CAL_TASKS),
                    key=lambda e: (e["tag"], e["stem"])):
        obs, M, _ = A.attn_maps(e)
        pos = {t: i for i, t in enumerate(obs)}
        tc = e["event"]["t_c"]
        gpatch = {c["t"]: c["patch"].get("head") for c in e["intent"]}
        for t in sorted(e["gt"]):
            if t not in pos or (tc is not None and t >= tc):
                continue
            counts = e["gt"][t]["head"]
            twins = [n for n in e["twins"] if counts.get(n, np.zeros(1)).sum() >= A.MIN_PX]
            if counts.get(e["target"], np.zeros(1)).sum() < A.MIN_PX or not twins:
                continue
            names = sorted(counts)
            maj = np.array(names)[np.stack([counts[n] for n in names]).argmax(0)]
            out = {"e": e, "t": t, "twin": twins[0], "maj": maj, "grasp_patch": gpatch.get(t)}
            for k, (p, l, h) in UNITS.items():
                m = M[pos[t], A.POOLS.index(p), l, h, 0]
                out[k] = m
                out[k + "_top"] = str(maj[int(m.argmax())])
            yield out


def label(v, k):
    lab = v[k + "_top"]
    return "target" if lab == v["e"]["target"] else ("twin" if lab in v["e"]["twins"] else "other")


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from PIL import Image

    V = list(views())
    tab = {}
    for v in V:
        key = (label(v, "inherited"), label(v, "selected"))
        tab[key] = tab.get(key, 0) + 1
    print("held-out head views with both bowls >= 64 px:", len(V))
    for k in sorted(tab):
        print("  inherited %-6s selected %-6s %d" % (k[0], k[1], tab[k]))
    pick = next((v for v in V if label(v, "inherited") == "twin" and label(v, "selected") == "target"
                 and v["grasp_patch"] is not None), None)
    if "--list" in sys.argv or pick is None:
        print("example:", None if pick is None else (pick["e"]["tag"][:30], pick["e"]["stem"], pick["t"]))
        return

    e, t = pick["e"], pick["t"]
    with np.load(A.run_dir(e["tag"]) / "episodes" / f"{e['stem']}.npz") as z:
        raw = z["obs_agentview_image"][t]
    img = np.asarray(Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((224, 224), Image.BILINEAR))
    up = np.ones((14, 14))
    tpx = e["gt"][t]["head"][e["target"]].reshape(16, 16) > 0
    wpx = e["gt"][t]["head"][pick["twin"]].reshape(16, 16) > 0
    pr, pc = pick["grasp_patch"]

    S = json.loads((AHS_OUT / "summary.json").read_text())["results"]
    I = json.loads((IDC_OUT / "summary.json").read_text())["layers"]["8"]["variants"]

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(6.875, 4.1))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 0.8], hspace=0.38, wspace=0.75)
    ax_img = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(3)]
    ax_bar = fig.add_subplot(gs[1, 0:4])
    ax_auc = fig.add_subplot(gs[1, 4:6])
    fs.style_axes(fig, [ax_bar, ax_auc])
    fig.patch.set_facecolor("white")

    def outline(ax, mask, color):
        ax.contour(np.kron(mask, up), levels=[0.5], colors=[color], linewidths=1.3)

    def grasp(ax):
        ax.add_patch(Rectangle((pc * 14 - 0.5, pr * 14 - 0.5), 14, 14, fill=False, ec=RED, lw=1.5))

    ax_img[0].imshow(img)
    outline(ax_img[0], tpx, BLUE)
    outline(ax_img[0], wpx, ORANGE)
    grasp(ax_img[0])
    ax_img[0].set_title("(a) target, identical twin,\nand where the policy grasps", loc="left")
    titles = {"inherited": "(b) inherited unit L8H2", "selected": "(c) selected unit L12H3"}
    data_maps = {}
    for ax, k in zip(ax_img[1:], ("inherited", "selected")):
        m = pick[k].reshape(16, 16)
        ax.imshow(img, alpha=0.55)
        ax.imshow(np.kron(np.sqrt(m / m.max()), up), cmap="Blues", alpha=0.62, vmin=0, vmax=1)
        outline(ax, tpx, BLUE)
        outline(ax, wpx, ORANGE)
        top = int(m.argmax())
        ax.add_patch(Rectangle(((top % 16) * 14 - 0.5, (top // 16) * 14 - 0.5), 14, 14, fill=False, ec="black",
                               lw=1.3, ls="--"))
        grasp(ax)
        ax.set_title(f"{titles[k]}\nattention peak on the {label(pick, k)}", loc="left")
        data_maps[k] = {"unit": "%s:L%dH%d" % UNITS[k], "top_patch": [top // 16, top % 16],
                        "top_label": label(pick, k)}
    for ax in ax_img:
        ax.set_xlim(-0.5, CROP[1] - 0.5)
        ax.set_ylim(CROP[0] - 0.5, CROP[2] - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ax_img[0].legend(handles=[Patch(fc="none", ec=BLUE, label="target"), Patch(fc="none", ec=ORANGE, label="twin"),
                              Patch(fc="none", ec=RED, label="later grasp")],
                     loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=5.5, frameon=False,
                     handlelength=1.0, columnspacing=0.8)

    x = np.arange(len(RULES))
    w = 0.38
    bars = {}
    for j, (key, ylab, col) in enumerate((("E1", "peak on target", BLUE), ("E2", "peak on twin", ORANGE))):
        ys = [S[r]["E1_identity" if key == "E1" else "E2_twin"] for r, _ in RULES]
        ci = np.array([S[r]["E1_ci95" if key == "E1" else "E2_ci95"] for r, _ in RULES])
        err = np.abs(ci.T - np.array(ys))
        ax_bar.bar(x + (j - 0.5) * w, ys, w, color=col, label=ylab)
        ax_bar.errorbar(x + (j - 0.5) * w, ys, yerr=err, fmt="none", ecolor="#444", lw=0.8, capsize=1.5)
        for xi, y, hi in zip(x, ys, ci[:, 1]):
            ax_bar.text(xi + (j - 0.5) * w, max(y, hi) + 0.02, f"{y:.2f}", ha="center", fontsize=5.5, color="#333")
        bars[key] = {r: {"mean": S[r]["E1_identity" if key == "E1" else "E2_twin"],
                         "ci95": S[r]["E1_ci95" if key == "E1" else "E2_ci95"], "unit": S[r]["unit"]} for r, _ in RULES}
    ax_bar.set_xticks(x, [n for _, n in RULES], fontsize=6)
    ax_bar.set_ylim(0, 0.85)
    ax_bar.set_ylabel("fraction of pre-grasp views")
    ax_bar.set_title("(d) which unit to read: held-out, 15 episodes, 491 views", loc="left")
    ax_bar.legend(fontsize=6, frameon=False, loc="upper left", ncol=2)

    auc = {v: {"other objects": I[v]["eval_auroc"], "identical twin": I[v]["eval_auroc_twin"]} for v in ("V0", "V1")}
    for j, (v, name, col) in enumerate((("V0", "raw", "#9aa5b1"), ("V1", "centred", BLUE))):
        ys = [auc[v]["other objects"], auc[v]["identical twin"]]
        ax_auc.bar(np.arange(2) + (j - 0.5) * w, ys, w, color=col, label=name)
        for xi, y in enumerate(ys):
            ax_auc.text(xi + (j - 0.5) * w, y + 0.01, f"{y:.2f}", ha="center", fontsize=5.5, color="#333")
    ax_auc.axhline(0.5, color="#888", lw=0.6, ls=":")
    ax_auc.set_xticks([0, 1], ["target vs\nother objects", "target vs\nidentical twin"], fontsize=6)
    ax_auc.set_ylim(0.5, 1.05)
    ax_auc.set_ylabel("AUROC (pooled requests)")
    ax_auc.set_title("(e) appearance descriptor", loc="left")
    ax_auc.legend(fontsize=6, frameon=False, loc="upper left", ncol=2)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"supp-twin-identity.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    side = {
        "artifact_id": "FS-twin-identity",
        "status": "MEASURED (offline replay of recorded runs); qualitative example selected by the stated rule",
        "scope": "LIBERO-Spatial (Panda, frozen pi0.5-LIBERO), held-out tasks 4,6-9 x seeds 7,8,9 = 15 episodes; "
                 "every scene has two identical akita_black_bowl instances. Offline: does not measure closed-loop SR/SSR.",
        "panels": {
            "a-c": {"episode": f"{e['tag']}/{e['stem']}", "t": t, "twin": pick["twin"], "grasp_patch": [pr, pc],
                    "maps": data_maps, "map_normalisation": "per-view attention / max, sqrt for display only", "display_crop_rows_cols": [30, 190, 0, 175],
                    "example_rule": "first held-out pre-grasp head view in (tag, stem, t) order with target and twin "
                                    ">= 64 px whose inherited-unit peak is on the twin and selected-unit peak on the target",
                    "view_counts_inherited_vs_selected": {f"{a}->{b}": n for (a, b), n in sorted(tab.items())},
                    "n_views_both_bowls": len(V)},
            "d": {"metric": "E1 = fraction of pre-grasp (call, camera) views whose top-attention patch's majority GT "
                            "label is the target (target >= 64 px); E2 = same with the twin bowl",
                  "aggregation": "per-episode mean then mean over 15 held-out episodes; 95 % CI = episode bootstrap "
                                 "2000, seed 20261113 (episodes share scenes across seeds -> CI optimistic)",
                  "values": bars},
            "e": {"metric": "AUROC of cosine to the stored target descriptor: target vs other valid objects, and "
                            "target vs identical twin; layer 8, head camera, GT-mask regions",
                  "aggregation": "eval requests pooled (476), no CI", "values": auc},
        },
        "sources": {
            "action_head_summary": {"path": str(AHS_OUT / "summary.json"), "sha256": sha(AHS_OUT / "summary.json")},
            "identity_centering_summary": {"path": str(IDC_OUT / "summary.json"),
                                           "sha256": sha(IDC_OUT / "summary.json")},
            "attention_features": str(FEAT),
            "records": "action-head README §8; identity-centering README §6A",
        },
        "script": str(pathlib.Path(__file__).relative_to(ROOT)),
        "not_shown": "close-seed grounding (object under the policy's planned grasp point) is described in the "
                     "caption only; its replay numbers are in outputs/2026-11-08_PE_경로끝점_identity/README.md",
    }
    (OUT / "supp-twin-identity.json").write_text(json.dumps(side, indent=1, default=float, ensure_ascii=False))
    print("example:", e["stem"], e["tag"][:30], "t", t)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
