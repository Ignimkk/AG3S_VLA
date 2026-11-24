#!/usr/bin/env python3
"""B11 (qualitative results): example grid and limitation figures for the supplement.  CPU only, reads records only.

Inputs (read only): the offline grounding evaluation of the 160 SafeLIBERO AG3S-VLA episodes of Tab. 1
(outputs/2026-11-16_grounding_offline: gt/, pred/A_recorded, pred/C_gsam2, score/) and the Tab. 1 AG3S-VLA run records
(episode npz, geometry npz, per-request call log and server chunk).  The per-frame regions are recomputed exactly as the
scorer does (experiments/segmentation/grounding_eval/score.py, imported), and each row's IoU is checked against the
recorded score.

What a panel shows (both cameras of the request; images in the upright policy orientation):
  * RGB, with the ground-truth target outline (white; simulator segmentation, used for scoring only)
  * AG3S target surface (orange): observed pixels whose 5 mm voxel holds a pixel labelled target by AG3S's point
    representation (scene cloud U target points, nearest point within 12 mm) -- the scored prediction "P" of row A
  * External mask (blue): observed pixels whose 5 mm voxel holds a Grounded-SAM-2 mask pixel (per frame, instruction
    noun prompt) -- the scored prediction of row C.  Robot pixels are excluded from both (as in scoring).

Selection rule of the example grid (fixed before drawing): frames of the main grounding table (in_main_table = 1,
5,907 frames); numpy default_rng(20261117); for each of the 8 suite x level cells in the order Spatial, Object, Goal,
Long x (I, II) draw one frame uniformly; then 2 more frames uniformly from the frames of episodes not yet drawn.

Selected example grid (`selected`, examples_selected_grid): rule in examples_selected(); not a random sample.

usage: b11_figures.py [examples|selected|merged|identity|drawer|hold|obstacle|all]   (default all)
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import pathlib
import sys
import textwrap

import numpy as np

ROOT = pathlib.Path("/mnt/dev/AG3S_VLA")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/segmentation/grounding_eval"))
import score as S  # noqa: E402  (the scorer of Tab. 4; same functions, same constants)
from Baseline.paper_baselines import lift as L  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

G = ROOT / "outputs/2026-11-16_grounding_offline"
LEDGER = ROOT / "supplyment/supp_handoff/ledgers/grounding_frames.csv"
EPLEDGER = ROOT / "supplyment/supp_handoff/ledgers/episodes.csv"
OUT = ROOT / "supplyment/supp_handoff/items/B11"
RESULTS = pathlib.Path("/mnt/dev/AG3S_VLA-storage/results/benchmark")
SEED = 20261117
CELLS = [f"{s}-L{l}" for s in ("spatial", "object", "goal", "long") for l in ("I", "II")]
SUITE = {"spatial": "Spatial", "object": "Object", "goal": "Goal", "long": "Long"}
CAMS = S.CAMERAS
ORANGE, BLUE = np.array([242, 153, 0]) / 255, np.array([26, 115, 232]) / 255
UP = 3
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42})
PNG_META = {"Software": None}
PDF_META = {"Creator": None, "Producer": None, "CreationDate": None, "Author": None, "Title": None}

_EP: dict = {}


def episode(cell, stem):
    """All records of one episode (cached)."""
    if (cell, stem) not in _EP:
        idx = json.loads((G / "pred/A_recorded" / cell / "index.json").read_text())
        run = pathlib.Path(idx["run"])
        e = {"run": run, "first": {x["stem"]: int(x["first_chunk"][6:11]) for x in idx["episodes"]}[stem]}
        gz = np.load(G / "gt/episodes" / f"{cell}__{stem}.npz", allow_pickle=True)
        e["gz"] = gz
        e["inst"] = json.loads(str(gz["instances_json"]))
        e["names"] = {i["id"]: i["name"] for i in e["inst"]["instances"]}
        e["robot_ids"] = [i["id"] for i in e["inst"]["instances"] if i["role"] == "robot"]
        e["segs"] = {c: gz[f"seg_robot/{c}"] for c in CAMS}
        e["g"], e["grow"] = S.load_geom(run, stem)
        e["pa"] = np.load(G / "pred/A_recorded" / cell / f"{stem}.npz", allow_pickle=True)
        e["pc"] = np.load(G / "pred/C_gsam2" / cell / f"{stem}.npz", allow_pickle=True)
        e["masks"] = {c: np.unpackbits(e["pc"][f"packed_{c}"], axis=-1)[..., : int(e["pc"][f"shape_{c}"][-1])].astype(bool)
                      for c in CAMS}
        ep = np.load(run / "episodes" / f"{stem}.npz")
        e["rgb"] = {"head": ep["obs_agentview_image"], "left_wrist": ep["obs_robot0_eye_in_hand_image"]}
        e["row"] = next(json.loads(l) for l in open(run / "episodes.jsonl")
                        if f"{json.loads(l)['suite']}_t{json.loads(l)['task_id']}_e{json.loads(l)['episode_idx']}" == stem)
        _EP.clear() if len(_EP) > 6 else None
        _EP[(cell, stem)] = e
    return _EP[(cell, stem)]


def frame(cell, stem, k, tid=None):
    """tid: target id, or {"A": id, "C": id} (two-object tasks: each arm is scored against its own goal object)."""
    """Scored regions of request k: per camera boolean images (OpenCV frame) for A and C, GT target, metrics."""
    e = episode(cell, stem)
    cobs = e["gz"]["call_obs_index"]
    t = int(cobs[k]); r = e["grow"][t]
    pts, ids, cam, v, u = S.frame_pixels(e["g"], r, e["segs"], k, e["robot_ids"])
    pk = S.pack(np.floor(pts / S.VS).astype(np.int64))
    uk, inv = np.unique(pk, return_inverse=True); inv = inv.reshape(-1)
    pa = e["pa"]
    tp = pa[f"target_points_{k}"].astype(np.float64) if f"target_points_{k}" in pa.files else np.zeros((0, 3))
    if len(tp):
        cloud = S.cloud_of(cell, stem, k)
        dup, _ = cKDTree(tp).query(cloud)
        cloud = cloud[dup > 1e-6]
        lab = np.concatenate([np.zeros(len(cloud), bool), np.ones(len(tp), bool)])
        d, j = cKDTree(np.concatenate([cloud, tp])).query(pts)
        predA = lab[j] & (d <= S.NN_MAX_M)
    else:
        predA = np.zeros(len(pk), bool)
    predC = np.zeros(len(pk), bool)
    for ci, c in enumerate(CAMS):
        sel = cam == ci
        predC[sel] = e["masks"][c][k][v[sel], u[sel]]
    out = {"t": t, "k": k}
    for name, pred in (("A", predA), ("C", predC)):
        hit = np.zeros(len(uk), bool); hit[inv[pred]] = True
        tt = tid.get(name) if isinstance(tid, dict) else tid
        m = S.metrics(pk, ids, tt, pred) if tt is not None else None
        pix = hit[inv]
        out[name] = {c: np.zeros((256, 256), bool) for c in CAMS}
        for ci, c in enumerate(CAMS):
            sel = cam == ci
            out[name][c][v[sel], u[sel]] = pix[sel]
        out[name + "_m"] = m
        if pred.any():
            vals, cnt = np.unique(ids[pix], return_counts=True)
            out[name + "_inst"] = dict(zip(vals.tolist(), cnt.tolist()))
        else:
            out[name + "_inst"] = {}
    out["rgb"] = {c: L.opencv_rgb_from_raw(e["rgb"][c][t]) for c in CAMS}
    out["seg"] = {c: e["segs"][c][k] for c in CAMS}
    out["tid"] = sorted(set(tid.values())) if isinstance(tid, dict) else tid
    return out


# ----------------------------------------------------------------------------------------------------------- drawing
def up(img):
    return np.asarray(Image.fromarray(img).resize((img.shape[1] * UP, img.shape[0] * UP), Image.BICUBIC)).astype(float) / 255


def upm(m):
    return np.kron(m, np.ones((UP, UP), bool))


def edge(m, w=2):
    return m & ~ndi.binary_erosion(m, iterations=w)


def panel(rgb, region=None, col=None, outline=None, dashed=None):
    """Upright display (OpenCV frame flipped left-right = the policy view)."""
    flip = lambda a: np.ascontiguousarray(a[:, ::-1])
    a = up(flip(rgb))
    if region is not None and region.any():
        m = upm(flip(region))
        a[m] = 0.5 * a[m] + 0.5 * col
        a[edge(m)] = col * 0.8
    if dashed is not None and dashed.any():
        m = edge(upm(flip(dashed)), 2)
        a[m & ((np.indices(m.shape).sum(0) // 8) % 2 == 0)] = (0.9, 0.1, 0.1)
    if outline is not None and outline.any():
        a[edge(upm(flip(outline)), 2)] = 1.0
    return np.clip(a, 0, 1)


def style(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4); s.set_color("0.4")


def score_txt(m, inst_n, prec=False):
    if m is None:
        return ""
    if not inst_n:
        return f"no region: IoU 0  ID {'✓' if m['id_ok'] else '✗'}"
    p = f"  P {m['prec']:.2f}" if prec and m.get("prec") is not None else ""
    return f"IoU {m['iou'] if m['iou'] is not None else 0:.2f}{p}  ID {'✓' if m['id_ok'] else '✗'}"


def save(fig, stem, pdf=True):
    fig.savefig(OUT / f"{stem}.png", dpi=300, metadata=PNG_META)
    if pdf:
        fig.savefig(OUT / f"{stem}.pdf", metadata=PDF_META)
    plt.close(fig)
    print("wrote", stem)


def three_col(rows, stem, title=None, pdf=True, prec=False, caption=None):
    """rows: list of (label, frame dict). Columns: RGB | AG3S | External mask, each = third-person + wrist.
    prec: also print the precision in each score box; caption: one line under the legend (both off = original layout)."""
    n = len(rows)
    lw = 0.72; W = 7.0; iw = (W - lw - 0.1 - 2 * 0.06) / 6
    top = 0.42 + (0.18 if title else 0); bot = 0.26 + (0.14 if caption else 0)
    H = top + n * (iw + 0.03) + bot
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(n, 8, width_ratios=[1, 1, 0.05, 1, 1, 0.05, 1, 1], left=(lw + 0.04) / W, right=1 - 0.06 / W,
                          top=1 - top / H, bottom=bot / H, wspace=0.025, hspace=0.06)
    colx = [1, 4, 7]
    for r, (label, f) in enumerate(rows):
        gt = {c: np.isin(f["seg"][c], f["tid"]) for c in CAMS}
        for gi, (name, col) in enumerate([(None, None), ("A", ORANGE), ("C", BLUE)]):
            for ci, c in enumerate(CAMS):
                ax = fig.add_subplot(gs[r, gi * 3 + ci])
                ax.imshow(panel(f["rgb"][c], f[name][c] if name else None, col, outline=gt[c]), interpolation="lanczos")
                style(ax)
                if ci == 0 and name:
                    ax.text(0.03, 0.04, score_txt(f[name + "_m"], f[name + "_inst"], prec), transform=ax.transAxes, fontsize=5.6,
                            color="k", bbox=dict(boxstyle="round,pad=0.15", fc=(1, 1, 1, 0.8), ec="none"))
                if r == 0:
                    ax.set_title(["third-person", "wrist"][ci], fontsize=5.8, pad=1.5, color="0.3")
                if gi == 0 and ci == 0:
                    ax.text(-0.06, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=6)
    for gi, t in enumerate(["RGB (white: ground-truth target)", "AG3S target surface", "External mask (Grounded-SAM-2)"]):
        x0 = fig.axes[gi * 2].get_position().x0; x1 = fig.axes[gi * 2 + 1].get_position().x1
        fig.text((x0 + x1) / 2, 1 - (0.17 + (0.18 if title else 0)) / H, t, ha="center", fontsize=7, fontweight="bold")
    if title:
        fig.text(0.5, 1 - 0.1 / H, title, ha="center", fontsize=7)
    fig.legend(handles=[Patch(facecolor=ORANGE, edgecolor=ORANGE * 0.8, label="AG3S target surface (scored region)"),
                        Patch(facecolor=BLUE, edgecolor=BLUE * 0.8, label="Grounded-SAM-2 mask, instruction noun, per frame (scored region)"),
                        Patch(facecolor="white", edgecolor="0.3", label="ground-truth target outline (scoring only)")],
               loc="lower center", ncol=3, frameon=False, fontsize=6, handlelength=1.2,
               bbox_to_anchor=(0.5, 0.13 / H if caption else -0.005))
    if caption:
        fig.text(0.5, 0.05 / H, caption, ha="center", va="bottom", fontsize=5.4, color="0.15")
    save(fig, stem, pdf)


def timeline(frames, stem, title, col_titles, region_key="A", dashed_ids=None, notes=None):
    """2 rows (third-person, wrist) x len(frames) columns."""
    n = len(frames); W = 7.0; iw = (W - 0.3) / n
    H = 0.5 + 2 * iw + 0.3
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(2, n, left=0.3 / W, right=1 - 0.02 / W, top=1 - 0.5 / H, bottom=0.3 / H, wspace=0.03, hspace=0.04)
    for j, f in enumerate(frames):
        for ci, c in enumerate(CAMS):
            ax = fig.add_subplot(gs[ci, j])
            gt = np.isin(f["seg"][c], f["tid"]) if f.get("tid") is not None else None
            dash = np.isin(f["seg"][c], dashed_ids) if dashed_ids else None
            reg = f[region_key][c] if region_key else None
            ax.imshow(panel(f["rgb"][c], reg, ORANGE, outline=gt, dashed=dash), interpolation="lanczos")
            style(ax)
            if ci == 0:
                ax.set_title(col_titles[j], fontsize=6, pad=2)
            if j == 0:
                ax.set_ylabel(["third-person", "wrist"][ci], fontsize=6)
            if notes and notes[j] and ci == 1:
                ax.text(0.03, 0.04, notes[j], transform=ax.transAxes, fontsize=5.6,
                        bbox=dict(boxstyle="round,pad=0.15", fc=(1, 1, 1, 0.85), ec="none"))
    fig.text(0.5, 1 - 0.06 / H, "\n".join(textwrap.wrap(title, 120)), ha="center", va="top", fontsize=7)
    hs = []
    if region_key:
        hs.append(Patch(facecolor=ORANGE, edgecolor=ORANGE * 0.8, label="AG3S target surface"))
    if any(f.get("tid") is not None for f in frames):
        hs.append(Patch(facecolor="white", edgecolor="0.3", label="ground-truth task object (scoring only)"))
    if dashed_ids:
        hs.append(Patch(facecolor="white", edgecolor=(0.9, 0.1, 0.1), linestyle="--", label="object AG3S selected"))
    if hs:
        fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.005))
    save(fig, stem)


# ------------------------------------------------------------------------------------------------------------ ledger
def ledger():
    rows = list(csv.DictReader(open(LEDGER)))
    key = lambda r: (r["suite"], r["level"], r["task_id"], r["init_id"], r["request_idx"])
    A = {key(r): r for r in rows if r["method"] == "AG3S-VLA"}
    C = {key(r): r for r in rows if r["method"].startswith("Grounded-SAM-2")}
    return A, C


def cell_stem(r):
    s = r["suite"].split("_")[1]
    return f"{s}-L{r['level']}", f"{r['suite']}_t{r['task_id']}_e{r['init_id']}"


_SC: dict = {}


def scored(arm):
    """score rows (dominant, target_scored) of arm A or C by (cell, stem, call)."""
    if arm not in _SC:
        _SC[arm] = {(x["cell"], x["stem"], x["call"]): x
                    for f in sorted(glob.glob(str(G / f"score/{arm}_p?_frames.jsonl"))) for x in map(json.loads, open(f))}
    return _SC[arm]


def get(cell, stem, k):
    tid = {arm: scored(arm)[(cell, stem, k)]["target_scored"] for arm in ("A", "C")}
    f = frame(cell, stem, k, tid)
    for arm in ("A", "C"):
        rec = scored(arm)[(cell, stem, k)]
        rec_iou = rec["iou"] or 0.0; mine = f[arm + "_m"]["iou"] or 0.0
        assert abs(rec_iou - mine) < 1e-6, (cell, stem, k, arm, rec_iou, mine)
        # the ID / identity actually scored (incl. the memory fallback for an empty region)
        f[arm + "_m"]["id_ok"] = rec["id_ok"]; f[arm + "_dom"] = rec["dominant"]
    return f


def short(cell, stem, k):
    s, l = cell.split("-"); t = stem.split("_t")[1].split("_e")
    return f"{SUITE[s]} L-{l[1:]}\ntask {t[0]} · init {t[1]}\nrequest {k}"


# ---------------------------------------------------------------------------------------------------------- examples
def examples():
    A, C = ledger()
    main = [r for r in A.values() if r["in_main_table"] == "1"]
    rng = np.random.default_rng(SEED)
    by_cell = collections.defaultdict(list)
    for r in main:
        by_cell[cell_stem(r)[0]].append(r)
    for v in by_cell.values():
        v.sort(key=lambda r: (int(r["task_id"]), int(r["init_id"]), int(r["request_idx"])))
    pick = []
    for c in CELLS:
        pick.append(by_cell[c][int(rng.integers(len(by_cell[c])))])
    seen = {cell_stem(r) for r in pick}
    rest = sorted([r for r in main if cell_stem(r) not in seen],
                  key=lambda r: (CELLS.index(cell_stem(r)[0]), int(r["task_id"]), int(r["init_id"]), int(r["request_idx"])))
    for _ in range(2):
        r = rest[int(rng.integers(len(rest)))]
        pick.append(r)
        rest = [x for x in rest if cell_stem(x) != cell_stem(r)]
    rows, csv_rows = [], []
    for i, r in enumerate(pick):
        cell, stem = cell_stem(r); k = int(r["request_idx"])
        f = get(cell, stem, k)
        e = episode(cell, stem)
        rows.append((f"({'abcdefghijkl'[i]}) " + short(cell, stem, k), f))
        c = C[(r["suite"], r["level"], r["task_id"], r["init_id"], r["request_idx"])]
        nm = e["names"]
        csv_rows.append(collections.OrderedDict(
            row="abcdefghijkl"[i], benchmark="SafeLIBERO", suite=r["suite"], level=r["level"], task=int(r["task_id"]),
            init=int(r["init_id"]), seed=int(r["seed"]), request=k, obs_index=int(r["obs_index"]),
            instruction=e["row"]["task_description"], external_prompt=str(e["pc"]["prompt"]),
            draw="per-cell" if i < 8 else "extra",
            target="+".join(nm[i] for i in f["tid"]), ag3s_iou=round(float(r["soft_iou"] or 0), 4), ag3s_precision=r["precision"] and round(float(r["precision"]), 4),
            ag3s_recall=round(float(r["recall"] or 0), 4), ag3s_id_correct=r["id_correct"],
            ag3s_selected=nm.get(f["A_dom"], "") if f["A_dom"] is not None else "",
            ext_iou=round(float(c["soft_iou"] or 0), 4), ext_precision=c["precision"] and round(float(c["precision"]), 4),
            ext_recall=round(float(c["recall"] or 0), 4), ext_id_correct=c["id_correct"],
            ext_selected=nm.get(f["C_dom"], "") if f["C_dom"] is not None else "",
            occluded=r["occluded"], touching=r["touching"], similar_object_visible=r["similar_object_visible"],
            episode_task_success=int(bool(e["row"]["official_success"]))))
    with open(OUT / "examples.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys())); w.writeheader(); w.writerows(csv_rows)
    three_col(rows, "examples_grid")
    m = lambda key: np.mean([float(x[key] or 0) for x in csv_rows])
    print("examples mean IoU AG3S %.3f ext %.3f" % (m("ag3s_iou"), m("ext_iou")))


SITUATIONS = [("similar_object_visible", "similar object"), ("touching", "touching"), ("occluded", "robot-occluded")]
SEL_CAPTION = ("Selected (not random): AG3S ID correct, precision ≥ 0.8; external precision < 0.5 or wrong ID; "
               "≥ 2 rows each: similar object, touching, occluded. Random examples: examples_grid.")


def examples_selected():
    """Selected example grid (strength of AG3S, Tab. 4: precision, identity).  Rule (fixed before drawing):
    candidates = main-table frames with AG3S id_correct = 1 and precision >= 0.8 whose external-mask frame has
    precision < 0.5 or id_correct = 0.  numpy default_rng(20261117) over the candidates sorted by (cell, task, init,
    request); for each situation in the order similar_object_visible, touching, occluded: draw uniformly from the
    candidates with that flag until the drawn rows hold >= 2 frames with it; then draw uniformly from all candidates up
    to 10 rows.  Every draw only from frames whose episode is not yet drawn and whose cell holds < 2 drawn rows."""
    A, C = ledger()
    key = lambda r: (r["suite"], r["level"], r["task_id"], r["init_id"], r["request_idx"])
    fl = lambda x: float(x) if x not in ("", None) else None
    cand = [r for r in A.values() if r["in_main_table"] == "1" and r["id_correct"] == "1" and (fl(r["precision"]) or 0) >= 0.8
            and ((fl(C[key(r)]["precision"]) is not None and fl(C[key(r)]["precision"]) < 0.5) or C[key(r)]["id_correct"] == "0")]
    cand.sort(key=lambda r: (CELLS.index(cell_stem(r)[0]), int(r["task_id"]), int(r["init_id"]), int(r["request_idx"])))
    stats = {"candidates": len(cand), "episodes": len({cell_stem(r) for r in cand})}
    stats.update({f"candidates_{s}": sum(r[s] == "1" for r in cand) for s, _ in SITUATIONS})
    rng = np.random.default_rng(SEED)
    pick, why = [], []
    ok = lambda r: (cell_stem(r) not in {cell_stem(p) for p in pick}
                    and sum(cell_stem(p)[0] == cell_stem(r)[0] for p in pick) < 2)
    for s, _ in SITUATIONS:
        while sum(p[s] == "1" for p in pick) < 2:
            pool = [r for r in cand if r[s] == "1" and ok(r)]
            if not pool:
                stats[f"shortage_{s}"] = True
                break
            pick.append(pool[int(rng.integers(len(pool)))]); why.append(s)
    while len(pick) < 10:
        pool = [r for r in cand if ok(r)]
        if not pool:
            break
        pick.append(pool[int(rng.integers(len(pool)))]); why.append("fill")
    rows, csv_rows = [], []
    for i, r in enumerate(pick):
        cell, stem = cell_stem(r); k = int(r["request_idx"])
        f = get(cell, stem, k)
        c = C[key(r)]
        for arm, led in (("A", r), ("C", c)):  # the recomputed precision is the ledger's
            mp, lp = f[arm + "_m"]["prec"], fl(led["precision"])
            assert (mp is None and lp is None) or abs(mp - lp) < 1e-6, (cell, stem, k, arm, mp, lp)
        e = episode(cell, stem); nm = e["names"]
        tags = "\n".join(t for s, t in SITUATIONS if r[s] == "1")
        rows.append((f"({'abcdefghijkl'[i]}) " + short(cell, stem, k) + ("\n" + tags if tags else ""), f))
        csv_rows.append(collections.OrderedDict(
            row="abcdefghijkl"[i], benchmark="SafeLIBERO", suite=r["suite"], level=r["level"], task=int(r["task_id"]),
            init=int(r["init_id"]), seed=int(r["seed"]), request=k, obs_index=int(r["obs_index"]),
            instruction=e["row"]["task_description"], external_prompt=str(e["pc"]["prompt"]),
            draw=why[i], target="+".join(nm[i] for i in f["tid"]),
            ag3s_iou=round(float(r["soft_iou"] or 0), 4), ag3s_precision=r["precision"] and round(float(r["precision"]), 4),
            ag3s_recall=round(float(r["recall"] or 0), 4), ag3s_id_correct=r["id_correct"],
            ag3s_selected=nm.get(f["A_dom"], "") if f["A_dom"] is not None else "",
            ext_iou=round(float(c["soft_iou"] or 0), 4), ext_precision=c["precision"] and round(float(c["precision"]), 4),
            ext_recall=round(float(c["recall"] or 0), 4), ext_id_correct=c["id_correct"],
            ext_selected=nm.get(f["C_dom"], "") if f["C_dom"] is not None else "",
            ext_region_empty=int(not f["C_inst"]),
            occluded=r["occluded"], touching=r["touching"], similar_object_visible=r["similar_object_visible"],
            episode_task_success=int(bool(e["row"]["official_success"]))))
    with open(OUT / "examples_selected.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys())); w.writeheader(); w.writerows(csv_rows)
    three_col(rows, "examples_selected_grid", prec=True, caption=SEL_CAPTION)
    m = lambda key: np.mean([float(x[key]) for x in csv_rows if x[key] not in ("", None)])
    stats.update(rows=len(csv_rows), **{f"rows_{s}": sum(x[s] == "1" for x in csv_rows) for s, _ in SITUATIONS},
                 mean_iou=(m("ag3s_iou"), m("ext_iou")), mean_precision=(m("ag3s_precision"), m("ext_precision")),
                 id_correct=(sum(x["ag3s_id_correct"] == "1" for x in csv_rows), sum(x["ext_id_correct"] == "1" for x in csv_rows)),
                 ext_empty=sum(x["ext_region_empty"] for x in csv_rows))
    print(json.dumps(stats, indent=1))


# ------------------------------------------------------------------------------------------------------- limitations
def merged():
    """Touching frames (<= 5 mm to another object) where the AG3S region mixes the target with the object it touches.
    Candidates: main-table AG3S frames, touching = 1, soft precision in [0.2, 0.8] (a region holding both the target and
    something else; 10 of 1,616 touching frames), in ascending precision; keep the frames whose largest non-target
    instance in the region is a visible or contact neighbour of the target (GT tag; support surfaces excluded), at most
    one per episode, first two."""
    A, _ = ledger()
    tags = {(x["cell"], x["stem"], x["call"]): x for x in map(json.loads, open(G / "gt/tags.jsonl"))}
    cand = [r for r in A.values() if r["in_main_table"] == "1" and r["touching"] == "1"
            and r["precision"] and 0.2 <= float(r["precision"]) <= 0.8]
    cand.sort(key=lambda r: float(r["precision"]))
    rows, used, log = [], set(), []
    for r in cand:
        cell, stem = cell_stem(r); k = int(r["request_idx"])
        if (cell, stem) in used:
            continue
        f = get(cell, stem, k)
        nm = episode(cell, stem)["names"]
        other = {i: n for i, n in f["A_inst"].items() if i not in f["tid"]}
        if not other:
            continue
        top = max(other, key=other.get)
        tg = tags[(cell, stem, k)]
        neigh = set(tg.get("vis_neighbours_mm") or {}) | set(tg.get("contact_neighbours") or [])
        tot = sum(f["A_inst"].values())
        log.append(dict(cell=cell, stem=stem, request=k, precision=float(r["precision"]), top_other=nm[top],
                        top_other_share=other[top] / tot, target_share=sum(f["A_inst"].get(i, 0) for i in f["tid"]) / tot,
                        is_touching_neighbour=nm[top] in neigh))
        if nm[top] in neigh and nm[top] not in ("main_table", "living_room_table", "floor"):
            used.add((cell, stem))
            lab = short(cell, stem, k) + (f"\nregion pixels:\n{100 * log[-1]['target_share']:.0f}% target\n"
                                          f"{100 * log[-1]['top_other_share']:.0f}% {nm[top].rsplit('_', 1)[0].replace('_', ' ')}")
            rows.append((lab, f))
        if len(rows) == 2:
            break
    json.dump(log, open(OUT / "limitations_merged_objects_candidates.json", "w"), indent=1)
    three_col(rows, "limitations_merged_objects", pdf=False,
              title="Weak boundary: the AG3S target surface covers the target and the object it touches as one region.")


def identity():
    """Episode whose first pre-grasp request already selects a wrong object and keeps it: the longest run of
    ID-wrong main-table frames from the first one (ties: more frames); frames at 0, 1/3, 2/3, end of that run."""
    A, _ = ledger()
    ep = collections.defaultdict(list)
    for r in A.values():
        if r["in_main_table"] == "1":
            ep[cell_stem(r)].append(r)
    best = None
    for key, v in ep.items():
        v.sort(key=lambda r: int(r["request_idx"]))
        run = 0
        for r in v:
            if r["id_correct"] == "1":
                break
            run += 1
        if best is None or (run, len(v)) > (best[0], best[1]):
            best = (run, len(v), key, v)
    run, n, (cell, stem), v = best
    ks = [int(v[int(round(x * (run - 1)))]["request_idx"]) for x in (0, 1 / 3, 2 / 3, 1)]
    fr = [get(cell, stem, k) for k in ks]
    nm = episode(cell, stem)["names"]
    doms = collections.Counter(scored("A")[(cell, stem, int(r["request_idx"]))]["dominant"] for r in v[:run])
    wrong = doms.most_common(1)[0][0]
    info = dict(cell=cell, stem=stem, run=run, frames=n, selected=nm.get(wrong), selected_frames=doms[wrong],
                task_object="+".join(nm[i] for i in fr[0]["tid"]), requests=ks)
    json.dump(info, open(OUT / "limitations_wrong_identity.json", "w"), indent=1)
    timeline(fr, "limitations_wrong_identity",
             f"Wrong initial identity kept: from the first request on, AG3S selects {nm.get(wrong)} instead of a task object "
             f"({doms[wrong]} of {run} pre-grasp frames; never corrected).",
             [f"request {k}" for k in ks], dashed_ids=[wrong])
    print(info)


def drawer():
    """SafeLIBERO-Goal L-I task 3 ("open the top drawer and put the bowl inside"): the episode with the lowest AG3S ID
    accuracy over the main-table frames (ties: more frames); frames at 0, 1/3, 2/3, end."""
    A, _ = ledger()
    ep = collections.defaultdict(list)
    for r in A.values():
        if r["in_main_table"] == "1" and r["suite"] == "safelibero_goal" and r["level"] == "I" and r["task_id"] == "3":
            ep[cell_stem(r)].append(r)
    key = min(ep, key=lambda k: (np.mean([x["id_correct"] == "1" for x in ep[k]]), -len(ep[k])))
    v = sorted(ep[key], key=lambda r: int(r["request_idx"])); cell, stem = key
    ks = [int(v[int(round(x * (len(v) - 1)))]["request_idx"]) for x in (0, 1 / 3, 2 / 3, 1)]
    fr = [get(cell, stem, k) for k in ks]
    e = episode(cell, stem); nm = e["names"]
    doms = collections.Counter(scored("A")[(cell, stem, int(r["request_idx"]))]["dominant"] for r in v)
    cab = [i["id"] for i in e["inst"]["instances"] if i["name"].startswith("wooden_cabinet")]
    info = dict(cell=cell, stem=stem, frames=len(v), id_accuracy=float(np.mean([x["id_correct"] == "1" for x in v])),
                selected={nm.get(i, "none"): c for i, c in doms.most_common()}, cabinet_selected=sum(doms[i] for i in cab),
                requests=ks, instruction=e["row"]["task_description"], task_success=bool(e["row"]["official_success"]))
    json.dump(info, open(OUT / "limitations_drawer.json", "w"), indent=1)
    top = ", ".join(f"{n} {c}" for n, c in list(info["selected"].items())[:2])
    timeline(fr, "limitations_drawer",
             f"Drawer task: the drawer (cabinet) is never selected as the target; AG3S selects {top} of {len(v)} pre-grasp frames.",
             [f"request {k}" for k in ks], dashed_ids=[d for d in doms if d is not None and d not in fr[0]["tid"]])
    print(info)


def hold():
    """The recorded HOLD mechanism: the SafeLIBERO episode with the most HOLD requests among the Tab. 1 AG3S runs whose
    HOLDs carry `esdf_dead_camera`; frames = request before the first HOLD, first HOLD, last request."""
    runs = [d for d in sorted(RESULTS.glob("2*_tab1sdm-ag3s-*-gh156a-fwd-tro-C")) if not (d / "INTERRUPTED.txt").exists()]
    stats = collections.Counter(); per_ep = []
    for d in runs:
        cell = d.name.split("tab1sdm-ag3s-")[1].split("-vla")[0]
        for f in sorted(d.glob("episodes/*_calls.jsonl")):
            C = [json.loads(l) for l in open(f)]
            H = [c for c in C if c.get("hold")]
            dead = [c for c in H if "esdf_dead_camera" in json.dumps(c.get("ag3s") or {})]
            stats["requests"] += len(C); stats["hold"] += len(H); stats["hold_dead_camera"] += len(dead)
            stats["dead_camera"] += sum("esdf_dead_camera" in json.dumps(c.get("ag3s") or {}) for c in C)
            if H:
                per_ep.append(dict(cell=cell, stem=f.name[:-12], n_requests=len(C), n_hold=len(H), n_hold_dead_camera=len(dead),
                                   first_hold=H[0]["seq"], hold_to_end=all(c.get("hold") for c in C[H[0]["seq"]:]),
                                   grasp_at_first_hold=H[0]["grasp"]["state"], d=str(d)))
    sl = [p for p in per_ep if p["cell"].startswith("sl-") and p["n_hold_dead_camera"]]
    p = max(sl, key=lambda p: (p["n_hold_dead_camera"], p["n_hold"]))
    d = pathlib.Path(p["d"]); stem = p["stem"]
    C = [json.loads(l) for l in open(d / f"episodes/{stem}_calls.jsonl")]
    ep = np.load(d / f"episodes/{stem}.npz")
    ks = [p["first_hold"] - 1, p["first_hold"], len(C) - 1]
    fr, notes = [], []
    for k in ks:
        t = C[k]["obs_index"]
        fr.append({"rgb": {"head": L.opencv_rgb_from_raw(ep["obs_agentview_image"][t]),
                           "left_wrist": L.opencv_rgb_from_raw(ep["obs_robot0_eye_in_hand_image"][t])},
                   "seg": None, "tid": None})
        dead = "esdf_dead_camera" in json.dumps(C[k].get("ag3s") or {})
        notes.append(("HOLD" if C[k].get("hold") else "executed") + (": no voxels from this camera" if dead else ""))
    for x in per_ep:
        x.pop("d")
    json.dump(dict(totals=stats, episodes=per_ep), open(OUT / "limitations_hold.json", "w"), indent=1)
    lvl = p["cell"].split("-")
    timeline(fr, "limitations_hold",
             f"HOLD as recorded: the wrist camera sees only space outside the workspace (no voxels), the field is marked "
             f"degraded and every request is held ({p['n_hold']} requests, to the end of the episode).",
             [f"request {k} ({C[k]['grasp']['state']})" for k in ks], region_key=None, notes=notes)
    print({k: v for k, v in p.items() if k != "d"}, dict(stats))


def obstacle():
    """Depth-gap check over every AG3S SafeLIBERO collision episode: at the last request before the first collision,
    the fraction of the obstacle's observed surface (its GT-visible pixels in both cameras over all requests up to that
    one, lifted with the recorded depth) that lies in the main collision field (ESDF distance <= 1 voxel)."""
    def grid_read(o, vs, D, pnt):
        ijk = np.rint((pnt - o) / vs).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(D.shape)), axis=1)
        out = np.full(len(pnt), np.nan); out[ok] = D[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        return out
    rows = [r for r in csv.DictReader(open(EPLEDGER)) if r["method"] == "AG3S-VLA" and r["benchmark"] == "safelibero"
            and r["collision_or_violation"] == "1"]
    out = []
    for r in rows:
        cell, stem = f"{r['suite'].split('_')[1]}-L{r['level']}", f"{r['suite']}_t{r['task_id']}_e{r['init_id']}"
        idx = json.loads((G / "pred/A_recorded" / cell / "index.json").read_text())
        run = pathlib.Path(idx["run"]); first = {x["stem"]: int(x["first_chunk"][6:11]) for x in idx["episodes"]}[stem]
        gz = np.load(G / "gt/episodes" / f"{cell}__{stem}.npz", allow_pickle=True)
        inst = json.loads(str(gz["instances_json"]))["instances"]
        cobs = gz["call_obs_index"]
        pxn = sum(gz[f"px_norobot/{c}"] for c in CAMS)
        ob = max([i["id"] for i in inst if i.get("is_obstacle")], key=lambda i: pxn[:, i].sum())
        ct = int(r["first_collision_step"])
        ks = [k for k, t in enumerate(cobs) if t <= ct]
        kc = ks[-1]
        g = np.load(run / "episodes" / f"{stem}_geom.npz", allow_pickle=True); grow = {int(t): i for i, t in enumerate(g["obs_index"])}
        P = []
        for k in ks:
            gi = grow[int(cobs[k])]
            for c in CAMS:
                m = gz[f"seg_robot/{c}"][k] == ob
                if m.any():
                    P.append(L.lift_mask(m, g[f"depth_mm/{c}"][gi] / 1000.0, g[f"K/{c}"][gi], g[f"T_base_cam/{c}"][gi]))
        P = np.concatenate(P)
        z = np.load(run / "server_constraints/run_0000" / f"chunk_{first + kc:05d}.npz", allow_pickle=True)
        fd = grid_read(z["esdf_origin"], float(z["esdf_voxel_size"]), z["esdf_distance"].astype(np.float32), P)
        cd = grid_read(z["esdf_coarse_origin"], float(z["esdf_coarse_voxel_size"]), z["esdf_coarse_distance"].astype(np.float32), P)
        dd = np.where(np.isnan(fd), cd, fd)
        vs = np.where(np.isnan(fd), float(z["esdf_coarse_voxel_size"]), float(z["esdf_voxel_size"]))
        depth_valid = float(np.mean([(g[f"depth_mm/{c}"][grow[int(cobs[kc])]] > 0).mean() for c in CAMS]))
        out.append(collections.OrderedDict(
            suite=r["suite"], level=r["level"], task=int(r["task_id"]), init=int(r["init_id"]), seed=int(r["seed"]),
            obstacle=inst[ob]["name"], first_collision_obs=ct, first_collision_stage=r["first_collision_stage"],
            request_before_collision=kc, obstacle_visible_px_at_request=int(sum(gz[f"px_robot/{c}"][kc, ob] for c in CAMS)),
            obstacle_observed_points=len(P), fraction_in_collision_field=round(float(np.mean(dd <= vs)), 4),
            valid_depth_fraction_at_request=round(depth_valid, 4), obstacle_max_displacement_mm=r["obstacle_max_displacement_mm"]))
        print(dict(out[-1]), flush=True)
    with open(OUT / "obstacle_field_coverage.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("examples", examples), ("selected", examples_selected), ("merged", merged),("identity", identity), ("drawer", drawer),
                     ("hold", hold), ("obstacle", obstacle)]:
        if what in (name, "all"):
            fn()
