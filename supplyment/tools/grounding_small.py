#!/usr/bin/env python3
"""Small paired grounding comparison (Tab. 4 / Sec. 4.4): AG3S target surface (v3 setting) vs. Grounded-SAM-2 on the
same recorded SafeLIBERO requests, both scored with the same Tab. 4 metric. CPU only.

AG3S (v3 setting): the code's select_target_surface with GraphConfig.lam = 0.01 (paper_revision #1) and the
`last:L12H3` action-query attention (supplyment/report/demos/v3/v3_attention_resid.npz, GPU-extracted from the same
requests). Per request the selected region R_t is taken as a pixel mask on each camera (head, wrist).

Grounded-SAM-2: the per-frame masks of the Tab. 4 evaluation (outputs/2026-11-16_grounding_offline/pred/C_gsam2,
instruction-noun prompt).

Both are scored by the Tab. 4 scorer's own functions (experiments/segmentation/grounding_eval/score.py:
frame_pixels, metrics; kind "mask" = a 5 mm voxel is predicted when any of its observed pixels is in the mask), on
the same observed pixels and simulator ground truth. Long two-object tasks: same rule as the scorer.

  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=.:supplyment/tools:experiments/segmentation/grounding_eval \
      .venv-ag3s/bin/python supplyment/tools/grounding_small.py OUT_DIR [k=v ...]
"""
import csv, json, os, pathlib, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ""); os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import demo_surface_graph as D
import demo_surface_graph_v2 as V
import demo_surface_graph_v3 as V3
import score as SC

ROOT = pathlib.Path("/mnt/dev/AG3S_VLA")
NPZ = ROOT / "supplyment/report/demos/v3/v3_attention_resid.npz"
GSAM = ROOT / "outputs/2026-11-16_grounding_offline/pred/C_gsam2"
CAMS = ("head", "left_wrist")


def setup(params):
    z = np.load(NPZ, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    paths = [V3.chunk_path(r["cell"], r["stem"], r["call"]) for r in meta["rows"]]
    V3.install({p: (z["att_L12H3"][i, :256].reshape(16, 16), z["att_L12H3"][i, 256:512].reshape(16, 16))
                for i, p in enumerate(paths)}, V3.TRANSFORMS["fliplr"])
    V.use(params)
    return set(paths)


def score_frame(cell, stem, k, ag_masks):
    run = pathlib.Path(D.run_dir(cell))
    gz = np.load(f"{D.GT}/episodes/{cell}__{stem}.npz")
    inst = json.loads(str(gz["instances_json"]))
    target_id = [i["id"] for i in inst["instances"] if i["role"] == "target"][0]
    name2id = {i["name"]: i["id"] for i in inst["instances"]}
    goal_ids = sorted({name2id[n] for n in inst.get("goal_objects", []) if n in name2id} | {target_id})
    robot_ids = [i["id"] for i in inst["instances"] if i["role"] == "robot"]
    segs = {c: gz[f"seg_robot/{c}"] for c in CAMS}
    g, grow = SC.load_geom(run, stem)
    t = int(gz["call_obs_index"][k])
    pts, ids, cam, v, u = SC.frame_pixels(g, grow[t], segs, k, robot_ids)
    pk = SC.pack(np.floor(pts / SC.VS).astype(np.int64))
    pz = np.load(GSAM / cell / f"{stem}.npz", allow_pickle=True)
    assert int(pz["call_obs_index"][k]) == t
    gs_masks = {c: np.unpackbits(pz[f"packed_{c}"], axis=-1)[..., : int(pz[f"shape_{c}"][-1])].astype(bool)[k]
                for c in CAMS}
    out = {}
    for name, masks in (("ag3s", ag_masks), ("gsam2", gs_masks)):
        pred = np.zeros(len(pk), bool)
        if masks is not None:
            for ci, c in enumerate(CAMS):
                sel = cam == ci
                pred[sel] = masks[c][v[sel], u[sel]]
        uk, inv = np.unique(pk, return_inverse=True)
        hit = np.zeros(len(uk), bool); hit[inv.reshape(-1)[pred]] = True
        pred = hit[inv.reshape(-1)]
        tid = target_id
        if len(goal_ids) > 1:
            inp = [int(np.sum(pred & (ids == gi))) for gi in goal_ids]
            vis = [int(np.sum(ids == gi)) for gi in goal_ids]
            tid = goal_ids[int(np.argmax(inp))] if max(inp) > 0 else goal_ids[int(np.argmax(vis))]
        m = SC.metrics(pk, ids, tid, pred)
        out[name] = m
    return out


def run(ts, cat):
    rows, imgs_by = [], {}
    for t in ts:
        r, imgs = D.run_one(dict(t, _cat=cat, _n=0), "x")
        ag = None
        if imgs:
            ag = {im["cam"]: im["R"] for im in imgs}
        s = score_frame(t["cell"], t["stem"], t["call"], ag)
        row = dict(category=cat, cell=t["cell"], stem=t["stem"], call=t["call"],
                   seed_mass_on_target=r.get("seed_mass_on_target"))
        for nm, m in s.items():
            row.update({f"{nm}_{k}": m[k] for k in ("iou", "prec", "rec", "id_ok", "n_pred", "gt_mass")})
        rows.append(row)
        imgs_by[(t["cell"], t["stem"], t["call"])] = imgs
    return rows, imgs_by


def summ(rows):
    def mean(key, only=None):
        vals = [r[key] for r in rows if r[key] is not None and (only is None or only(r))]
        return (round(float(np.mean(vals)), 3), len(vals)) if vals else (None, 0)
    both = lambda r: r["ag3s_prec"] is not None and r["gsam2_prec"] is not None
    out = {"n": len(rows)}
    for nm in ("ag3s", "gsam2"):
        out[nm] = {"iou": mean(f"{nm}_iou"), "prec_frames_with_output": mean(f"{nm}_prec"),
                   "prec_frames_both_output": mean(f"{nm}_prec", both), "rec": mean(f"{nm}_rec"),
                   "id": round(float(np.mean([bool(r[f"{nm}_id_ok"]) for r in rows])), 3),
                   "empty": sum(1 for r in rows if not r[f"{nm}_n_pred"])}
    return out


def boot(rows, key, n=2000, seed=0, only=None):
    """Paired episode-level bootstrap of mean(ag3s - gsam2) over frames."""
    rs = [r for r in rows if r[f"ag3s_{key}"] is not None and r[f"gsam2_{key}"] is not None and (only is None or only(r))]
    ep = {}
    for r in rs:
        ep.setdefault((r["cell"], r["stem"]), []).append(float(r[f"ag3s_{key}"]) - float(r[f"gsam2_{key}"]))
    groups = list(ep.values())
    if not groups:
        return None
    rng = np.random.default_rng(seed)
    point = float(np.mean([d for g in groups for d in g]))
    bs = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        bs.append(np.mean([d for i in pick for d in groups[i]]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(diff=round(point, 3), ci95=[round(float(lo), 3), round(float(hi), 3)], frames=len(rs), episodes=len(groups))


def write(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    out = sys.argv[1]
    params = {"lam": 0.01}
    for s in sys.argv[2:]:
        k, v = s.split("="); params[k] = int(v) if k == "seed_k" else float(v)
    os.makedirs(out, exist_ok=True)
    setup(params)
    P = V.pool()
    tag = "_".join(f"{k}{v}" for k, v in sorted(params.items()))
    res = {"params": params}
    for name, ts in (("random40", P[:40]), ("tuning20", P[40:60])):
        rows, _ = run(ts, name)
        write(f"{out}/frames_{name}_{tag}.csv", rows)
        res[name] = summ(rows)
        res[name]["boot"] = {k: boot(rows, k) for k in ("prec", "rec", "iou")}
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(f"{out}/summary_{tag}.json", "w"), indent=1)
