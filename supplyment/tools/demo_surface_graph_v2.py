#!/usr/bin/env python3
"""v2 of the Sec. 3.2 step illustration: same pipeline as demo_surface_graph.py (code's select_target_surface,
unchanged code), with modified GraphConfig values passed in. CPU only.

  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=. .venv-ag3s/bin/python supplyment/tools/demo_surface_graph_v2.py \
      sweep OUT          # tuning set (requests 40-59 of the shuffled pool, disjoint from the random-40 set)
      eval OUT k=v ...   # chosen setting on the random-40 set and the named samples, figures *_v2
"""
import csv, dataclasses, json, os, random, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ""); os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import demo_surface_graph as D
from AG3S.ag3s.experiments.studies import ifg_graph as G
from AG3S.ag3s.experiments.studies import ifg_s1 as S1

DEFAULT = G.GraphConfig()


def use(params):
    """params: GraphConfig fields + optional seed_k (top-k patches)."""
    p = dict(params)
    k = p.pop("seed_k", None)
    S1.SEED_K = DEFAULT_K if k is None else int(k)
    cfg = dataclasses.replace(DEFAULT, **p)
    D.graph_config = lambda: cfg
    return cfg


DEFAULT_K = S1.SEED_K


def pool():
    tags = [json.loads(l) for l in open(f"{D.GT}/tags.jsonl")]
    by = {}
    for t in tags:
        by.setdefault((t["cell"], t["stem"]), []).append(t)
    out = []
    for ts in by.values():
        held = [t["call"] for t in ts if t["target_held"]]
        fh = min(held) if held else 10 ** 9
        out += [t for t in ts if t["call"] < fh and t["target_visible"] and not t["occluded"]]
    out.sort(key=lambda t: (t["cell"], t["stem"], t["call"]))
    random.Random(1).shuffle(out)
    return out


def run_set(ts, cat):
    rows = []
    for t in ts:
        try:
            r = D.run_one(dict(t, _cat=cat, _n=0), None)[0]
        except Exception as e:   # record, do not hide
            r = dict(category=cat, cell=t["cell"], stem=t["stem"], call=t["call"], why=f"error:{type(e).__name__}:{e}")
        rows.append(r)
    return rows


def summary(rows):
    iou = np.array([r.get("iou_R") or 0.0 for r in rows], float)
    pr = [r["precision_R"] for r in rows if r.get("precision_R") is not None and (r.get("n_selected") or 0) > 0]
    rc = np.array([r.get("recall_R") or 0.0 for r in rows], float)
    empty = sum(1 for r in rows if not (r.get("n_selected") or 0))
    return dict(n=len(rows), iou_median=round(float(np.median(iou)), 3), iou_mean=round(float(iou.mean()), 3),
                precision_mean=round(float(np.mean(pr)), 3) if pr else None, recall_mean=round(float(rc.mean()), 3),
                n_iou_ge_05=int((iou >= 0.5).sum()), n_empty=empty)


KEYS = ["category", "cell", "stem", "call", "grasp_state", "seed_mass_on_target", "n_selected", "why",
        "iou_R", "precision_R", "recall_R", "target_voxels", "pred_voxels_R", "ms_build", "ms_solve"]


def write(path, rows, extra=None):
    keys = (list(extra) if extra else []) + KEYS
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({**(extra or {}), **r})


def parse(kv):
    out = {}
    for s in kv:
        k, v = s.split("=")
        out[k] = int(v) if k == "seed_k" else float(v)
    return out


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    P = pool()
    if mode == "sweep":
        tune = P[40:60]
        grid = json.loads(sys.argv[3])
        allrows = []
        for params in grid:
            use(params)
            rows = run_set(tune, "tuning")
            s = summary(rows)
            print(json.dumps({"params": params, **s}), flush=True)
            tag = json.dumps(params, sort_keys=True)
            allrows += [dict(r, params=tag) for r in rows]
        with open(f"{out}/sweep_rows.jsonl", "a") as f:
            for r in allrows:
                f.write(json.dumps(r, default=str) + "\n")

    if mode == "eval":
        params = parse(sys.argv[3:])
        tag = json.dumps(params, sort_keys=True)
        use(params)
        rows = run_set(P[:40], "random")
        write(f"{out}/sec32_surface_graph_random40_v2.csv", rows, {"params": tag})
        print("random40", json.dumps(summary(rows)))
        seeded = [r for r in rows if (r.get("seed_mass_on_target") or 0) >= 0.3]
        print("random40 seeded>=0.3", json.dumps(summary(seeded)))
        # tuning-set rows of the chosen setting (same file layout)
        trows = run_set(P[40:60], "tuning")
        write(f"{out}/sec32_surface_graph_tuning20_v2.csv", trows, {"params": tag})
        print("tuning20", json.dumps(summary(trows)))
        # named samples: same fixed selection rule as v1; "touching" relaxed (no >= 50 px per camera condition)
        tags = [json.loads(l) for l in open(f"{D.GT}/tags.jsonl")]
        pick = D.select_requests(tags)
        if pick["touching"][0] is None:
            by = {}
            for t in tags:
                by.setdefault((t["cell"], t["stem"]), []).append(t)
            c = []
            for (cell, stem), ts in by.items():
                held = [t["call"] for t in ts if t["target_held"]]
                fh = min(held) if held else 10 ** 9
                c += [t for t in ts if t["call"] < fh and t.get("episode_valid") and t.get("target_visible")
                      and t["touching"] and "obstacle" not in (t.get("vis_touch_neighbour") or "")
                      and t["task_id"] == 1 and cell.startswith("spatial")]
            c.sort(key=lambda t: (t["cell"], t["stem"], t["call"]))
            random.Random(D.SEED).shuffle(c)
            pick["touching"] = (c[0], len(c)) if c else (None, 0)
            print("touching relaxed candidates", len(c))
        nrows = []
        for cat, (t, n) in pick.items():
            if t is None:
                print("no candidate", cat); continue
            r, imgs = D.run_one(dict(t, _cat=cat, _n=n), out)
            nrows.append(r)
            print(cat, json.dumps({k: r.get(k) for k in KEYS}, default=str))
            if imgs:
                D.figure(r, imgs, f"{out}/fig_sec32_{cat}_v2")
        write(f"{out}/sec32_surface_graph_v2.csv", nrows, {"params": tag})
