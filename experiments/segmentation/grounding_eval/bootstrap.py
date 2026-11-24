"""Episode-cluster bootstrap CIs for the Sec. 4.4 grounding table (pre-grasp main table, aggregate.py definitions).

Resample the 160 episodes with replacement (2,000 times, seed 20261015 as eval/metrics.py); each resample recomputes
IoU / Prec. / Rec. / ID as frame -> episode -> task -> mean (tasks present in the resample) and Sw. as the mean over the
resampled episodes' occlusion segments. Paired differences use the same resample for both arms.

Usage: .venv-ag3s/bin/python experiments/segmentation/grounding_eval/bootstrap.py --score-dir <dir> \
          --arm A=A_p1,A_p2 --arm B=B_p1,B_p2 --arm C=C_p1,C_p2 --out <dir>/bootstrap_ABC.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
from collections import defaultdict

import numpy as np

METRICS = ("IoU", "Prec", "Rec", "ID")
N_BOOT, SEED = 2000, 20261015


def load(d, parts):
    rows, segs = [], []
    for p in parts:
        rows += [json.loads(l) for l in (d / f"{p}_frames.jsonl").read_text().splitlines() if l.strip()]
        segs += [json.loads(l) for l in (d / f"{p}_segments.jsonl").read_text().splitlines() if l.strip()]
    held = {(r["cell"], r["stem"], r["call"]) for r in rows if r.get("held")}
    rows = [r for r in rows if r["scored"] and not r.get("held")]
    segs = [s for s in segs if not any((s["cell"], s["stem"], c) in held for c in range(s["start"], s["end"] + 1))]
    ep = defaultdict(lambda: {"task": None, "IoU": [], "Prec": [], "Rec": [], "ID": [], "sw": []})
    for r in rows:
        e = ep[(r["cell"], r["stem"])]
        e["task"] = r["task"]
        e["IoU"].append(0.0 if r["iou"] is None else r["iou"])
        if r["prec"] is not None:
            e["Prec"].append(r["prec"])
        e["Rec"].append(0.0 if r["rec"] is None else r["rec"])
        e["ID"].append(1.0 if r["id_ok"] else 0.0)
    for s in segs:
        if (s["cell"], s["stem"]) in ep:
            ep[(s["cell"], s["stem"])]["sw"].append(s["switches"])
    return ep


def stat(ep, keys):
    """keys: list of episode keys (with repeats). -> dict metric -> value."""
    out = {}
    for m in METRICS:
        task = defaultdict(list)
        for k in keys:
            v = ep[k][m]
            if v:
                task[ep[k]["task"]].append(np.mean(v))
        out[m] = float(np.mean([np.mean(v) for v in task.values()])) if task else np.nan
    sw = list(itertools.chain.from_iterable(ep[k]["sw"] for k in keys))
    out["Sw"] = float(np.mean(sw)) if sw else np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-dir", type=pathlib.Path, required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    eps = {}
    for spec in a.arm:
        name, parts = spec.split("=")
        eps[name] = load(a.score_dir, parts.split(","))
    common = sorted(set.intersection(*[set(e) for e in eps.values()]))
    rng = np.random.default_rng(SEED)
    point = {n: stat(e, common) for n, e in eps.items()}
    boots = {n: defaultdict(list) for n in eps}
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(common), len(common))
        keys = [common[i] for i in idx]
        for n, e in eps.items():
            for m, v in stat(e, keys).items():
                boots[n][m].append(v)
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
    out = {"n_episodes": len(common), "n_boot": N_BOOT, "seed": SEED, "arms": {}, "paired": {}}
    for n in eps:
        out["arms"][n] = {m: {"point": point[n][m], "ci95": ci(boots[n][m])} for m in point[n]}
    names = list(eps)
    for x, y in itertools.combinations(names, 2):
        d = {}
        for m in point[x]:
            diff = np.asarray(boots[x][m]) - np.asarray(boots[y][m])
            d[m] = {"point": point[x][m] - point[y][m], "ci95": ci(diff),
                    "p_le_0": float(np.mean(diff <= 0)), "p_ge_0": float(np.mean(diff >= 0))}
        out["paired"][f"{x}-{y}"] = d
    a.out.write_text(json.dumps(out, indent=1))
    f = lambda v: f"{v['point']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
    for n in names:
        print(n, " | ".join(f"{m} {f(out['arms'][n][m])}" for m in out["arms"][n]))
    for k, d in out["paired"].items():
        print(k, " | ".join(f"{m} {f(d[m])}" for m in d))


if __name__ == "__main__":
    main()
