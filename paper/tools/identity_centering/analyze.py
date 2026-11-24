#!/usr/bin/env python3
"""Identity-centering experiment, CPU analysis (rules fixed in outputs/2026-11-13_identity_centering_offline/README.md).

Inputs:  FEAT dir (extract_patch_hidden.py: <tag>/<stem>.npz h4/h8/h12 [n, 256, 2048] f16, obs_index, call_k)
         SEG dir  (phase_export.py: s{7,8,9}/phase_<stem>.npz segP/head [C, 256, 256] geom id, call_frames, target_geoms,
                   frames, target_xpos)
         the runs' *_geom.npz (model_geom_bodyid, model_body_names)
Outputs: OUT/regions.npz, OUT/summary.json, OUT/per_request.jsonl, figures (+ .json sidecars).

usage: .venv-ag3s/bin/python paper/tools/identity_centering/analyze.py FEAT SEG OUT
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path("/mnt/dev/AG3S_VLA")
sys.path.insert(0, str(ROOT))
RESULTS = pathlib.Path("/mnt/dev/AG3S_VLA-storage/results/benchmark")
LAYERS = (4, 8, 12)
MAIN_LAYER = 8
MIN_PX = 64
CAL_TASKS = {0, 1, 2, 3}
D_GRID = (1, 2, 5, 10, 20)
VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5")
NAMES = {"V0": "raw", "V1": "frame mean", "V2": "dataset mean", "V3": "all-but-the-top",
         "V4": "standardize", "V5": "frame mean + top-D"}
EXCLUDE = re.compile(r"^(robot0_|gripper0_|mount0_|table|world|floor|wall)")
BOOT, SEED = 2000, 20261113


# ----------------------------------------------------------------------------------------------------------------- data
def object_of_body(name: str):
    if EXCLUDE.match(name):
        return None
    m = re.match(r"^(.+?_\d+)(?:_|$)", name)
    return m.group(1) if m else None


def seg_to_patches(seg256: np.ndarray, geom_obj: dict) -> dict:
    """segP/head (OpenCV rows = the raw robosuite image flipped vertically) -> client orientation (the client turns the raw
    image by 180 deg, so the OpenCV-row segmentation needs a horizontal flip only; checked visually,
    figures/check_mask_alignment.png) -> 224 nearest -> per-object pixel counts over the 16x16 patch grid (14 px/patch)."""
    s = seg256[:, ::-1]
    idx = np.floor((np.arange(224) + 0.5) * 256 / 224).astype(int)
    s = s[np.ix_(idx, idx)]
    patch = (np.arange(224) // 14)[:, None] * 16 + (np.arange(224) // 14)[None, :]
    out = {}
    for g, obj in geom_obj.items():
        m = s == g
        if m.any():
            out.setdefault(obj, np.zeros(256))
            out[obj] += np.bincount(patch[m], minlength=256)
    return out


def load_episodes(feat: pathlib.Path, seg: pathlib.Path):
    eps = []
    for tagdir in sorted(p for p in feat.iterdir() if p.is_dir()):
        seed = int(re.search(r"libero9s(\d+)", tagdir.name).group(1))
        run = sorted(RESULTS.glob(f"*_{tagdir.name}"))[0]
        for f in sorted(tagdir.glob("*.npz")):
            stem = f.stem
            task = int(re.search(r"_t(\d+)_e", stem).group(1))
            sz = np.load(seg / f"s{seed}" / f"phase_{stem}.npz", allow_pickle=False)
            gz = np.load(run / "episodes" / f"{stem}_geom.npz", allow_pickle=False)
            bodies = [str(b) for b in gz["model_body_names"]]
            geom_obj = {}
            for g, b in enumerate(gz["model_geom_bodyid"]):
                o = object_of_body(bodies[int(b)])
                if o is not None:
                    geom_obj[g] = o
            tg = set(int(x) for x in sz["target_geoms"])
            target = sorted({geom_obj[g] for g in tg if g in geom_obj})
            assert len(target) == 1, (stem, target)
            target = target[0]
            fz = np.load(f, allow_pickle=False)
            call_frames = list(int(x) for x in sz["call_frames"])
            frames = list(int(x) for x in sz["frames"])
            z0 = None
            reqs = []
            for i, t in enumerate(fz["obs_index"]):
                t = int(t)
                if t not in call_frames:
                    continue
                c = call_frames.index(t)
                regions = seg_to_patches(sz["segP/head"][c], geom_obj)
                tz = float(sz["target_xpos"][frames.index(t), 2]) if t in frames else np.nan
                z0 = tz if z0 is None else z0
                reqs.append({"i": i, "t": t, "regions": regions, "lifted": bool(tz - z0 >= 0.02)})
            eps.append({"stem": stem, "seed": seed, "task": task, "split": "cal" if task in CAL_TASKS else "eval",
                        "target": target, "feat": f, "reqs": reqs,
                        "twin": [o for o in set().union(*[r["regions"].keys() for r in reqs])
                                 if o != target and o.startswith("akita_black_bowl")]})
    return eps


# ------------------------------------------------------------------------------------------------------------ transforms
def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def calibrate(eps, layer):
    """Mean / std / PCs of unit token features (and of frame-centred ones) over calibration episodes, chunked."""
    n, s1, s2, c1, cc = 0, None, None, None, None
    for e in eps:
        if e["split"] != "cal":
            continue
        H = np.load(e["feat"])[f"h{layer}"].astype(np.float64)
        Uf = unit(H)
        U = Uf.reshape(-1, H.shape[-1])
        Fc = (Uf - Uf.mean(1, keepdims=True)).reshape(-1, H.shape[-1])
        if s1 is None:
            d = U.shape[1]
            s1, s2, c1, cc, sc, scc = (np.zeros(d), np.zeros(d), np.zeros((d, d)), np.zeros(d), np.zeros(d),
                                       np.zeros((d, d)))
        n += len(U)
        s1 += U.sum(0)
        s2 += (U ** 2).sum(0)
        c1 += U.T @ U
        sc += Fc.sum(0)
        scc += Fc.T @ Fc
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 1e-12))
    cov = c1 / n - np.outer(mu, mu)
    w, v = np.linalg.eigh(cov)
    pcs = v[:, ::-1][:, : max(D_GRID)].T
    muc = sc / n
    covc = scc / n - np.outer(muc, muc)
    wc, vc = np.linalg.eigh(covc)
    pcs_c = vc[:, ::-1][:, : max(D_GRID)].T
    return {"mu": mu, "sd": sd, "pcs": pcs, "pcs_c": pcs_c, "n_tokens": n,
            "var_top": (w[::-1][: max(D_GRID)] / w.sum()).tolist()}


def token_features(H, variant, cal, D=None):
    U = unit(H.astype(np.float64))                                   # (n, 256, d)
    if variant == "V0":
        X = U
    elif variant == "V1":
        X = U - U.mean(1, keepdims=True)
    elif variant == "V2":
        X = U - cal["mu"]
    elif variant == "V3":
        X = U - cal["mu"]
        P = cal["pcs"][:D]
        X = X - (X @ P.T) @ P
    elif variant == "V4":
        X = (U - cal["mu"]) / cal["sd"]
    elif variant == "V5":
        X = U - U.mean(1, keepdims=True)
        P = cal["pcs_c"][:D]
        X = X - (X @ P.T) @ P
    else:
        raise ValueError(variant)
    return unit(X)


def region_desc(X_req, counts):
    return unit(counts @ X_req)


# --------------------------------------------------------------------------------------------------------------- metrics
def episode_metrics(e, X):
    """X: (n_req, 256, d) token features of the episode. Returns metrics + per-request rows."""
    valid = [{o: c for o, c in r["regions"].items() if c.sum() >= MIN_PX} for r in e["reqs"]]
    g_star, g_prev = None, None
    first, chain, hard, margin, rows, pos, neg, twin_cos, other_cos = [], [], [], [], [], [], [], [], []
    for r, v in zip(e["reqs"], valid):
        if e["target"] not in v:
            continue
        D = {o: region_desc(X[r["i"]], c) for o, c in v.items()}
        if g_star is None:
            g_star = g_prev = D[e["target"]]
            continue
        others = [o for o in v if o != e["target"]]
        if not others:
            g_prev = D[e["target"]]
            continue
        cs = {o: float(D[o] @ g_star) for o in v}
        cc = {o: float(D[o] @ g_prev) for o in v}
        top = max(cs, key=cs.get)
        first.append(top == e["target"])
        chain.append(max(cc, key=cc.get) == e["target"])
        tw = [o for o in others if o.startswith("akita_black_bowl")]
        if tw:
            hard.append(top == e["target"])
            twin_cos += [cs[o] for o in tw]
        other_cos += [cs[o] for o in others if o not in tw]
        margin.append(cs[e["target"]] - max(cs[o] for o in others))
        pos.append(cs[e["target"]])
        neg += [cs[o] for o in others]
        rows.append({"t": r["t"], "lifted": r["lifted"], "first_ok": top == e["target"], "twin_visible": bool(tw),
                     "cos_target": cs[e["target"]], "cos_twin": max([cs[o] for o in tw], default=None),
                     "cos_other_max": max([cs[o] for o in others if o not in tw], default=None)})
        g_prev = D[e["target"]]
    mean = lambda a: float(np.mean(a)) if len(a) else None  # noqa: E731
    lift = [x["first_ok"] for x in rows if x["lifted"]]
    pre = [x["first_ok"] for x in rows if not x["lifted"]]
    return {"M1": mean(first), "M1_hard": mean(hard), "M2": mean(chain), "margin_median": float(np.median(margin)) if margin else None,
            "M1_lifted": mean(lift), "M1_before_lift": mean(pre), "n_req": len(first), "n_hard": len(hard),
            "pos": pos, "neg": neg, "twin_cos": twin_cos, "other_cos": other_cos, "target_cos": pos}, rows


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def paired_boot(a: dict, b: dict):
    keys = sorted(k for k in a if a[k] is not None and b.get(k) is not None)
    d = np.array([a[k] - b[k] for k in keys])
    if not len(d):
        return None
    rng = np.random.default_rng(SEED)
    bs = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "n": len(d)}


def boot_mean(vals):
    v = np.array([x for x in vals if x is not None])
    rng = np.random.default_rng(SEED)
    bs = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(1)
    return {"mean": float(v.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": len(v)}


# ------------------------------------------------------------------------------------------------------------------ main
def run_layer(eps, layer):
    cal = calibrate(eps, layer)
    feats = {e["stem"] + f"_s{e['seed']}": np.load(e["feat"])[f"h{layer}"] for e in eps}
    chosen = {}
    for v in ("V3", "V5"):
        best = None
        for D in D_GRID:
            m = [episode_metrics(e, token_features(feats[e["stem"] + f"_s{e['seed']}"], v, cal, D))[0]["M1"]
                 for e in eps if e["split"] == "cal"]
            s = float(np.mean([x for x in m if x is not None]))
            if best is None or s > best[1] + 1e-12:
                best = (D, s)
        chosen[v] = {"D": best[0], "cal_M1": best[1]}
    res, rows_all = {}, []
    for v in VARIANTS:
        per = {}
        pooled = {"pos": [], "neg": [], "twin_cos": [], "other_cos": [], "target_cos": []}
        for e in eps:
            key = e["stem"] + f"_s{e['seed']}"
            X = token_features(feats[key], v, cal, chosen.get(v, {}).get("D"))
            m, rows = episode_metrics(e, X)
            per[key] = {k: m[k] for k in ("M1", "M1_hard", "M2", "margin_median", "M1_lifted", "M1_before_lift", "n_req", "n_hard")}
            per[key]["split"] = e["split"]
            if e["split"] == "eval":
                for k in pooled:
                    pooled[k] += m[k]
            for r in rows:
                rows_all.append({"layer": layer, "variant": v, "episode": key, "split": e["split"], **r})
        ev = {k: x for k, x in per.items() if x["split"] == "eval"}
        res[v] = {"D": chosen.get(v, {}).get("D"), "per_episode": per,
                  "eval": {m: boot_mean([x[m] for x in ev.values()]) for m in ("M1", "M1_hard", "M2", "margin_median")},
                  "eval_auroc": auroc(pooled["pos"], pooled["neg"]),
                  "eval_auroc_twin": auroc(pooled["target_cos"], pooled["twin_cos"]),
                  "eval_cos": {k: pooled[k] for k in ("target_cos", "twin_cos", "other_cos")}}
    for v in VARIANTS:
        ev = lambda vv, m: {k: x[m] for k, x in res[vv]["per_episode"].items() if x["split"] == "eval"}  # noqa: E731
        res[v]["vs_V1"] = {m: paired_boot(ev(v, m), ev("V1", m)) for m in ("M1", "M1_hard", "M2")}
        res[v]["vs_V0"] = {m: paired_boot(ev(v, m), ev("V0", m)) for m in ("M1", "M1_hard", "M2")}
    return {"calibration": {k: cal[k] for k in ("n_tokens", "var_top")}, "chosen_D": chosen, "variants": res}, rows_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat")
    ap.add_argument("seg")
    ap.add_argument("out")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = load_episodes(pathlib.Path(a.feat), pathlib.Path(a.seg))
    summary = {"episodes": [{k: e[k] for k in ("stem", "seed", "task", "split", "target", "twin")} | {"n_req": len(e["reqs"])}
                            for e in eps],
               "rules": "outputs/2026-11-13_identity_centering_offline/README.md", "min_px": MIN_PX, "layers": {}}
    rows_all = []
    for layer in LAYERS:
        r, rows = run_layer(eps, layer)
        summary["layers"][str(layer)] = r
        rows_all += rows
        print(f"layer {layer}: " + "  ".join(
            f"{v}={r['variants'][v]['eval']['M1']['mean']:.3f}" for v in VARIANTS), flush=True)
    cos = {L: {v: summary["layers"][L]["variants"][v].pop("eval_cos") for v in VARIANTS} for L in summary["layers"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    np.savez_compressed(out / "eval_cos.npz", **{f"L{L}_{v}_{k}": np.asarray(x) for L, d in cos.items()
                                                 for v, dd in d.items() for k, x in dd.items()})
    with open(out / "per_request.jsonl", "w") as f:
        for r in rows_all:
            f.write(json.dumps(r, default=float) + "\n")
    np.savez_compressed(out / "regions.npz", **{f"{e['stem']}_s{e['seed']}__{r['t']}__{o}": c
                                                for e in eps for r in e["reqs"] for o, c in r["regions"].items()})


if __name__ == "__main__":
    main()
