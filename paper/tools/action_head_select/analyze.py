#!/usr/bin/env python3
"""Action-query head selection: rules R0-R4 on calibration episodes, GT evaluation on held-out ones (CPU).

Protocol: outputs/2026-11-13_action_head_intent_selection/README.md (fixed before results).

usage: .venv-ag3s/bin/python paper/tools/action_head_select/analyze.py FEAT OUT [--synthetic]
  FEAT  extract_action_attention.py output (<tag>/<stem>.npz: last, mean [n, 18, 8, 768] f16, obs_index, call_k)
  OUT   writes summary.json, unit_scores.csv, per_call_L.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "identity_centering"))
import geometry as G  # noqa: E402

RESULTS = pathlib.Path("/mnt/dev/AG3S_VLA-storage/results/benchmark")
SEG = pathlib.Path("/mnt/dev/AG3S_VLA/outputs/2026-11-13_identity_centering_offline/seg")
POOL_L = ("gtto-pkgFrssdm-libero9s7-", "gtto-pkgFrssdm-libero9s8-", "gtto-pkgFrssdm-libero9s9-")
POOL_S = ("sdm-pi05-sl-spatial-LI-LI-vla_only", "sdm-pi05-sl-spatial-LII-LII-vla_only")
L_CAL_TASKS = {0, 1, 2, 3}
S_CAL_INITS = set(range(19, 24))
POOLS = ("last", "mean")
NL, NH = 18, 8
UNITS = [(p, l, h) for p in POOLS for l in range(NL) for h in range(NH)]
R0 = ("last", 8, 2)
MIN_PX = 64
FLOOR = 1e-8
KANG_TOP = 10
BOOT, SEED = 2000, 20261113
EXCLUDE_OTHER = re.compile(r"^(mount0_|table|world|floor|wall)")
ROBOT = re.compile(r"^(robot0_|gripper0_)")


# ---------------------------------------------------------------------------------------------------------------- labels
def label_of_body(name: str) -> str:
    if ROBOT.match(name):
        return "robot"
    if EXCLUDE_OTHER.match(name):
        return "other"
    m = re.match(r"^(.+?_\d+)(?:_|$)", name)
    return m.group(1) if m else "other"


def patch_label_counts(seg256: np.ndarray, geom_label: dict) -> dict:
    """segP (OpenCV rows) -> policy orientation (horizontal flip, `identity_centering.analyze.seg_to_patches`) -> 224
    nearest -> per-label pixel counts over the 16 x 16 policy patch grid. Pixels with no geom count as 'other'."""
    s = seg256[:, ::-1]
    idx = np.floor((np.arange(224) + 0.5) * 256 / 224).astype(int)
    s = s[np.ix_(idx, idx)]
    patch = (np.arange(224) // 14)[:, None] * 16 + (np.arange(224) // 14)[None, :]
    names = sorted(set(geom_label.values()) | {"other"})
    lut = np.full(max(geom_label) + 2, names.index("other"), np.int64)  # index 0 = geom id -1 (no geom)
    for g, n in geom_label.items():
        lut[g + 1] = names.index(n)
    lab = lut[np.clip(s.astype(np.int64) + 1, 0, len(lut) - 1)]
    out = {}
    for li in np.unique(lab):
        out[names[li]] = np.bincount(patch[lab == li], minlength=256).astype(float)
    return out


# ------------------------------------------------------------------------------------------------------------------ data
def run_dir(prefix: str) -> pathlib.Path:
    c = sorted(d for d in RESULTS.iterdir() if d.is_dir() and d.name.split("_", 2)[-1].startswith(prefix))
    assert len(c) == 1, (prefix, [x.name for x in c])
    return c[0]


def episodes_meta(run: pathlib.Path) -> dict:
    out = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[f"{r['suite']}_t{r['task_id']}_e{r['episode_idx']}"] = r
    return out


def release_step(action: np.ndarray, tc: int) -> int:
    g = np.asarray(action)[:, 6] > 0
    for t in range(tc + 1, len(g)):
        if not g[t]:
            return t
    return len(g)


def load_pool(feat: pathlib.Path, prefixes, with_gt: bool, need_attn: bool = True):
    eps = []
    for pre in prefixes:
        run = run_dir(pre)
        tag = run.name.split("_", 2)[2]
        meta = episodes_meta(run)
        for stem, r in sorted(meta.items()):
            fa = feat / tag / f"{stem}.npz"
            if need_attn and not fa.exists():
                continue
            ep, gz = run / "episodes" / f"{stem}.npz", run / "episodes" / f"{stem}_geom.npz"
            calls, ev = G.episode_targets(ep, gz)
            with np.load(ep) as z:
                action, chunk_t = z["action"], z["chunk_t"].astype(int)
            e = {"tag": tag, "stem": stem, "task": int(r["task_id"]), "init": int(r["init_state_index"]),
                 "success": bool(r["official_success"]), "attn": fa, "event": ev, "intent": calls or [],
                 "chunk_t": chunk_t}
            if ev["t_c"] is not None:
                e["t_release"] = release_step(action, ev["t_c"])
            if with_gt:
                seed = int(re.search(r"libero9s(\d+)", tag).group(1))
                sz = np.load(SEG / f"s{seed}" / f"phase_{stem}.npz", allow_pickle=False)
                g = np.load(gz, allow_pickle=False)
                bodies = [str(b) for b in g["model_body_names"]]
                geom_label = {gi: label_of_body(bodies[int(b)]) for gi, b in enumerate(g["model_geom_bodyid"])}
                tg = {geom_label[int(x)] for x in sz["target_geoms"]}
                assert len(tg) == 1, (stem, tg)
                e["target"] = tg.pop()
                e["seed"] = seed
                cf = [int(x) for x in sz["call_frames"]]
                e["gt"] = {}
                for t in chunk_t:
                    if int(t) in cf:
                        c = cf.index(int(t))
                        e["gt"][int(t)] = {cam: patch_label_counts(sz[f"segP/{cam}"][c], geom_label) for cam in G.CAMS}
                e["dest"] = sorted({lab for v in e["gt"].values() for cam in v.values() for lab in cam
                                    if lab.startswith("plate")})
                e["twins"] = sorted({lab for v in e["gt"].values() for cam in v.values() for lab in cam
                                     if lab.startswith("akita_black_bowl") and lab != e["target"]})
            eps.append(e)
    return eps


def attn_maps(e, synthetic=None):
    """-> obs_index list, array [n, 2 pools, 18, 8, 2 cams, 256] normalized within each camera block, and raw block sums."""
    if synthetic is not None:
        return synthetic(e)
    z = np.load(e["attn"])
    A = np.stack([z["last"], z["mean"]], 1).astype(np.float64)          # [n, 2, 18, 8, 768]
    blocks = np.stack([A[..., 0:256], A[..., 256:512]], -2)              # [n, 2, 18, 8, 2, 256]
    s = blocks.sum(-1, keepdims=True)
    return [int(x) for x in z["obs_index"]], blocks / np.maximum(s, 1e-30), s[..., 0]


# ----------------------------------------------------------------------------------------------------------- unit scores
def neigh_mass(M: np.ndarray, r: int, c: int) -> np.ndarray:
    """M [..., 256] -> mass in the 3 x 3 patch neighbourhood of (r, c) times 256 / |N|."""
    rs, cs = range(max(r - 1, 0), min(r + 2, 16)), range(max(c - 1, 0), min(c + 2, 16))
    idx = [rr * 16 + cc for rr in rs for cc in cs]
    return M[..., idx].sum(-1) * 256.0 / len(idx)


def intent_terms(e, obs, A):
    """Per valid (call, cam): log-score array [2, 18, 8]. Only pre-grasp calls, inside the view, not occluded."""
    out = []
    pos = {t: i for i, t in enumerate(obs)}
    for c in e["intent"]:
        if c["t"] not in pos:
            continue
        for ci, cam in enumerate(G.CAMS):
            p = c["patch"].get(cam)
            if p is None or c["occluded"].get(cam, False):
                continue
            out.append(np.log(np.maximum(neigh_mass(A[pos[c["t"]], :, :, :, ci], *p), FLOOR)))
    return out


def spatial_entropy(M: np.ndarray) -> float:
    from scipy import ndimage

    B = M.reshape(16, 16) > M.mean()
    lab, n = ndimage.label(B, structure=np.ones((3, 3)))
    if n == 0:
        return np.inf
    sizes = np.bincount(lab.ravel())[1:].astype(float)
    p = sizes / sizes.sum()
    return float(-(p * np.log(p)).sum())


def max_curvature_threshold(S: np.ndarray) -> float:
    s = np.sort(S)[::-1]
    x = np.linspace(0, 1, len(s))
    y = (s - s.min()) / max(s.max() - s.min(), 1e-30)
    d1, d2 = np.gradient(y, x), np.gradient(np.gradient(y, x), x)
    k = np.abs(d2) / (1 + d1 ** 2) ** 1.5
    return float(s[int(np.argmax(k))])


def gt_terms(e, obs, A, labels_needed=("target",)):
    """Per (call, cam) with GT and >= MIN_PX target pixels, pre-grasp: (identity bool [2,18,8], target mass [2,18,8],
    twin bool [2,18,8]). Also placement-phase destination mass for R1."""
    tc, tr = e["event"]["t_c"], e.get("t_release")
    pos = {t: i for i, t in enumerate(obs)}
    pre, place = [], []
    for t, cams in e["gt"].items():
        if t not in pos:
            continue
        for ci, cam in enumerate(G.CAMS):
            counts = cams[cam]
            M = A[pos[t], :, :, :, ci]                                   # [2, 18, 8, 256]
            names = sorted(counts)
            C = np.stack([counts[n] for n in names])                    # [labels, 256]
            maj = np.array(names)[C.argmax(0)]                          # patch majority label
            top = M.argmax(-1)                                          # [2, 18, 8]
            if tc is None or t < tc:
                tpx = counts.get(e["target"], np.zeros(256))
                if tpx.sum() < MIN_PX:
                    continue
                ident = maj[top] == e["target"]
                twin = np.isin(maj[top], e["twins"])
                mass = (M * (tpx / 196.0)).sum(-1)
                pre.append((ident, mass, twin))
            elif t < (tr if tr is not None else 10 ** 9) and e["dest"]:
                dpx = sum(counts.get(d, np.zeros(256)) for d in e["dest"])
                if dpx.sum() < MIN_PX:
                    continue
                place.append((M * (dpx / 196.0)).sum(-1))
    return pre, place


def mean_over_eps(per_ep):
    """list of per-episode arrays (or None) -> mean over episodes with data."""
    v = [x for x in per_ep if x is not None]
    return np.mean(v, 0) if v else None


def boot_ci(x, seed=SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(BOOT)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def unit_index(u):
    p, l, h = u
    return POOLS.index(p), l, h


# ------------------------------------------------------------------------------------------------------------------ main
def synthetic_factory():
    """Dry run: attention = noise + a bump at the projected grasp point for one planted unit (mean, L5, H3)."""
    rng = np.random.default_rng(0)

    def make(e):
        obs = [int(t) for t in e["chunk_t"]]
        A = rng.random((len(obs), 2, NL, NH, 2, 256)) + 0.5
        pos = {t: i for i, t in enumerate(obs)}
        for c in e["intent"]:
            for ci, cam in enumerate(G.CAMS):
                p = c["patch"].get(cam)
                if p is not None and c["t"] in pos:
                    A[pos[c["t"]], 1, 5, 3, ci, p[0] * 16 + p[1]] += 200
        s = A.sum(-1, keepdims=True)
        return obs, A / s, s[..., 0]

    return make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat")
    ap.add_argument("out")
    ap.add_argument("--synthetic", action="store_true", help="dry run with planted attention (numbers are meaningless)")
    args = ap.parse_args()
    feat, out = pathlib.Path(args.feat), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    syn = synthetic_factory() if args.synthetic else None

    L = load_pool(feat, POOL_L, with_gt=True, need_attn=not args.synthetic)
    S = load_pool(feat, POOL_S, with_gt=False, need_attn=not args.synthetic)
    for e in L:
        e["split"] = "cal" if e["task"] in L_CAL_TASKS else "eval"
    for e in S:
        e["split"] = "cal" if e["init"] in S_CAL_INITS else "eval"

    shape = (2, NL, NH)
    acc = {k: [] for k in ("R1_pre", "R1_place", "R2", "R4", "S_img", "R4S_terms")}
    kang_counts, kang_n = np.zeros(shape), 0
    kang_samples = []
    eval_rows = []                                         # per eval episode: identity / twin per unit
    R4L_eval, R4S_eval = [], []
    per_call = []

    for e in L:
        obs, A, sums = attn_maps(e, syn) if syn else attn_maps(e)
        pre, place = gt_terms(e, obs, A)
        it = intent_terms(e, obs, A) if e["success"] else []
        if e["split"] == "cal":
            if pre:
                acc["R2"].append(np.mean([p[0] for p in pre], 0))
                acc["R1_pre"].append(np.mean([p[1] for p in pre], 0))
            if place:
                acc["R1_place"].append(np.mean(place, 0))
            acc["R4"].extend(it)
            pre_idx = [i for i, t in enumerate(obs) if e["event"]["t_c"] is None or t < e["event"]["t_c"]]
            acc["S_img"].append(sums[pre_idx].mean((0, -1)))
            for i in pre_idx:
                for ci in range(2):
                    kang_samples.append((A[i, :, :, :, ci], sums[i, :, :, :, ci]))
        else:
            if pre:
                eval_rows.append({"stem": f"{e['tag'][-40:]}/{e['stem']}", "task": e["task"],
                                  "ident": np.mean([p[0] for p in pre], 0), "twin": np.mean([p[2] for p in pre], 0),
                                  "n": len(pre)})
            if it:
                R4L_eval.append(np.mean(it, 0))
        for p in pre:
            per_call.append({"stem": e["stem"], "tag": e["tag"][-25:], "split": e["split"],
                             "R0_ident": bool(p[0][unit_index(R0)])})

    for e in S:
        if not e["success"]:
            continue
        obs, A, _ = attn_maps(e, syn) if syn else attn_maps(e)
        it = intent_terms(e, obs, A)
        if not it:
            continue
        if e["split"] == "cal":
            acc["R4S_terms"].extend(it)
        else:
            R4S_eval.append(np.mean(it, 0))

    # ---- rule scores on cal
    score = {}
    score["R2"] = np.mean(acc["R2"], 0)
    score["R1"] = (np.mean(acc["R1_pre"], 0) + (np.mean(acc["R1_place"], 0) if acc["R1_place"] else 0)) / (
        2 if acc["R1_place"] else 1)
    score["R4"] = np.mean(acc["R4"], 0)
    score["R4S"] = np.mean(acc["R4S_terms"], 0)
    S_img = np.mean(acc["S_img"], 0)
    tau = max_curvature_threshold(S_img.ravel())
    keep = S_img >= tau
    for M, s in kang_samples:
        H = np.full(shape, np.inf)
        for u in zip(*np.nonzero(keep)):
            H[u] = spatial_entropy(M[u])
        order = sorted(zip(*np.nonzero(keep)), key=lambda u: (H[u], -s[u]))[:KANG_TOP]
        for u in order:
            kang_counts[u] += 1
        kang_n += 1
    score["R3"] = kang_counts / max(kang_n, 1)

    def argmax_unit(a, tie=None):
        flat = np.lexsort(((-tie).ravel(), (-a).ravel())) if tie is not None else np.argsort(-a.ravel(), kind="stable")
        i = int(flat[0])
        p, l, h = np.unravel_index(i, shape)
        return (POOLS[p], int(l), int(h))

    sel = {"R0": R0, "R1": argmax_unit(score["R1"]), "R2": argmax_unit(score["R2"], tie=score["R1"]),
           "R3": argmax_unit(score["R3"]), "R4": argmax_unit(score["R4"]), "R4S": argmax_unit(score["R4S"])}

    # ---- evaluation on pool L eval episodes
    def ev(u):
        ix = unit_index(u)
        idv = np.array([r["ident"][ix] for r in eval_rows])
        tw = np.array([r["twin"][ix] for r in eval_rows])
        return idv, tw

    res = {}
    base_id, _ = ev(R0)
    r2_id, _ = ev(sel["R2"])
    for k, u in sel.items():
        idv, tw = ev(u)
        res[k] = {"unit": f"{u[0]}:L{u[1]}H{u[2]}", "E1_identity": float(idv.mean()), "E1_ci95": boot_ci(idv),
                  "E2_twin": float(tw.mean()), "E2_ci95": boot_ci(tw),
                  "minus_R0": {"mean": float((idv - base_id).mean()), "ci95": boot_ci(idv - base_id)},
                  "minus_R2": {"mean": float((idv - r2_id).mean()), "ci95": boot_ci(idv - r2_id)},
                  "E3_intent_L_eval": float(np.mean([x[unit_index(u)] for x in R4L_eval])) if R4L_eval else None,
                  "E3_intent_S_eval": float(np.mean([x[unit_index(u)] for x in R4S_eval])) if R4S_eval else None,
                  "cal_rank_R4": int((score["R4"] > score["R4"][unit_index(u)]).sum()) + 1,
                  "cal_rank_R2": int((score["R2"] > score["R2"][unit_index(u)]).sum()) + 1}

    from scipy.stats import spearmanr

    rank4L = np.argsort(np.argsort(-score["R4"].ravel()))
    e4 = {"rho_R4_R2_cal": float(spearmanr(score["R4"].ravel(), score["R2"].ravel())[0]),
          "rho_R4L_R4S_cal": float(spearmanr(score["R4"].ravel(), score["R4S"].ravel())[0]),
          "R4S_unit_rank_in_R4L": int(rank4L[np.ravel_multi_index(unit_index(sel["R4S"]), shape)]) + 1}
    judge = {
        "J1_label_free_as_good_as_GT": res["R4"]["E1_identity"] >= res["R2"]["E1_identity"] - 0.03,
        "J2_better_than_R0": res["R4"]["minus_R0"]["ci95"][0] > 0,
        "J3_rank_agreement": e4["rho_R4_R2_cal"] >= 0.5,
        "J4_transfer": sel["R4S"] == sel["R4"] or e4["R4S_unit_rank_in_R4L"] <= 5,
    }
    counts = {"L_cal_eps": sum(e["split"] == "cal" for e in L), "L_eval_eps_with_gt": len(eval_rows),
              "L_eval_calls_cams": int(sum(r["n"] for r in eval_rows)), "R4_terms_L_cal": len(acc["R4"]),
              "R4_terms_S_cal": len(acc["R4S_terms"]), "S_success_eps": sum(e["success"] for e in S),
              "kang_samples": kang_n, "kang_tau": tau, "kang_kept_units": int(keep.sum()),
              "L_no_grasp_event": [e["stem"] for e in L if e["event"]["t_c"] is None]}
    summary = {"synthetic": bool(args.synthetic), "selected": {k: f"{u[0]}:L{u[1]}H{u[2]}" for k, u in sel.items()},
               "results": res, "E4": e4, "judgements": judge, "counts": counts}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    with open(out / "unit_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pool", "layer", "head", "R1_cal", "R2_cal", "R3_freq", "R4_cal", "R4S_cal", "S_img", "E1_eval", "E2_eval"])
        for u in UNITS:
            ix = unit_index(u)
            idv, tw = ev(u)
            w.writerow([u[0], u[1], u[2], score["R1"][ix], score["R2"][ix], score["R3"][ix], score["R4"][ix],
                        score["R4S"][ix], S_img[ix], idv.mean(), tw.mean()])
    with open(out / "per_call_L.jsonl", "w") as f:
        for r in per_call:
            f.write(json.dumps(r) + "\n")
    np.savez(out / "scores.npz", **{k: v for k, v in score.items()}, S_img=S_img, keep=keep)
    print(json.dumps({"selected": summary["selected"], "judgements": judge, "E4": e4,
                      "E1": {k: round(v["E1_identity"], 3) for k, v in res.items()}, "counts": counts}, indent=1))


if __name__ == "__main__":
    main()
