#!/usr/bin/env python3
"""Denoise step x noise seed analysis (CPU). Pre-registered: outputs/2026-11-13_action_head_intent_selection/README.md §9.

Every variant is scored with the functions of analyze.py unchanged (R4 selection on pool L cal = task 0-3 successes, E1 / E2
on the eval episodes = task 4, 6-9).

usage: .venv-ag3s/bin/python paper/tools/action_head_select/step_seed_analyze.py FEAT OUT
  FEAT  extract_step_seed.py output (s{step}-seed{k}/<tag>/<stem>.npz, actions/<tag>/<stem>.npz)
"""
from __future__ import annotations

import csv
import importlib.util
import itertools
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ahs_analyze", HERE / "analyze.py")
A = importlib.util.module_from_spec(_spec)
sys.modules["ahs_analyze"] = A
_spec.loader.exec_module(A)
G = A.G

STEPS = (0, 4, 9)
SEEDS = tuple(range(8))
FIXED = {"L12H3": ("last", 12, 3), "L8H2": ("last", 8, 2)}
SHAPE = (2, A.NL, A.NH)


def load_rows(feat, e, step, seed_of_call):
    """Gather, per call, the attention of the seed `seed_of_call[i]` at `step`; normalize as analyze.attn_maps."""
    zs = {}
    rows_last, rows_mean = [], []
    for i, k in enumerate(seed_of_call):
        if k not in zs:
            sub = f"s{step}-seed{k}" if isinstance(k, int) else f"s{step}-{k}"
            zs[k] = np.load(feat / sub / e["tag"] / f"{e['stem']}.npz")
        rows_last.append(zs[k]["last"][i])
        rows_mean.append(zs[k]["mean"][i])
    obs = [int(x) for x in next(iter(zs.values()))["obs_index"]]
    X = np.stack([np.stack(rows_last), np.stack(rows_mean)], 1).astype(np.float64)   # [n, 2, 18, 8, 768]
    blocks = np.stack([X[..., 0:256], X[..., 256:512]], -2)
    s = blocks.sum(-1, keepdims=True)
    return obs, blocks / np.maximum(s, 1e-30)


def view_labels(e, obs, M, u):
    """Eval-style pre-grasp views (target >= MIN_PX): majority label of the top patch of unit u, keyed by (t, cam)."""
    tc = e["event"]["t_c"]
    pos = {t: i for i, t in enumerate(obs)}
    out = {}
    p, l, h = A.unit_index(u)
    for t, cams in e["gt"].items():
        if t not in pos or not (tc is None or t < tc):
            continue
        for ci, cam in enumerate(G.CAMS):
            counts = cams[cam]
            if counts.get(e["target"], np.zeros(256)).sum() < A.MIN_PX:
                continue
            names = sorted(counts)
            maj = np.array(names)[np.stack([counts[n] for n in names]).argmax(0)]
            out[(t, cam)] = str(maj[int(M[pos[t], p, l, h, ci].argmax())])
    return out


def score_variant(feat, L, seed_choice, step):
    """-> dict with R4 cal score, selected unit, eval rows; plus per-episode normalized maps for later use (eval only)."""
    r4_terms, eval_rows, maps = [], [], {}
    for e in L:
        obs, M = load_rows(feat, e, step, seed_choice(e))
        if e["split"] == "cal":
            if e["success"]:
                r4_terms.extend(A.intent_terms(e, obs, M))
        else:
            pre, _ = A.gt_terms(e, obs, M)
            if pre:
                eval_rows.append({"stem": e["stem"], "tag": e["tag"], "ident": np.mean([p[0] for p in pre], 0),
                                  "twin": np.mean([p[2] for p in pre], 0)})
    score = np.mean(r4_terms, 0)
    i = int(np.argsort(-score.ravel(), kind="stable")[0])
    p, l, h = np.unravel_index(i, SHAPE)
    sel = (A.POOLS[p], int(l), int(h))
    return {"score": score, "sel": sel, "eval_rows": eval_rows, "n_terms": len(r4_terms)}


def ev(rows, u):
    ix = A.unit_index(u)
    return np.array([r["ident"][ix] for r in rows]), np.array([r["twin"][ix] for r in rows])


def name(u):
    return f"{u[0]}:L{u[1]}H{u[2]}"


def main():
    feat, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    L = A.load_pool(feat, A.POOL_L, with_gt=True, need_attn=False)
    for e in L:
        e["split"] = "cal" if e["task"] in A.L_CAL_TASKS else "eval"
        e["n_calls"] = len(e["chunk_t"])

    # ---- match quality: distance of each seed's chunk to the chunk the policy actually sent
    dist, ratio, dabs_rel, grip_agree, replay_ratio = {}, [], [], [], []
    for e in L:
        run = A.run_dir(next(p for p in A.POOL_L if e["tag"].startswith(p)))
        with np.load(run / "episodes" / f"{e['stem']}_calls.npz") as z:
            pol = z["actions_policy"].astype(np.float64)                                  # [n, 10, 7]
        with np.load(feat / "actions" / e["tag"] / f"{e['stem']}.npz") as z:
            act = z["actions"].astype(np.float64)                                         # [n, 9, 10, 7], slot 8 = replay
        rep = act[:, 8]
        act = act[:, :8]
        assert act.shape[0] == pol.shape[0] == e["n_calls"], e["stem"]
        d = np.sqrt(((act[..., :6] - pol[:, None, :, :6]) ** 2).mean((2, 3)))             # [n, 8]
        dist[(e["tag"], e["stem"])] = d
        replay_ratio.extend(np.sqrt(((rep[..., :6] - pol[..., :6]) ** 2).mean((1, 2))) / np.median(d, 1))
        ratio.extend(d.min(1) / np.median(d, 1))
        dabs_rel.extend(d.min(1) / np.sqrt((pol[..., :6] ** 2).mean((1, 2))))
        kbest = d.argmin(1)
        grip_agree.extend((np.sign(act[np.arange(len(kbest)), kbest, :, 6]) == np.sign(pol[..., 6])).mean(1))
    ratio = np.asarray(ratio)
    match = {"n_calls": int(len(ratio)), "ratio_min_over_median": {"median": float(np.median(ratio)),
             "p25": float(np.percentile(ratio, 25)), "p75": float(np.percentile(ratio, 75))},
             "dmin_over_policy_rms_median": float(np.median(dabs_rel)),
             "gripper_sign_agreement_matched": float(np.mean(grip_agree)),
             "matched_seed_histogram": np.bincount(np.concatenate([d.argmin(1) for d in dist.values()]),
                                                   minlength=8).tolist(),
             "rule": "median ratio > 0.5 -> H_alt verdict 'inconclusive' (README §9.3)",
             "replay_ratio_over_median_seed": {"median": float(np.median(replay_ratio)),
                                               "p95": float(np.percentile(replay_ratio, 95))},
             "replay_valid_rule": "median < 0.05 (README §9.7)"}
    match["replay_valid"] = match["replay_ratio_over_median_seed"]["median"] < 0.05
    print(json.dumps(match, indent=1), flush=True)

    choosers = {f"seed{k}": (lambda e, k=k: [k] * e["n_calls"]) for k in SEEDS}
    choosers["matched"] = lambda e: [int(x) for x in dist[(e["tag"], e["stem"])].argmin(1)]
    choosers["anti"] = lambda e: [int(x) for x in dist[(e["tag"], e["stem"])].argmax(1)]
    choosers["replay"] = lambda e: ["replay"] * e["n_calls"]

    V = {}
    for s in STEPS:
        for c, fn in choosers.items():
            V[(s, c)] = score_variant(feat, L, fn, s)
            print(f"s{s}-{c}: sel {name(V[(s, c)]['sel'])}", flush=True)

    base_rows = V[(0, "seed0")]["eval_rows"]
    stems = [r["stem"] + r["tag"] for r in base_rows]
    for v in V.values():
        assert [r["stem"] + r["tag"] for r in v["eval_rows"]] == stems

    table = []
    for (s, c), v in V.items():
        row = {"step": s, "variant": c, "selected": name(v["sel"])}
        for lab, u in (("sel", v["sel"]), *FIXED.items()):
            idv, tw = ev(v["eval_rows"], u)
            row[f"E1_{lab}"], row[f"E1_{lab}_ci"] = float(idv.mean()), A.boot_ci(idv)
            row[f"E2_{lab}"], row[f"E2_{lab}_ci"] = float(tw.mean()), A.boot_ci(tw)
        table.append(row)

    def diff(a, b, metric="ident"):
        ka = 0 if metric == "ident" else 1
        x = ev(V[a]["eval_rows"], V[a]["sel"])[ka] - ev(V[b]["eval_rows"], V[b]["sel"])[ka]
        return {"mean": float(x.mean()), "ci95": A.boot_ci(x)}

    comp = {}
    for s in (4, 9):
        comp[f"E1 s{s}-seed0 - s0-seed0"] = diff((s, "seed0"), (0, "seed0"))
        comp[f"E1 s{s}-matched - s0-seed0"] = diff((s, "matched"), (0, "seed0"))
        comp[f"E2 s{s}-matched - s0-seed0"] = diff((s, "matched"), (0, "seed0"), "twin")
        comp[f"E1 s{s}-matched - s{s}-anti"] = diff((s, "matched"), (s, "anti"))
    comp["E1 s0-matched - s0-seed0"] = diff((0, "matched"), (0, "seed0"))
    for s in STEPS:
        comp[f"E1 s{s}-replay - s0-seed0"] = diff((s, "replay"), (0, "seed0"))
        comp[f"E2 s{s}-replay - s0-seed0"] = diff((s, "replay"), (0, "seed0"), "twin")
    for s in (4, 9):
        comp[f"E1 s{s}-replay - s0-replay"] = diff((s, "replay"), (0, "replay"))
        comp[f"E2 s{s}-replay - s0-replay"] = diff((s, "replay"), (0, "replay"), "twin")
    comp["E2 s0-matched - s0-seed0"] = diff((0, "matched"), (0, "seed0"), "twin")

    # ---- peak instability across the 8 seeds, per step, for the step's seed-0 selected unit and for L12H3
    instab = {}
    eval_eps = [e for e in L if e["split"] == "eval"]
    for s in STEPS:
        for lab, u in (("sel_seed0", V[(s, "seed0")]["sel"]), ("L12H3", FIXED["L12H3"])):
            pair_diff, flips, n = [], 0, 0
            for e in eval_eps:
                labs = []
                for k in SEEDS:
                    obs, M = load_rows(feat, e, s, [k] * e["n_calls"])
                    labs.append(view_labels(e, obs, M, u))
                for key in labs[0]:
                    vals = [lb[key] for lb in labs]
                    pair_diff.append(np.mean([a != b for a, b in itertools.combinations(vals, 2)]))
                    flips += (e["target"] in vals) and any(x in e["twins"] for x in vals)
                    n += 1
            instab[f"s{s}_{lab}"] = {"unit": name(u), "views": n, "pairwise_label_disagreement": float(np.mean(pair_diff)),
                                     "target_twin_flip_views": flips / max(n, 1)}

    sel_by_seed = {s: [name(V[(s, f"seed{k}")]["sel"]) for k in SEEDS] for s in STEPS}
    mode0 = max(set(sel_by_seed[0]), key=sel_by_seed[0].count)
    judge = {
        "K1_step0_kept": all(comp[f"E1 s{s}-seed0 - s0-seed0"]["ci95"][0] <= 0 for s in (4, 9)),
        "K2_H_alt": ("inconclusive (match quality)" if match["ratio_min_over_median"]["median"] > 0.5 else
                     any((comp[f"E1 s{s}-matched - s0-seed0"]["ci95"][0] > 0 or
                          comp[f"E2 s{s}-matched - s0-seed0"]["ci95"][1] < 0)
                         and comp[f"E1 s{s}-matched - s{s}-anti"]["mean"] > 0 for s in (4, 9))),
        "K2R_H_alt_replay": ("invalid replay" if not match["replay_valid"] else
                             any(comp[f"E1 s{s}-replay - s0-replay"]["ci95"][0] > 0 or
                                 comp[f"E2 s{s}-replay - s0-replay"]["ci95"][1] < 0 for s in (4, 9))),
        "K3_seed_stable_step0": {"mode": mode0, "count": sel_by_seed[0].count(mode0), "pass": sel_by_seed[0].count(mode0) >= 6},
    }
    summary = {"match_quality": match, "table": table, "comparisons": comp, "instability": instab,
               "selected_by_seed": sel_by_seed, "judgements": judge,
               "counts": {"eval_eps": len(base_rows), "cal_terms_s0_seed0": V[(0, "seed0")]["n_terms"]}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    with open(out / "variants.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    np.savez(out / "ratio.npz", ratio=ratio)
    np.savez(out / "scores.npz", **{f"s{s}_{c}": v["score"] for (s, c), v in V.items()})
    print(json.dumps({"judgements": judge, "comparisons": comp, "selected_by_seed": sel_by_seed,
                      "instability": instab}, indent=1))


if __name__ == "__main__":
    main()
