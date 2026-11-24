#!/usr/bin/env python3
"""E5 (report only): R4 ranking of the 144 `last` units vs. an independent GT ranking on the AMRC dev audit (pi0.5 alone,
LIBERO spatial init 1-4, 40 ep; `external/cell_rows.jsonl`, copied from AG3S_VLA_amrc outputs/2026-11-08_AG3S_review_attention).

usage: .venv-ag3s/bin/python paper/tools/action_head_select/e5_external.py OUT   (OUT = analyze.py output, has scores.npz)
"""
import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

out = pathlib.Path(sys.argv[1])
rows = [json.loads(l) for l in open(out / "external" / "cell_rows.jsonl")]
pre = [r for r in rows if r["phase"] == "approach" and r["target_px"] > 0]
by_ep = {}
for r in pre:
    by_ep.setdefault(r["stem"], []).append(r)
# cells whose float16 block sum underflowed are NaN in the source table (its own rule): average the valid rows only
def ep_mean(f):
    per = [np.nanmean(np.stack([f(r) for r in v]), 0) for v in by_ep.values()]
    return np.nanmean(np.stack(per), 0)


import warnings
warnings.simplefilter("ignore", RuntimeWarning)
mt = ep_mean(lambda r: np.asarray(r["mass_target"], float))
md = ep_mean(lambda r: np.asarray(r["mass_target"], float) - np.asarray(r["mass_distractor"], float))
valid = np.mean(np.stack([np.isfinite(np.asarray(r["mass_target"], float)) for r in pre]), 0)   # [18, 8]
sc = np.load(out / "scores.npz")
r4 = sc["R4"][0]          # pool index 0 = last
r4s = sc["R4S"][0]
def rho(a, b, mask):
    m = mask & np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m])[0]), int(m.sum())


def best(a, mask):
    a = np.where(mask & np.isfinite(a), a, -np.inf)
    return np.unravel_index(int(np.argmax(a)), a.shape)


def rank(a, mask, ij):
    a = np.where(mask & np.isfinite(a), a, -np.inf)
    return int((a > a[ij]).sum()) + 1


res = {"n_episodes": len(by_ep), "n_rows": len(pre), "nan_rule": "source marks float16-underflow cells NaN; rows averaged "
       "over valid entries", "valid_fraction_min": float(valid.min())}
r4_best = np.unravel_index(int(np.argmax(r4)), r4.shape)
for name, mask in (("all_cells", np.ones_like(valid, bool)), ("cells_valid_ge_0.5", valid >= 0.5)):
    d = {"n_cells": int(mask.sum())}
    for lab, a in (("mass_target", mt), ("target_minus_twin", md)):
        d[f"rho_R4L_vs_{lab}"], _ = rho(r4, a, mask)
        d[f"rho_R4S_vs_{lab}"], _ = rho(r4s, a, mask)
        d[f"external_best_{lab}"] = "L%dH%d" % best(a, mask)
        d[f"L8H2_rank_{lab}"] = rank(a, mask, (8, 2))
        d[f"R4L_best_rank_{lab}"] = rank(a, mask, r4_best)
    res[name] = d
res["R4L_best_last"] = "L%dH%d" % r4_best
res["valid_fraction_R4L_best"] = float(valid[r4_best])
(out / "e5_external.json").write_text(json.dumps(res, indent=1))
np.savez(out / "e5_external_scores.npz", mass_target=mt, target_minus_twin=md, valid_fraction=valid)
print(json.dumps(res, indent=1))
