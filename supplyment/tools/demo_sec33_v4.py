#!/usr/bin/env python3
"""v4 of the Sec. 3.3 reassociation demo: the paper's rule, run beside the code's chain rule. CPU only.

Inputs are exactly those of v3 (demo_surface_graph_v3.py): the occlusion episode's pre-grasp requests, the
`last:L12H3` attention and prefix-L8 residual from the same GPU pass (v3/v3_attention_resid.npz), λ_L = 0.01.

Paper (Sec. 3.3): g* = descriptor of the first valid selection (fixed).  R*_t = argmax_{R in C_t} g_t(R)ᵀ g*.
R*_t replaces R_t only if it is in another component and g_t(R*_t)ᵀg* − g_t(R_t)ᵀg* ≥ δ (δ = 0.1).  T_t = result.
Consistency: g_t(T_t)ᵀ g^chain_{t−1} (g^chain_{t−1} = descriptor of T_{t−1}) below 0.5904 withholds new exemptions.

Chain variant (code's `ConfidenceGate.step`, paper_revision #11): the same switch test against the previous
request's descriptor instead of g*.

Ground truth (simulator) is used only to score each region's target fraction.

  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=. .venv-ag3s/bin/python supplyment/tools/demo_sec33_v4.py \
      OUT_DIR V3_NPZ [DELTA ...]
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
import demo_surface_graph_v3 as V3

GATE = 0.5904207590672415


def collect(z, meta):
    """Per request: geometry, per-request selection R_t, candidate regions, descriptors, target fractions."""
    from AG3S.ag3s.runtime import confidence_gate as CG
    from AG3S.ag3s.experiments.studies import ifg_memory as M

    cell, stem, n = meta["occ_episode"]
    tags_all = [json.loads(l) for l in open(f"{D.GT}/tags.jsonl")]
    t0 = D.select_requests(tags_all)["occluded"][0]
    tags = {x["call"]: x for x in tags_all if x["cell"] == cell and x["stem"] == stem}
    resid = {int(k): CG.dump_rounding(r.astype(np.float32)) for k, r in zip(z["resid_call"], z["resid_l8"])}
    cap = {}
    orig = D.select_target_surface

    def spy(*a, **k):
        res = orig(*a, **k); cap["res"] = res; return res
    D.select_target_surface = spy
    frames = []
    try:
        for k in range(n):
            t = dict(tags[k], _cat="occ_seq", _n=0, episode_idx=t0["episode_idx"], task_id=t0["task_id"])
            cap.clear()
            r, _ = D.run_one(t, None)
            res = cap.get("res"); geo = None if res is None else res.geometry
            fr = dict(call=k, occ_frac=round(float(tags[k].get("occ_frac_combined") or 0), 3),
                      grasp_state=r.get("grasp_state"), ok=False)
            if geo is not None and len(res.selected_nodes) and k in resid:
                chosen = np.zeros(len(geo.pos), bool); chosen[res.selected_nodes] = True
                U = CG.unit_patch_features(resid[k])
                comp, reg_w = CG.candidate_regions(geo)
                ok = comp >= 0
                tgt = geo.eval_target[geo.node_eval] >= 0.5
                px = geo.patch_px.tocsr()
                fr.update(ok=True,
                          g_R=M.unit_rows(np.asarray(px[chosen].sum(0)).ravel(), U),
                          comp_R=int(np.bincount(comp[chosen & ok]).argmax()) if (chosen & ok).any() else -1,
                          tf_R=float(tgt[chosen].mean()), n_R=int(chosen.sum()),
                          cand={rr: (M.unit_rows(w, U), float(tgt[comp == rr].mean()), int((comp == rr).sum()))
                                for rr, w in reg_w.items()})
            frames.append(fr)
    finally:
        D.select_target_surface = orig
    return (cell, stem), frames


def run_rule(frames, rule, delta):
    """rule = 'paper' (fixed g*) or 'chain' (previous request's descriptor)."""
    g_star, g_chain, rows = None, None, []
    for fr in frames:
        row = dict(call=fr["call"], occ_frac=fr["occ_frac"], grasp_state=fr["grasp_state"], rule=rule, delta=delta)
        if not fr["ok"]:
            row["why"] = "no_region_or_feature"; rows.append(row); continue
        row.update(n_candidates=len(fr["cand"]), R_target_frac=round(fr["tf_R"], 3), R_nodes=fr["n_R"])
        ref = g_star if rule == "paper" else g_chain
        T_g, T_tf, switched = fr["g_R"], fr["tf_R"], False
        if ref is None:
            row["why"] = "first_valid_selection"
        else:
            cur = float(fr["g_R"] @ ref)
            sims = {rr: float(c[0] @ ref) for rr, c in fr["cand"].items()}
            row["sim_R_to_ref"] = round(cur, 3)
            if sims:
                best = max(sims, key=sims.get)
                row.update(best_sim_to_ref=round(sims[best], 3), best_target_frac=round(fr["cand"][best][1], 3),
                           best_is_R_component=bool(best == fr["comp_R"]))
                if best != fr["comp_R"] and sims[best] - cur >= delta:
                    switched = True
                    T_g, T_tf = fr["cand"][best][0], fr["cand"][best][1]
        if g_star is not None:
            row["sim_T_to_g_star"] = round(float(T_g @ g_star), 3)
        if g_chain is not None:
            cs = float(T_g @ g_chain)
            row.update(consistency=round(cs, 3), withhold=bool(cs < GATE))
        row.update(switched=switched, T_target_frac=round(T_tf, 3))
        if g_star is None:
            g_star = fr["g_R"]
        g_chain = T_g
        rows.append(row)
    return rows


def main():
    out, npz = sys.argv[1], sys.argv[2]
    deltas = [float(x) for x in sys.argv[3:]] or [0.1]
    z = np.load(npz, allow_pickle=True); meta = json.loads(str(z["meta"]))
    V.use(V3.PARAMS)
    rows = meta["rows"]; paths = [V3.chunk_path(r["cell"], r["stem"], r["call"]) for r in rows]
    V3.install({p: (z["att_L12H3"][i, :256].reshape(16, 16), z["att_L12H3"][i, 256:512].reshape(16, 16))
                for i, p in enumerate(paths)}, V3.TRANSFORMS["fliplr"])
    ep, frames = collect(z, meta)
    allrows = []
    for rule in ("paper", "chain"):
        for d in deltas:
            allrows += run_rule(frames, rule, d)
    keys = ["rule", "delta", "call", "occ_frac", "grasp_state", "n_candidates", "R_nodes", "R_target_frac",
            "sim_R_to_ref", "best_sim_to_ref", "best_target_frac", "best_is_R_component", "switched",
            "T_target_frac", "sim_T_to_g_star", "consistency", "withhold", "why"]
    with open(f"{out}/sec33_reassociation_v4.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(allrows)
    summ = {}
    for rule in ("paper", "chain"):
        for d in deltas:
            rs = [r for r in allrows if r["rule"] == rule and r["delta"] == d and "T_target_frac" in r]
            summ[f"{rule}_delta{d}"] = dict(requests=len(rs), switches=sum(r["switched"] for r in rs),
                                            min_T_target_frac=min(r["T_target_frac"] for r in rs),
                                            requests_T_on_target=sum(r["T_target_frac"] >= 0.5 for r in rs),
                                            withheld=sum(bool(r.get("withhold")) for r in rs))
    json.dump({"episode": list(ep), "summary": summ}, open(f"{out}/sec33_v4_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
    for r in allrows:
        print({k: r.get(k) for k in keys if k in r})


def figure(out, rule, delta, ep, title_note):
    rows = [r for r in csv.DictReader(open(f"{out}/sec33_reassociation_v4.csv"))
            if r["rule"] == rule and float(r["delta"]) == delta]
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else np.nan
    ks = [int(r["call"]) for r in rows]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ax.bar(ks, [f(r, "occ_frac") for r in rows], color="0.85", label="robot-occluded fraction", zorder=0)
    ref = "$g_\\star$" if rule == "paper" else "$g^{chain}_{t-1}$"
    ax.plot(ks, [f(r, "sim_R_to_ref") for r in rows], "o-", label=f"$R_t$ · {ref}")
    ax.plot(ks, [f(r, "best_sim_to_ref") for r in rows], "s--", label=f"best candidate $R^\\star_t$ · {ref}")
    ax.plot(ks, [f(r, "consistency") for r in rows], "^-", label="consistency $g_t(T_t)^\\top g^{chain}_{t-1}$")
    ax.axhline(GATE, color="0.5", ls=":", lw=0.8)
    ax.text(ks[0], GATE + 0.02, "consistency threshold 0.590", fontsize=6, color="0.4")
    for r in rows:
        if r["switched"] == "True":
            ax.axvline(int(r["call"]), color="red", ls="--", lw=0.8); ax2.axvline(int(r["call"]), color="red", ls="--", lw=0.8)
    ax.set_ylim(-0.05, 1.05); ax.set_ylabel("cosine / fraction"); ax.legend(fontsize=6, loc="lower left")
    ax.set_title(f"Sec. 3.3 identity through occlusion ({ep[0]}, {ep[1]}); {title_note}; red = reassociation", fontsize=7)
    ax2.plot(ks, [f(r, "R_target_frac") for r in rows], "o-", color="tab:gray", label="$R_t$ (per-request selection)")
    ax2.plot(ks, [f(r, "T_target_frac") for r in rows], "D-", color="tab:green", label="$T_t$ (after reassociation)")
    ax2.set_ylim(-0.05, 1.05); ax2.set_ylabel("target fraction\n(sim. GT)", fontsize=7); ax2.set_xlabel("request (pre-grasp)")
    for r in rows:
        ax2.text(int(r["call"]), -0.02, r["grasp_state"][:5], fontsize=5, ha="center", va="top", rotation=0)
    ax2.legend(fontsize=6, loc="lower left")
    fig.savefig(f"{out}/fig_sec33_reassociation_v4.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out}/fig_sec33_reassociation_v4.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "figure":
    # figure OUT RULE DELTA "note"
    s = json.load(open(f"{sys.argv[2]}/sec33_v4_summary.json"))
    figure(sys.argv[2], sys.argv[3], float(sys.argv[4]), s["episode"], sys.argv[5])
elif __name__ == "__main__":
    main()
