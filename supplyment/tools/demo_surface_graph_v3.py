#!/usr/bin/env python3
"""v3 of the Sec. 3.2 step illustration and the Sec. 3.3 reassociation demo. CPU only.

Same pipeline as v2 (demo_surface_graph.py `run_one` -> the code's `select_target_surface`, GraphConfig.lam = 0.01,
paper_revision #1); the only change is the attention map: instead of the map stored in the server dump, each request
reads the `last:L12H3` action-query attention (the unit the head-selection criterion picks, A.2.1) computed offline on
GPU by demo_v3_extract_gpu.py from the same recorded request.

Sec. 3.3: on the pre-grasp requests of the occlusion episode, the code's `ConfidenceGate.step` (centered prefix-L8
descriptors, Eq. 6; switch when another candidate is >= delta = 0.1 more similar to the memory) is run in time order on
the v3 region and the prefix residual from the same GPU pass. Ground truth is used only for scoring.

  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=. .venv-ag3s/bin/python supplyment/tools/demo_surface_graph_v3.py \
      OUT_DIR V3_NPZ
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

PARAMS = {"lam": 0.01}
TRANSFORMS = {"id": lambda m: m, "rot180": lambda m: m[::-1, ::-1], "flipud": lambda m: m[::-1], "fliplr": lambda m: m[:, ::-1]}
_np_load = np.load


class _Chunk(dict):
    pass


def install(att_by_key, transform):
    """Route D.run_one's chunk attention to the v3 maps (by run file name of the chunk = request); nothing else changes."""
    class NP:
        def __getattr__(self, n):
            return getattr(np, n)

        @staticmethod
        def load(path, *a, **k):
            z = _np_load(path, *a, **k)
            p = str(path)
            if "/server_constraints/" in p and p in att_by_key:
                c = _Chunk({kk: z[kk] for kk in z.files})
                h, w = att_by_key[p]
                c["attention_head"], c["attention_left_wrist"] = transform(h), transform(w)
                return c
            return z
    D.np = NP()


def chunk_path(cell, stem, call):
    d = D.run_dir(cell)
    off = D.call_offsets(d)
    ep = next(e for e in map(json.loads, open(f"{d}/episodes.jsonl"))
              if f"{e['suite']}_t{e['task_id']}_e{e['episode_idx']}" == stem)
    ci = off[ep["episode_idx"], ep["task_id"]] + call
    return f"{d}/server_constraints/run_0000/chunk_{ci:05d}.npz"


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def main():
    out, npz = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    z = np.load(npz, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    rows = meta["rows"]
    A12, A8 = z["att_L12H3"], z["att_L8H2"]
    paths = [chunk_path(r["cell"], r["stem"], r["call"]) for r in rows]
    # ---- orientation / fidelity check: offline L8H2 vs the map stored for that request
    sc = {n: [] for n in TRANSFORMS}
    for i, p in enumerate(paths[:40]):
        rec = _np_load(p, allow_pickle=True)
        for n, f in TRANSFORMS.items():
            sc[n].append(np.mean([corr(f(A8[i, :256].reshape(16, 16)), np.asarray(rec["attention_head"], float)),
                                  corr(f(A8[i, 256:512].reshape(16, 16)), np.asarray(rec["attention_left_wrist"], float))]))
    best = max(sc, key=lambda n: np.median(sc[n]))
    check = {n: round(float(np.median(v)), 3) for n, v in sc.items()}
    print("L8H2 offline vs recorded, median corr by transform:", check, "->", best)
    att = {p: (A12[i, :256].reshape(16, 16), A12[i, 256:512].reshape(16, 16)) for i, p in enumerate(paths)}
    install(att, TRANSFORMS[best])
    V.use(PARAMS)
    tag = json.dumps({**PARAMS, "attention": "last:L12H3"}, sort_keys=True)
    P = V.pool()
    rnd = V.run_set(P[:40], "random"); V.write(f"{out}/sec32_surface_graph_random40_v3.csv", rnd, {"params": tag})
    tun = V.run_set(P[40:60], "tuning"); V.write(f"{out}/sec32_surface_graph_tuning20_v3.csv", tun, {"params": tag})
    summ = {"random40": V.summary(rnd), "tuning20": V.summary(tun),
            "random40_seed_on_target_ge_0.3": sum(1 for r in rnd if (r.get("seed_mass_on_target") or 0) >= 0.3),
            "random40_seed_mass_on_target_median": float(np.median([r.get("seed_mass_on_target") or 0 for r in rnd])),
            "l8h2_check_median_corr": check, "transform": best}
    tags = [json.loads(l) for l in open(f"{D.GT}/tags.jsonl")]
    pick = D.select_requests(tags)
    nrows = []
    for cat, (t, n) in pick.items():
        if t is None:
            continue
        r, imgs = D.run_one(dict(t, _cat=cat, _n=n), out)
        nrows.append(r)
        if imgs:
            D.figure(r, imgs, f"{out}/fig_sec32_{cat}_v3")
    V.write(f"{out}/sec32_surface_graph_v3.csv", nrows, {"params": tag})
    summ["named"] = {r["category"]: {k: r.get(k) for k in ("iou_R", "precision_R", "recall_R", "seed_mass_on_target")} for r in nrows}
    # ---- Sec. 3.3 on the occlusion episode
    summ["sec33"] = sec33(out, z, meta, pick)
    json.dump(summ, open(f"{out}/v3_summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


def sec33(out, z, meta, pick):
    from AG3S.ag3s.runtime import confidence_gate as CG
    from AG3S.ag3s.experiments.studies import ifg_memory as M

    cell, stem, n = meta["occ_episode"]
    t0 = pick["occluded"][0]
    tags = {x["call"]: x for x in map(json.loads, open(f"{D.GT}/tags.jsonl")) if x["cell"] == cell and x["stem"] == stem}
    resid = {int(k): CG.dump_rounding(r.astype(np.float32)) for k, r in zip(z["resid_call"], z["resid_l8"])}
    cap = {}
    orig = D.select_target_surface

    def spy(*a, **k):
        res = orig(*a, **k); cap["res"] = res; return res
    D.select_target_surface = spy
    gate = CG.ConfidenceGate()
    g_star, out_rows = None, []
    try:
        for k in range(n):
            t = dict(tags[k], _cat="occ_seq", _n=0, episode_idx=t0["episode_idx"], task_id=t0["task_id"])
            cap.clear()
            try:
                r, _ = D.run_one(t, None)
            except Exception as e:
                out_rows.append(dict(call=k, why=f"error:{type(e).__name__}")); continue
            res = cap.get("res"); geo = None if res is None else res.geometry
            chosen = None
            if geo is not None and len(res.selected_nodes):
                chosen = np.zeros(len(geo.pos), bool); chosen[res.selected_nodes] = True
            pre = None
            if gate.memory is not None and chosen is not None and k in resid:
                U0 = CG.unit_patch_features(resid[k]); comp0, rw0 = CG.candidate_regions(geo)
                cc = {rr: float(M.unit_rows(w, U0) @ gate.memory) for rr, w in rw0.items()}
                if cc:
                    b0 = max(cc, key=cc.get); t0m = geo.eval_target[geo.node_eval] >= 0.5
                    pre = round(float(t0m[comp0 == b0].mean()), 3)
            rec = gate.step(geo, chosen, resid.get(k))
            row = dict(call=k, occ_frac=round(float(tags[k].get("occ_frac_combined") or 0), 3),
                       grasp_state=r.get("grasp_state"), iou_R=r.get("iou_R"), n_selected=r.get("n_selected"),
                       gate_score=rec.get("gate_score"), best_candidate_cos=rec.get("best_candidate_cos"),
                       switched=rec.get("switched"), gate_alert=rec.get("gate_alert"), why=rec.get("gate_why"),
                       n_candidates=rec.get("n_candidates"), chain_best_region_target_frac=pre)
            if chosen is not None and k in resid:
                U = CG.unit_patch_features(resid[k])
                f = M.unit_rows(np.asarray(geo.patch_px.tocsr()[chosen].sum(0)).ravel(), U)
                tgt = geo.eval_target[geo.node_eval] >= 0.5
                row["chosen_target_frac"] = round(float(tgt[chosen].mean()), 3)
                if g_star is None:
                    g_star = f
                row["sim_to_g_star"] = round(float(f @ g_star), 3)
                comp, reg_w = CG.candidate_regions(geo)
                cs = {rr: float(M.unit_rows(w, U) @ g_star) for rr, w in reg_w.items()}
                if cs:
                    rb = max(cs, key=cs.get)
                    row["best_region_sim_to_g_star"] = round(cs[rb], 3)
                    row["best_region_target_frac"] = round(float(tgt[comp == rb].mean()), 3)
            out_rows.append(row)
    finally:
        D.select_target_surface = orig
    keys = sorted({k for r in out_rows for k in r}, key=lambda s: (s != "call", s))
    with open(f"{out}/sec33_reassociation_v3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out_rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ks = [r["call"] for r in out_rows]
    for key, lab, mk in (("sim_to_g_star", "chosen region · $g_\\star$", "o"),
                         ("best_region_sim_to_g_star", "best candidate · $g_\\star$", "s"),
                         ("gate_score", "chosen · $g^{chain}_{t-1}$ (code)", "^")):
        ax.plot(ks, [r.get(key, np.nan) if r.get(key) is not None else np.nan for r in out_rows], marker=mk, label=lab)
    ax.bar(ks, [r.get("occ_frac", 0) for r in out_rows], color="0.85", label="robot-occluded fraction", zorder=0)
    for r in out_rows:
        if r.get("switched"):
            ax.axvline(r["call"], color="red", ls="--", lw=0.8)
    ax.set_xlabel("request (pre-grasp)"); ax.set_ylabel("cosine / fraction"); ax.set_ylim(-0.1, 1.05)
    ax.set_title(f"Sec. 3.3 identity through occlusion ({cell}, {stem}); red dashed = switch (δ = 0.1)", fontsize=8)
    ax.legend(fontsize=7, loc="lower left")
    fig.savefig(f"{out}/fig_sec33_reassociation_v3.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out}/fig_sec33_reassociation_v3.pdf", bbox_inches="tight"); plt.close(fig)
    return {"episode": [cell, stem], "requests": n, "switches": sum(1 for r in out_rows if r.get("switched")),
            "rows": out_rows}


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "sec33":
    z = np.load(sys.argv[2], allow_pickle=True); meta = json.loads(str(z["meta"]))
    V.use(PARAMS)
    rows = meta["rows"]; paths = [chunk_path(r["cell"], r["stem"], r["call"]) for r in rows]
    install({p: (z["att_L12H3"][i, :256].reshape(16, 16), z["att_L12H3"][i, 256:512].reshape(16, 16))
             for i, p in enumerate(paths)}, TRANSFORMS["fliplr"])
    tags = [json.loads(l) for l in open(f"{D.GT}/tags.jsonl")]
    q = sec33(sys.argv[1], z, meta, D.select_requests(tags))
    summ = json.load(open(f"{sys.argv[1]}/v3_summary.json")); summ["sec33"] = q
    json.dump(summ, open(f"{sys.argv[1]}/v3_summary.json", "w"), indent=1, default=str)
    for r in q["rows"]:
        print({k: r.get(k) for k in ("call", "occ_frac", "grasp_state", "switched", "chain_best_region_target_frac", "chosen_target_frac", "gate_score", "best_candidate_cos")})
elif __name__ == "__main__":
    main()
