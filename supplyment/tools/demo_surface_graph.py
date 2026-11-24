#!/usr/bin/env python3
"""Small demo of Sec. 3.2 (attention-guided 3D segmentation, Eq. 3-5) on recorded SafeLIBERO requests. CPU only.

For each selected request it runs the code's own surface-graph selection
(`AG3S.ag3s.runtime.attention_surface.select_target_surface`, which calls `ifg_graph.build_geometry`,
`ifg_round_ns.eligible` and `ifg_round_ns.g_and_top1`) on what the request carried:
  depth / K / T_base_cam of the head and wrist cameras (episode `_geom.npz`), the 16x16 attention map of each camera
  (server dump `chunk_*.npz`: `attention_head`, `attention_left_wrist`), and a robot pixel mask rendered from the
  robot model at the request's state (robot instance of the re-rendered segmentation).
Simulator ground truth (re-rendered instance segmentation, outputs/2026-11-16_grounding_offline/gt) is used only to
score the result (soft IoU / precision / recall on 5 mm voxels, `ifg_graph.evaluate`).

usage:  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=. .venv-ag3s/bin/python \
            supplyment/tools/demo_surface_graph.py OUT_DIR
"""
import csv, glob, json, os, random, sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from AG3S.ag3s.experiments.studies import ifg_graph as G
from AG3S.ag3s.experiments.studies import ifg_s1 as S1
from AG3S.ag3s.runtime.attention_surface import SurfaceView, pad_missing_views, select_target_surface, graph_config

BENCH = "/mnt/dev/AG3S_VLA-storage/results/benchmark"
GT = "/mnt/dev/AG3S_VLA/outputs/2026-11-16_grounding_offline/gt"
CLASSES = ["background", "support", "target", "destination", "other_object", "robot", "robot_gripper"]
SEED = 20261120


def run_dir(cell):
    suite, lvl = cell.split("-")
    ds = [d for d in sorted(glob.glob(f"{BENCH}/2*_tab1sdm-ag3s-sl-{suite}-{lvl}-{lvl}-*")) if not os.path.exists(d + "/INTERRUPTED.txt")]
    return ds[-1]


def call_offsets(d):
    off, o = {}, 0
    for e in map(json.loads, open(d + "/episodes.jsonl")):
        off[e["episode_idx"], e["task_id"]] = o
        o += e["safe_client"]["calls"]
    return off


def grasp_states(d, stem):
    return [((c.get("grasp") or {}).get("state")) for c in map(json.loads, open(f"{d}/episodes/{stem}_calls.jsonl"))]


def select_requests(tags):
    """Deterministic rule: per category, candidates sorted by (cell, stem, call), shuffled with SEED, first taken."""
    by_ep = {}
    for t in tags:
        by_ep.setdefault((t["cell"], t["stem"]), []).append(t)
    cats = {"touching": [], "occluded": [], "similar": [], "obstacle_near": []}
    for (cell, stem), ts in by_ep.items():
        held = [t["call"] for t in ts if t["target_held"]]
        first_held = min(held) if held else 10 ** 9
        for t in ts:
            if t["call"] >= first_held or not t.get("episode_valid") or not t.get("target_visible"):
                continue
            if min(t.get("target_visible_px_head", 0), t.get("target_visible_px_left_wrist", 0)) < 50 and not t["occluded"]:
                continue
            nb = t.get("vis_touch_neighbour") or ""
            if t["touching"] and "obstacle" not in nb and t["task_id"] == 1 and cell.startswith("spatial"):
                cats["touching"].append(t)          # bowl resting on the ramekin, touching it
            if t["occluded"] and t.get("occ_frac_combined", 0) >= 0.3:
                cats["occluded"].append(t)          # robot hides >= 30 % of the target
            if t.get("similar_visible") and not t["occluded"] and any(
                    x.get("same_category") and x.get("px_head", 0) >= 200 for x in t["distractors"]):
                cats["similar"].append(t)           # an instance of the same category is visible
            if "obstacle" in nb and (t.get("vis_touch_mm") or 1e9) <= 15.0:
                cats["obstacle_near"].append(t)     # a SafeLIBERO obstacle within 15 mm of the target surface
    pick = {}
    for k, c in cats.items():
        c = sorted(c, key=lambda t: (t["cell"], t["stem"], t["call"]))
        random.Random(SEED).shuffle(c)
        pick[k] = (c[0], len(c)) if c else (None, 0)
    return pick


def class_map_from_seg(seg, inst):
    role = {i["id"]: i for i in inst["instances"]}
    lut = np.zeros(256, np.int64)
    for iid, i in role.items():
        r = i.get("role")
        c = {"target": "target", "destination": "destination", "object": "other_object", "fixture": "other_object",
             "robot": "robot", "support": "support"}.get(r, "background")
        lut[iid] = CLASSES.index(c)
    return lut[seg]


def run_one(t, out):
    d = run_dir(t["cell"]); off = call_offsets(d)
    stem, k = t["stem"], t["call"]
    ci = off[t["episode_idx"], t["task_id"]] + k
    z = np.load(f"{d}/server_constraints/run_0000/chunk_{ci:05d}.npz", allow_pickle=True)
    assert int(z["t_step"]) == k
    g = np.load(f"{d}/episodes/{stem}_geom.npz")
    ep = np.load(f"{d}/episodes/{stem}.npz")
    obs = int(np.load(f"{d}/episodes/{stem}_calls.npz")["call_obs_index"][k])
    row = int(np.flatnonzero(g["obs_index"] == obs)[0])
    gt = np.load(f"{GT}/episodes/{t['cell']}__{stem}.npz", allow_pickle=True)
    assert int(gt["call_obs_index"][k]) == obs
    inst = json.loads(str(gt["instances_json"]))
    cams = [("head", "attention_head", "obs_agentview_image"), ("left_wrist", "attention_left_wrist", "obs_robot0_eye_in_hand_image")]
    views, cmaps, rgbs = [], [], []
    for cam, akey, okey in cams:
        seg = gt[f"seg_robot/{cam}"][k]
        views.append(SurfaceView(name=cam, depth_m=g[f"depth_mm/{cam}"][row].astype(np.float64) / 1000.0,
                                 K=g[f"K/{cam}"][row], T_base_cam=g[f"T_base_cam/{cam}"][row],
                                 robot_mask=(seg == 1), attention=np.asarray(z[akey], np.float32)))
        cmaps.append(class_map_from_seg(seg, inst))
        rgbs.append(ep[okey][obs][::-1])            # recorded RGB is OpenGL row order
    views, padded = pad_missing_views(views)
    cmaps = cmaps + [np.zeros(v.depth_m.shape, np.int64) for v in views[len(cmaps):]]
    cfg = graph_config()
    res = select_target_surface(views, cfg=cfg, class_map=cmaps, classes=CLASSES, keep_debug=True, device="cpu")
    rec = dict(res.record)
    geo = res.geometry
    row_out = dict(category=t["_cat"], n_candidates=t["_n"], cell=t["cell"], stem=stem, call=k, obs_index=obs,
                   instruction=next((e["task_description"] for e in map(json.loads, open(d + "/episodes.jsonl"))
                                     if e["episode_idx"] == t["episode_idx"] and e["task_id"] == t["task_id"]), ""),
                   target=t["target"], grasp_state=grasp_states(d, stem)[k], occ_frac=t.get("occ_frac_combined"),
                   touch_neighbour=t.get("vis_touch_neighbour"), touch_mm=t.get("vis_touch_mm"),
                   n_nodes=rec.get("n_nodes"), n_support_nodes=rec.get("n_support_nodes"), n_roi=rec.get("n_roi"),
                   n_selected=rec.get("n_selected_nodes"), applied=rec.get("applied"), why=rec.get("why"),
                   ms_build=rec["ms"].get("build"), ms_solve=rec["ms"].get("solve"))
    if res.solve is None:
        return row_out, None
    sub, six, m, mt, info = res.solve
    sub_ids = np.searchsorted(geo.node_eval, sub.node_eval)
    m_full = np.full(len(geo.pos), -1.0); m_full[sub_ids] = m
    sel = np.zeros(len(geo.pos), bool); sel[res.selected_nodes] = True
    ev_r = G.evaluate(geo, np.where(sel, 1.0, -1.0), 0.5, cfg)
    ev_m = G.evaluate(geo, m_full, 0.5, cfg)
    # seed mass on the target (simulator GT, scoring only)
    smap = np.concatenate([np.asarray(v.attention, np.float64).reshape(-1) for v in views])
    lam_plus = G.seed_unary(geo, six, smap[six] / smap[six].sum())
    tgt_node = geo.eval_target[geo.node_eval] >= 0.5
    row_out.update(seed_patches=";".join(map(str, six.tolist())),
                   seed_mass_on_target=round(float(lam_plus[tgt_node].sum() / max(lam_plus.sum(), 1e-12)), 3),
                   iou_R=ev_r["iou"], precision_R=ev_r["precision"], recall_R=ev_r["recall"],
                   neighbor_fp_R=ev_r["neighbor_fp"], support_fp_R=ev_r["support_fp"],
                   iou_m05=ev_m["iou"], precision_m05=ev_m["precision"], recall_m05=ev_m["recall"],
                   target_voxels=ev_r["target_voxels"], pred_voxels_R=ev_r["pred_voxels"])
    for kk in ("iou_R", "precision_R", "recall_R", "iou_m05", "precision_m05", "recall_m05", "neighbor_fp_R", "support_fp_R"):
        if row_out[kk] is not None:
            row_out[kk] = round(float(row_out[kk]), 3)
    # ---- per-pixel images
    pix = res.pixel_nodes
    if pix is None:   # no region at m* >= 0.5 (record `why`)
        return row_out, None
    imgs = []
    for ci_, (cam, _, _) in enumerate(cams):
        u, v, node = pix[ci_]
        H, W = views[ci_].depth_m.shape
        lam_img = np.full((H, W), np.nan); m_img = np.full((H, W), np.nan); r_img = np.zeros((H, W), bool)
        ok = node >= 0
        lam_img[v[ok], u[ok]] = lam_plus[node[ok]]
        mm = m_full[node[ok]]
        m_img[v[ok], u[ok]] = np.where(mm >= 0, mm, np.nan)
        r_img[v[ok], u[ok]] = sel[node[ok]]
        gt_t = (gt[f"seg_robot/{cam}"][k] == t["target_id"])
        A = np.asarray(views[ci_].attention, float)
        imgs.append(dict(cam=cam, rgb=rgbs[ci_], att=A, lam=lam_img, m=m_img, R=r_img, gt=gt_t,
                         seeds=[s - 256 * ci_ for s in six.tolist() if 256 * ci_ <= s < 256 * (ci_ + 1)]))
    return row_out, imgs


def figure(row, imgs, path):
    fig, ax = plt.subplots(2, 4, figsize=(10.0, 5.3))
    for r, im in enumerate(imgs):
        H, W = im["gt"].shape
        a = ax[r, 0]; a.imshow(im["rgb"]); a.set_ylabel({"head": "third-person", "left_wrist": "wrist"}[im["cam"]], fontsize=9)
        a = ax[r, 1]; a.imshow(im["rgb"], alpha=0.55)
        a.imshow(np.kron(im["att"] / max(im["att"].max(), 1e-12), np.ones((H // 16, W // 16))), cmap="magma", alpha=0.5)
        for s in im["seeds"]:
            rr, cc = divmod(s, 16)
            a.add_patch(plt.Rectangle((cc * W / 16, rr * H / 16), W / 16, H / 16, fill=False, ec="cyan", lw=1.2))
        a = ax[r, 2]; a.imshow(im["rgb"], alpha=0.35); h = a.imshow(im["m"], cmap="viridis", vmin=0, vmax=1, alpha=0.9)
        a = ax[r, 3]; a.imshow(im["rgb"])
        ov = np.zeros((H, W, 4)); ov[im["R"]] = (1.0, 0.45, 0.0, 0.6); a.imshow(ov)
        a.contour(im["gt"].astype(float), levels=[0.5], colors="white", linewidths=0.8)
    for c, title in enumerate(["RGB", "attention $a_p$, seeds $\\mathcal{P}$ (cyan)", "membership $m^*$ (ROI)",
                               "region $R_t$ (orange), GT target (white)"]):
        ax[0, c].set_title(title, fontsize=9)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(h, ax=ax[:, 2], fraction=0.04, pad=0.02)
    fig.suptitle(f"{row['category']}: {row['instruction']}  ({row['cell']}, init {row['stem'].split('_e')[-1]}, request {row['call']}, "
                 f"{row['grasp_state']})\nIoU {row['iou_R']}  precision {row['precision_R']}  recall {row['recall_R']}",
                 fontsize=9)
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight"); fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    tags = [json.loads(l) for l in open(f"{GT}/tags.jsonl")]
    pick = select_requests(tags)
    rows = []
    for cat, (t, n) in pick.items():
        if t is None:
            print("no candidate", cat); continue
        t = dict(t, _cat=cat, _n=n)
        row, imgs = run_one(t, out)
        rows.append(row)
        print(json.dumps(row, default=str))
        if imgs:
            figure(row, imgs, f"{out}/fig_sec32_{cat}")
    keys = sorted({k for r in rows for k in r})
    first = ["category", "cell", "stem", "call", "instruction", "grasp_state", "iou_R", "precision_R", "recall_R"]
    keys = first + [k for k in keys if k not in first]
    with open(f"{out}/sec32_surface_graph.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__" and "--random" not in sys.argv:
    main()


def random_sample(out, n=40, seed=1):
    """Unselected sample: pre-grasp requests with the target visible and not occluded, sorted then shuffled (seed 1)."""
    tags = [json.loads(l) for l in open(f"{GT}/tags.jsonl")]
    by = {}
    for t in tags:
        by.setdefault((t["cell"], t["stem"]), []).append(t)
    pool = []
    for ts in by.values():
        held = [t["call"] for t in ts if t["target_held"]]
        fh = min(held) if held else 10 ** 9
        pool += [t for t in ts if t["call"] < fh and t["target_visible"] and not t["occluded"]]
    pool.sort(key=lambda t: (t["cell"], t["stem"], t["call"]))
    random.Random(seed).shuffle(pool)
    rows = [run_one(dict(t, _cat="random", _n=len(pool)), out)[0] for t in pool[:n]]
    keys = ["category", "cell", "stem", "call", "grasp_state", "seed_mass_on_target", "n_selected", "why",
            "iou_R", "precision_R", "recall_R", "iou_m05", "target_voxels", "pred_voxels_R", "ms_build", "ms_solve"]
    with open(f"{out}/sec32_surface_graph_random{n}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--random":
    rows = random_sample(sys.argv[1])
    iou = np.array([r.get("iou_R") or 0.0 for r in rows])
    print("n", len(rows), "median IoU", float(np.median(iou)), "mean", float(iou.mean()), ">=0.5:", int((iou >= 0.5).sum()))
