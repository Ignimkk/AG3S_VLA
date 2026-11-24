"""Score per-call target regions (``extract_pred.py`` output) against re-rendered GT (paper Sec. 4.4, Tab. grounding).

Definitions (fixed before any method was scored, 2026-11-16 23:xx):

* **Eval grid E** (per call): every valid depth pixel of both cameras (head, left_wrist) of the call frame, back-projected
  with the recorded depth / K / T_base_cam (``Baseline.paper_baselines.lift.backproject_pixels``, the lift every
  provider shares) into the base frame and binned on the method's own 5 mm trace grid of that call
  (``floor((p - origin) / 0.005)``; a call without a target region uses the origin-0 grid). GT robot pixels are left
  out of E (every arm shares the server's rendered-robot self filter; robot occlusion is a GT tag, not an error).
* **Soft label** ``t(v)`` = target pixels / pixels in voxel v (development-evaluation soft IoU, BASELINE_LOG l.83).
* **Prediction P (A, B; kind ``server``, primary)** = the method's point representation lifted back to the pixels: each
  observed pixel takes the label of its nearest point among (the call's scene cloud ``raw_cloud``) U (the call's
  ``target_points``, incl. geometry carried by the identity memory), within 12 mm; P = voxels holding a predicted pixel.
  (C: voxels holding a mask pixel.)
* **Secondary (kind ``server_esdf``)**: P = E-voxels inside the server's ``target_free_removed_ijk`` (what it takes out of the obstacle
  field for the target), i.e. the *observed surface* the method frees. Removed voxels off the current observed surface
  (TSDF band, earlier frames) are not scored; their share is reported (``off_surface_frac``).
* ``TP = sum_{P} t``, ``FP = sum_{P} (1 - t)``, ``FN = sum_{E \\ P} t``; IoU = TP / (TP+FP+FN), Prec = TP / (TP+FP)
  (``None`` when P is empty), Rec = TP / (TP+FN). Empty P => IoU 0, Rec 0, ID wrong (never dropped).
* Frames scored = calls with a visible target (``sum_E t >= 1`` voxel-equivalent).
* **ID** correct iff the instance holding the largest pixel mass inside P is the target. Empty P with geometry carried
  by the identity memory (``target_points``): the majority instance of the current non-robot pixels nearest to those
  points (<= 30 mm). Nothing at all = wrong.
* **Main table = pre-grasp frames** (target not held, GT ``target_held``): after the grasp the target is represented by
  the attachment model, not by grounding. Occlusion segments: all calls not held. All-frame values are secondary.
* Two-object (Long) tasks: either goal object of the instruction is the target; per call the one with the most pixels in
  P is scored (empty P: the most visible one). Same rule for every arm.
* Server grid: ``target_free_trace_origin`` is the *centre* of voxel 0, so pixel keys are ``floor((p - o) / vs + 0.5)``.
* **Sw.**: occlusion segment = maximal run of consecutive calls with robot occlusion of the target ``occ >= 0.3``
  (GT: 1 - target px with robot / target px with the robot hidden, both cameras). Identity per call = the ID instance
  (None for empty P). Over [call before the segment] + segment, a switch = the identity becomes a *different* non-None
  instance than the last non-None one. Sw. = mean switches per segment.
* Averages: frame -> episode -> task (suite, level, task id) -> mean over tasks; pooled frame means too.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from Baseline.paper_baselines import lift as L

CAMERAS = ("head", "left_wrist")
A_REC = pathlib.Path(__file__).resolve().parents[3] / "outputs/2026-11-16_grounding_offline/pred/A_recorded"
VS = 0.005
OCC_THR = 0.3


SITUATIONS = ("single", "similar_visible", "touching", "occluded")
OFF = 1 << 20


def pack(keys: np.ndarray) -> np.ndarray:
    k = keys.astype(np.int64) + OFF
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def load_geom(run: pathlib.Path, stem: str):
    g = np.load(run / "episodes" / f"{stem}_geom.npz", allow_pickle=True)
    rows = {int(t): i for i, t in enumerate(g["obs_index"])}
    return g, rows


def frame_pixels(g, r, segs, k, robot_ids):
    """non-robot valid pixels of both cameras: points (n,3), instance ids (n,), (cam, v, u) for masks."""
    P, I, C, V, U = [], [], [], [], []
    for ci, cam in enumerate(CAMERAS):
        d = g[f"depth_mm/{cam}"][r].astype(np.float64) / 1000.0
        pts, u, v = L.backproject_pixels(d, g[f"K/{cam}"][r], g[f"T_base_cam/{cam}"][r])
        inst = segs[cam][k][v, u].astype(np.int64)
        keep = ~np.isin(inst, robot_ids)
        P.append(pts[keep]); I.append(inst[keep]); C.append(np.full(keep.sum(), ci)); V.append(v[keep]); U.append(u[keep])
    return np.concatenate(P), np.concatenate(I), np.concatenate(C), np.concatenate(V), np.concatenate(U)


def metrics(pk, ids, target_id, pred_pix):
    """pk: packed voxel key per pixel; pred_pix: bool per pixel (pixel's voxel is predicted)."""
    uk, inv = np.unique(pk, return_inverse=True)
    inv = inv.reshape(-1)
    n_pix = np.bincount(inv, minlength=len(uk)).astype(np.float64)
    t = np.bincount(inv, weights=(ids == target_id).astype(np.float64), minlength=len(uk)) / n_pix
    inP = np.zeros(len(uk), bool)
    inP[inv[pred_pix]] = True
    gt_mass = float(t.sum())
    tp = float(t[inP].sum()); fp = float((1 - t[inP]).sum()); fn = gt_mass - tp
    n_p = int(inP.sum())
    out = {"gt_mass": gt_mass, "n_pred": n_p,
           "iou": tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None,
           "prec": tp / (tp + fp) if n_p else None,
           "rec": tp / (tp + fn) if (tp + fn) > 0 else None}
    if n_p:
        vals, cnt = np.unique(ids[inP[inv]], return_counts=True)
        out["dominant"] = int(vals[np.argmax(cnt)])
    else:
        out["dominant"] = None
    out["id_ok"] = out["dominant"] == target_id
    return out


def switches(identities):
    last, n = None, 0
    for x in identities:
        if x is None:
            continue
        if last is not None and x != last:
            n += 1
        last = x
    return n


def hier(rows, key):
    ep = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            ep[(r["task"], r["stem"])].append(float(r[key]))
    task = defaultdict(list)
    for (tk, _), v in ep.items():
        task[tk].append(np.mean(v))
    return float(np.mean([np.mean(v) for v in task.values()])) if task else None


NN_MAX_M = 0.012
ID_NN_M = 0.030
_CLOUD_IDX: dict = {}


def cloud_of(cell, stem, k):
    """``raw_cloud`` of call k as the recorded closed-loop server built it (A's record; the same frame for every arm)."""
    if cell not in _CLOUD_IDX:
        idx = json.loads((A_REC / cell / "index.json").read_text())
        run = pathlib.Path(idx["run"])
        cdir = sorted((run / "server_constraints").glob("run_*"))[0]
        _CLOUD_IDX[cell] = (cdir, {e["stem"]: int(e["first_chunk"].split("_")[1].split(".")[0]) for e in idx["episodes"]})
    cdir, first = _CLOUD_IDX[cell]
    with np.load(cdir / f"chunk_{first[stem] + k:05d}.npz", allow_pickle=True) as z:
        return z["raw_cloud"].astype(np.float64)


def score_arm(arm, kind, pred_root, gt_root, runs, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, segs_out = [], []
    for cell, run in runs.items():
        tags = defaultdict(dict)
        for l in (gt_root / "tags" / f"{cell}.jsonl").read_text().splitlines():
            if l.strip():
                d = json.loads(l); tags[d["stem"]][d["call"]] = d
        for gf in sorted((gt_root / "episodes").glob(f"{cell}__*.npz")):
            stem = gf.stem.split("__", 1)[1]
            gz = np.load(gf)
            inst = json.loads(str(gz["instances_json"]))
            if not json.loads(str(gz["checks_json"])).get("valid", False):
                continue
            target_id = [i["id"] for i in inst["instances"] if i["role"] == "target"][0]
            # two-object (Long) tasks: every goal object of the instruction is a valid target; per call the scored
            # target is the goal object with the most pixels inside P (empty P: the most visible one) -- same rule
            # for every arm (GT render names only the first goal object as ``target``)
            name2id = {i["name"]: i["id"] for i in inst["instances"]}
            goal_ids = sorted({name2id[n] for n in inst.get("goal_objects", []) if n in name2id} | {target_id})
            robot_ids = [i["id"] for i in inst["instances"] if i["role"] == "robot"]
            segs = {c: gz[f"seg_robot/{c}"] for c in CAMERAS}
            g, grow = load_geom(run, stem)
            pf = pred_root / cell / f"{stem}.npz"
            if not pf.exists():
                raise FileNotFoundError(pf)
            pz = np.load(pf, allow_pickle=True)
            cobs = gz["call_obs_index"]
            if not np.array_equal(cobs, pz["call_obs_index"]):
                raise RuntimeError(f"{stem}: call index mismatch")
            if kind == "mask":
                masks = {c: np.unpackbits(pz[f"packed_{c}"], axis=-1)[..., : int(pz[f"shape_{c}"][-1])].astype(bool)
                         for c in CAMERAS}
            task = f"{cell.split('-')[1]}|{stem.rsplit('_e', 1)[0]}"
            ep_rows = []
            for k, t in enumerate(cobs.tolist()):
                r = grow[int(t)]
                pts, ids, cam, v, u = frame_pixels(g, r, segs, k, robot_ids)
                if kind == "server":
                    # the method's point representation: every observed pixel takes the label of its nearest point
                    # among (scene cloud of this call) U (the call's target points); predicted when that point is a
                    # target point and lies within NN_MAX_M (the cloud is a ~7.8 mm downsample of these pixels)
                    tp = pz[f"target_points_{k}"].astype(np.float64) if f"target_points_{k}" in pz.files else np.zeros((0, 3))
                    pk = pack(np.floor(pts / VS).astype(np.int64))
                    if len(tp):
                        cloud = cloud_of(cell, stem, k)
                        # target points are cloud points themselves: drop their duplicates from the scene cloud, or the
                        # nearest-point tie goes to the unlabelled copy
                        dup, _ = cKDTree(tp).query(cloud)
                        cloud = cloud[dup > 1e-6]
                        lab = np.concatenate([np.zeros(len(cloud), bool), np.ones(len(tp), bool)])
                        d, j = cKDTree(np.concatenate([cloud, tp])).query(pts)
                        pred = lab[j] & (d <= NN_MAX_M)
                    else:
                        pred = np.zeros(len(pk), bool)
                elif kind == "server_esdf":
                    if f"removed_ijk_{k}" in pz.files:
                        o = pz[f"origin_{k}"]; rem = pack(pz[f"removed_ijk_{k}"].astype(np.int64))
                    else:
                        o = np.zeros(3); rem = np.zeros(0, np.int64)
                    pk = pack(np.floor((pts - o) / VS + 0.5).astype(np.int64))   # origin = centre of voxel 0
                    pred = np.isin(pk, rem)
                else:
                    pk = pack(np.floor(pts / VS).astype(np.int64))
                    pred = np.zeros(len(pk), bool)
                    for ci, c in enumerate(CAMERAS):
                        sel = cam == ci
                        pred[sel] = masks[c][k][v[sel], u[sel]]
                    # a voxel is predicted when any of its pixels is in a mask (lift of the mask to 5 mm voxels)
                    uk, inv = np.unique(pk, return_inverse=True)
                    hit = np.zeros(len(uk), bool); hit[inv.reshape(-1)[pred]] = True
                    pred = hit[inv.reshape(-1)]
                tid = target_id
                if len(goal_ids) > 1:
                    inp = [int(np.sum(pred & (ids == gi))) for gi in goal_ids]
                    vis = [int(np.sum(ids == gi)) for gi in goal_ids]
                    tid = goal_ids[int(np.argmax(inp))] if max(inp) > 0 else goal_ids[int(np.argmax(vis))]
                m = metrics(pk, ids, tid, pred)
                m["target_scored"] = tid
                # identity of a call with an empty surface but geometry carried by the memory (target_points): the
                # majority instance of the current non-robot pixels nearest to those points (<= ID_NN_M)
                if m["dominant"] is None and kind == "server" and len(tp):
                    d, j = cKDTree(pts).query(tp.astype(np.float64))
                    near = ids[j[d <= ID_NN_M]]
                    if len(near):
                        vals, cnt = np.unique(near, return_counts=True)
                        m["dominant"] = int(vals[np.argmax(cnt)]); m["id_from_memory"] = True
                        m["id_ok"] = m["dominant"] == tid
                tg = tags[stem].get(k, {})
                row = {"arm": arm, "cell": cell, "stem": stem, "task": task, "call": k, "obs_index": int(t),
                       **m, "scored": m["gt_mass"] >= 1.0, "held": bool(tg.get("target_held")),
                       **{s: bool(tg.get(s)) for s in SITUATIONS}, "occ": tg.get("occ_frac_combined")}
                ep_rows.append(row)
            # occlusion segments
            i = 0
            while i < len(ep_rows):
                if (ep_rows[i]["occ"] or 0) >= OCC_THR:
                    j = i
                    while j + 1 < len(ep_rows) and (ep_rows[j + 1]["occ"] or 0) >= OCC_THR:
                        j += 1
                    ident = ([ep_rows[i - 1]["dominant"]] if i > 0 else []) + [x["dominant"] for x in ep_rows[i:j + 1]]
                    segs_out.append({"arm": arm, "cell": cell, "stem": stem, "task": task, "start": i, "end": j,
                                     "n": j - i + 1, "switches": switches(ident)})
                    i = j + 1
                else:
                    i += 1
            rows.extend(ep_rows)
        print(f"{arm} {cell}: {sum(r['cell'] == cell for r in rows)} calls", flush=True)
    with open(out_dir / f"{arm}_frames.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / f"{arm}_segments.jsonl", "w") as f:
        for s in segs_out:
            f.write(json.dumps(s) + "\n")
    return rows, segs_out


def summarize(rows, segs, pregrasp=True):
    """pregrasp=True: frames where the target is not held (grounding; after the grasp the attachment represents it)
    and occlusion segments whose calls are all not held."""
    if pregrasp:
        held = {(r["cell"], r["stem"], r["call"]) for r in rows if r.get("held")}
        rows = [r for r in rows if not r.get("held")]
        segs = [s for s in segs if not any((s["cell"], s["stem"], c) in held for c in range(s["start"], s["end"] + 1))]
    sc = [r for r in rows if r["scored"]]
    for r in sc:
        r["iou0"] = 0.0 if r["iou"] is None else r["iou"]
        r["id01"] = 1.0 if r["id_ok"] else 0.0
    def block(sub):
        return {"n_frames": len(sub), "n_episodes": len({r["stem"] + r["cell"] for r in sub}),
                "n_tasks": len({r["task"] for r in sub}),
                "IoU": hier(sub, "iou0"), "Prec": hier(sub, "prec"), "Rec": hier(sub, "rec"), "ID": hier(sub, "id01"),
                "found": hier([dict(r, f=float(r["n_pred"] > 0)) for r in sub], "f")}
    out = {"all": block(sc)}
    out["all"]["n_segments"] = len(segs)
    out["all"]["Sw"] = float(np.mean([s["switches"] for s in segs])) if segs else None
    # Sw. averaged segment -> episode -> task
    out["all"]["Sw_hier"] = hier([{"task": s["task"], "stem": s["cell"] + s["stem"], "sw": s["switches"]} for s in segs], "sw")
    for s in SITUATIONS:
        out[s] = block([r for r in sc if r[s]])
    out["pooled"] = {k: (float(np.mean([r[k] for r in sc if r[k] is not None])) if sc else None)
                     for k in ("iou0", "prec", "rec", "id01")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--kind", choices=("server", "server_esdf", "mask"), required=True)
    ap.add_argument("--pred", type=pathlib.Path, required=True)
    ap.add_argument("--gt", type=pathlib.Path, required=True)
    ap.add_argument("--runs", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    import re
    runs = {}
    for r in a.runs:
        m = re.search(r"tab1sdm-ag3s-sl-([a-z]+-L[I]+)-", r.name)
        if m and (not a.cells or m.group(1) in a.cells):
            runs[m.group(1)] = r
    rows, segs = score_arm(a.arm, a.kind, a.pred, a.gt, runs, a.out)
    s = summarize(rows, segs)
    (a.out / f"{a.arm}_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s["all"], indent=1))


if __name__ == "__main__":
    main()
