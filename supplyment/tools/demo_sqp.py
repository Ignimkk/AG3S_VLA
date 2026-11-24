"""A.6 demo — the joint-space SQP of Sec. 3.5 with the paper's values on recorded SafeLIBERO Panda requests (CPU only).

Inputs per request (all recorded, read only):
  server_constraints/run_0000/chunk_<i>.npz : coarse / fine / target-free ESDF arrays, target points, reference_chunk (Q^ref, 10 x [q1..q7, g]),
                                               summary (target_permission rows, joint_track_scale = W_t diagonal)
  episodes/<stem>_calls.npz                  : joint_refined of the previous request (Q^prev for the continuity term), call_obs_index
  episodes/<stem>.npz                        : obs_robot0_joint_pos / gripper_qpos at that observation (q_now, finger opening)
Optimizer: AG3S.trajopt.refiner.TrajOptChunkRefiner -> AG3S.trajopt.sqp.TrajectoryOptimizer, unchanged code. The config starts from the
resolved Panda config (supp_handoff/items/A6/resolved_config_panda.json) and sets the values of A_method_details.md A.6.2.

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" .venv-ag3s/bin/python supplyment/tools/demo_sqp.py --out supplyment/report/demos/sqp
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import random
import sys
import time

import numpy as np

ROOT = "/mnt/dev/AG3S_VLA"
sys.path.insert(0, ROOT)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

BENCH = "/mnt/dev/AG3S_VLA-storage/results/benchmark"
RESOLVED = f"{ROOT}/supplyment/supp_handoff/items/A6/resolved_config_panda.json"
SEED = 20261120

# Paper values (A_method_details.md A.6.2 / Sec. 3.5).
PAPER = {
    "cost.w_track": 1.0, "cost.w_smooth": 0.05, "cost.w_continuity": 0.5, "cost.w_slack": 1e3,
    "cost.w_deflection_rate": 0.0,
    "reduction.linearization_backoff": 0.005,
    "horizon.lookahead": "off",                     # one SQP over all H waypoints
    "sqp.max_iterations": 3, "sqp.time_budget_ms": 50.0, "sqp.min_iterations": 1,   # deadline after each iteration
    "sqp.trust_radius": 0.15, "sqp.trust_radius_min": 0.01, "sqp.trust_radius_max": 0.6,
    "sqp.trust_expand": 2.0, "sqp.trust_shrink": 0.5, "sqp.accept_ratio": 0.1,
    "sqp.passthrough_when_clear": True, "sqp.passthrough_tolerance": 0.0,
    "sqp.minimal_intervention": None,
    "safety.violation_tolerance": 0.0,               # final check: no collision row may remain
}


def D(x):
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return {}
    return x if isinstance(x, (dict, list)) else {}


def nest(flat):
    out = {}
    for k, v in flat.items():
        a, b = k.split(".", 1)
        out.setdefault(a, {})[b] = v
    return out


def run_dirs():
    return sorted(glob.glob(f"{BENCH}/20261114T*_tab1sdm-ag3s-sl-*-C"))


def chunk_map(d):
    """chunk index -> (stem, call k)."""
    m, o = {}, 0
    for e in map(json.loads, open(d + "/episodes.jsonl")):
        stem = f"{e['suite']}_t{e['task_id']}_e{e['episode_idx']}"
        n = e["safe_client"]["calls"]
        for k in range(n):
            m[o + k] = (stem, k)
        o += n
    return m


def select(scan_path):
    """Fixed rule: not held, pre-grasp (searching / latched / closing), reference fails the clearance check on an obstacle-object row
    by 5-30 mm; one per worst-link class (palm, finger, arm link) plus a second palm case from another cell; candidates sorted by
    (cell, chunk) and shuffled with random.Random(SEED)."""
    rows = json.load(open(scan_path))
    cls = lambda l: "palm" if l == "panda_hand" else "finger" if l and "finger" in l else "arm" if l else None
    pool = {"palm": [], "finger": [], "arm": []}
    for x in rows:
        v = x.get("obst_viol") or 0.0
        if x["grasp"] in ("searching", "latched", "closing") and 0.005 <= v <= 0.030 and cls(x["obst_worst"]):
            pool[cls(x["obst_worst"])].append(x)
    pick = []
    for c in ("palm", "finger", "arm"):
        p = sorted(pool[c], key=lambda x: (x["cell"], x["idx"]))
        random.Random(SEED).shuffle(p)
        pick.append((c, p[0], len(p)))
        if c == "palm":
            other = [x for x in p if x["cell"] != p[0]["cell"]]
            pick.append(("palm", other[0], len(p)))
    return pick


def load_request(cell_file):
    d = cell_file.split("/server_constraints/")[0]
    z = np.load(cell_file, allow_pickle=True)
    ci = int(os.path.basename(cell_file)[6:11])
    stem, k = chunk_map(d)[ci]
    calls = np.load(f"{d}/episodes/{stem}_calls.npz")
    ep = np.load(f"{d}/episodes/{stem}.npz")
    obs = int(calls["call_obs_index"][k])
    state = np.concatenate([ep["obs_robot0_joint_pos"][obs], ep["obs_robot0_gripper_qpos"][obs]])
    prev = calls["joint_refined"][k - 1] if k > 0 else None
    return d, z, json.loads(str(z["summary_json"])), stem, k, obs, state, prev


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="/tmp/claude-0/-mnt-dev/c3d1fe98-ce16-42f5-84bd-f852e2239885/scratchpad/scan_sqp.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--override", default="", help="extra dotted key=value overrides (JSON values), comma separated")
    ap.add_argument("--tag", default="paper")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    from AG3S.adapters.panda import model as pm
    from AG3S.adapters.panda.action import panda_chunk_layout
    from AG3S.trajopt.config import TrajOptConfig
    from AG3S.trajopt.refiner import TrajOptChunkRefiner
    from AG3S.trajopt.experiments.fixed_input_ablation import build_field, make_scene

    flat = dict(json.load(open(RESOLVED))["to"])
    flat.update(PAPER)
    for kv in filter(None, a.override.split(",")):
        k, v = kv.split("=", 1)
        flat[k] = json.loads(v)
    cfg = TrajOptConfig.from_dict(nest(flat))
    robot = pm.build_panda_models("arms", palm_shell={"hands": "both", "overflow": 0.005, "face_cos": 0.5}).constraint
    layout = panda_chunk_layout(robot.joint_names)
    holder = {}
    refiner = TrajOptChunkRefiner(robot, layout, lambda _c: holder["v"], cfg)
    lin = refiner.optimizer.linearizer
    radii = np.asarray(robot.radii, np.float64) if not callable(robot.radii) else np.asarray(robot.radii(), np.float64)
    names = list(robot.sphere_link_names)
    hand = np.asarray([n == "panda_hand" for n in names])

    records = []
    for cls, x, npool in select(a.scan):
        d, z, s, stem, k, obs, state, prev = load_request(x["file"])
        q_now = pm.set_finger_parameters(robot, state)
        field = build_field(z, outside_distance=0.5)
        tp = D(s.get("target_permission"))
        mask = np.asarray(tp.get("target_field_exclude") or [False] * len(names), bool)
        tgt = np.asarray(z["target_points"], np.float64)
        margin = np.where(mask, float(cfg.collision.esdf_margin), 0.05) if tgt.size else None
        scene = make_scene(field, radii, cfg.collision.esdf_margin, target_points=tgt if tgt.size else None, margin=margin,
                           mask=mask if (mask.any() and tgt.size) else None)
        holder["v"] = (scene, np.asarray(q_now, np.float64), True)
        wt = D((s.get("to") or {}).get("metrics", {}).get("joint_track_scale")) or None
        ref = np.asarray(z["reference_chunk"], np.float64)
        ctx = {"t_step": k}
        if prev is not None:
            ctx.update(previous_physical_chunk=np.asarray(prev, np.float64), previous_executed_steps=5)
        if wt:
            ctx["joint_track_scale"] = np.asarray(wt, np.float64)
        refiner.reset()
        t0 = time.perf_counter()
        out = np.asarray(refiner.refine(ref, ctx), np.float64)
        wall = (time.perf_counter() - t0) * 1000.0
        res = refiner.last_result
        Qref = ref[:, :7].T
        Qout = out[:, :7].T
        c_ref = lin.esdf_clearance(Qref, q_now, scene)[..., 0]     # (H, S) h_ik, all waypoints
        c_out = lin.esdf_clearance(Qout, q_now, scene)[..., 0]
        cen_ref = lin.sphere_states(Qref, q_now)[0][:, :len(names)]
        cen_out = lin.sphere_states(Qout, q_now)[0][:, :len(names)]
        m = res.metrics
        rec = dict(cls=cls, pool=npool, cell=x["cell"], chunk=int(x["idx"]), stem=stem, call=k, obs=obs, grasp=x["grasp"],
                   recorded_obstacle_row_violation_mm=round(1000 * x["obst_viol"], 2), recorded_worst_link=x["obst_worst"],
                   status=str(res.status.name if hasattr(res.status, "name") else res.status),
                   sqp_iterations=m.get("sqp_iterations"), returned=m.get("returned"), time_budget_hit=m.get("time_budget_hit"),
                   continuity=dict(refiner.last_continuity), wall_ms=round(wall, 1),
                   ref_min_clearance_mm=round(1000 * float(c_ref.min()), 2), out_min_clearance_mm=round(1000 * float(c_out.min()), 2),
                   ref_rows_violating=int((c_ref < 0).sum()), out_rows_violating=int((c_out < 0).sum()),
                   final_check="EXECUTE" if float(c_out.min()) >= 0.0 else "HOLD",
                   max_joint_dev_deg=round(float(np.degrees(np.abs(Qout - Qref).max())), 3),
                   candidates=m.get("candidates"), initial_merit=m.get("initial_merit"),
                   passthrough=m.get("passthrough_clear"), limit_overshoot=m.get("limit_overshoot"), notes=list(res.notes) if hasattr(res, "notes") else None)
        np.savez_compressed(f"{a.out}/req_{a.tag}_{cls}_{x['cell']}_{x['idx']}.npz", Qref=Qref, Qout=Qout, c_ref=c_ref, c_out=c_out,
                            hand_ref=cen_ref[:, hand].mean(1), hand_out=cen_out[:, hand].mean(1), q_now=q_now,
                            target_points=tgt, obstacle_rows_min_ref=c_ref.min(1), obstacle_rows_min_out=c_out.min(1))
        records.append(rec)
        print(json.dumps({k2: rec[k2] for k2 in ("cls", "cell", "chunk", "status", "sqp_iterations", "returned",
                                                   "ref_min_clearance_mm", "out_min_clearance_mm", "final_check", "max_joint_dev_deg",
                                                   "wall_ms")}), flush=True)
    json.dump({"paper_values": PAPER, "override": a.override, "records": records}, open(f"{a.out}/results_{a.tag}.json", "w"),
              indent=1, default=str)


if __name__ == "__main__":
    main()
