"""Offline target-grounding GT for the Tab. 1 AG3S SafeLIBERO runs (paper Sec. 4.4). **Python 3.8, .venv-libero.**

Per policy call (frame = ``chunk_t[k]`` = ``call_obs_index[k]``) of every episode of a source run, this

1. rebuilds the episode's SafeLIBERO env with the rollout's env history (one env per task block, the client's
   ``make_task_env`` + ``start_episode`` for every preceding episode of the block, ``env_history.plan`` order; the suite
   is built with the run's ``safety_level`` as ``libero_safe_client.main`` does);
2. restores ``sim_state_image`` (the image instant of the recorded RGB / depth) and re-renders, for ``agentview``
   (wire ``head``) and ``robot0_eye_in_hand`` (wire ``left_wrist``) at the recorded 256 x 256:
   RGB + depth (checked against the record: RGB bit-identical, depth uint16 mm equal), the geom segmentation with the
   robot visible and the same with every robot geom moved to a hidden geom group (``seg_norobot``);
3. maps geoms to **instances** (id table below) with roles (target / destination / object / robot / support / fixture /
   background) and computes per-call situation quantities (occlusion by the robot, visible-surface and MuJoCo
   distances target <-> others, same-category distractors, visibility).

Nothing in the source run is written. Output (exclusive files) under ``--out``::

    episodes/<cell>__<stem>.npz   seg_robot/{head,left_wrist}, seg_norobot/{...} (C,256,256) uint8 instance ids,
                                  px_robot/{cam}, px_norobot/{cam} (C, n_inst) int32 pixel counts, call_obs_index,
                                  instances_json, checks_json, provenance_json
    tags/<cell>.jsonl             one line per call (raw quantities + boolean tags)
    reports/<cell>.json           per-episode validation

Image convention: OpenCV rows (``raw[::-1]``; row 0 = top), the same grid as the recorded ``depth_mm`` -- NOT the
policy image (that one is additionally column-flipped and resized to 224).

usage::

    LP_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv-libero/bin/python experiments/segmentation/grounding_eval/render_gt.py \\
        --run RUN [--run RUN ...] --out OUT [--stems a,b] [--limit-episodes N]
"""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "benchmark/runners")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if __name__ == "__main__":
    from benchmark.adapters.libero_panda import client_env

    client_env.reexec_with_client_environment()

import numpy as np

CAMS = (("head", "agentview", "obs_agentview_image"),
        ("left_wrist", "robot0_eye_in_hand", "obs_robot0_eye_in_hand_image"))
RES = 256
MJOBJ_GEOM = 5
HIDDEN_GROUP = 5            # MjvOption default geomgroup = [1, 1, 1, 0, 0, 0]: group 5 is not drawn
OCCLUDED_THRESHOLD = 0.30
TOUCH_THRESHOLD_MM = 5.0
NEIGHBOUR_SEARCH_M = 0.03   # visible-surface neighbour search radius around the target's 3D bbox
ROBOT_BODY_PREFIXES = ("robot0_", "gripper0_", "mount0_")
ROBOT_BODY_NAMES = ("eef_marker",)
FINGER_BODIES = {"left": ("gripper0_leftfinger", "gripper0_finger_joint1_tip"),
                 "right": ("gripper0_rightfinger", "gripper0_finger_joint2_tip")}
SUPPORT_FIXTURES = ("main_table", "kitchen_table", "living_room_table", "study_table", "floor")
SCHEMA = 1


def sha256(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def is_robot_body(name):
    name = str(name or "")
    return name.startswith(ROBOT_BODY_PREFIXES) or name in ROBOT_BODY_NAMES


def base_category(cat):
    """Loose category: BDDL type without the SafeLIBERO obstacle suffixes (``milk_small_obstacle`` -> ``milk``)."""
    for suf in ("_small_obstacle", "_obstacle"):
        if cat.endswith(suf):
            return cat[: -len(suf)]
    return cat


# --- instance table -----------------------------------------------------------------------------------------------
def build_instances(model, problem, target, destination_raw):
    """``(geom_to_inst (ngeom,) int, instances [dict])``. Instance id 0 = no geom (background), 1 = robot."""
    from benchmark.adapters.libero_panda import task_target as tt

    nb, ng = int(model.nbody), int(model.ngeom)
    bnames = [model.body_id2name(i) or "" for i in range(nb)]
    gnames = [model.geom_id2name(i) or "" for i in range(ng)]
    root = np.asarray(model.body_rootid, np.int64)
    gb = np.asarray(model.geom_bodyid, np.int64)
    cat_of = {}
    for cat, names in problem["objects"].items():
        for n in names:
            cat_of[n] = cat
    fcat_of = {}
    for cat, names in problem["fixtures"].items():
        for n in names:
            fcat_of[n] = cat
    objects, fixtures = list(problem["object_names"]), list(problem["fixture_names"])
    # destination: an object / fixture, or a region of one (``basket_1_contain_region`` -> ``basket_1``)
    destination = None
    if destination_raw:
        cands = [n for n in objects + fixtures if destination_raw == n or destination_raw.startswith(n + "_")]
        destination = max(cands, key=len) if cands else None
    goal_objects = [p[1] for p in problem["goal"] if len(p) >= 2 and p[1] in objects]

    instances = [{"id": 0, "name": "__none__", "role": "background", "kind": "no_geom", "bodies": [], "geoms": []},
                 {"id": 1, "name": "robot", "role": "robot", "kind": "robot", "bodies": [], "geoms": []}]
    body_inst = np.full(nb, -1, np.int64)
    for i, n in enumerate(bnames):
        if is_robot_body(n) or is_robot_body(bnames[int(root[i])]):
            body_inst[i] = 1

    def add(entry, body_ids):
        entry["id"] = len(instances)
        if entry["id"] > 255:
            raise ValueError("more than 255 instances: uint8 ids would overflow")
        instances.append(entry)
        for b in body_ids:
            if body_inst[b] < 0:
                body_inst[b] = entry["id"]
        return entry["id"]

    unresolved = []
    for name in fixtures:
        try:
            ids = tt.instance_body_ids(name, bnames)
        except ValueError:
            ids = []
        ids = [b for b in ids if body_inst[b] < 0 and b != 0]
        if not ids:
            unresolved.append(name)
            continue
        role = "support" if name in SUPPORT_FIXTURES else "fixture"
        if name == destination:
            role = "destination"
        add({"name": name, "role": role, "kind": "bddl_fixture", "category": fcat_of.get(name)}, ids)
    for name in objects:
        ids = [b for b in tt.instance_body_ids(name, bnames) if body_inst[b] < 0] if any(
            x.startswith(name + "_") for x in bnames) else []
        if not ids:
            unresolved.append(name)
            continue
        role = "target" if name == target else ("destination" if name == destination else "object")
        add({"name": name, "role": role, "kind": "bddl_object", "category": cat_of.get(name),
             "is_obstacle": "obstacle" in cat_of.get(name, ""), "goal_object": name in goal_objects}, ids)
    # remaining non-world bodies, by root body
    for b in range(1, nb):
        if body_inst[b] >= 0:
            continue
        r = int(root[b])
        if body_inst[r] >= 0:
            body_inst[b] = body_inst[r]
            continue
        members = [x for x in range(1, nb) if int(root[x]) == r and body_inst[x] < 0]
        if not np.isin(gb, members).any():
            continue   # geom-less leftover (e.g. the root body ``living_room_table`` whose ``_col`` child is the fixture)
        role = "background" if bnames[r] == "floor" else "fixture"   # arena floor of the table scenes
        add({"name": bnames[r], "role": role, "kind": "other_root_body"}, members)
    # world-body geoms (floor plane, walls)
    geom_inst = np.zeros(ng, np.int64)
    world_groups = {}
    for g in range(ng):
        b = int(gb[g])
        if b != 0:
            geom_inst[g] = body_inst[b]
            continue
        key = "floor" if gnames[g].startswith("floor") else ("walls" if gnames[g].startswith("wall") else "world_other")
        if key == "floor" and "floor" in [i["name"] for i in instances]:
            geom_inst[g] = [i["id"] for i in instances if i["name"] == "floor"][0]
            continue
        if key not in world_groups:
            world_groups[key] = add({"name": key, "role": "support" if key == "floor" else "background",
                                     "kind": "world_geoms"}, [])
        geom_inst[g] = world_groups[key]
    if (geom_inst < 0).any():
        raise ValueError("unassigned geoms {}".format(np.flatnonzero(geom_inst < 0).tolist()))
    for inst in instances:
        gids = np.flatnonzero(geom_inst == inst["id"]).tolist() if inst["id"] > 0 else []
        inst["geoms"] = gids
        inst["bodies"] = sorted(set(bnames[int(gb[g])] for g in gids))
    # same-category / same-model distractors of the target
    tid = [i for i in instances if i["role"] == "target"]
    if len(tid) != 1:
        raise ValueError("target {!r} resolves to {} instances".format(target, len(tid)))
    t = tid[0]

    def meshes(inst):
        out = set()
        for g in inst["geoms"]:
            if int(model.geom_type[g]) == 7 and int(model.geom_dataid[g]) >= 0:
                out.add(model.mesh_id2name(int(model.geom_dataid[g])) or str(int(model.geom_dataid[g])))
        return sorted(out)

    tm = meshes(t)
    for inst in instances:
        if inst.get("kind") != "bddl_object" or inst is t:
            continue
        m = meshes(inst)
        inst["same_category"] = inst.get("category") == t.get("category")
        inst["same_category_loose"] = base_category(inst.get("category") or "") == base_category(t.get("category") or "")
        inst["same_model"] = bool(tm) and m == tm
        inst["mesh_names"] = m
    t["mesh_names"] = tm
    info = {"target": target, "destination": destination, "destination_raw": destination_raw,
            "goal_objects": goal_objects, "unresolved": unresolved}
    return geom_inst, instances, info


# --- rendering ----------------------------------------------------------------------------------------------------
def render_rgb_depth(sim, cam):
    rgb, depth = sim.render(camera_name=cam, height=RES, width=RES, depth=True)
    return rgb, depth


NON_GEOM_PX = [0]


def render_geom_ids(sim, cam):
    """``(geom ids, normalized depth)`` of the segmentation pass, both raw (OpenGL rows). The depth of this pass is the
    pixel-centre depth of the labelled surface; the RGB pass depth (= recorded ``depth_mm``) is multisample-resolved
    (``vis.quality.offsamples`` = 4) and does not line up with the labels at silhouettes (probe 2026-11-16: a target
    pixel back-projected with it lands up to 27 mm off the target mesh, with the segmentation-pass depth <= 2.2 mm)."""
    s, depth = sim.render(camera_name=cam, height=RES, width=RES, depth=True, segmentation=True)
    NON_GEOM_PX[0] += int(((s[..., 0] != MJOBJ_GEOM) & (s[..., 0] != -1)).sum())
    return np.where(s[..., 0] == MJOBJ_GEOM, s[..., 1], -1).astype(np.int64), depth


def to_inst(geom_ids_raw, lut):
    """raw (OpenGL rows) geom ids -> OpenCV-row uint8 instance ids."""
    g = geom_ids_raw[::-1]
    out = lut[np.clip(g + 1, 0, len(lut) - 1)]
    out[(g < -1) | (g + 1 >= len(lut))] = 0
    return np.ascontiguousarray(out.astype(np.uint8))


def backproject(depth_m, K, T_world_cam, mask):
    v, u = np.nonzero(mask)
    z = depth_m[v, u].astype(np.float64)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    p = np.stack([x, y, z], 1)
    return p.dot(T_world_cam[:3, :3].T) + T_world_cam[:3, 3]


def visible_neighbour_dist(seg, depth_m, K, T, target_id, n_inst):
    """``(min distance (m) per instance id (n_inst,), inf if none within NEIGHBOUR_SEARCH_M)`` between the target's
    back-projected visible pixels and every other labelled pixel of this camera."""
    from scipy.spatial import cKDTree

    out = np.full(n_inst, np.inf)
    tmask = seg == target_id
    if not tmask.any():
        return out
    tp = backproject(depth_m, K, T, tmask)
    lo, hi = tp.min(0) - NEIGHBOUR_SEARCH_M, tp.max(0) + NEIGHBOUR_SEARCH_M
    omask = (seg != target_id) & (seg != 0)
    if not omask.any():
        return out
    op = backproject(depth_m, K, T, omask)
    oid = seg[omask].astype(np.int64)
    keep = np.all((op >= lo) & (op <= hi), 1)
    if not keep.any():
        return out
    op, oid = op[keep], oid[keep]
    dist, _ = cKDTree(tp).query(op, k=1, distance_upper_bound=NEIGHBOUR_SEARCH_M)
    ok = np.isfinite(dist)
    if ok.any():
        np.minimum.at(out, oid[ok], dist[ok])
    return out


# --- per episode --------------------------------------------------------------------------------------------------
def process_episode(env, task, problem, target, destination_raw, run, row, cell, out_dir, history, overlay_frames=0):
    import mujoco
    from benchmark.adapters.libero_panda import camera, wire_pack

    t0 = time.time()
    stem = "{}_t{}_e{}".format(row["suite"], int(row["task_id"]), int(row["episode_idx"]))
    target_file = out_dir / "episodes" / "{}__{}.npz".format(cell, stem)
    if target_file.exists():
        raise SystemExit("refusing to overwrite {}".format(target_file))
    sim = env.sim
    model = sim.model
    m, d = model._model, sim.data._data
    ep_path = run / "episodes" / (stem + ".npz")
    geom_path = run / "episodes" / (stem + "_geom.npz")
    calls_path = run / "episodes" / (stem + "_calls.npz")
    e = np.load(str(ep_path), allow_pickle=False)
    g = np.load(str(geom_path), allow_pickle=False)
    c = np.load(str(calls_path), allow_pickle=False)
    # NpzFile re-reads (and decompresses) an array on every item access: load each array once
    rgb_rec = {cam: e[key] for cam, _, key in CAMS}
    states = g["sim_state_image"]
    depth_rec = {cam: g["depth_mm/" + cam] for cam, _, _ in CAMS}
    K_rec = {cam: g["K/" + cam] for cam, _, _ in CAMS}
    T_rec = {cam: g["T_world_cam/" + cam] for cam, _, _ in CAMS}
    checks = {}
    bnames = [model.body_id2name(i) or "" for i in range(model.nbody)]
    checks["model_tables_equal"] = bool(bnames == [str(x) for x in g["model_body_names"]] and np.array_equal(
        np.asarray(model.geom_bodyid), np.asarray(g["model_geom_bodyid"])))
    if not checks["model_tables_equal"]:
        raise ValueError("{}: body / geom table differs from the record".format(stem))
    chunk_t = np.asarray(e["chunk_t"], np.int64).reshape(-1)
    call_obs = np.asarray(c["call_obs_index"], np.int64).reshape(-1)
    checks["call_obs_index_equals_chunk_t"] = bool(np.array_equal(chunk_t, call_obs))
    obs_index = np.asarray(g["obs_index"], np.int64).reshape(-1)
    row_of = {int(o): i for i, o in enumerate(obs_index)}
    frames = [int(x) for x in call_obs]
    missing = [f for f in frames if f not in row_of]
    if missing:
        raise ValueError("{}: call frames {} not in the geom record".format(stem, missing))

    geom_inst, instances, info = build_instances(model, problem, target, destination_raw)
    n_inst = len(instances)
    lut = np.zeros(int(model.ngeom) + 1, np.uint8)
    lut[1:] = geom_inst.astype(np.uint8)
    t_id = [i["id"] for i in instances if i["role"] == "target"][0]
    robot_geoms = np.asarray(instances[1]["geoms"], np.int64)
    orig_group = np.asarray(m.geom_group).copy()
    geom_alpha = np.asarray(m.geom_rgba)[:, 3].copy()
    matid = np.asarray(m.geom_matid)
    mat_alpha = np.where(matid >= 0, np.asarray(m.mat_rgba)[np.clip(matid, 0, None), 3] if int(m.nmat) else 1.0, 1.0)
    transparent_geoms = np.flatnonzero((geom_alpha == 0) & ((matid < 0) | (mat_alpha == 0)) & (orig_group <= 2))
    transparent_names = [model.geom_id2name(int(x)) or str(int(x)) for x in transparent_geoms]
    # finger table for the held flag
    finger_side = np.zeros(int(model.ngeom), np.int8)
    for code, side in ((1, "left"), (2, "right")):
        for bn in FINGER_BODIES[side]:
            if bn in bnames:
                finger_side[np.asarray(model.geom_bodyid) == bnames.index(bn)] = code
    t_geom_mask = geom_inst == t_id
    roles = [i["role"] for i in instances]
    touch_ids = [i["id"] for i in instances if i["role"] in ("destination", "object", "fixture")]
    distractor_ids = [i["id"] for i in instances if i.get("same_category") or i.get("same_model")]
    distractor_loose_ids = [i["id"] for i in instances if i.get("same_category_loose") and i["id"] not in distractor_ids]
    # obstacle activity (CollisionMonitor rule on the object's root body)
    root_body = {}
    for inst in instances:
        if inst.get("kind") == "bddl_object":
            main = inst["name"] + "_main"
            root_body[inst["id"]] = bnames.index(main) if main in bnames else bnames.index(inst["bodies"][0])

    C = len(frames)
    seg = {(k, cam): np.zeros((C, RES, RES), np.uint8) for k in ("seg_robot", "seg_norobot") for cam, _, _ in CAMS}
    px = {(k, cam): np.zeros((C, n_inst), np.int32) for k in ("px_robot", "px_norobot") for cam, _, _ in CAMS}
    rgb_equal = {cam: 0 for cam, _, _ in CAMS}
    depth_equal = {cam: 0 for cam, _, _ in CAMS}
    depth_bad_px = {cam: 0 for cam, _, _ in CAMS}
    depth_max_abs_mm = {cam: 0 for cam, _, _ in CAMS}
    cam_pose_err = 0.0
    hidden_robot_px = 0
    extent, znear, zfar = float(model.stat.extent), float(model.vis.map.znear), float(model.vis.map.zfar)
    tags = []
    NON_GEOM_PX[0] = 0
    for k, f in enumerate(frames):
        i = row_of[f]
        sim.set_state_from_flattened(np.asarray(states[i]).copy())
        sim.forward()
        depth_m = {}
        for cam, src, _key in CAMS:
            rgb, draw = render_rgb_depth(sim, src)
            rgb_ok = bool(np.array_equal(rgb, rgb_rec[cam][f]))
            rgb_equal[cam] += int(rgb_ok)
            dm = camera.opengl_rows_to_opencv(camera.real_depth(draw, extent, znear, zfar)).astype(np.float32)
            dmm = wire_pack.depth_to_mm(dm)
            rec = np.asarray(depth_rec[cam][i])
            diff = np.abs(dmm.astype(np.int64) - rec.astype(np.int64))
            depth_equal[cam] += int(not diff.any())
            depth_bad_px[cam] += int((diff > 0).sum())
            depth_max_abs_mm[cam] = max(depth_max_abs_mm[cam], int(diff.max()))
            cid = model.camera_name2id(src)
            Twc = camera.world_camera_pose_opencv(d.cam_xpos[cid], d.cam_xmat[cid])
            cam_pose_err = max(cam_pose_err, float(np.abs(Twc - np.asarray(T_rec[cam][i])).max()))
        # segmentation passes: fully transparent geoms (alpha 0: eef_marker ellipsoid, a few object collision geoms) are
        # invisible in the RGB but MuJoCo's segmentation pass draws them -> hidden in both segmentation passes
        # sites (gripper0_grip_site*, flat_stove_1_burner: rgba alpha < 0, absent from the RGB) are drawn by the
        # segmentation pass too -> site groups off during the segmentation passes (RGB unaffected, probe 2026-11-16)
        m.geom_group[transparent_geoms] = HIDDEN_GROUP
        vopt = sim._render_context_offscreen.vopt
        site_groups = np.array(vopt.sitegroup).copy()
        vopt.sitegroup[:] = 0
        try:
            for cam, src, _ in CAMS:
                gids, sdepth = render_geom_ids(sim, src)
                s = to_inst(gids, lut)
                # back-projection depth: the segmentation pass's own depth (see render_geom_ids)
                depth_m[cam] = camera.opengl_rows_to_opencv(camera.real_depth(sdepth, extent, znear, zfar))
                seg[("seg_robot", cam)][k] = s
                px[("px_robot", cam)][k] = np.bincount(s.ravel(), minlength=n_inst)[:n_inst]
            m.geom_group[robot_geoms] = HIDDEN_GROUP
            for cam, src, _ in CAMS:
                s = to_inst(render_geom_ids(sim, src)[0], lut)
                seg[("seg_norobot", cam)][k] = s
                px[("px_norobot", cam)][k] = np.bincount(s.ravel(), minlength=n_inst)[:n_inst]
                hidden_robot_px += int((s == 1).sum())
        finally:
            m.geom_group[:] = orig_group
            vopt.sitegroup[:] = site_groups
        # --- quantities -------------------------------------------------------------------------------------------
        tag = {"cell": cell, "stem": stem, "call": k, "obs_index": f, "suite": row["suite"],
               "task_id": int(row["task_id"]), "episode_idx": int(row["episode_idx"]),
               "target": target, "target_id": int(t_id)}
        pr = {cam: int(px[("px_robot", cam)][k][t_id]) for cam, _, _ in CAMS}
        pn = {cam: int(px[("px_norobot", cam)][k][t_id]) for cam, _, _ in CAMS}
        for cam, _, _ in CAMS:
            tag["target_visible_px_" + cam] = pr[cam]
            tag["target_px_norobot_" + cam] = pn[cam]
            tag["occ_frac_" + cam] = (1.0 - pr[cam] / float(pn[cam])) if pn[cam] > 0 else None
        sn, sr = sum(pn.values()), sum(pr.values())
        tag["occ_frac_combined"] = (1.0 - sr / float(sn)) if sn > 0 else None
        tag["target_in_view_norobot"] = sn > 0
        # visible-surface distances (seg with robot = what the cameras see)
        vis = np.full(n_inst, np.inf)
        for cam, _, _ in CAMS:
            dd = visible_neighbour_dist(seg[("seg_robot", cam)][k], depth_m[cam], np.asarray(K_rec[cam][i]),
                                        np.asarray(T_rec[cam][i]), t_id, n_inst)
            tag["vis_touch_mm_" + cam] = None
            cand = [(float(dd[j]), j) for j in touch_ids if np.isfinite(dd[j])]
            if cand:
                tag["vis_touch_mm_" + cam] = round(min(cand)[0] * 1e3, 3)
            vis = np.minimum(vis, dd)
        cand = sorted((float(vis[j]) * 1e3, j) for j in touch_ids if np.isfinite(vis[j]))
        tag["vis_touch_mm"] = round(cand[0][0], 3) if cand else None
        tag["vis_touch_neighbour"] = instances[cand[0][1]]["name"] if cand else None
        tag["vis_neighbours_mm"] = {instances[j]["name"]: round(v, 3) for v, j in cand[:5]}
        tag["vis_dist_robot_mm"] = round(float(vis[1]) * 1e3, 3) if np.isfinite(vis[1]) else None
        sup = [(float(vis[j]) * 1e3, j) for j in range(n_inst) if roles[j] == "support" and np.isfinite(vis[j])]
        tag["vis_dist_support_mm"] = round(min(sup)[0], 3) if sup else None
        # held: target in contact with both fingers
        left = right = False
        contact_others = set()
        for q in range(d.ncon):
            g1, g2 = int(d.contact[q].geom1), int(d.contact[q].geom2)
            for a, b in ((g1, g2), (g2, g1)):
                if t_geom_mask[a] and not t_geom_mask[b]:
                    contact_others.add(b)
                    left = left or finger_side[b] == 1
                    right = right or finger_side[b] == 2
        tag["target_held"] = bool(left and right)
        tag["contact_neighbours"] = sorted(set(instances[int(geom_inst[b2])]["name"] for b2 in contact_others))
        # distractors
        def active(j):
            p = np.asarray(d.xpos[root_body[j]])
            return bool(p[2] > 0 and -0.5 < p[0] < 0.5 and -0.5 < p[1] < 0.5)

        ds = []
        for j in distractor_ids + distractor_loose_ids:
            ds.append({"name": instances[j]["name"], "same_category": bool(instances[j].get("same_category")),
                       "same_model": bool(instances[j].get("same_model")),
                       "loose_only": j in distractor_loose_ids, "in_scene": active(j),
                       "px_head": int(px[("px_robot", "head")][k][j]),
                       "px_left_wrist": int(px[("px_robot", "left_wrist")][k][j])})
        tag["distractors"] = ds
        strict = [x for x in ds if not x["loose_only"] and x["in_scene"]]
        tag["similar"] = bool(strict)
        tag["similar_visible"] = any(x["px_head"] + x["px_left_wrist"] > 0 for x in strict)
        tag["similar_loose"] = any(x["in_scene"] for x in ds)
        tag["occluded"] = bool(tag["occ_frac_combined"] is not None and tag["occ_frac_combined"] >= OCCLUDED_THRESHOLD)
        tag["touching"] = bool(tag["vis_touch_mm"] is not None and tag["vis_touch_mm"] <= TOUCH_THRESHOLD_MM)
        tag["single"] = not (tag["occluded"] or tag["touching"] or tag["similar"])
        tag["target_visible"] = sr > 0
        tags.append(tag)

    C_ = float(max(C, 1))
    checks.update({
        "calls": C,
        "rgb_equal_calls": rgb_equal, "depth_equal_calls": depth_equal, "depth_mismatch_px": depth_bad_px,
        "depth_max_abs_mm": depth_max_abs_mm, "T_world_cam_vs_record_max_abs": cam_pose_err,
        "robot_px_in_norobot_render": hidden_robot_px, "non_geom_object_px_in_seg": NON_GEOM_PX[0],
    })
    valid = (checks["call_obs_index_equals_chunk_t"] and all(v == C for v in rgb_equal.values())
             and all(v == C for v in depth_equal.values()) and hidden_robot_px == 0 and cam_pose_err < 1e-6
             and NON_GEOM_PX[0] == 0)
    checks["valid"] = bool(valid)
    checks["rgb_match_rate"] = {k_: v / C_ for k_, v in rgb_equal.items()}
    checks["depth_match_rate"] = {k_: v / C_ for k_, v in depth_equal.items()}
    for tag in tags:
        tag["episode_valid"] = bool(valid)
    prov = {"schema": SCHEMA, "run": str(run), "run_id": run.name, "cell": cell, "stem": stem,
            "npz_sha256": sha256(ep_path), "geom_npz_sha256": sha256(geom_path), "calls_npz_sha256": sha256(calls_path),
            "script": str(pathlib.Path(__file__).resolve().relative_to(ROOT)), "script_sha256": sha256(__file__),
            "mujoco": mujoco.__version__, "env_history": history, "language": str(task.language),
            "state": "sim_state_image at obs_index = call_obs_index (image instant of the recorded RGB / depth)",
            "image_rows": "OpenCV (raw[::-1]); same grid as depth_mm", "hidden_group": HIDDEN_GROUP,
            "row_status": row.get("status"), "row_official_success": row.get("official_success"),
            "row_safelibero": row.get("safelibero")}
    out = {"call_obs_index": np.asarray(frames, np.int64),
           "instances_json": np.array(json.dumps({"instances": instances, "transparent_geoms_hidden_in_seg":
                                                   transparent_names, **info}, sort_keys=True)),
           "checks_json": np.array(json.dumps(checks, sort_keys=True)),
           "provenance_json": np.array(json.dumps(prov, sort_keys=True))}
    for (kk, cam), arr in seg.items():
        out["{}/{}".format(kk, cam)] = arr
    for (kk, cam), arr in px.items():
        out["{}/{}".format(kk, cam)] = arr
    target_file.parent.mkdir(parents=True, exist_ok=True)
    with open(str(target_file), "xb") as stream:
        np.savez_compressed(stream, **out)
    e.close(); g.close(); c.close()
    return {"stem": stem, "file": target_file.name, "seconds": time.time() - t0, "checks": checks,
            "target": target, "destination": info["destination"], "n_instances": n_inst}, tags


def cell_of(protocol):
    return "{}-L{}".format(protocol["suite"].replace("safelibero_", ""), protocol["safety_level"])


def run_one(run, out_dir, stems=None, limit=None):
    from benchmark.adapters.libero_panda import env_history, task_target as tt, gtto_oracle_codes as oc
    import libero_pi05_client as base
    import libero_safe_client as safe
    from libero.libero import benchmark

    run = pathlib.Path(run).resolve()
    protocol = env_history.read_protocol(run)
    cell = cell_of(protocol)
    blocks = env_history.run_history(run)
    rows_all = [r for b in blocks for r in b["rows"]]
    wanted = set(env_history.stem_of(r) for r in rows_all)
    if stems:
        wanted &= set(stems)
    if limit:
        wanted = set(sorted(wanted, key=[env_history.stem_of(r) for r in rows_all].index)[:limit])
    (out_dir / "tags").mkdir(parents=True, exist_ok=True)
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    tag_path = out_dir / "tags" / (cell + ".jsonl")
    rep_path = out_dir / "reports" / (cell + ".json")
    if tag_path.exists() or rep_path.exists():
        raise SystemExit("refusing to overwrite {} / {}".format(tag_path, rep_path))
    report = {"run": str(run), "cell": cell, "episodes": [], "errors": []}
    t0 = time.time()
    with open(str(tag_path), "x") as tag_stream:
        for block, items in env_history.plan(blocks, wanted):
            env = None
            try:
                suite = benchmark.get_benchmark_dict()[block["suite"]](safety_level=protocol["safety_level"])
                task = suite.get_task(block["task_id"])
                inits = suite.get_task_init_states(block["task_id"])
                bddl = safe.SAFELIBERO_ROOT / "libero/libero/bddl_files" / task.problem_folder / task.bddl_file
                problem = tt.parse_bddl(bddl)
                target, _objs, rec = oc.bddl_oracle_target(bddl, tt)
                env, _ = base.make_task_env(task, block["seed"], block["capture_geometry"])
                for position, (row, want) in enumerate(items):
                    base.start_episode(env, inits, int(row["episode_idx"]))
                    if not want:
                        continue
                    note = env_history.history_note(block, position)
                    note["bddl_file"] = str(bddl.relative_to(ROOT))
                    note["target_rule"] = rec["rule"]
                    try:
                        res, tags = process_episode(env, task, problem, target, rec.get("destination"), run, row, cell,
                                                    out_dir, note)
                    except Exception as exc:  # noqa: BLE001  (flagged, not silently used)
                        report["errors"].append({"stem": env_history.stem_of(row), "error": repr(exc),
                                                 "traceback": traceback.format_exc()})
                        print("ERROR", cell, env_history.stem_of(row), repr(exc), flush=True)
                        continue
                    for tg in tags:
                        tag_stream.write(json.dumps(tg, sort_keys=True) + "\n")
                    tag_stream.flush()
                    report["episodes"].append(res)
                    ch = res["checks"]
                    print(json.dumps({"cell": cell, "stem": res["stem"], "calls": ch["calls"], "valid": ch["valid"],
                                      "rgb": ch["rgb_equal_calls"], "depth": ch["depth_equal_calls"],
                                      "sec": round(res["seconds"], 1), "total_sec": round(time.time() - t0, 1)}),
                          flush=True)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append({"block": block["block"], "task_id": block["task_id"], "error": repr(exc),
                                         "traceback": traceback.format_exc()})
                print("BLOCK ERROR", cell, block["task_id"], repr(exc), flush=True)
            finally:
                if env is not None:
                    env.close()
    report["seconds"] = time.time() - t0
    with open(str(rep_path), "x") as f:
        f.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stems", default=None)
    ap.add_argument("--limit-episodes", type=int, default=None)
    a = ap.parse_args()
    import libero_safe_client as safe

    safe.activate_safelibero()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stems = [s for s in a.stems.split(",") if s] if a.stems else None
    bad = 0
    for run in a.run:
        rep = run_one(run, out, stems, a.limit_episodes)
        bad += len(rep["errors"]) + sum(not e["checks"]["valid"] for e in rep["episodes"])
    sys.stdout.flush()
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
