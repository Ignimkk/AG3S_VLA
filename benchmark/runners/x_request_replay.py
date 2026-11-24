"""Open-loop request replay of the frozen Tab. 1 AG3S Panda server X (``...-gh156a-fwd-tro``) and its variants.

For every recorded policy call of a Tab. 1 AG3S SafeLIBERO run the request the live client sent is rebuilt from the run's
records and passed to the real Panda server (``AG3S.adapters.panda.server.build_safe_server``: SafePolicy, AG3S
perception / grounding / ESDF, TrajOpt, conversion) with a stub policy that returns the **recorded** policy chunk and the
**recorded** in-pass attention. The trajectory is the recorded one (open loop): what the client executed and sent back
(``ag3s/exec_feedback`` + ``panda/exec_applied_osc``) is replayed as recorded, whatever the variant server answers.

Arms (server flags relative to X = ``profile.SOTA_FINAL_X_FWD``, the version Tab. 1 used):

    A  X itself (fidelity check against the recorded run: ``--compare``)
    B  X + ``--identity-memory off``                         (version ``...-gh156a-fwd-ab4-tro``)

(The external-segmenter variants are computed outside the server -- scope change 2026-11-16; not in this tool.)

What is replayed per call (the live client's ``libero_safe_client.SafeClient._request``):
  * policy element: ``observation/image`` · ``observation/wrist_image`` = raw render ``[::-1, ::-1]`` +
    ``openpi_client.image_tools.resize_with_pad(224)`` (the stub policy ignores them), ``observation/state`` =
    recorded ``policy_state``, ``prompt`` = task description;
  * ``ag3s/*`` camera geometry of the call's observation (``wire_pack.wire_from_geom``), phase / manipulators / seq / reset,
    ``ag3s/policy_seed`` on the first call (no effect on the stub: the chunk is the recorded one);
  * from the 2nd call: ``ag3s/exec_feedback`` exactly as ``SafeClient._confirmed_feedback`` built it (from the recorded
    executed / response chunks, the call's obs index and ``robot_state/left_wrist``) and ``panda/exec_applied_osc``;
  * ``panda/robot_state`` (9-D, left_wrist frame), ``panda/T_world_base``, ``panda/prev_step_world`` (from the recorded EE poses).
The stub's attention = the recorded ``attention_head`` / ``attention_left_wrist`` maps of the source chunk npz (float16 as
recorded, already unmirrored by the live server) mirrored back to the policy orientation, so the server's
``attention_extractor`` (``unmirror_grid``) gives the recorded maps again. With ``--attention-inpass`` the
``AttentionPolicy`` in-pass sampler is replaced by the stub (``_build_inpass`` / ``_infer_inpass`` patched here).

Output (new run, ``common.run_artifacts.create_run``):
  ``calls/<cell>/<stem>.jsonl``     one row per call (response summary, feedback, timing,
                                    ``chunk_file`` = the light npz of the call; with ``--compare`` the per-call match record)
  ``constraints/run_0000/chunk_*.npz``  the server's own ConstraintRecordWriter with ``esdf_mode=none`` (no ESDF grids)
                                    and, by default, without the duplicate ``raw_cloud`` / ``attention_cloud``
  ``fidelity/<cell>/<stem>.json``          (``--compare``) per-key match rates against the source run's chunk npz
  ``summary.json``                  calls, wall time per call, bytes per episode, match totals

GPU (cuRobo ESDF / TrajOpt); several ``--source-run`` share one server process (one ~6 min build) -- run it under the shared exclusive lock:

    source scripts/setup/env.sh
    ( flock -w 600 9 || exit 1
      OPENPI_DATA_HOME=$PWD/.cache/openpi XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_enable_command_buffer= \\
      .venv-openpi-live/bin/python benchmark/runners/x_request_replay.py --source-run <tab1 run dir> --arm A \\
          --episodes safelibero_spatial_t0_e13 --compare
    ) 9>/tmp/ag3s-vla-gpu-validation.lock

``--dry-run`` (CPU, no lock): resolves the source runs, the arm's argv (and its difference to the recorded argv), and
exits.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARMS = ("A", "B")
#: argv tokens of the recorded server argv that belong to the launcher, not to the version
LAUNCHER_FLAGS = {"--port": 1, "--record-constraints": 1, "--record-constraints-esdf": 1}
#: the in-pass attention policy cameras (``policy_record.CAMERA_BINDINGS``) <- recorded wire camera maps
POLICY_CAMERA_OF_WIRE = {"head": "cam_high", "left_wrist": "cam_left_wrist"}
FINGER_OPEN_M = 0.04
PHASE, MANIPULATORS = "approach", ("left",)


# ------------------------------------------------------------------------------------------------ source run
def load_source(source_run: Path) -> dict:
    """Server argv (recorded), conversion mode, and the episodes in run order with their first chunk file index."""
    source_run = Path(source_run)
    manifest = json.loads((source_run / "run_manifest.json").read_text())
    server = [e["settings"] for e in manifest["executions"] if e["settings"].get("role") == "server"]
    if len(server) != 1:
        raise ValueError(f"{source_run}: expected one server execution, got {len(server)}")
    argv = list(server[0]["argv"])
    argv = argv[argv.index("AG3S.trajopt.serve_safe") + 1:]
    stripped, i = [], 0
    while i < len(argv):
        if argv[i] in LAUNCHER_FLAGS:
            i += 1 + LAUNCHER_FLAGS[argv[i]]
            continue
        stripped.append(argv[i])
        i += 1
    config = json.loads((source_run / "logs" / "panda_server_config.json").read_text())
    episodes, offset = [], 0
    for line in open(source_run / "episodes.jsonl"):
        row = json.loads(line)
        stem = Path(row["npz"]).name[:-len(".npz")]
        episodes.append({"stem": stem, "suite": row["suite"], "task_id": int(row["task_id"]),
                         "episode_idx": int(row["episode_idx"]), "task_description": row["task_description"],
                         "calls": int(row["policy_calls"]), "first_chunk": offset,
                         "official_success": row.get("official_success"), "status": row.get("status")})
        offset += int(row["policy_calls"])
    chunk_dir = source_run / "server_constraints" / "run_0000"
    n_chunks = len(list(chunk_dir.glob("chunk_*.npz")))
    if n_chunks != offset:
        raise ValueError(f"{chunk_dir}: {n_chunks} chunk files for {offset} recorded calls")
    return {"run": source_run, "run_id": manifest["run_id"], "commit": manifest["commit"],
            "algorithm_trees": manifest.get("algorithm_trees"), "argv": stripped,
            "conversion_mode": config["conversion_mode"]["mode"], "version": config["final_config"]["version"],
            "checkpoint": config["checkpoint"], "chunk_dir": chunk_dir, "episodes": episodes}


def arm_version(arm: str) -> str:
    from AG3S.adapters.panda import profile as pf

    x = pf.SOTA_FINAL_X_FWD
    return {"A": x, "B": x[:-len("-tro")] + "-ab4-tro"}[arm]


def arm_argv(src: dict, arm: str, extra: list[str]) -> tuple[list[str], dict]:
    """The arm's serve_safe argv: the launcher's ``server_argv`` of the arm's version (port 0; checkpoint of the source),
    checked against the recorded argv for X (they must be equal for arm A to replay X)."""
    from benchmark.runners import launch_libero_paired as lp

    if src["version"] != arm_version("A"):
        raise ValueError(f"source run version {src['version']!r} is not X-fwd {arm_version('A')!r}")
    port_argv = lambda v: lp.server_argv("vla_v11ab", src["checkpoint"], 0, v)   # noqa: E731
    x_now = [t for t in _strip_port(port_argv(arm_version("A")))]
    rec = {"x_argv_equals_recorded": x_now == src["argv"]}
    if not rec["x_argv_equals_recorded"]:
        rec["x_argv_now"], rec["x_argv_recorded"] = x_now, src["argv"]
        raise ValueError("the launcher's X argv today differs from the recorded one: " + json.dumps(rec)[:2000])
    argv = src["argv"] if arm == "A" else _strip_port(port_argv(arm_version(arm)))
    rec["version"] = arm_version(arm)
    rec["diff_vs_x"] = {"removed": [t for t in src["argv"] if t not in argv], "added": [t for t in argv if t not in src["argv"]]}
    return list(argv) + list(extra), rec


def _strip_port(argv):
    argv = list(argv)
    i = argv.index("--port")
    del argv[i:i + 2]
    return argv


# ------------------------------------------------------------------------------------------------ stub policy
class RecordedPolicy:
    """Stub policy: the recorded chunk (float64, as the live policy returned it) and the recorded in-pass attention in
    the policy camera orientation. ``_rng`` is the attribute ``policy_seed.reseed`` sets (the seed has no effect here)."""

    def __init__(self):
        self.chunk = None
        self.attention = None
        self._rng = None
        self.calls = 0

    def infer(self, obs, **kwargs):
        self.calls += 1
        return {"actions": np.array(self.chunk, copy=True), "attention": {k: np.array(v, copy=True)
                                                                         for k, v in self.attention.items()}}


def install_patches(keep_cloud: str) -> dict:
    """Monkeypatches (this process only; no server code is edited)."""
    from AG3S.ag3s.experiments.sources import constraint_record as cr
    from AG3S.trajopt import attention_policy as apm
    from AG3S.trajopt import policy_seed as ps

    # (1) FWDATT in-pass sampler -> the stub (no model): AttentionPolicy returns the stub's chunk + attention dict as is.
    #     The live in-pass path returns ``Policy.infer``'s result + ``cell_maps`` of step 0 (no ``attention_source`` key
    #     with the default cell, X has no --attention-source).
    apm._build_inpass = lambda policy, model_config, source: "x_request_replay: recorded attention"
    apm.AttentionPolicy._infer_inpass = lambda self, obs, **kw: dict(self._policy.infer(obs, **kw))
    # (2) the request's policy_seed re-keys the stub (no jax)
    ps._jax_key = lambda seed: ("x_request_replay seed", int(seed))
    # (3) light record: no ESDF grids (esdf_mode none) and no duplicate clouds
    orig = cr._resolve_deferred
    dropped = {"n": 0, "keys": set()}

    def light(payload):
        out = orig(payload)
        drop = [k for k in out if k.startswith("esdf_") and k.endswith("_distance")] + \
               [k for k in ("esdf_distance", "esdf_occupancy") if k in out]
        if keep_cloud == "none":
            drop += [k for k in ("raw_cloud", "filtered_cloud", "attention_cloud", "attention_values", "attention_raw",
                                 "support_mask") if k in out]
        else:
            f = out.get("filtered_cloud")
            for k in ("raw_cloud", "attention_cloud"):
                if k in out and f is not None and np.array_equal(out[k], f):
                    drop.append(k)
        for k in set(drop):
            out.pop(k, None)
            dropped["keys"].add(k)
        dropped["n"] += 1
        return out

    cr._resolve_deferred = light
    return dropped


# ------------------------------------------------------------------------------------------------ requests
def policy_images(ep_arr: dict, oi: int) -> dict:
    from openpi_client import image_tools

    out = {}
    for key, src in (("observation/image", "obs_agentview_image"), ("observation/wrist_image", "obs_robot0_eye_in_hand_image")):
        img = np.ascontiguousarray(ep_arr[src][oi][::-1, ::-1])
        out[key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    return out


def rotvec_between(q1_xyzw, q0_xyzw):
    from scipy.spatial.transform import Rotation as Rot

    return (Rot.from_quat(q1_xyzw) * Rot.from_quat(q0_xyzw).inv()).as_rotvec()


def confirmed_feedback(prev: dict, obs_index_now: int, rs9: np.ndarray) -> tuple[dict, np.ndarray]:
    """``SafeClient._confirmed_feedback`` with the recorded values (``prev`` = the previous call's sent record)."""
    n = max(0, min(prev["applied"].shape[0], obs_index_now - prev["t_call"]))
    applied, planned = prev["applied"][:n], prev["planned"][:n]
    g_app = (1.0 - np.clip(applied[:, 6], -1, 1)) / 2.0
    g_plan = (1.0 - np.clip(planned[:, 6], -1, 1)) / 2.0
    safe = prev["safe"]
    fb = {"available": True, "seq": prev["seq"], "t_step_start": prev["t_call"], "n_steps": int(n),
          "n_exec": int(n) if safe else 0, "n_hold": 0 if safe else int(n),
          "executed": [bool(safe)] * n, "executed_chunk": "refined" if safe else "none", "ipc": "websocket",
          "hold_kind": None if safe else "unsafe", "hold_reason": None if safe else "server safe=False",
          "planned_gripper": np.stack([g_plan, np.ones_like(g_plan)], 1).astype(np.float32),
          "applied_gripper": np.stack([g_app, np.ones_like(g_app)], 1).astype(np.float32),
          "measured_gripper": np.array([abs(float(rs9[7])) / FINGER_OPEN_M, 1.0], np.float32)}
    return fb, applied.astype(np.float64)


class EpisodeRecord:
    """Everything of one source episode the requests are rebuilt from."""

    def __init__(self, src: dict, ep: dict):
        d = Path(src["run"]) / "episodes"
        stem = ep["stem"]
        self.ep = ep
        with np.load(d / f"{stem}.npz") as z:
            self.arr = {k: z[k] for k in ("obs_robot0_eef_pos", "obs_robot0_eef_quat", "obs_agentview_image",
                                         "obs_robot0_eye_in_hand_image", "chunk_t", "policy_state")}
        with np.load(d / f"{stem}_geom.npz") as z:
            self.geom = {k: z[k] for k in z.files}
        with np.load(d / f"{stem}_calls.npz") as z:
            self.calls_npz = {k: z[k] for k in z.files}
        self.rows = [json.loads(line) for line in open(d / f"{stem}_calls.jsonl")]
        if len(self.rows) != ep["calls"]:
            raise ValueError(f"{stem}: {len(self.rows)} call rows, episodes.jsonl says {ep['calls']}")
        self.row_of = {int(o): i for i, o in enumerate(np.asarray(self.geom["obs_index"]).reshape(-1))}
        self.cameras = [str(c) for c in self.geom["cameras"]]
        self.chunk_dir = src["chunk_dir"]

    def source_chunk(self, k: int) -> Path:
        return self.chunk_dir / f"chunk_{self.ep['first_chunk'] + k:05d}.npz"

    def check_mapping(self) -> None:
        """The source chunk file of the first and last call is this episode's (reference chunk bit-equal)."""
        for k in {0, len(self.rows) - 1}:
            with np.load(self.source_chunk(k)) as z:
                ok = np.array_equal(np.asarray(z["reference_chunk"], np.float32),
                                    np.asarray(self.calls_npz["joint_reference"][k], np.float32))
            if not ok:
                raise ValueError(f"{self.ep['stem']} call {k}: source chunk {self.source_chunk(k).name} is not this call")

    def request(self, k: int, prev_sent) -> dict:
        from benchmark.adapters.libero_panda import wire_pack

        row = self.rows[k]
        oi = int(row["obs_index"])
        if oi != int(self.arr["chunk_t"][k]) or int(row["seq"]) != k:
            raise ValueError(f"{self.ep['stem']} call {k}: obs_index {oi} / chunk_t {self.arr['chunk_t'][k]} / seq {row['seq']}")
        gi = self.row_of[oi]
        req = dict(policy_images(self.arr, oi))
        req["observation/state"] = np.asarray(self.arr["policy_state"][k], np.float64)
        req["prompt"] = str(self.ep["task_description"])
        req.update(wire_pack.wire_from_geom(self.geom, gi))
        req.update({"ag3s/phase": PHASE, "ag3s/active_manipulators": list(MANIPULATORS), "ag3s/seq": k,
                    "ag3s/reset": k == 0})
        if k == 0:
            req["ag3s/policy_seed"] = int(row["policy_seed"])
        rs9 = np.asarray(self.geom[f"robot_state/{self.cameras[-1]}"][gi], np.float64)
        fb_check = None
        if prev_sent is not None:
            fb, osc = confirmed_feedback(prev_sent, oi, rs9)
            req["ag3s/exec_feedback"] = fb
            req["panda/exec_applied_osc"] = osc
            want = row.get("feedback_sent") or {}
            fb_check = {"n_steps": fb["n_steps"] == want.get("n_steps"),
                        "measured_gripper": float(fb["measured_gripper"][0]) == want.get("measured_gripper"),
                        "seq": fb["seq"] == want.get("seq")}
        req["panda/robot_state"] = rs9
        req["panda/T_world_base"] = np.asarray(self.geom["T_world_base"][gi], np.float64)
        if oi >= 1:
            p, q = self.arr["obs_robot0_eef_pos"], self.arr["obs_robot0_eef_quat"]
            req["panda/prev_step_world"] = np.concatenate([p[oi] - p[oi - 1], rotvec_between(q[oi], q[oi - 1])])
        else:
            req["panda/prev_step_world"] = np.zeros(6)
        return req, fb_check

    def sent(self, k: int) -> dict:
        """What the live client remembered after call ``k`` (``SafeClient.infer``: ``self.sent``)."""
        n = self.calls_npz["actions_executed"][k].shape[0]
        return {"seq": k, "t_call": int(self.rows[k]["obs_index"]), "safe": bool(self.rows[k]["safe"]),
                "applied": np.asarray(self.calls_npz["actions_executed"][k], np.float64),
                "planned": np.asarray(self.calls_npz["actions_response"][k][:n], np.float64)}

    def stub_inputs(self, k: int) -> tuple[np.ndarray, dict]:
        with np.load(self.source_chunk(k)) as z:
            att = {POLICY_CAMERA_OF_WIRE[c]: np.asarray(z[f"attention_{c}"], np.float32)[..., ::-1].copy()
                   for c in POLICY_CAMERA_OF_WIRE if f"attention_{c}" in z.files}
        return np.asarray(self.calls_npz["actions_policy"][k], np.float64), att


# ------------------------------------------------------------------------------------------------ comparison
COMPARE_KEYS = ("removed_ijk_set", "trace_origin_voxel", "target_point_indices", "has_target", "grounding_status",
                "manipulated_id_state", "status", "verdict_safe", "refined_chunk", "exec_feedback_applied_arm",
                "attention_maps", "filtered_cloud", "seed_indices")


def _summary(z) -> dict:
    return json.loads(str(z["summary_json"]))


def _arr(z, key):
    return None if key not in z.files else np.asarray(z[key])


def compare_call(src_path: Path, rep_path: Path, resp: dict, src_row: dict) -> dict:
    with np.load(src_path) as a, np.load(rep_path) as b:
        sa, sb = _summary(a), _summary(b)
        out: dict = {}
        ra, rb = _arr(a, "target_free_removed_ijk"), _arr(b, "target_free_removed_ijk")
        set_a = set() if ra is None else set(map(tuple, ra.tolist()))
        set_b = set() if rb is None else set(map(tuple, rb.tolist()))
        out["removed_ijk_set"] = (ra is None) == (rb is None) and set_a == set_b
        union = set_a | set_b
        out["_removed_n"] = [len(set_a), len(set_b)]
        out["_removed_jaccard"] = 1.0 if not union else len(set_a & set_b) / len(union)
        oa, ob = _arr(a, "target_free_trace_origin"), _arr(b, "target_free_trace_origin")
        va, vb = _arr(a, "target_free_trace_voxel_size"), _arr(b, "target_free_trace_voxel_size")
        out["trace_origin_voxel"] = ((oa is None) == (ob is None)) and (oa is None or (np.array_equal(oa, ob)
                                                                                      and float(va) == float(vb)))
        ta, tb = _arr(a, "target_point_indices"), _arr(b, "target_point_indices")
        out["target_point_indices"] = ((ta is None) == (tb is None)) and (ta is None or np.array_equal(ta, tb))
        if ta is not None and tb is not None and not out["target_point_indices"]:
            u = set(ta.tolist()) | set(tb.tolist())
            out["_target_points_jaccard"] = len(set(ta.tolist()) & set(tb.tolist())) / max(len(u), 1)
        out["has_target"] = sa.get("has_target") == sb.get("has_target")
        out["grounding_status"] = sa.get("grounding_status") == sb.get("grounding_status")
        ma, mb = sa.get("manipulated") or {}, sb.get("manipulated") or {}
        out["manipulated_id_state"] = (ma.get("id"), ma.get("state")) == (mb.get("id"), mb.get("state"))
        out["status"] = (sa.get("status"), sa.get("validity")) == (sb.get("status"), sb.get("validity"))
        out["verdict_safe"] = bool(resp.get("safe")) == bool(src_row.get("safe"))
        fa, fb = _arr(a, "refined_chunk"), _arr(b, "refined_chunk")
        out["refined_chunk"] = fa is not None and fb is not None and np.array_equal(fa, fb)
        if fa is not None and fb is not None:
            out["_refined_max_abs_diff"] = float(np.max(np.abs(fa.astype(np.float64) - fb.astype(np.float64))))
        ea = (sa.get("exec_feedback") or {}).get("applied_arm")
        eb = (sb.get("exec_feedback") or {}).get("applied_arm")
        out["exec_feedback_applied_arm"] = (ea is None and eb is None) or (
            ea is not None and eb is not None and np.array_equal(np.asarray(ea), np.asarray(eb)))
        out["attention_maps"] = all(np.array_equal(_arr(a, k), _arr(b, k)) for k in ("attention_head", "attention_left_wrist")
                                    if k in a.files)
        ca, cb = _arr(a, "filtered_cloud"), _arr(b, "filtered_cloud")
        out["filtered_cloud"] = None if cb is None else bool(ca is not None and np.array_equal(ca, cb))
        xa, xb = _arr(a, "seed_indices"), _arr(b, "seed_indices")
        out["seed_indices"] = ((xa is None) == (xb is None)) and (xa is None or np.array_equal(xa, xb))
        ara, arb = _arr(a, "attention_raw"), _arr(b, "attention_raw")
        if ara is not None and arb is not None and ara.shape == arb.shape:
            d = np.abs(ara.astype(np.float64) - arb.astype(np.float64))
            out["_attention_raw_max_rel"] = float(np.max(d / np.maximum(np.abs(ara), 1e-30)))
        out["_to_status"] = [(sa.get("to") or {}).get("status"), (sb.get("to") or {}).get("status")]
        out["_to_time_budget_hit"] = [(sa.get("to") or {}).get("time_budget_hit"), (sb.get("to") or {}).get("time_budget_hit")]
        out["_grounding"] = [sa.get("grounding_status"), sb.get("grounding_status")]
        out["_manipulated"] = [(ma.get("id"), ma.get("state")), (mb.get("id"), mb.get("state"))]
    return out


def _j(v):
    if isinstance(v, dict):
        return {str(k): _j(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_j(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


# ------------------------------------------------------------------------------------------------ run
def build_server(argv: list[str], record_dir: Path, conversion: str):
    from AG3S.adapters.panda import server as ps
    from AG3S.trajopt import serve_safe as ss

    os.environ[ps.ENV_CONVERSION] = conversion
    ap = ss.build_parser()
    args = ap.parse_args(argv + ["--record-constraints", str(record_dir), "--record-constraints-esdf", "none"])
    ss.reject_bad_flag_combinations(ap, args)
    ss.reject_panda_only_flags(ap, args)
    if args.blas_threads:   # serve_safe.main (the source run: --blas-threads 1)
        from AG3S.trajopt.blas_threads import limit_blas_threads

        limit_blas_threads(args.blas_threads)
    ss.apply_attention_surface_device(args)
    ss.resolve_subtask_gate(args)
    ps.check_unported_flags(args, ap)
    ps.check_record_flags(args)
    ps.check_inpass_flags(args, ap)
    stub = RecordedPolicy()
    served, info = ps.build_safe_server(stub, args, model_config=object())
    return stub, served, info, args


def _cell(src: dict) -> str:
    return src["run_id"].split("tab1sdm-ag3s-sl-")[1].split("-vla_v11ab")[0]   # e.g. spatial-LI-LI


def run(a) -> int:
    from common.run_artifacts import create_run

    extra = a.extra_flags.split() if a.extra_flags else []
    sources, argv = [], None
    for path in a.source_run:
        src = load_source(Path(path))
        src_argv, argv_rec = arm_argv(src, a.arm, extra)
        if argv is not None and src_argv != argv:   # one server process for every cell: the argv must be one
            raise ValueError(f"{src['run_id']}: argv differs from the first source run's")
        argv = src_argv
        episodes = src["episodes"]
        if a.episodes:
            want = a.episodes.split(",")
            episodes = [e for e in episodes if e["stem"] in want]
            if len(sources) == 0 and len(a.source_run) == 1 and len(episodes) != len(want):
                raise ValueError(f"episodes not in the source run: {sorted(set(want) - {e['stem'] for e in episodes})}")
        src["selected"] = episodes
        src["argv_record"] = argv_rec
        sources.append(src)
    if len({_cell(s) for s in sources}) != len(sources):
        raise ValueError("two source runs of the same cell")
    cells = [_cell(s) for s in sources]
    run_id = a.run_id or (f"sdm-groundrep-{a.arm}-{cells[0]}" if len(cells) == 1 else f"sdm-groundrep-{a.arm}-{len(cells)}cells")
    plan = {"arm": a.arm, "version": arm_version(a.arm), "argv": argv, "run_id": run_id, "keep_cloud": a.keep_cloud,
            "limit_calls": a.limit_calls, "n_calls": sum(sum(e["calls"] for e in s["selected"]) for s in sources),
            "sources": [{"cell": _cell(s), "source_run": str(s["run"]), "source_run_id": s["run_id"],
                         "source_commit": s["commit"], "source_algorithm_trees": s["algorithm_trees"],
                         "source_version": s["version"], "conversion_mode": s["conversion_mode"],
                         "argv_record": s["argv_record"], "episodes": [e["stem"] for e in s["selected"]],
                         "n_calls": sum(e["calls"] for e in s["selected"])} for s in sources]}
    if len({s["conversion_mode"] for s in sources}) != 1:
        raise ValueError("source runs with different conversion modes")
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return 0
    settings = {"step": "SDM-GROUNDREP", "purpose": "open-loop request replay of the Tab. 1 AG3S X-fwd server (and "
                "variants) on the recorded policy calls, for the offline target-grounding evaluation (paper Sec. 4.4)",
                "script": "benchmark/runners/x_request_replay.py", **plan}
    run_dir = create_run(run_id=run_id, settings=settings)
    os.environ["AG3S_RUN_DIR"] = str(run_dir)
    print(run_dir, flush=True)
    dropped = install_patches(a.keep_cloud)
    t_build = time.perf_counter()
    stub, served, info, args = build_server(argv, run_dir / "constraints", sources[0]["conversion_mode"])
    build_s = time.perf_counter() - t_build
    recorder = served.recorder
    (run_dir / "logs" / "panda_server_config.json").write_text(json.dumps(_j(info), indent=1, default=str))
    totals = {"build_server_s": build_s, "dropped_keys": None, "cells": {}, "errors": []}
    n_written = 0
    t_run = time.perf_counter()
    try:
        for src in sources:
            cell = _cell(src)
            (run_dir / "calls" / cell).mkdir(parents=True)
            if a.compare:
                (run_dir / "fidelity" / cell).mkdir(parents=True)
            cell_sum = totals["cells"][cell] = {"source_run": str(src["run"]), "episodes": []}
            for e in src["selected"]:
                ep_t, ep_bytes, matches = [], 0, []
                prev = None
                jl = run_dir / "calls" / cell / f"{e['stem']}.jsonl"
                try:
                    rec = EpisodeRecord(src, e)
                    rec.check_mapping()
                    n = e["calls"] if not a.limit_calls else min(a.limit_calls, e["calls"])
                    with open(jl, "x") as f:
                        for k in range(n):
                            req, fb_check = rec.request(k, prev)
                            stub.chunk, stub.attention = rec.stub_inputs(k)
                            t0 = time.perf_counter()
                            resp = served.infer(req)
                            dt = (time.perf_counter() - t0) * 1000.0
                            recorder.flush()
                            chunk_file = recorder.run_dir / f"chunk_{n_written:05d}.npz"
                            n_written += 1
                            if not chunk_file.exists():
                                raise RuntimeError(f"no record for {e['stem']} call {k} ({chunk_file})")
                            ep_bytes += chunk_file.stat().st_size
                            row = {"cell": cell, "stem": e["stem"], "call": k, "obs_index": int(rec.rows[k]["obs_index"]),
                                   "chunk_file": str(chunk_file.relative_to(run_dir)),
                                   "source_chunk_file": str(rec.source_chunk(k)), "t_server_ms": dt,
                                   "safe": bool(resp.get("safe")), "verdict_reasons": _j(resp.get("verdict_reasons")),
                                   "ag3s_status": resp.get("ag3s_status"), "trajopt_status": resp.get("trajopt_status"),
                                   "timing_ms": _j(resp.get("timing_ms")), "feedback_server": _j(resp.get("panda/feedback")),
                                   "feedback_request_matches_record": fb_check}
                            if a.compare:
                                row["match"] = compare_call(rec.source_chunk(k), chunk_file, resp, rec.rows[k])
                                matches.append(row["match"])
                            f.write(json.dumps(row) + "\n")
                            f.flush()
                            ep_t.append(dt)
                            prev = rec.sent(k)
                            m = row.get("match") or {}
                            bad = [kk for kk in COMPARE_KEYS if m.get(kk) is False]
                            print(f"{cell} {e['stem']} call {k}/{n} safe={row['safe']} {dt:.0f} ms "
                                  f"{chunk_file.stat().st_size / 1e3:.0f} kB" + (f" mismatch={bad}" if a.compare else ""),
                                  flush=True)
                except Exception as exc:  # noqa: BLE001 -- one broken episode must not lose the rest of a long run
                    import traceback

                    totals["errors"].append({"cell": cell, "stem": e["stem"], "calls_done": len(ep_t),
                                             "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
                    print(f"!!! {cell} {e['stem']} failed after {len(ep_t)} calls: {type(exc).__name__}: {exc}", flush=True)
                if not ep_t:
                    continue
                ep_sum = {"stem": e["stem"], "calls": len(ep_t), "t_server_ms_p50": float(np.median(ep_t)),
                          "t_server_ms_mean": float(np.mean(ep_t)), "t_server_ms_first": float(ep_t[0]),
                          "t_server_ms_total": float(np.sum(ep_t)), "bytes_chunks": int(ep_bytes),
                          "bytes_calls_jsonl": jl.stat().st_size}
                if a.compare:
                    ep_sum["match_rate"] = {kk: float(np.mean([bool(m[kk]) for m in matches if m.get(kk) is not None]))
                                            for kk in COMPARE_KEYS if any(m.get(kk) is not None for m in matches)}
                    ep_sum["first_mismatch_call"] = {kk: next((i for i, m in enumerate(matches) if m.get(kk) is False), None)
                                                     for kk in COMPARE_KEYS}
                    (run_dir / "fidelity" / cell / f"{e['stem']}.json").write_text(json.dumps(
                        {"summary": ep_sum, "calls": matches}, indent=1, default=str))
                cell_sum["episodes"].append(ep_sum)
                print(json.dumps({"cell": cell, **ep_sum}), flush=True)
                (run_dir / "summary.json").write_text(json.dumps(totals, indent=1, default=str))   # progress
    finally:
        totals["wall_s_after_build"] = time.perf_counter() - t_run
        totals["calls_written"] = n_written
        totals["dropped_keys"] = sorted(dropped["keys"])
        from AG3S.adapters.panda import server as ps

        totals["recorder_close"] = ps.close_recorder(served)
        (run_dir / "summary.json").write_text(json.dumps(totals, indent=1, default=str))
    return 1 if totals["errors"] else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-run", required=True, nargs="+",
                    help="Tab. 1 AG3S SafeLIBERO run directories (X-fwd); several = one server process for all, in order")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--episodes", default=None, help="comma-separated stems (default: every episode of the run)")
    ap.add_argument("--limit-calls", type=int, default=None, help="first N calls of each episode (smoke)")
    ap.add_argument("--extra-flags", default="", help="serve_safe flags appended to the arm's argv (quoted string)")
    ap.add_argument("--keep-cloud", choices=("filtered", "none"), default="filtered",
                    help="filtered (default): keep filtered_cloud / attention_values / attention_raw / support_mask "
                         "(target_point_indices index them); none: drop every cloud array")
    ap.add_argument("--compare", action="store_true", help="per-call match against the source run's chunk npz (arm A)")
    ap.add_argument("--run-id", default=None, help="default sdm-groundrep-<arm>-<cell> (one source) / -<n>cells")
    ap.add_argument("--dry-run", action="store_true", help="CPU: resolve argv / episodes and exit")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
