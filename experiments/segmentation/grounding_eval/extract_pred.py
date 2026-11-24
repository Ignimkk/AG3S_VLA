"""Per-call predicted target region of a Panda-server run (recorded closed-loop run or a request replay).

For every episode of a run (``episodes.jsonl`` order) and every policy call ``k`` the server wrote one
``server_constraints/run_0000/chunk_NNNNN.npz``; chunks are numbered across the run in episode order, so
episode ``e`` owns chunks ``[sum(calls before e), +calls(e))``. The mapping is checked: total chunks ==
total calls, and every chunk's ``summary_json.t_step`` is consecutive.

Saved per episode (``<out>/<stem>.npz``, CPU, small):
  call_obs_index (n,)            obs index of each call (``_calls.npz``)
  removed_ijk_<k> (m, 3) int16   ``target_free_removed_ijk`` (voxels the server takes out of the obstacle field
                                 for the target) -- absent key = no target region at that call
  origin_<k> (3,), vs_<k> ()     trace grid of that call (base frame)
  target_points_<k> (p, 3)       representative target points (has_target calls)
  meta_json                      per call: status, has_target, grounding_status, manipulated id/state,
                                 exclusion source, external-mask record when present, timing

Usage: .venv-ag3s/bin/python experiments/segmentation/grounding_eval/extract_pred.py --run <run dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np


def stems(run: pathlib.Path) -> list[tuple[str, dict]]:
    rows = [json.loads(l) for l in (run / "episodes.jsonl").read_text().splitlines() if l.strip()]
    return [(f"{r['suite']}_t{int(r['task_id'])}_e{int(r['episode_idx'])}", r) for r in rows]


def chunk_dir(run: pathlib.Path) -> pathlib.Path:
    d = sorted((run / "server_constraints").glob("run_*"))
    if len(d) != 1:
        raise RuntimeError(f"{run}: expected one server_constraints/run_*, got {d}")
    return d[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args()
    run, out = a.run.resolve(), a.out
    out.mkdir(parents=True, exist_ok=True)
    cdir = chunk_dir(run)
    chunks = sorted(cdir.glob("chunk_*.npz"))
    eps = stems(run)
    ncalls = [len(np.load(run / "episodes" / f"{s}_calls.npz")["call_obs_index"]) for s, _ in eps]
    if sum(ncalls) != len(chunks):
        raise RuntimeError(f"{run.name}: {sum(ncalls)} calls but {len(chunks)} chunks")
    pos = 0
    index = []
    for (stem, row), n in zip(eps, ncalls):
        cobs = np.load(run / "episodes" / f"{stem}_calls.npz")["call_obs_index"]
        arrays: dict[str, np.ndarray] = {"call_obs_index": cobs}
        meta = []
        steps = []
        for k in range(n):
            z = np.load(chunks[pos + k], allow_pickle=True)
            s = json.loads(str(z["summary_json"]))
            steps.append(int(s.get("t_step", -1)))
            if "target_free_removed_ijk" in z.files:
                arrays[f"removed_ijk_{k}"] = z["target_free_removed_ijk"].astype(np.int16)
                arrays[f"origin_{k}"] = z["target_free_trace_origin"].astype(np.float64)
                arrays[f"vs_{k}"] = np.asarray(z["target_free_trace_voxel_size"], np.float64)
            if "target_points" in z.files:
                arrays[f"target_points_{k}"] = z["target_points"].astype(np.float32)
            man = s.get("manipulated") or {}
            exc = s.get("exclusion") or {}
            meta.append({
                "k": k, "chunk": chunks[pos + k].name, "status": s.get("status"), "has_target": s.get("has_target"),
                "grounding_status": s.get("grounding_status"),
                "manipulated_id": man.get("id"), "manipulated_state": man.get("state"),
                "switched_from": man.get("switched_from"),
                "exclusion_active": exc.get("active"), "exclusion_source": exc.get("source"),
                "trace_tier": (s.get("target_exclusion") or {}).get("trace_tier"),
                "external_mask": (s.get("oracle") or {}).get("external_mask") if isinstance(s.get("oracle"), dict) else None,
                "identity_memory_forgot": s.get("identity_memory_forgot"),
                "profile_ms": s.get("profile_ms"),
            })
        if steps != list(range(steps[0], steps[0] + n)):
            raise RuntimeError(f"{stem}: non-consecutive t_step {steps[:5]}...")
        arrays["meta_json"] = np.asarray(json.dumps(meta))
        np.savez_compressed(out / f"{stem}.npz", **arrays)
        index.append({"stem": stem, "n_calls": n, "first_chunk": chunks[pos].name, "t_step0": steps[0],
                      "suite": row["suite"], "task_id": row["task_id"], "episode_idx": row["episode_idx"]})
        pos += n
    (out / "index.json").write_text(json.dumps({"run": str(run), "episodes": index}, indent=1))
    print(f"{run.name}: {len(index)} episodes, {pos} calls -> {out}")


if __name__ == "__main__":
    main()
