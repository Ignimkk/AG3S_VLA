"""``extract_pred.py`` format from an ``x_request_replay.py`` run (rows B; also A replays).

Replay layout: ``calls/<cell>/<stem>.jsonl`` (one row per call: ``call``, ``obs_index``, ``chunk_file``) and
``constraints/run_0000/chunk_NNNNN.npz``. Writes ``<out>/<cell>/<stem>.npz`` with ``call_obs_index``,
``target_points_<k>``, ``removed_ijk_<k>`` / ``origin_<k>`` / ``vs_<k>``, ``meta_json``. The cell name is mapped to
the A extraction's naming (``spatial-LI`` ...).

Usage: .venv-ag3s/bin/python experiments/segmentation/grounding_eval/extract_pred_replay.py --run <replay run> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args()
    n_ep = n_call = 0
    for cf in sorted((a.run / "calls").glob("*/*.jsonl")):
        m = re.match(r"([a-z]+)-(L[I]+)", cf.parent.name)
        cell = f"{m.group(1)}-{m.group(2)}"
        stem = cf.stem
        rows = [json.loads(l) for l in cf.read_text().splitlines() if l.strip()]
        rows.sort(key=lambda r: r["call"])
        if [r["call"] for r in rows] != list(range(len(rows))):
            raise RuntimeError(f"{cf}: calls not 0..n-1")
        arrays = {"call_obs_index": np.asarray([r["obs_index"] for r in rows], np.int64)}
        meta = []
        for k, r in enumerate(rows):
            with np.load(a.run / r["chunk_file"], allow_pickle=True) as z:
                s = json.loads(str(z["summary_json"]))
                if "target_free_removed_ijk" in z.files:
                    arrays[f"removed_ijk_{k}"] = z["target_free_removed_ijk"].astype(np.int16)
                    arrays[f"origin_{k}"] = z["target_free_trace_origin"].astype(np.float64)
                    arrays[f"vs_{k}"] = np.asarray(z["target_free_trace_voxel_size"], np.float64)
                if "target_points" in z.files:
                    arrays[f"target_points_{k}"] = z["target_points"].astype(np.float32)
            man = s.get("manipulated") or {}
            meta.append({"k": k, "status": s.get("status"), "has_target": s.get("has_target"),
                         "manipulated_id": man.get("id"), "manipulated_state": man.get("state"),
                         "t_server_ms": r.get("t_server_ms")})
        arrays["meta_json"] = np.asarray(json.dumps(meta))
        (a.out / cell).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out / cell / f"{stem}.npz", **arrays)
        n_ep += 1; n_call += len(rows)
    print(f"{a.run.name}: {n_ep} episodes, {n_call} calls -> {a.out}")


if __name__ == "__main__":
    main()
