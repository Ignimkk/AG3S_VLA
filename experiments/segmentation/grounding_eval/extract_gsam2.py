"""Row C (Sec. 4.4 grounding): Grounded-SAM-2 per_frame masks on the recorded policy-call frames of Tab. 1 AG3S runs.

Same model / preset / prompt rule as the main ablation row 6 (``-m6``): provider ``grounded_sam2`` mode ``per_frame``
(``.cache/paper_baselines`` GDINO base + SAM 2.1 large), prompt = the instruction's noun phrase by the baselines' rule
(``wire_obs.target_phrase_from_instruction``), ``TargetQuery(prompt_mode="phrase")`` exactly as the sidecar does.
RGB = the recorded frame in the OpenCV pixel frame (``lift.opencv_rgb_from_raw``), so the mask is in the depth's
pixel frame and lifts with the same depth / K / T as every other row.

Output per episode ``<out>/<cell>/<stem>.npz``: ``call_obs_index``, ``mask_<cam>`` (n, H, W) bool (packbits along
the last axis: ``packed_<cam>`` + ``shape``), ``found_<cam>``, ``score_<cam>``, ``latency_ms`` (n,), ``prompt``.

Run (.venv-baselines, GPU under the shared lock)::

    source Baseline/paper_baselines/setup/paper_baselines_env.sh
    ( flock -w 3600 9 || exit 1; .venv-baselines/bin/python experiments/segmentation/grounding_eval/extract_gsam2.py \\
        --runs <run dir> ... --out outputs/2026-11-16_grounding_offline/pred/C_gsam2 ) 9>/tmp/ag3s-vla-gpu-validation.lock
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from Baseline.paper_baselines import lift as L  # noqa: E402
from Baseline.paper_baselines.closed_loop.wire_obs import target_phrase_from_instruction  # noqa: E402
from Baseline.paper_baselines.interface import TargetQuery, get_provider  # noqa: E402

CAMS = {"head": "obs_agentview_image", "left_wrist": "obs_robot0_eye_in_hand_image"}


def cell_of(run: pathlib.Path) -> str:
    m = re.search(r"tab1sdm-ag3s-sl-([a-z]+-L[I]+)-", run.name)
    return m.group(1) if m else run.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--limit-episodes", type=int, default=None)
    a = ap.parse_args()
    seg = get_provider("grounded_sam2", mode="per_frame")
    t0 = time.time(); n_done = 0
    for run in a.runs:
        cell = cell_of(run)
        od = a.out / cell
        od.mkdir(parents=True, exist_ok=True)
        rows = [json.loads(l) for l in (run / "episodes.jsonl").read_text().splitlines() if l.strip()]
        for r in rows[: a.limit_episodes]:
            stem = f"{r['suite']}_t{int(r['task_id'])}_e{int(r['episode_idx'])}"
            if (od / f"{stem}.npz").exists():
                continue
            prompt = target_phrase_from_instruction(r["task_description"])
            cobs = np.load(run / "episodes" / f"{stem}_calls.npz")["call_obs_index"]
            with np.load(run / "episodes" / f"{stem}.npz") as z:
                raw = {c: z[k] for c, k in CAMS.items()}
            out = {"call_obs_index": cobs, "prompt": np.asarray(str(prompt))}
            masks = {c: [] for c in CAMS}; found = {c: [] for c in CAMS}; score = {c: [] for c in CAMS}; lat = []
            seg.reset()
            for t in cobs.tolist():
                rgb = {c: L.opencv_rgb_from_raw(raw[c][t]) for c in CAMS}
                t1 = time.perf_counter()
                if prompt is None:
                    res = None
                else:
                    res = seg.predict(rgb, TargetQuery(instruction=prompt, target_phrase=prompt, prompt_mode="phrase"))
                lat.append((time.perf_counter() - t1) * 1000)
                for c in CAMS:
                    h, w = rgb[c].shape[:2]
                    if res is None:
                        masks[c].append(np.zeros((h, w), bool)); found[c].append(False); score[c].append(np.nan)
                    else:
                        masks[c].append(np.asarray(res[c].mask, bool)); found[c].append(bool(res[c].found))
                        score[c].append(np.nan if res[c].score is None else float(res[c].score))
            for c in CAMS:
                m = np.stack(masks[c])
                out[f"packed_{c}"] = np.packbits(m, axis=-1); out[f"shape_{c}"] = np.asarray(m.shape)
                out[f"found_{c}"] = np.asarray(found[c]); out[f"score_{c}"] = np.asarray(score[c])
            out["latency_ms"] = np.asarray(lat)
            np.savez_compressed(od / f"{stem}.npz", **out)
            n_done += len(cobs)
            print(f"{cell} {stem}: {len(cobs)} calls, prompt={prompt!r}, found head {np.mean(found['head']):.2f} "
                  f"wrist {np.mean(found['left_wrist']):.2f}, median {np.median(lat):.0f} ms; total {n_done} calls "
                  f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
