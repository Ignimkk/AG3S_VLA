#!/usr/bin/env python3
"""Action-query -> image attention of every (layer, head) of pi0.5 for recorded LIBERO / SafeLIBERO episodes (GPU, offline).

Action-head selection experiment (outputs/2026-11-13_action_head_intent_selection/README.md). For every policy call of every
episode of the given runs, the request is rebuilt from the episode npz exactly as the client sends it (the same path as
paper/tools/identity_centering/extract_patch_hidden.py: `attention_audit.client_images`, state = `policy_state[k]`, prompt =
`task_description`), and V11AB's attention path is run: `AttentionSampler.attention` (return_attn_probs copy of the
checkpoint, Gaussian start noise with seed 0, 10 Euler steps) at denoise step 0 -- the step V11AB and the served
`action:last:L8H2` cell read. The [L=18, H=8, action_tokens=10, 768 image keys] block is pooled over the action tokens with
`last` (V11AB) and `mean`, and stored as float16.

Output per episode: <out>/<run tag>/<stem>.npz with last, mean [n_calls, 18, 8, 768] float16, obs_index, call_k.

usage:
  source scripts/setup/env.sh
  python3 scripts/setup/gpu_lock.py shared --est-gib 24 --tag ahs-attn -- \
      .venv-openpi-live/bin/python paper/tools/action_head_select/extract_action_attention.py OUT RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path("/mnt/dev/AG3S_VLA")
sys.path.insert(0, str(ROOT))
CHECKPOINT = "/mnt/dev/AG3S_VLA-storage/checkpoints/panda/pi05_libero"
CONFIG = "pi05_libero"
DENOISE_STEP = 0
NOISE_SEED = 0
NUM_DENOISE = 10


def requests_of(ep_npz: pathlib.Path, prompt: str):
    from benchmark.runners.attention_audit import client_images

    with np.load(ep_npz) as z:
        chunk_t, state = z["chunk_t"].astype(int), z["policy_state"]
        a, w = z["obs_agentview_image"], z["obs_robot0_eye_in_hand_image"]
        for k, t in enumerate(chunk_t):
            img, wrist = client_images(a[t], w[t], 224)
            yield k, int(t), {"observation/image": img, "observation/wrist_image": wrist,
                              "observation/state": np.asarray(state[k]), "prompt": prompt}


def episodes_meta(run: pathlib.Path) -> dict:
    out = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[f"{r['suite']}_t{r['task_id']}_e{r['episode_idx']}"] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--limit-episodes", type=int, default=None, help="smoke: only the first N episodes of each run")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import jax

    from AG3S.adapters.panda.attention import PandaAttentionReader
    from AG3S.ag3s.experiments.sources.pi05_attention import AGGREGATIONS, load_policy

    rec = {"started": time.strftime("%F %T %Z"), "argv": sys.argv, "jax_devices": [str(d) for d in jax.devices()],
           "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "gpu_lock_mode": os.environ.get("AG3S_GPU_LOCK_MODE"), "checkpoint": CHECKPOINT, "config": CONFIG,
           "denoise_step": DENOISE_STEP, "noise_seed": NOISE_SEED, "num_denoise_steps": NUM_DENOISE,
           "pools": ["last", "mean"], "keys": "768 image tokens (head 0..255, left_wrist 256..511, right_wrist pad 512..767)"}
    if jax.default_backend() != "gpu":
        raise SystemExit(f"expected a GPU backend, got {jax.devices()}")
    t0 = time.perf_counter()
    policy = load_policy(CONFIG, CHECKPOINT)
    reader = PandaAttentionReader(policy, num_denoise_steps=NUM_DENOISE, noise_seed=NOISE_SEED)
    rec["load_s"] = time.perf_counter() - t0
    secs, done, v11ab_check = [], [], []
    for run_s in args.runs:
        run = pathlib.Path(run_s)
        tag = run.name.split("_", 2)[2]
        meta = episodes_meta(run)
        for n_ep, (stem, r) in enumerate(sorted(meta.items())):
            if args.limit_episodes is not None and n_ep >= args.limit_episodes:
                break
            ep = run / "episodes" / f"{stem}.npz"
            target = out / tag / f"{stem}.npz"
            if not ep.exists() or target.exists():
                continue
            cols = {k: [] for k in ("last", "mean", "obs_index", "call_k")}
            for k, t, req in requests_of(ep, r["task_description"]):
                s = time.perf_counter()
                block = reader.sampler.attention(reader.observation(req), [DENOISE_STEP], noise_seed=NOISE_SEED)[DENOISE_STEP]
                block = np.asarray(block, np.float32)              # [L, H, action_tokens, 768]
                secs.append(time.perf_counter() - s)
                last = AGGREGATIONS["last"](block)
                cols["last"].append(last.astype(np.float16))
                cols["mean"].append(AGGREGATIONS["mean"](block).astype(np.float16))
                cols["obs_index"].append(t)
                cols["call_k"].append(k)
                if len(v11ab_check) < 2:                             # same pass as the served V11AB read-out
                    ref = reader.read(req, full=False, with_feature=False)["cell_tokens"]
                    v11ab_check.append(float(np.abs(ref - last[8, 2]).max()))
            target.parent.mkdir(exist_ok=True)
            with open(target, "xb") as f:
                np.savez(f, last=np.stack(cols["last"]), mean=np.stack(cols["mean"]),
                         obs_index=np.asarray(cols["obs_index"]), call_k=np.asarray(cols["call_k"]))
            done.append(f"{tag}/{stem}")
            print(f"{tag[:40]} {stem} calls={len(cols['call_k'])}", flush=True)
    rec.update({"ended": time.strftime("%F %T %Z"), "episodes": len(done), "requests": len(secs),
                "request_s_median": float(np.median(secs)) if secs else None,
                "v11ab_cell_max_abs_diff": v11ab_check, "done": done})
    (out / f"extract_record_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("episodes", "requests", "request_s_median", "v11ab_cell_max_abs_diff")}))


if __name__ == "__main__":
    main()
