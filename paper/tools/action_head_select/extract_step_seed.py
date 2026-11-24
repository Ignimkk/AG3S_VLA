#!/usr/bin/env python3
"""Action-query -> image attention at denoise steps {0, 4, 9} for noise seeds 0..7, plus each seed's final action chunk (GPU).

Pre-registered in outputs/2026-11-13_action_head_intent_selection/README.md §9. Same request rebuild as
extract_action_attention.py. Per call: one prefix pass (`AttentionSampler._jit_prefix`), then for every seed the 10-step Euler
loop of `AttentionSampler._sample` (same `_jit_suffix`, same Gaussian start `normal(key(seed), (1, H, D))`, same dt and time),
keeping the attention of the wanted steps and the final x_0, which goes through the policy's own `_output_transform` (the path
`Policy.infer` takes) to give the [10, 7] chunk that this seed would have sent.

Slot "replay" (README §9.7): the noise the serving policy itself drew. The client sends `policy_seed` on the first call of an
episode; `SeededPolicy` re-keys `Policy._rng = jax.random.key(seed)` and every `Policy.infer` then does
`_rng, sample_rng = split(_rng)`; `Pi0.sample_actions` draws `normal(sample_rng, (1, H, D))`. Replaying that chain per call
gives the executed sample, checked against `actions_policy`.

Output:
  <out>/s{step}-seed{k}/<run tag>/<stem>.npz   last, mean [n_calls, 18, 8, 768] f16, obs_index, call_k  (analyze.py format)
  <out>/s{step}-replay/<run tag>/<stem>.npz    same, with the replayed serving noise
  <out>/actions/<run tag>/<stem>.npz           actions [n_calls, 9, 10, 7] f32 (slots 0..7 = seeds, 8 = replay), obs_index, call_k

usage:
  source scripts/setup/env.sh
  python3 scripts/setup/gpu_lock.py shared --est-gib 24 --tag ahs-step -- \
      .venv-openpi-live/bin/python paper/tools/action_head_select/extract_step_seed.py OUT REF_FEAT RUN_DIR [RUN_DIR ...]
  REF_FEAT = the step-0 / seed-0 features of extract_action_attention.py (checked against, abort on mismatch)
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

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_action_attention import CHECKPOINT, CONFIG, NUM_DENOISE, ROOT, episodes_meta, requests_of  # noqa: E402

STEPS = (0, 4, 9)
SEEDS = tuple(range(8))
SLOTS = SEEDS + ("replay",)
CHECK_TOL = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("ref_feat")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--limit-episodes", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop cleanly at the next episode boundary after this wall time (the GPU window is shared); "
                         "a rerun skips finished episodes")
    args = ap.parse_args()
    out, ref_feat = pathlib.Path(args.out), pathlib.Path(args.ref_feat)
    out.mkdir(parents=True, exist_ok=True)

    import jax
    import jax.numpy as jnp

    from AG3S.ag3s.experiments.sources.pi05_attention import AGGREGATIONS, AttentionSampler, load_policy
    from openpi.models import model as _model

    if jax.default_backend() != "gpu":
        raise SystemExit(f"expected a GPU backend, got {jax.devices()}")
    rec = {"started": time.strftime("%F %T %Z"), "argv": sys.argv,
           "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "gpu_lock_mode": os.environ.get("AG3S_GPU_LOCK_MODE"), "checkpoint": CHECKPOINT, "config": CONFIG,
           "steps": STEPS, "seeds": SEEDS, "slots": [str(x) for x in SLOTS], "num_denoise_steps": NUM_DENOISE}
    t0 = time.perf_counter()
    policy = load_policy(CONFIG, CHECKPOINT)
    sampler = AttentionSampler(policy._model, num_steps=NUM_DENOISE)  # noqa: SLF001
    rec["load_s"] = time.perf_counter() - t0
    H, D = sampler._action_horizon, sampler._action_dim  # noqa: SLF001
    dt = -1.0 / NUM_DENOISE
    noise = {k: jax.random.normal(jax.random.key(k), (1, H, D), jnp.float32) for k in SEEDS}

    def replay_noise(ep_calls_jsonl, n_calls):
        seeds = [json.loads(l).get("policy_seed") for l in open(ep_calls_jsonl) if l.strip()]
        assert len(seeds) == n_calls and seeds[0] is not None and all(x is None for x in seeds[1:]), ep_calls_jsonl
        rng, out = jax.random.key(int(seeds[0])), []
        for _ in range(n_calls):
            rng, sr = jax.random.split(rng)
            out.append(jax.random.normal(sr, (1, H, D)))
        return out, int(seeds[0])
    secs, done, checks = [], [], []
    tim = {"prefix_ms": [], "suffix_ms": [], "probs_to_host_ms": []}   # cost model for the copy vs. single-pass question

    for run_s in args.runs:
        run = pathlib.Path(run_s)
        tag = run.name.split("_", 2)[2]
        for n_ep, (stem, r) in enumerate(sorted(episodes_meta(run).items())):
            if args.limit_episodes is not None and n_ep >= args.limit_episodes:
                break
            if args.max_minutes is not None and time.perf_counter() - t0 > 60 * args.max_minutes:
                rec["stopped_at_budget"] = True
                break
            ep = run / "episodes" / f"{stem}.npz"
            act_path = out / "actions" / tag / f"{stem}.npz"
            if not ep.exists() or act_path.exists():
                continue
            cols = {(s, k): {"last": [], "mean": []} for s in STEPS for k in SLOTS}
            with np.load(ep) as z:
                n_calls = len(z["chunk_t"])
            rnoise, ep_seed = replay_noise(run / "episodes" / f"{stem}_calls.jsonl", n_calls)
            acts, obs_index, call_k = [], [], []
            for kc, t, req in requests_of(ep, r["task_description"]):
                st = time.perf_counter()
                inputs = policy._input_transform(dict(req))  # noqa: SLF001
                state_unbatched = inputs["state"]
                obs = _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs))
                obs = _model.preprocess_observation(None, obs, train=False)
                tp = time.perf_counter()
                kv, prefix_mask = sampler._jit_prefix(sampler._state, obs)  # noqa: SLF001
                jax.block_until_ready(kv)
                tim["prefix_ms"].append(1e3 * (time.perf_counter() - tp))
                per_seed = []
                for k in SLOTS:
                    x_t = rnoise[kc] if k == "replay" else noise[k]
                    tm = jnp.asarray(1.0, jnp.float32)
                    for step in range(NUM_DENOISE):
                        ts = time.perf_counter()
                        v_t, probs = sampler._jit_suffix(sampler._state, obs, x_t, tm, kv, prefix_mask)  # noqa: SLF001
                        if k == 0 and step == 1:                         # a step whose probs are not copied
                            jax.block_until_ready(v_t)
                            tim["suffix_ms"].append(1e3 * (time.perf_counter() - ts))
                        if step in STEPS:
                            th = time.perf_counter()
                            block = np.asarray(probs, np.float32)            # [L, H, action_tokens, 768]
                            if k == 0 and step == 0:
                                tim["probs_to_host_ms"].append(1e3 * (time.perf_counter() - th))
                            cols[(step, k)]["last"].append(AGGREGATIONS["last"](block).astype(np.float16))
                            cols[(step, k)]["mean"].append(AGGREGATIONS["mean"](block).astype(np.float16))
                        x_t = x_t + dt * v_t
                        tm = tm + dt
                    o = policy._output_transform({"state": np.asarray(state_unbatched),  # noqa: SLF001
                                                  "actions": np.asarray(x_t[0])})
                    per_seed.append(np.asarray(o["actions"], np.float32))
                acts.append(np.stack(per_seed))
                obs_index.append(t)
                call_k.append(kc)
                secs.append(time.perf_counter() - st)
            # step-0 / seed-0 must equal the earlier extraction (the analysis it is compared with)
            ref = ref_feat / tag / f"{stem}.npz"
            if ref.exists():
                with np.load(ref) as z:
                    diff = float(np.abs(z["last"].astype(np.float32)
                                        - np.stack(cols[(0, 0)]["last"]).astype(np.float32)).max())
                checks.append({"ep": f"{tag[-30:]}/{stem}", "max_abs_diff": diff})
                if diff > CHECK_TOL:
                    raise SystemExit(f"step0/seed0 mismatch {diff} on {stem}; stopping (README §9.2)")
            for (s, k), c in cols.items():
                p = out / (f"s{s}-replay" if k == "replay" else f"s{s}-seed{k}") / tag / f"{stem}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "xb") as f:
                    np.savez(f, last=np.stack(c["last"]), mean=np.stack(c["mean"]),
                             obs_index=np.asarray(obs_index), call_k=np.asarray(call_k))
            act_path.parent.mkdir(parents=True, exist_ok=True)
            with open(act_path, "xb") as f:
                np.savez(f, actions=np.stack(acts), obs_index=np.asarray(obs_index), call_k=np.asarray(call_k),
                         episode_policy_seed=ep_seed)
            done.append(f"{tag}/{stem}")
            print(f"{time.strftime('%T')} {tag[:40]} {stem} calls={len(call_k)} "
                  f"s/call={np.median(secs[-len(call_k):]):.2f} check={checks[-1]['max_abs_diff'] if checks else None}",
                  flush=True)
    rec.update({"ended": time.strftime("%F %T %Z"), "episodes": len(done), "requests": len(secs),
                "request_s_median": float(np.median(secs)) if secs else None,
                "timing_median_ms": {k: float(np.median(v)) for k, v in tim.items() if v},
                "timing_note": "shared GPU; prefix and one suffix step synchronised with block_until_ready; probs_to_host = step-0 suffix compute (not pre-synchronised) + device->host copy of the full [18,8,10,768] block", "step0_seed0_check": checks, "done": done})
    (out / f"extract_record_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("episodes", "requests", "request_s_median")}))


if __name__ == "__main__":
    main()
