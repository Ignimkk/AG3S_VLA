#!/usr/bin/env python3
"""B2 (README §10): GPU check of FWDATT in-pass attention (worktree wip/fwd-attn, c4317ae6) on the real pi05_libero checkpoint.

For every pool-L policy call (765, LIBERO spatial libero9s7-9 V11AB runs), the request is rebuilt as the client sent it and the
policy RNG is replayed from the episode's `policy_seed` (SeededPolicy re-keys `Policy._rng = key(seed)` on the first call; each
`Policy.infer` splits it). Then, in this one process:
  ref  = Policy.infer(req)                         -- the served path (openpi sample_actions)
  inp  = InpassSampler.infer(req), same RNG state  -- FWDATT: chunk + step-0 cell from one sampling
and we report
  A1 |ref - inp|               same process: what the different compiled program alone moves (GPU rounding)
  A2 |ref - actions_policy|    this process vs the recorded server process: the restart / cross-process baseline
  A3 |inp - actions_policy|
  R  RNG state after inp == after ref
  T1 inp cell (L12H3, last action token) vs E-A s0-replay `last[:, 12, 3]` (float16 store)
  T2 same for L8H2 (a second sampler, first N_L8H2 calls)
Timing on the first N_TIME calls (block_until_ready, shared GPU, medians):
  t_ref (serving alone) · t_copy10 (current V11AB copy: prefix + 10 suffix + host copy, noise seed 0)
  t_copy1 (copy stopped at step 0: prefix + 1 suffix + host copy; = KNOWS AttentionTap-style recompute cost) · t_inp
usage (GPU, shared lock):
  .venv-openpi-live/bin/python paper/tools/action_head_select/b2_inpass_verify.py OUT EA_FEAT RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_action_attention import CHECKPOINT, CONFIG, NUM_DENOISE, ROOT, episodes_meta, requests_of  # noqa: E402

WT = pathlib.Path("/mnt/dev/AG3S_VLA-wt-fwdattn")
N_TIME, N_L8H2 = 100, 120


def load_inpass():
    p = WT / "AG3S/trajopt/inpass_attention.py"
    spec = importlib.util.spec_from_file_location("fwdatt_inpass_attention", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert pathlib.Path(m.__file__).resolve() == p.resolve()
    return m, hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("ea_feat")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--max-minutes", type=float, default=15.0)
    a = ap.parse_args()
    out, ea = pathlib.Path(a.out), pathlib.Path(a.ea_feat)
    out.mkdir(parents=True, exist_ok=True)

    import jax
    import jax.numpy as jnp

    from AG3S.ag3s.experiments.sources.pi05_attention import AttentionSampler
    from openpi.models import model as _model
    from openpi.policies import policy_config as _pc
    from openpi.shared import download
    from openpi.training import config as _config

    if jax.default_backend() != "gpu":
        raise SystemExit(f"expected GPU, got {jax.devices()}")
    t0 = time.perf_counter()
    inp_mod, inp_sha = load_inpass()
    cfg = _config.get_config(CONFIG)
    policy = _pc.create_trained_policy(cfg, download.maybe_download(CHECKPOINT))      # the served model: no attn probs
    inp = inp_mod.InpassSampler(policy, cfg.model, layer=12, head=3)
    inp82 = inp_mod.InpassSampler(policy, cfg.model, layer=8, head=2)
    attn_model = inp._nnx.merge(inp._attn_graphdef, inp._state)                     # same arrays, probs on (copy-path cost)
    copy = AttentionSampler(attn_model, num_steps=NUM_DENOISE)
    rec = {"started": time.strftime("%F %T %Z"), "argv": sys.argv, "load_s": time.perf_counter() - t0,
           "git_head_main": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "git_head_worktree": subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "inpass_sha256": inp_sha, "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}

    A1, A2, A3, R, T1, T2, n_call = [], [], [], [], [], [], 0
    tim = {"ref": [], "copy10": [], "copy1": [], "inp": []}
    stopped = False
    for run_s in a.runs:
        run = pathlib.Path(run_s)
        tag = run.name.split("_", 2)[2]
        for stem, r in sorted(episodes_meta(run).items()):
            if time.perf_counter() - t0 > 60 * a.max_minutes:
                stopped = True
                break
            ep = run / "episodes" / f"{stem}.npz"
            calls = [json.loads(l) for l in open(run / "episodes" / f"{stem}_calls.jsonl") if l.strip()]
            seed = calls[0]["policy_seed"]
            assert seed is not None and all(c.get("policy_seed") is None for c in calls[1:])
            pol = np.load(run / "episodes" / f"{stem}_calls.npz")["actions_policy"]
            with np.load(ea / "s0-replay" / tag / f"{stem}.npz") as z:
                ea_last = z["last"].astype(np.float32)                                  # [n, 18, 8, 768]
            policy._rng = jax.random.key(int(seed))                                      # SeededPolicy.reseed
            for k, t, req in requests_of(ep, r["task_description"]):
                r0 = policy._rng
                ts = time.perf_counter()
                ref = policy.infer(dict(req))
                jax.block_until_ready(policy._rng)
                t_ref = time.perf_counter() - ts
                r1 = policy._rng
                policy._rng = r0
                ts = time.perf_counter()
                o, cell = inp.infer(dict(req))
                t_inp = time.perf_counter() - ts
                R.append(bool(np.array_equal(jax.random.key_data(policy._rng), jax.random.key_data(r1))))
                policy._rng = r1
                a_ref, a_inp = np.asarray(ref["actions"], np.float64), np.asarray(o["actions"], np.float64)
                A1.append(float(np.abs(a_ref - a_inp).max()))
                A2.append(float(np.abs(a_ref - pol[k]).max()))
                A3.append(float(np.abs(a_inp - pol[k]).max()))
                T1.append(float(np.abs(cell[-1] - ea_last[k, 12, 3]).max()))
                if n_call < N_L8H2:
                    rs = policy._rng
                    policy._rng = r0
                    _, cell82 = inp82.infer(dict(req))
                    policy._rng = rs
                    T2.append(float(np.abs(cell82[-1] - ea_last[k, 8, 2]).max()))
                if n_call < N_TIME:
                    obs = _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None, ...],
                                                                    policy._input_transform(dict(req))))
                    ts = time.perf_counter()
                    copy.attention(obs, [0], noise_seed=0)                              # prefix + 10 suffix + host copy
                    t_copy10 = time.perf_counter() - ts
                    ts = time.perf_counter()
                    po = _model.preprocess_observation(None, obs, train=False)
                    kv, pm = copy._jit_prefix(copy._state, po)
                    x = jax.random.normal(jax.random.key(0), (1, inp._ah, inp._ad))
                    _, probs = copy._jit_suffix(copy._state, po, x, jnp.asarray(1.0, jnp.float32), kv, pm)
                    np.asarray(probs)
                    t_copy1 = time.perf_counter() - ts
                    for key, v in (("ref", t_ref), ("copy10", t_copy10), ("copy1", t_copy1), ("inp", t_inp)):
                        tim[key].append(1e3 * v)
                n_call += 1
            print(f"{time.strftime('%T')} {stem} n={n_call} A1max={max(A1):.2e} A2med={np.median(A2):.2e} "
                  f"T1max={max(T1):.2e}", flush=True)
        if stopped:
            break

    q = lambda x: {"n": len(x), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(np.max(x))}
    rec.update({"ended": time.strftime("%F %T %Z"), "calls": n_call, "stopped_at_budget": stopped,
                "A1_ref_vs_inpass_same_process": q(A1), "A2_ref_vs_recorded_server": q(A2), "A3_inpass_vs_recorded_server": q(A3),
                "A1_bit_equal_fraction": float(np.mean(np.asarray(A1) == 0.0)),
                "R_rng_same": {"n": len(R), "all": bool(all(R))},
                "T1_L12H3_inpass_vs_EA_replay": q(T1), "T2_L8H2_inpass_vs_EA_replay": q(T2) if T2 else None,
                "T_note": "E-A stores float16; values sit near 1/768, so max abs diff ~1e-4 is float16 rounding",
                "timing_ms_median": {k: float(np.median(v)) for k, v in tim.items() if v},
                "timing_n": {k: len(v) for k, v in tim.items()},
                "timing_note": "shared GPU; ref = Policy.infer (served); copy10 = current V11AB attention copy; copy1 = copy "
                               "stopped after step 0; inp = FWDATT one sampling (chunk + cell). Extra attention cost: "
                               "copy10 (current), copy1, inp - ref (FWDATT)"})
    (out / f"b2_record_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(rec, indent=1))
    np.savez(out / "b2_per_call.npz", A1=A1, A2=A2, A3=A3, T1=T1, T2=np.asarray(T2), R=R,
             **{f"t_{k}": np.asarray(v) for k, v in tim.items()})
    print(json.dumps({k: rec[k] for k in ("calls", "A1_ref_vs_inpass_same_process", "A2_ref_vs_recorded_server",
                                          "A3_inpass_vs_recorded_server", "R_rng_same", "T1_L12H3_inpass_vs_EA_replay",
                                          "timing_ms_median")}, indent=1))


if __name__ == "__main__":
    main()
