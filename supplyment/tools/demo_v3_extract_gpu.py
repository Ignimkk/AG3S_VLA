#!/usr/bin/env python3
"""v3 GPU step of the Sec. 3.2 / 3.3 demo: per recorded SafeLIBERO request, the action-query attention of the unit the
head-selection criterion picks (`last:L12H3`, denoise step 0) and of `last:L8H2` (for a check against the recorded map),
plus, for one occlusion episode, the prefix residual after block 8 (768 image rows) used by Eq. (6).

Reuses the existing tooling unchanged:
  * request rebuild = paper/tools/action_head_select/extract_action_attention.py `requests_of` (client_images, policy_state,
    task_description)
  * attention block = `PandaAttentionReader.sampler.attention` (noise seed 0, 10 Euler steps, step 0), pooled with
    `AGGREGATIONS["last"]`  -> [18, 8, 768]
  * residual = `attention_source.JaxPrefixBackend.resid_l8` (the confidence gate's feature)

usage (GPU, shared lock):
  source scripts/setup/env.sh
  python3 scripts/setup/gpu_lock.py shared --est-gib 24 --tag supp-v3 -- \
      .venv-openpi-live/bin/python supplyment/tools/demo_v3_extract_gpu.py OUT_NPZ
"""
from __future__ import annotations

import json, os, pathlib, sys, time

import numpy as np

ROOT = pathlib.Path("/mnt/dev/AG3S_VLA")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "supplyment/tools"))
sys.path.insert(0, str(ROOT / "paper/tools/action_head_select"))
CHECKPOINT = "/mnt/dev/AG3S_VLA-storage/checkpoints/panda/pi05_libero"
CONFIG = "pi05_libero"
UNITS = {"L12H3": (12, 3), "L8H2": (8, 2)}


def request_list():
    """(cell, stem, call, tag) for random-40, tuning-20, named samples and the whole pre-grasp occlusion episode."""
    import demo_surface_graph as D
    import demo_surface_graph_v2 as V

    P = V.pool()
    out = [(t["cell"], t["stem"], t["call"], "random") for t in P[:40]]
    out += [(t["cell"], t["stem"], t["call"], "tuning") for t in P[40:60]]
    tags = [json.loads(l) for l in open(f"{D.GT}/tags.jsonl")]
    pick = D.select_requests(tags)
    for cat, (t, _) in pick.items():
        if t is not None:
            out.append((t["cell"], t["stem"], t["call"], cat))
    t = pick["occluded"][0]
    ep = [x for x in tags if x["cell"] == t["cell"] and x["stem"] == t["stem"]]
    held = [x["call"] for x in ep if x["target_held"]]
    fh = min(held) if held else max(x["call"] for x in ep) + 1
    for k in range(fh):
        out.append((t["cell"], t["stem"], k, "occ_seq"))
    return out, (t["cell"], t["stem"], fh)


def main():
    out_path = pathlib.Path(sys.argv[1])
    import jax

    if jax.default_backend() != "gpu":
        raise SystemExit(f"expected a GPU backend, got {jax.devices()}")
    import demo_surface_graph as D
    from extract_action_attention import requests_of
    from AG3S.adapters.panda.attention import PandaAttentionReader
    from AG3S.ag3s.experiments.sources.pi05_attention import AGGREGATIONS, load_policy
    from AG3S.trajopt.attention_source import JaxPrefixBackend
    from openpi.models import model as _model

    reqs, occ = request_list()
    t0 = time.perf_counter()
    policy = load_policy(CONFIG, CHECKPOINT)
    reader = PandaAttentionReader(policy, num_denoise_steps=10, noise_seed=0)
    backend = JaxPrefixBackend(reader.sampler, noise_seed=0)
    load_s = time.perf_counter() - t0
    cache, rows = {}, []
    att = {u: [] for u in UNITS}
    resid_keys, resid = [], []
    secs = []
    for cell, stem, k, tag in reqs:
        key = (cell, stem)
        if key not in cache:
            d = D.run_dir(cell)
            prompt = next(e["task_description"] for e in map(json.loads, open(f"{d}/episodes.jsonl"))
                          if f"{e['suite']}_t{e['task_id']}_e{e['episode_idx']}" == stem)
            cache[key] = {kk: (t, r) for kk, t, r in requests_of(pathlib.Path(f"{d}/episodes/{stem}.npz"), prompt)}
        obs_t, req = cache[key][k]
        s = time.perf_counter()
        mobs = reader.observation(req)
        block = np.asarray(reader.sampler.attention(mobs, [0], noise_seed=0)[0], np.float32)   # [L, H, A, 768]
        last = AGGREGATIONS["last"](block)                                                      # [L, H, 768]
        for u, (l, h) in UNITS.items():
            att[u].append(last[l, h].astype(np.float32))
        if tag == "occ_seq":
            r = backend.resid_l8(_model.preprocess_observation(None, mobs, train=False))
            resid.append(r.astype(np.float16)); resid_keys.append(k)
        secs.append(time.perf_counter() - s)
        rows.append(dict(cell=cell, stem=stem, call=int(k), tag=tag, obs_index=int(obs_t)))
        print(cell, stem, k, tag, f"{secs[-1]:.2f}s", flush=True)
    np.savez(out_path, **{f"att_{u}": np.stack(v) for u, v in att.items()},
             resid_l8=np.stack(resid) if resid else np.zeros((0, 768, 2048), np.float16),
             resid_call=np.asarray(resid_keys), meta=json.dumps(dict(
                 rows=rows, occ_episode=occ, checkpoint=CHECKPOINT, config=CONFIG, units=UNITS, pool="last",
                 denoise_step=0, noise_seed=0, load_s=load_s, request_s_median=float(np.median(secs)),
                 started_ended=[time.strftime("%F %T")], jax_devices=[str(x) for x in jax.devices()])))
    print("done", len(rows), "requests; resid", len(resid), "load_s", round(load_s, 1))


if __name__ == "__main__":
    main()
