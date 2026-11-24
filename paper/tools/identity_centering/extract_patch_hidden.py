#!/usr/bin/env python3
"""Per-patch pi0.5 prefix hidden states of the agentview camera for recorded LIBERO episodes (GPU, offline, shared lock).

Identity-centering experiment (outputs/2026-11-13_identity_centering_offline/README.md). For every policy call of every
episode of the given runs, the request is rebuilt from the episode npz exactly as the client sends it (the ST1 path,
`experiments/segmentation/stage_track/p3_extract_hidden.py` on wip/stage-track: `attention_audit.client_images`, 180 deg
rotation + resize_with_pad 224, state = `policy_state[k]`, prompt = `task_description`), put through
`policy._input_transform`, and one jitted prefix pass returns the Gemma residual stream rows of the agentview tokens
(prefix rows 0..255) at the layers in LAYERS (index convention of `pi05_hidden`: h_0 = input embedding).

Output per episode: <out>/<run tag>/<stem>.npz with h{L} [n_calls, 256, 2048] float16, obs_index, call_k.

usage:
  source scripts/setup/env.sh
  python3 scripts/setup/gpu_lock.py shared --est-gib 24 --tag idc-hidden -- \
      .venv-openpi-live/bin/python paper/tools/identity_centering/extract_patch_hidden.py OUT RUN_DIR [RUN_DIR ...]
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
LAYERS = (4, 8, 12)
AGENT = (0, 256)


def build_extractor(model):
    import jax
    import jax.numpy as jnp

    from AG3S.ag3s.experiments.sources.pi05_hidden import HiddenExtractor

    class Extractor(HiddenExtractor):
        def _feat(self, state, obs):
            from openpi.models import model as _model
            from openpi.models.pi0 import make_attn_mask

            m = self._nnx.merge(self._graphdef, state)
            obs = _model.preprocess_observation(None, obs, train=False)
            tokens, mask, ar_mask = m.embed_prefix(obs)
            attn = make_attn_mask(mask, ar_mask)
            positions = jnp.cumsum(mask, axis=1) - 1
            (_, _), _kv, hidden = m.PaliGemma.llm([tokens, None], mask=attn, positions=positions)
            h = hidden[:, 0]                                   # (L+1, T, D)
            return jnp.stack([h[l, AGENT[0]:AGENT[1]] for l in LAYERS]).astype(jnp.float16)

        def features(self, obs):
            from openpi.shared import array_typing as at

            with at.disable_typechecking():
                if getattr(self, "_fc", None) is None:
                    t0 = time.perf_counter()
                    self._fc = jax.jit(self._feat).lower(self._state, obs).compile()
                    self.feat_compile_s = time.perf_counter() - t0
                out = self._fc(self._state, obs)
            return np.asarray(jax.block_until_ready(out))

    return Extractor(model)


def observation(policy, request):
    import jax
    import jax.numpy as jnp

    from openpi.models import model as _model

    inputs = policy._input_transform(dict(request))  # noqa: SLF001
    return _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs))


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
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import jax

    from AG3S.ag3s.experiments.sources.pi05_hidden import load_hidden_policy

    rec = {"started": time.strftime("%F %T %Z"), "argv": sys.argv, "jax_devices": [str(d) for d in jax.devices()],
           "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "gpu_lock_mode": os.environ.get("AG3S_GPU_LOCK_MODE"), "checkpoint": CHECKPOINT, "config": CONFIG,
           "layers": list(LAYERS), "tokens": "agentview rows 0..255"}
    if jax.default_backend() != "gpu":
        raise SystemExit(f"expected a GPU backend, got {jax.devices()}")
    t0 = time.perf_counter()
    policy, _ = load_hidden_policy(CONFIG, CHECKPOINT)
    ex = build_extractor(policy._model)  # noqa: SLF001
    rec["load_s"] = time.perf_counter() - t0
    secs, n_req, done = [], 0, []
    for run_s in args.runs:
        run = pathlib.Path(run_s)
        tag = run.name.split("_", 2)[2]
        meta = episodes_meta(run)
        for stem, r in sorted(meta.items()):
            ep = run / "episodes" / f"{stem}.npz"
            target = out / tag / f"{stem}.npz"
            if not ep.exists() or target.exists():
                continue
            cols = {k: [] for k in ("h", "obs_index", "call_k")}
            for k, t, req in requests_of(ep, r["task_description"]):
                s = time.perf_counter()
                cols["h"].append(ex.features(observation(policy, req)))
                secs.append(time.perf_counter() - s)
                cols["obs_index"].append(t)
                cols["call_k"].append(k)
            H = np.stack(cols["h"])                            # (n, len(LAYERS), 256, 2048)
            if not np.isfinite(H.astype(np.float32)).all():
                raise SystemExit(f"{tag}/{stem}: non-finite hidden (float16 overflow?)")
            target.parent.mkdir(exist_ok=True)
            with open(target, "xb") as f:
                np.savez(f, **{f"h{l}": H[:, i] for i, l in enumerate(LAYERS)},
                         obs_index=np.asarray(cols["obs_index"]), call_k=np.asarray(cols["call_k"]))
            n_req += len(cols["call_k"])
            done.append(f"{tag}/{stem}")
            print(f"{tag} {stem} {len(cols['call_k'])} req, {np.median(secs) * 1e3:.1f} ms/req", flush=True)
    rec.update({"finished": time.strftime("%F %T %Z"), "episodes": done, "requests": n_req,
                "feat_compile_s": getattr(ex, "feat_compile_s", None),
                "ms_per_request_median": float(np.median(secs) * 1e3) if secs else None})
    (out / "extract_record.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
