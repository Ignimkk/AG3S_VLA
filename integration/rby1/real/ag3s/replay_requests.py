"""Offline replay of saved real RB-Y1 requests through the bridge conversion into a running AG3S server (SDM, CPU side). 2026-11-18.

The bridge (`bridge_proxy.py`, default `--save-all`) stored every request it received as `ep<k>_requests/req<seq>.npz`
(policy images · state · prompt + raw/*). This script feeds a chosen sequence of them, in order, to `BridgePolicy` (the same
raw -> ag3s/* conversion, exec_feedback and episode logic the live bridge ran) whose upstream is the server under test.
The robot does not move: every request carries the observation recorded on 11-15, so the comparison between two server
configurations is per request (open loop), not a closed-loop outcome.

usage (worktree root; a server must be listening on --upstream-port):
  JAX_PLATFORMS=cpu /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python integration/rby1/real/ag3s/replay_requests.py \
      --log-dir outputs/2026-11-18_rby1_real_trail_carve/<arm> --upstream-port 8210 \
      --episode outputs/2026-11-15_rby1_real_ag3s/bridge_logs/ep001_requests:1-15 \
      --episode outputs/2026-11-15_rby1_real_ag3s/bridge_logs/ep002_requests:16-49 ...
Each --episode is `<dir>:<first>-<last>` (request seq numbers); its first request is sent with raw/reset = True.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bridge_proxy as bp  # noqa: E402
import obs_bridge as ob  # noqa: E402

log = logging.getLogger("replay")


def load_request(path: pathlib.Path) -> dict:
    z = np.load(path, allow_pickle=False)
    obs: dict = {"images": {}}
    for k in z.files:
        v = z[k]
        if k.startswith("images__"):
            obs["images"][k[len("images__"):]] = v
        elif k == "prompt":
            obs["prompt"] = str(v)
        else:
            obs[k.replace("__", "/")] = v
    return obs


def episodes(specs: list[str]) -> list[list[pathlib.Path]]:
    out = []
    for s in specs:
        d, rng = s.rsplit(":", 1)
        a, b = (int(x) for x in rng.split("-"))
        files = [pathlib.Path(d) / f"req{i:05d}.npz" for i in range(a, b + 1)]
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            raise SystemExit(f"missing requests: {missing[:3]} ...")
        out.append(files)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", action="append", required=True)
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, default=8210)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--calib", default=str(ob.DEFAULT_CALIB))
    ap.add_argument("--conf", default=None)
    ap.add_argument("--sgbm-scale", type=float, default=0.5)
    ap.add_argument("--sgbm-uniqueness", type=int, default=10, help="SGBM uniquenessRatio (bridge 와 같게; 기본 10)")
    ap.add_argument("--head-lr-check", action="store_true", help="head 좌우 시차 일관성 검사 (bridge 와 같게; 기본 off)")
    ap.add_argument("--hand", default=str(bp.ROOT / "integration/rby1/real/calib/results/hand_capsules_v6.json"))  # 2026-11-19: calib v6 짝
    ap.add_argument("--manipulators", nargs="*", default=["right"],
                    help="ag3s/active_manipulators (대상에 닿아도 되는 손). 2026-11-20: basket_left (왼손) 재생은 left")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from openpi_client import websocket_client_policy

    eps = episodes(a.episode)
    log_dir = pathlib.Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg = ob.load_config(a.calib, a.conf, letterbox=True, sgbm_scale=a.sgbm_scale, crop_box="default", drop_head_if_moved=True,
                         sgbm_uniqueness=a.sgbm_uniqueness, head_lr_check=a.head_lr_check)
    up = websocket_client_policy.WebsocketClientPolicy(host=a.upstream_host, port=a.upstream_port)
    pol = bp.BridgePolicy(up, cfg, log_dir, gap_s=1e9, phase="approach", manipulators=tuple(a.manipulators), on_error="raise",
                          save_first=False, hand=json.load(open(a.hand)), save_all=False)
    summary = []
    for k, files in enumerate(eps, 1):
        for j, f in enumerate(files):
            obs = load_request(f)
            obs["raw/reset"] = np.asarray(j == 0)
            t0 = time.perf_counter()
            out = pol.infer(obs)
            summary.append({"episode": k, "file": f"{f.parent.name}/{f.name}", "seq_sent": pol.seq,
                            "ms": round((time.perf_counter() - t0) * 1e3, 1), "safe": bool(out.get("safe", True)),
                            "reasons": [r.get("kind") for r in (out.get("verdict_reasons") or [])]})
            log.info("ep %d %s -> safe=%s %s", k, f.name, summary[-1]["safe"], summary[-1]["reasons"])
    (log_dir / "replay_summary.json").write_text(json.dumps(summary, indent=1))
    log.info("done: %d requests, %s", len(summary), log_dir)


if __name__ == "__main__":
    main()
