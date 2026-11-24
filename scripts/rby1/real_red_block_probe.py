"""실물 RB-Y1 red_block policy server 점검 (로봇 없이, SDM 안 또는 노트북 tunnel 너머에서).

학습 데이터의 frame 을 UPC client 와 같은 방식으로 만들어 (HWC uint8 -> resize_with_pad 224 -> CHW) 서버에 보내고,
- 왕복 latency (첫 call 은 JIT 이라 따로)
- 예측 chunk 의 앞 K step 과 데이터의 실제 action 의 차이 (오른팔 joint rad, 오른 그리퍼)
- 왼팔 · 왼 그리퍼 (idx 0-7) 가 상수로 유지되는지
를 출력한다. 학습한 frame 이므로 차이가 작아야 정상이다 (일반화 성능을 재는 것이 아니다).

usage (worktree root, env.sh 를 source 한 shell):
  python scripts/rby1/real_red_block_probe.py --host 127.0.0.1 --port 8100 [--episodes 0,16,32,48] [--k 15]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from openpi_client import image_tools
from openpi_client import websocket_client_policy

CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
PROMPT = "Pick up the red block and place it in the basket"


def to_client_image(chw_float) -> np.ndarray:
    """LeRobot frame (C,H,W float 0-1) -> UPC client 와 같은 전처리 (C,224,224 uint8)."""
    hwc = (np.asarray(chw_float).transpose(1, 2, 0) * 255.0).round().clip(0, 255).astype(np.uint8)
    hwc = image_tools.convert_to_uint8(image_tools.resize_with_pad(hwc, 224, 224))
    return np.ascontiguousarray(hwc.transpose(2, 0, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--repo-id", default="local/rby1_red_block_16d_v1")
    ap.add_argument("--episodes", default="0,16,32,48")
    ap.add_argument("--k", type=int, default=15, help="비교할 chunk 앞부분 길이 (15 = 1 s)")
    ap.add_argument("--fracs", default="0.1,0.4,0.7", help="episode 안에서 볼 위치 (0-1, 쉼표)")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--arm", choices=("right", "left"), default="right",
                    help="움직이는 팔 (basket_left 는 left): active_* 는 이 팔 7 관절 + 그리퍼, idle_* 는 반대쪽 8 차원")
    a = ap.parse_args()
    act, grip, idle = (slice(8, 15), 15, slice(0, 8)) if a.arm == "right" else (slice(0, 7), 7, slice(8, 16))

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(a.repo_id)
    client = websocket_client_policy.WebsocketClientPolicy(host=a.host, port=a.port)
    print("server metadata:", client.get_server_metadata())

    ep_from = ds.episode_data_index["from"].numpy()
    ep_to = ds.episode_data_index["to"].numpy()
    rows, lat = [], []
    first = True
    for ep in [int(x) for x in a.episodes.split(",")]:
        lo, hi = int(ep_from[ep]), int(ep_to[ep])
        for frac in [float(x) for x in a.fracs.split(",")]:
            t = lo + int(frac * (hi - lo))
            item = ds[t]
            obs = {
                "images": {c: to_client_image(item[f"observation.images.{c}"]) for c in CAMS},
                "state": np.asarray(item["observation.state"], dtype=np.float32),
                "prompt": str(item.get("task", PROMPT)),
            }
            t0 = time.perf_counter()
            out = client.infer(obs)
            dt = (time.perf_counter() - t0) * 1000
            if first:
                print(f"first call (JIT 포함): {dt:.0f} ms")
                first = False
            else:
                lat.append(dt)
            pred = np.asarray(out["actions"])  # (50, 16) absolute
            k = min(a.k, hi - t)
            gt = np.stack([np.asarray(ds[t + i]["action"]) for i in range(k)])
            err = np.abs(pred[:k] - gt)
            rows.append({
                "episode": ep, "frame": t - lo, "chunk_shape": list(pred.shape),
                "right_arm_mae_rad": float(err[:, 8:15].mean()),
                "right_arm_max_rad": float(err[:, 8:15].max()),
                "right_gripper_mae": float(err[:, 15].mean()),
                "left_0_7_max_dev_from_state": float(np.abs(pred[:, :8] - obs["state"][:8]).max()),
                "arm": a.arm,
                "active_arm_mae_rad": float(err[:, act].mean()),
                "active_arm_max_rad": float(err[:, act].max()),
                "active_gripper_mae": float(err[:, grip].mean()),
                "idle_max_dev_from_state": float(np.abs(pred[:, idle] - obs["state"][idle]).max()),
            })
            r = rows[-1]
            print(f"ep {ep:2d} f {r['frame']:3d}: chunk {tuple(pred.shape)}  {a.arm[0].upper()}-arm MAE {r['active_arm_mae_rad']:.3f} "
                  f"(max {r['active_arm_max_rad']:.3f}) rad  grip MAE {r['active_gripper_mae']:.3f}  "
                  f"idle max dev {r['idle_max_dev_from_state']:.4f}  {dt:.0f} ms")
    lat_a = np.asarray(lat)
    summary = {
        "n": len(rows),
        "latency_ms_median": float(np.median(lat_a)) if len(lat_a) else None,
        "latency_ms_p90": float(np.percentile(lat_a, 90)) if len(lat_a) else None,
        "right_arm_mae_rad_mean": float(np.mean([r["right_arm_mae_rad"] for r in rows])),
        "right_gripper_mae_mean": float(np.mean([r["right_gripper_mae"] for r in rows])),
        "left_0_7_max_dev": float(np.max([r["left_0_7_max_dev_from_state"] for r in rows])),
        "arm": a.arm,
        "active_arm_mae_rad_mean": float(np.mean([r["active_arm_mae_rad"] for r in rows])),
        "active_gripper_mae_mean": float(np.mean([r["active_gripper_mae"] for r in rows])),
        "idle_max_dev": float(np.max([r["idle_max_dev_from_state"] for r in rows])),
    }
    print("SUMMARY", json.dumps(summary))
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump({"summary": summary, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
