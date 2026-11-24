"""UPC 수집 데이터 (episode 마다 LeRobot v3.0 데이터셋 + sidecar) -> openpi 학습용 LeRobot v2.1 데이터셋 하나.

어제 (2026-11-14) red_block 변환 (`rby1_red_block_16d_v1/conversion_manifest.json`) 과 같은 규칙:
- 16D 순서: 수집 [R7, L7, Rg, Lg] -> 정책 [L7, Lg, R7, Rg] (REAL_TO_SIM).
- 카메라 이름: front -> cam_high, left -> cam_left_wrist, right -> cam_right_wrist. 영상은 AV1 (libsvtav1, crf 30, yuv420p) 로 다시 인코딩.
- 앞뒤 정지 구간 자르기: 팔 관절 (state 또는 action) 이 첫 frame 에서 move_threshold_deg 넘게 벗어나는 처음 frame - pad,
  마지막 frame 에서 벗어나는 마지막 frame + pad. 그리퍼 명령 변화 (> 0.02) 도 움직임으로 본다.
다른 점 (11-15 확인):
- 왼 그리퍼: 수집 코드 (vendor rby1.py) 는 왼쪽을 뒤집지 않고 하드웨어 규약 (0 = 열림, 1 = 닫힘) 그대로 저장한다.
  정책 규약 (1 = 열림, red_block 과 같음) 에 맞추려면 1 - x 로 뒤집는다 (기본 --flip-left).
  basket 데이터의 0.999 는 "닫힘" 이다 — sidecar gripper_calib 왼쪽 close_rad 0.588 ≈ 수집 중 encoder 0.598 (11-15 확인).
- 준비 자세에서 시작한 ep000 도 빼지 않는다.
sidecar 는 복사하지 않고 manifest 에 원본 경로와 자른 offset 을 남긴다 (frame_index 원본 = 자른 frame_index + start).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import shutil

import av
import numpy as np
import pandas as pd

REAL_TO_SIM = [7, 8, 9, 10, 11, 12, 13, 15, 0, 1, 2, 3, 4, 5, 6, 14]
SIM_NAMES = [f"left_arm_{i}" for i in range(7)] + ["left_gripper"] + [f"right_arm_{i}" for i in range(7)] + ["right_gripper"]
CAMS = {"front": "cam_high", "left": "cam_left_wrist", "right": "cam_right_wrist"}
FPS = 15


def trim_range(S, A, thr_deg, pad):
    arms = np.r_[0:14]
    thr = np.radians(thr_deg)
    dev0 = np.maximum(np.abs(S[:, arms] - S[0, arms]).max(1), np.abs(A[:, arms] - A[0, arms]).max(1))
    devN = np.maximum(np.abs(S[:, arms] - S[-1, arms]).max(1), np.abs(A[:, arms] - A[-1, arms]).max(1))
    g0 = np.abs(A[:, 14:16] - A[0, 14:16]).max(1) > 0.02
    gN = np.abs(A[:, 14:16] - A[-1, 14:16]).max(1) > 0.02
    mv0 = np.nonzero((dev0 > thr) | g0)[0]
    mvN = np.nonzero((devN > thr) | gN)[0]
    if len(mv0) == 0 or len(mvN) == 0:
        return 0, len(S)
    return max(0, int(mv0[0]) - pad), min(len(S), int(mvN[-1]) + pad + 1)


def encode(frames, path, threads=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        st = out.add_stream("libsvtav1", rate=FPS)
        st.width, st.height, st.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        st.options = {"crf": "30", "g": "2", "svtav1-params": f"lp={threads}"}
        for f in frames:
            for pkt in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)


def decode(path):
    with av.open(str(path)) as c:
        return [fr.to_ndarray(format="rgb24") for fr in c.decode(video=0)]


def stats(x):
    x = np.asarray(x, np.float64)
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "count": [len(x)]}


def img_stats(frames):
    f = np.stack(frames[:: max(1, len(frames) // 50)]).astype(np.float64) / 255.0   # (n, H, W, 3)
    r = lambda v: [[[float(c)]] for c in v]
    return {"min": r(f.min((0, 1, 2))), "max": r(f.max((0, 1, 2))), "mean": r(f.mean((0, 1, 2))),
            "std": r(f.std((0, 1, 2))), "count": [len(frames)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="episode 폴더들이 있는 곳 (basket_*_epNNN/)")
    ap.add_argument("out", help="만들 v2.1 데이터셋 폴더 (.../local/<name>)")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--move-threshold-deg", type=float, default=1.0)
    ap.add_argument("--pad", type=int, default=5)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--no-flip-left", dest="flip_left", action="store_false", help="왼 그리퍼를 뒤집지 않는다 (기본: 뒤집음)")
    ap.add_argument("--left-note", default="수집 원본 왼쪽은 하드웨어 규약 (0 = 열림, 1 = 닫힘). basket 은 수집 내내 왼 그리퍼가 닫혀 있었다 (원본 0.999, encoder 0.598 rad ≈ close 0.588 rad). 뒤집은 정책 값 0.001 = 닫힘.",
                    help="manifest 의 left_gripper_note (데이터셋마다 근거를 적는다)")
    ap.add_argument("--template-info", required=True, help="어제 red_block 의 meta/info.json (feature 형식 기준)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if out.exists():
        raise SystemExit(f"이미 있음: {out}")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    srcs = sorted(p for p in pathlib.Path(a.src).glob("*_ep*") if p.is_dir() and p.name not in a.exclude)
    tasks, ep_rows, ep_stats, man_eps = {}, [], [], []
    gidx = 0
    for ei, sp in enumerate(srcs):
        info = json.load(open(sp / "meta/info.json"))
        assert info["codebase_version"].startswith("v3"), (sp, info["codebase_version"])
        names = info["features"]["observation.state"]["names"]
        assert names[:7] == [f"right_arm_{i}" for i in range(7)] and names[14:] == ["right_gripper_0", "left_gripper_0"], names
        d = pd.read_parquet(sorted((sp / "data").rglob("*.parquet"))[0])
        S = np.stack(d["observation.state"].values).astype(np.float32)
        A = np.stack(d["action"].values).astype(np.float32)
        tk = pd.read_parquet(sp / "meta/tasks.parquet")
        task = str(tk.index[0]) if tk.index.dtype == object else str(tk.iloc[0, 0])
        tasks.setdefault(task, len(tasks))
        s, e = trim_range(S, A, a.move_threshold_deg, a.pad)
        Ss, As = S[s:e][:, REAL_TO_SIM].copy(), A[s:e][:, REAL_TO_SIM].copy()
        if a.flip_left:
            Ss[:, 7] = 1.0 - Ss[:, 7]
            As[:, 7] = 1.0 - As[:, 7]
        n = e - s
        df = pd.DataFrame({"observation.state": list(Ss), "action": list(As),
                           "timestamp": (np.arange(n) / FPS).astype(np.float32), "frame_index": np.arange(n, dtype=np.int64),
                           "episode_index": np.full(n, ei, np.int64), "index": np.arange(gidx, gidx + n, dtype=np.int64),
                           "task_index": np.full(n, tasks[task], np.int64)})
        (tmp / "data/chunk-000").mkdir(parents=True, exist_ok=True)
        df.to_parquet(tmp / f"data/chunk-000/episode_{ei:06d}.parquet", index=False)
        st = {"observation.state": stats(Ss), "action": stats(As), "timestamp": stats(df["timestamp"].values[:, None]),
              "frame_index": stats(df["frame_index"].values[:, None]), "episode_index": stats(df["episode_index"].values[:, None]),
              "index": stats(df["index"].values[:, None]), "task_index": stats(df["task_index"].values[:, None])}
        dropped = {}
        for src_cam, dst in CAMS.items():
            frames = decode(sorted((sp / f"videos/observation.images.{src_cam}").rglob("*.mp4"))[0])
            if len(frames) != len(S):
                dropped[dst] = len(frames) - len(S)
            frames = frames[s:e]
            assert len(frames) == n, (sp, src_cam, len(frames), n)
            encode(frames, tmp / f"videos/chunk-000/observation.images.{dst}/episode_{ei:06d}.mp4")
            st[f"observation.images.{dst}"] = img_stats(frames)
        sc = glob.glob(str(sp / "sidecar/*/meta.json"))
        sm = json.load(open(sc[0])) if sc else {}
        ep_rows.append({"episode_index": ei, "tasks": [task], "length": n})
        ep_stats.append({"episode_index": ei, "stats": st})
        man_eps.append({"episode_index": ei, "source": sp.name, "src_frames": len(S), "start": s, "end": e, "frames": n,
                        "video_extra_frames_vs_parquet": dropped, "task": task, "hand": sm.get("hand"),
                        "target_object": sm.get("target_object"), "layout_id": sm.get("layout_id"), "success": sm.get("success"),
                        "sidecar": str(pathlib.Path(sc[0]).parent) if sc else None,
                        "left_arm_first_deg": np.degrees(S[s, 7:14]).round(2).tolist()})
        gidx += n
        print(f"ep {ei:2d} {sp.name}: {len(S)} -> [{s}:{e}) {n} frames | {task}")
    info = json.load(open(a.template_info))
    info.update(total_episodes=len(srcs), total_frames=gidx, total_tasks=len(tasks), total_videos=3 * len(srcs),
                total_chunks=1, splits={"train": f"0:{len(srcs)}"})
    for k in ("observation.state", "action"):
        info["features"][k]["names"] = [SIM_NAMES]
    (tmp / "meta").mkdir(parents=True, exist_ok=True)
    json.dump(info, open(tmp / "meta/info.json", "w"), indent=4)
    with open(tmp / "meta/episodes.jsonl", "w") as f:
        for r in ep_rows:
            f.write(json.dumps(r) + "\n")
    with open(tmp / "meta/tasks.jsonl", "w") as f:
        for t, i in tasks.items():
            f.write(json.dumps({"task_index": i, "task": t}) + "\n")
    with open(tmp / "meta/episodes_stats.jsonl", "w") as f:
        for r in ep_stats:
            f.write(json.dumps(r) + "\n")
    json.dump({"repo_id": a.repo_id, "source": str(pathlib.Path(a.src).resolve()), "converter": "integration/rby1/real/data/convert_v3_to_v21.py",
               "pad_frames": a.pad, "move_threshold_deg": a.move_threshold_deg, "left_gripper_flipped": bool(a.flip_left),
               "left_gripper_note": a.left_note,
               "excluded": a.exclude, "real_to_sim": REAL_TO_SIM, "sim_names": SIM_NAMES, "cameras": CAMS,
               "video": "AV1 libsvtav1 crf 30 g 2 yuv420p (원본 AV1 를 decode 해 자른 뒤 다시 인코딩)", "episodes": man_eps},
              open(tmp / "conversion_manifest.json", "w"), indent=1, ensure_ascii=False)
    os.rename(tmp, out)
    print("wrote", out, "episodes", len(srcs), "frames", gidx, "tasks", tasks)


if __name__ == "__main__":
    main()
