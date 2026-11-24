#!/usr/bin/env python3
"""C2 / C3 videos, v2: same frames as v1 (render_overlay_video.py), but the AG3S-VLA status band shows the paper's
five stages S = {approach, grasp, lift, transport, placement} and the grasp state z_t with the paper's names
{SEARCHING, LATCHED, CLOSING, HELD, PLACED}.  CPU only.

The recorded episodes carry no per-request probe output, so the band's stage is derived by a fixed rule from the
recorded grasp state and the recorded end-effector pose (no simulator ground truth):

  z_t (recorded)      stage
  searching/latched   approach
  closing             grasp
  held                lift       if hand < 2 cm above the pick height, or < 5 cm horizontal travel from the lift point
                      transport  otherwise; once transport, it stays transport in that hold (stage only stays or
                                 advances, as the paper's transition matrix T)
                      placement  last 5 held requests before release (or before the episode end when the episode
                                 ends in task success while held)
  release             z_t shown as PLACED (held -> latched with detach, opening not below 0.02) from the release
                      request until the next closing; LATCHED if the grasp was lost (opening < 0.02); stage approach
  pick height / lift point = end-effector z / xy at the first held request of that hold segment.

Implementation: decode the v1 video, re-draw only the AG3S panel (draw_ag3s of v1 with the new labels) and paste it
at its v1 position; captions, the pi0.5 panel and the header stay the v1 pixels.  Encoding as in v1.

usage: render_overlay_video_v2.py --src v1.mp4 --out v2.mp4 <v1 episode args: --benchmark --suite --level --task
       --init --seed [--no-compare]> [--check-dir DIR --check-frames 0,100]
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_overlay_video as R  # noqa: E402

LIFT_DZ, LIFT_DXY, PLACE_LAST = 0.02, 0.05, 5


def labels(A):
    calls = A["calls"]
    Tbe = A["T_base_eef"]
    n = len(calls)
    st = [(c.get("grasp") or {}).get("state") or "-" for c in calls]
    stage, z = [None] * n, [None] * n
    # held segments
    segs, i = [], 0
    while i < n:
        if st[i] == "held":
            j = i
            while j + 1 < n and st[j + 1] == "held":
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    success = bool(A["ep"].get("official_success"))
    for (i0, i1) in segs:
        p0 = Tbe[calls[i0]["obs_index"]][:3, 3]
        released = i1 + 1 < n
        place = set(range(max(i0, i1 - PLACE_LAST + 1), i1 + 1)) if (released or success) else set()
        carried = False                     # stages only stay or advance within a hold (paper's T)
        for k in range(i0, i1 + 1):
            p = Tbe[calls[k]["obs_index"]][:3, 3]
            dz, dxy = p[2] - p0[2], float(np.linalg.norm(p[:2] - p0[:2]))
            carried = carried or not (dz < LIFT_DZ or dxy < LIFT_DXY)
            if k in place:
                stage[k] = "placement"
            else:
                stage[k] = "transport" if carried else "lift"
            z[k] = "HELD"
    placed = False
    for k in range(n):
        s = st[k]
        if s == "held":
            placed = False
            continue
        if k > 0 and st[k - 1] == "held":
            ev = ((calls[k].get("grasp") or {}).get("evidence") or {})
            op = ev.get("opening_after")
            placed = not (op is not None and op < 0.02)
        if s == "closing":
            placed = False
        stage[k] = "grasp" if s == "closing" else "approach"
        z[k] = "PLACED" if placed else s.upper()
    return stage, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--benchmark", choices=["safelibero", "libero"], default="safelibero")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--level", choices=["I", "II"])
    ap.add_argument("--task", required=True, type=int)
    ap.add_argument("--init", required=True, type=int)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-compare", action="store_true")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--check-dir", default="")
    ap.add_argument("--check-frames", default="")
    ap.add_argument("--labels-csv", default="")
    a = ap.parse_args()
    level = a.level if a.benchmark == "safelibero" else None
    A = R.load_episode("ag3s", a.suite, level, a.task, a.init, a.seed)
    stage, z = labels(A)
    if a.labels_csv:
        with open(a.labels_csv, "w") as f:
            f.write("seq,obs_index,recorded_state,recorded_stage,z_t,stage\n")
            for c, s_, z_ in zip(A["calls"], stage, z):
                f.write(f"{c['seq']},{c['obs_index']},{(c.get('grasp') or {}).get('state')},"
                        f"{((c.get('to') or {}).get('contact_phase') or {}).get('applied')},{z_},{s_}\n")

    # source video geometry
    pr = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                                             "-show_entries", "stream=width,height,nb_read_frames", "-of", "json",
                                             a.src]))["streams"][0]
    W, H, nf = int(pr["width"]), int(pr["height"]), int(pr["nb_read_frames"])
    pw = A["imgs"].shape[2] * R.SCALE
    x0 = (W - pw) // 2 if a.no_compare else pw + R.GAP
    nA = len(A["imgs"]) - A["wait"]

    cache = {}

    def overlay_at(t, relabel):
        j = -1
        for i, c in enumerate(A["calls"]):
            if c["obs_index"] <= t:
                j = i
        if j < 0:
            return None
        if j not in cache:
            cache[j] = R.request_overlay(A["run"], A["chunk_offset"], A["calls"][j], "points")
        ov = dict(cache[j])
        if relabel:
            ov["stage"], ov["state"] = stage[j], z[j]
        return ov

    def panel(k, relabel=True):
        tA = min(k + A["wait"], len(A["imgs"]) - 1)
        ov = overlay_at(tA, relabel)
        Tm = None
        if ov is not None and len(ov["spheres"]):
            Tm = A["T_base_eef"][tA] @ np.linalg.inv(A["T_base_eef"][ov["obs"]])
        pa = R.draw_ag3s(A["imgs"][tA][::-1, ::-1], ov, A["K"][tA], A["Tbc"][tA], Tm)
        if k >= nA - 1:
            R.tag(pa, R.outcome(A["ep"]), (120, 240, 120) if R.safe(A["ep"]) else (255, 120, 120), "br")
        return pa

    dec = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", a.src, "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = None
    if not a.check_dir:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        enc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", "10", "-i", "-", "-an", "-map_metadata", "-1", "-c:v", "libx264",
             "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-threads", "2", "-movflags",
             "+faststart", "-bsf:v", "filter_units=remove_types=6", "-fflags", "+bitexact", "-flags:v",
             "+bitexact", "-metadata", "encoder=", a.out], stdin=subprocess.PIPE)
    checks = {int(x) for x in a.check_frames.split(",") if x}
    mae = []
    for k in range(nf):
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            raise SystemExit(f"short read at frame {k}")
        fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        if k % 50 == 0:   # v1 panel reproduces the decoded pixels (alignment check)
            old = np.asarray(panel(k, relabel=False), np.int16)
            mae.append(float(np.abs(fr[R.TOP:R.TOP + old.shape[0], x0:x0 + old.shape[1]].astype(np.int16)
                                    - old).mean()))
        fr[R.TOP:R.TOP + pw, x0:x0 + pw] = np.asarray(panel(k), np.uint8)
        if a.check_dir and k in checks:
            os.makedirs(a.check_dir, exist_ok=True)
            Image.fromarray(fr).save(f"{a.check_dir}/{pathlib.Path(a.out).stem}_f{k:03d}.png")
        if enc:
            enc.stdin.write(fr.tobytes())
    dec.wait()
    if enc:
        enc.stdin.close()
        if enc.wait() != 0:
            raise SystemExit("ffmpeg failed")
    print(json.dumps({"out": a.out, "frames": nf, "size": [W, H], "panel_x0": x0,
                      "v1_panel_mae_max": round(max(mae), 2) if mae else None,
                      "stages": sorted(set(s for s in stage if s)), "z": sorted(set(z_ for z_ in z if z_))}))


if __name__ == "__main__":
    sys.exit(main())
