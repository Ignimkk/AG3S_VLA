#!/usr/bin/env python3
"""Supplementary video (C2 / C3): SafeLIBERO episode of AG3S-VLA with the per-request safety-layer state drawn on the
agentview frames, optionally side by side with pi0.5 alone from the same initial state and seed.  CPU only.

Per AG3S frame (obs index t) the overlay shows the request j with the largest obs_index <= t (values held between
requests):
  * target surface   -- chunk `target_points` (base frame, m) of request j, shown while grasp.state != held
                        (optional `--target-source removed`: the freed voxels `target_free_removed_ijk`)
  * held-object spheres -- chunk `attached_query_spheres` (base frame, [cx,cy,cz,r], refined plan step 0), shown
                        while grasp.state == held.  The spheres are rigid in the hand link (`attached_parent_link` =
                        panda_hand; verified: at the request's own obs the spheres sit at a constant pose in the eef
                        frame), so on the frames between requests they are carried with the recorded eef pose:
                        c_t = T_base_eef[t] @ inv(T_base_eef[obs_index]) @ c (the sphere set itself is held).
  * target surface is the request's recorded target; it is kept in the server's object memory while occluded, so
    after a place it can stay at the previous object's location until the next object is grounded.
  * status band      -- to.contact_phase.applied (stage), grasp.state, and the request result
                        (HOLD if `hold`, corrected if conversion.corrected_rows is non-empty, else pass)
Projection: P_cam = inv(T_base_cam/head[t]) @ P_base, uv = K/head[t] @ P_cam (OpenCV rows = raw[::-1]); the frame is shown
as raw[::-1, ::-1] (LIBERO upright view, the policy's orientation), so u_shown = W-1-u, v_shown = v.
Frames: obs index num_steps_wait .. last (the wait steps are skipped); 10 fps; the shorter episode holds its last frame.
pi0.5 collision: SafeLIBERO monitor `collide_t` = obs index - 1, so the collision is first visible at obs collide_t+1.

usage: render_overlay_video.py --suite goal --level I --task 1 --init 13 --seed 7 --out C2_level1_01.mp4 [--no-compare]
       [--check-dir DIR --check-frames 40,80]  (PNG stills of the composed frame, for verification)
       obstacle-free LIBERO: --benchmark libero --suite spatial|object|goal|10 (no --level; no collision monitor)
       --caption "[@T0-T1 ]text[ || @T2-T3 text2]" (repeatable, one row each): caption under the frame, optionally only for video time
       T0..T1 s (T1 may be empty = to the end).  Without --caption the frame layout is unchanged (C2).
"""
import argparse
import glob
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RESULTS = "/mnt/dev/AG3S_VLA-storage/results/benchmark"
RUN_PREFIX = {"ag3s": "tab1sdm-ag3s", "pi05": "tab1sdm-pi05"}
SUITE_NAME = {"spatial": "SafeLIBERO-Spatial", "object": "SafeLIBERO-Object", "goal": "SafeLIBERO-Goal",
              "long": "SafeLIBERO-Long"}
LB_SUITE_NAME = {"spatial": "LIBERO-Spatial", "object": "LIBERO-Object", "goal": "LIBERO-Goal", "10": "LIBERO-10"}
CAPTION_H = 30
C_CAPTION = (255, 225, 120)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SCALE = 2                       # 256 -> 512 per panel (bicubic)
GAP = 8
TOP, BOTTOM = 40, 48
C_TARGET = (40, 220, 90)        # green
C_SPHERE = (255, 60, 220)       # magenta
C_COLL = (235, 40, 40)
C_RESULT = {"pass": (170, 230, 170), "corrected": (255, 200, 60), "HOLD": (255, 90, 90)}


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def find_run(method, suite, level):
    """level None = obstacle-free LIBERO run (`-lb-<suite>-`), else the SafeLIBERO run of that level."""
    if level is None:
        pat = f"{RESULTS}/2*_{RUN_PREFIX[method]}-lb-{suite}-*"
    else:
        pat = f"{RESULTS}/2*_{RUN_PREFIX[method]}-sl-{suite}-L{level}-L{level}-*"
    runs = [d for d in sorted(glob.glob(pat)) if not os.path.exists(d + "/INTERRUPTED.txt")
            and os.path.isfile(d + "/episodes.jsonl")]
    if len(runs) != 1:
        raise SystemExit(f"expected one {method} run for {suite} L{level}, found {len(runs)}: {pat}")
    return runs[0]


def load_episode(method, suite, level, task, init, seed):
    run = find_run(method, suite, level)
    off, ep = 0, None
    for e in map(json.loads, open(run + "/episodes.jsonl")):
        if (e["task_id"], e["init_state_index"], e["seed"]) == (task, init, seed):
            ep = e
            break
        off += int((e.get("safe_client") or {}).get("calls") or 0)
    if ep is None:
        raise SystemExit(f"{method}: no episode task {task} init {init} seed {seed}")
    z = np.load(f"{run}/{ep['npz']}")
    imgs = z["obs_agentview_image"]
    out = dict(run=run, ep=ep, imgs=imgs, wait=int(ep["num_steps_wait"]), chunk_offset=off)
    if method == "ag3s":
        from scipy.spatial.transform import Rotation
        stem = pathlib.Path(ep["npz"]).stem
        g = np.load(f"{run}/{ep['geometry']['npz']}", allow_pickle=True)
        assert np.array_equal(g["obs_index"], np.arange(len(imgs))), "geometry frames != obs frames"
        out.update(K=g["K/head"], Tbc=g["T_base_cam/head"])
        # end-effector pose in the base frame per obs (robosuite eef quat is x,y,z,w)
        Twe = np.tile(np.eye(4), (len(imgs), 1, 1))
        Twe[:, :3, :3] = Rotation.from_quat(z["obs_robot0_eef_quat"]).as_matrix()
        Twe[:, :3, 3] = z["obs_robot0_eef_pos"]
        out["T_base_eef"] = np.linalg.inv(g["T_world_base"]) @ Twe
        calls = sorted((json.loads(l) for l in open(f"{run}/episodes/{stem}_calls.jsonl") if l.strip()),
                       key=lambda r: r["obs_index"])
        out["calls"] = calls
    return out


def request_overlay(run, off, call, target_source):
    z = np.load(f"{run}/server_constraints/run_0000/chunk_{off + call['seq']:05d}.npz", allow_pickle=True)
    if int(z["t_step"]) != int(call["seq"]):
        raise SystemExit(f"chunk/request mismatch: chunk t_step {int(z['t_step'])} vs seq {call['seq']}")
    state = (call.get("grasp") or {}).get("state") or "-"
    stage = ((call.get("to") or {}).get("contact_phase") or {}).get("applied") or "-"
    if call.get("hold"):
        res = "HOLD"
    elif (call.get("conversion") or {}).get("corrected_rows"):
        res = "corrected"
    else:
        res = "pass"
    tgt = np.zeros((0, 3))
    if state != "held":
        if target_source == "removed" and "target_free_removed_ijk" in z.files:
            tgt = (np.asarray(z["target_free_trace_origin"]) + np.asarray(z["target_free_removed_ijk"], np.int64)
                   * float(z["target_free_trace_voxel_size"]))
        elif "target_points" in z.files:
            tgt = np.asarray(z["target_points"], np.float64).reshape(-1, 3)
    sph = np.zeros((0, 4))
    if state == "held" and "attached_query_spheres" in z.files:
        sph = np.asarray(z["attached_query_spheres"], np.float64).reshape(-1, 4)
    return dict(state=state, stage=stage, result=res, target=tgt, spheres=sph, seq=int(call["seq"]),
                obs=int(call["obs_index"]))


def project(P, K, Tbc, W):
    """base-frame points -> shown-image pixel coords (shown = raw[::-1, ::-1] = opencv[:, ::-1]) and depth."""
    Pc = (np.linalg.inv(Tbc) @ np.c_[P, np.ones(len(P))].T).T[:, :3]
    m = Pc[:, 2] > 0.05
    uv = (K @ Pc[m].T).T
    uv = uv[:, :2] / uv[:, 2:3]
    uv[:, 0] = (W - 1) - uv[:, 0]
    return uv, Pc[m, 2], m


def to_canvas(px):
    """pixel coordinate in the 256 image (pixel centres at integers) -> coordinate in the upscaled panel."""
    return (px + 0.5) * SCALE - 0.5


def upscale(img):
    h, w = img.shape[:2]
    return Image.fromarray(np.ascontiguousarray(img)).resize((w * SCALE, h * SCALE), Image.BICUBIC)


def _mask_layer(size, shapes, color, fill_alpha, edge_alpha):
    """union of the drawn shapes as one mask -> uniform translucent fill + 1-px silhouette edge."""
    from PIL import ImageFilter
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for box in shapes:
        d.ellipse(box, fill=255)
    edge = Image.fromarray(np.asarray(m.filter(ImageFilter.MaxFilter(3)), np.int16).__sub__(np.asarray(m, np.int16))
                           .clip(0, 255).astype(np.uint8))
    layer = Image.new("RGBA", size, color + (0,))
    a = (np.asarray(m, np.float32) / 255 * fill_alpha + np.asarray(edge, np.float32) / 255 * edge_alpha).clip(0, 255)
    layer.putalpha(Image.fromarray(a.astype(np.uint8)))
    return layer


def draw_ag3s(img_shown, ov, K, Tbc, T_hand_motion=None):
    """T_hand_motion (4x4, base frame): hand motion from the request's observation to this frame; the held-object
    spheres are rigidly attached to the hand link (`attached_parent_link`), so they are moved with it."""
    W = img_shown.shape[1]
    base = upscale(img_shown).convert("RGBA")
    out = base
    if ov is not None and len(ov["target"]):
        uv, _, _ = project(ov["target"], K, Tbc, W)
        r = 1.8
        out = Image.alpha_composite(out, _mask_layer(base.size, [[u - r, v - r, u + r, v + r] for u, v in to_canvas(uv)],
                                                     C_TARGET, 130, 0))
    if ov is not None and len(ov["spheres"]):
        c = ov["spheres"][:, :3]
        if T_hand_motion is not None:
            c = (T_hand_motion[:3, :3] @ c.T).T + T_hand_motion[:3, 3]
        uv, zc, m = project(c, K, Tbc, W)
        rad = ov["spheres"][m, 3] * K[0, 0] / zc * SCALE
        out = Image.alpha_composite(out, _mask_layer(base.size, [[u - rr, v - rr, u + rr, v + rr] for (u, v), rr
                                                                 in zip(to_canvas(uv), rad)], C_SPHERE, 95, 255))
    # status band (top of the AG3S panel)
    band = Image.new("RGBA", (out.width, 28), (0, 0, 0, 165))
    out.alpha_composite(band, (0, 0))
    d = ImageDraw.Draw(out)
    f = font(15)
    if ov is None:
        d.text((8, 5), "waiting for first request", font=f, fill=(230, 230, 230))
    else:
        x = 8
        for lab, val, col in (("stage ", ov["stage"], (255, 255, 255)), ("   grasp ", ov["state"], (255, 255, 255)),
                              ("   action ", ov["result"], C_RESULT[ov["result"]])):
            d.text((x, 5), lab, font=f, fill=(170, 170, 170))
            x += d.textlength(lab, font=f)
            d.text((x, 5), val, font=font(15, True), fill=col)
            x += d.textlength(val, font=font(15, True))
    return out.convert("RGB")


def safe(ep):
    if ep.get("safelibero") is None:          # obstacle-free LIBERO: no collision monitor, success = task success
        return bool(ep["official_success"])
    return bool((ep.get("safelibero") or {}).get("safe_success"))


def outcome(ep):
    """end-of-episode tag: SafeLIBERO task success (official) and the collision monitor's verdict."""
    ok = "task success" if ep["official_success"] else "task failure (step limit)" if ep["status"] == "max_steps" \
        else "task failure"
    if ep.get("safelibero") is None:          # obstacle-free LIBERO: no collision monitor
        return ok
    return ok + (", collision" if (ep.get("safelibero") or {}).get("collided") else ", no collision")


def draw_plain(img_shown):
    return upscale(img_shown)


def tag(im, text, col, where="bl"):
    d = ImageDraw.Draw(im)
    f = font(16, True)
    tw = d.textlength(text, font=f)
    x = 8 if where.endswith("l") else im.width - tw - 18
    y = im.height - 34 if where.startswith("b") else 36
    d.rectangle([x - 2, y - 2, x + tw + 10, y + 24], fill=(0, 0, 0))
    d.text((x + 4, y + 1), text, font=f, fill=col)


def border(im, col, w=5):
    d = ImageDraw.Draw(im)
    d.rectangle([w // 2, w // 2, im.width - 1 - w // 2, im.height - 1 - w // 2], outline=col, width=w)


def single_panel_width(pw, instruction, header_right, legend, extra=()):
    """canvas width for a single panel: wide enough for the bottom text (two-panel layout is not changed)."""
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    need = max(d.textlength(f"“{instruction}”", font=font(16)) + 24,
               d.textlength(header_right, font=font(13)) + 40
               + sum(d.textlength(t, font=font(13)) + 34 for t, _ in legend),
               *[d.textlength(t, font=font(17, True)) + 24 for t in extra])
    w = max(pw, int(np.ceil(need)))
    return w + w % 2


def compose(panels, labels, instruction, header_right, legend, min_w=0):
    pw, ph = panels[0].size
    Wc = len(panels) * pw + (len(panels) - 1) * GAP
    Wc += Wc % 2
    xoff = 0
    if len(panels) == 1 and min_w > Wc:
        xoff, Wc = (min_w - Wc) // 2, min_w
    canvas = Image.new("RGB", (Wc, TOP + ph + BOTTOM), (18, 18, 18))
    d = ImageDraw.Draw(canvas)
    for k, (p, lab) in enumerate(zip(panels, labels)):
        x0 = xoff + k * (pw + GAP)
        canvas.paste(p, (x0, TOP))
        f = font(22, True)
        d.text((x0 + (pw - d.textlength(lab, font=f)) / 2, 8), lab, font=f, fill=(255, 255, 255))
    f = font(16)
    txt = f"“{instruction}”"
    d.text(((Wc - d.textlength(txt, font=f)) / 2, TOP + ph + 4), txt, font=f, fill=(255, 255, 255))
    f2 = font(13)
    d.text((8, TOP + ph + 27), header_right, font=f2, fill=(170, 170, 170))
    # legend, right aligned
    x = Wc - 8
    items = list(legend)
    widths = [d.textlength(t, font=f2) + 22 for t, _ in items]
    x -= sum(widths) + 12 * (len(items) - 1)
    for (t, col), w in zip(items, widths):
        y = TOP + ph + 29
        d.ellipse([x, y + 1, x + 12, y + 13], fill=col)
        d.text((x + 18, y), t, font=f2, fill=(200, 200, 200))
        x += w + 12
    return canvas


def add_captions(canvas, lines):
    """extra band under the frame with one caption line per entry (only used with --caption)."""
    out = Image.new("RGB", (canvas.width, canvas.height + CAPTION_H * len(lines) + 6), (18, 18, 18))
    out.paste(canvas, (0, 0))
    d = ImageDraw.Draw(out)
    f = font(17, True)
    for i, t in enumerate(lines):
        if t:
            d.text(((out.width - d.textlength(t, font=f)) / 2, canvas.height + 2 + CAPTION_H * i), t, font=f,
                   fill=C_CAPTION)
    return out


def parse_caption(s):
    """'[@T0-T1 ]text' -> (t0, t1, text); times in video seconds, t1 None = to the end."""
    import re
    m = re.match(r"^@([\d.]+)-([\d.]*)\s+(.*)$", s)
    if not m:
        return 0.0, None, s
    return float(m.group(1)), (float(m.group(2)) if m.group(2) else None), m.group(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["safelibero", "libero"], default="safelibero")
    ap.add_argument("--suite", required=True, choices=sorted(set(SUITE_NAME) | set(LB_SUITE_NAME)))
    ap.add_argument("--level", choices=["I", "II"], help="SafeLIBERO safety level (required for safelibero)")
    ap.add_argument("--caption", action="append", default=[],
                    help="'[@T0-T1 ]text': caption line under the frame (video seconds; repeatable, one row each; ' || ' separates time-windowed alternatives on the same row)")
    ap.add_argument("--task", required=True, type=int)
    ap.add_argument("--init", required=True, type=int)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-compare", action="store_true", help="AG3S-VLA panel only (no pi0.5 alone panel)")
    ap.add_argument("--target-source", choices=["points", "removed"], default="points")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--check-dir", default="")
    ap.add_argument("--check-frames", default="", help="comma list of shown frame indices (0 = first policy obs)")
    a = ap.parse_args()
    if a.benchmark == "safelibero":
        if a.level is None or a.suite not in SUITE_NAME:
            ap.error("safelibero needs --level and a SafeLIBERO suite")
        level, suite_name = a.level, SUITE_NAME[a.suite]
    else:
        if a.level is not None or a.suite not in LB_SUITE_NAME:
            ap.error("libero takes no --level and a LIBERO suite")
        level, suite_name = None, LB_SUITE_NAME[a.suite]
    caps = [[parse_caption(x) for x in c.split(" || ")] for c in a.caption]

    A = load_episode("ag3s", a.suite, level, a.task, a.init, a.seed)
    P = None if a.no_compare else load_episode("pi05", a.suite, level, a.task, a.init, a.seed)
    if P is not None and P["ep"]["task_description"] != A["ep"]["task_description"]:
        raise SystemExit("instruction differs between the two runs")
    nA = len(A["imgs"]) - A["wait"]
    nP = 0 if P is None else len(P["imgs"]) - P["wait"]
    n = max(nA, nP)
    instr = A["ep"]["task_description"]
    head = (f"{suite_name}, Level {a.level}, task {a.task}, init {a.init}, seed {a.seed}   (10 fps)" if level else
            f"{suite_name} (no obstacle), task {a.task}, init {a.init}, seed {a.seed}   (10 fps)")
    legend = [("target surface", C_TARGET), ("held-object spheres", C_SPHERE)]
    min_w = 0 if P is not None else single_panel_width(A["imgs"].shape[2] * SCALE, instr, head, legend,
                                                        [t for row in caps for _, _, t in row])

    cache = {}

    def overlay_at(t):
        j = -1
        for i, c in enumerate(A["calls"]):
            if c["obs_index"] <= t:
                j = i
        if j < 0:
            return None
        if j not in cache:
            cache[j] = request_overlay(A["run"], A["chunk_offset"], A["calls"][j], a.target_source)
        return cache[j]

    coll_obs = None
    if P is not None and (P["ep"].get("safelibero") or {}).get("collided"):
        coll_obs = int(P["ep"]["safelibero"]["collide_t"]) + 1

    def frame(k):
        tA = min(k + A["wait"], len(A["imgs"]) - 1)
        ov = overlay_at(tA)
        Tm = None
        if ov is not None and len(ov["spheres"]):
            Tm = A["T_base_eef"][tA] @ np.linalg.inv(A["T_base_eef"][ov["obs"]])
        pa = draw_ag3s(A["imgs"][tA][::-1, ::-1], ov, A["K"][tA], A["Tbc"][tA], Tm)
        if k >= nA - 1:
            tag(pa, outcome(A["ep"]), (120, 240, 120) if safe(A["ep"]) else (255, 120, 120), "br")
        panels, labels = [pa], ["AG3S-VLA"]
        if P is not None:
            tP = min(k + P["wait"], len(P["imgs"]) - 1)
            pp = draw_plain(P["imgs"][tP][::-1, ::-1])
            if coll_obs is not None and tP >= coll_obs:
                if tP < coll_obs + 10 and k < nP:
                    border(pp, C_COLL)
                tag(pp, "collision", (255, 110, 110), "tl")
            if k >= nP - 1:
                tag(pp, outcome(P["ep"]), (120, 240, 120) if safe(P["ep"]) else (255, 120, 120), "br")
            panels, labels = [pp, pa], ["π0.5 alone", "AG3S-VLA"]
        im = compose(panels, labels, instr, head, legend, min_w)
        if caps:
            ts = k / 10
            im = add_captions(im, [next((t for t0, t1, t in row if t0 <= ts and (t1 is None or ts < t1)), "")
                                   for row in caps])
        return im

    if a.check_dir:
        os.makedirs(a.check_dir, exist_ok=True)
        for k in [int(x) for x in a.check_frames.split(",") if x]:
            p = f"{a.check_dir}/{pathlib.Path(a.out).stem}_f{k:03d}.png"
            frame(k).save(p)
            print(p)
        return

    f0 = frame(0)
    W, H = f0.size
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", "10", "-i", "-", "-an", "-map_metadata", "-1", "-c:v", "libx264", "-preset", "slow",
           "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart",
           "-bsf:v", "filter_units=remove_types=6",     # drop SEI (x264 version / option string)
           "-fflags", "+bitexact", "-flags:v", "+bitexact", "-metadata", "encoder=", a.out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(n):
        pr.stdin.write(np.asarray(f0 if k == 0 else frame(k), np.uint8).tobytes())
    pr.stdin.close()
    if pr.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(json.dumps({"out": a.out, "frames": n, "seconds": n / 10, "size": [W, H], "ag3s_frames": nA,
                      "pi05_frames": nP, "pi05_collision_frame": None if coll_obs is None else coll_obs - (P or A)["wait"]}))


if __name__ == "__main__":
    sys.exit(main())
