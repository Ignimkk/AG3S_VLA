#!/usr/bin/env python3
"""C1 / L5: turn the real RB-Y1 shoot (2026-11-21) into anonymised handoff videos and real_trials.csv.

Input (filled at the robot while shooting; template: supplyment/raw_real/trial_sheet_template.csv):
  <raw_dir>/trial_sheet.csv  one row per attempted trial (successes AND failures), columns
    trial, task (block|cup), setting (carry_path|beside_target), method (pi05|ag3s), layout,
    task_success (0|1), collision (0|1, judged from the video), failure_cause, collision_time_s,
    raw_video (file name inside <raw_dir>), trim_start_s, trim_end_s, deliver (0|1), notes
  <raw_dir>/<raw_video>      camera files as recorded

Output:
  supp_handoff/videos/real/C1_<task>_<setting>_<method>_<trial>.mp4   for rows with deliver=1
      H.264, no audio, no metadata/SEI, <= 1280 px wide, 30 fps, CRF 26, optional trim
  supp_handoff/videos/real/C1_<task>_carry_compare_<layout>.mp4       side by side pi05 | ag3s for every
      carry_path layout that has one delivered pi05 row and one delivered ag3s row (same initial layout)
  supp_handoff/ledgers/real_trials.csv   every row of the sheet (L5: only trials that were actually run),
      raw file names replaced by the delivered name or "not delivered"
  work/C1_check/<name>_{first,mid,last}.png   frames for a manual anonymity look (faces, logos, screens)

usage: python3 supplyment/tools/real_footage_ingest.py supplyment/raw_real [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

ROOT = os.environ.get("SUPP_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # supplyment/ (env for tests)
VID_OUT = os.path.join(ROOT, "supp_handoff", "videos", "real")
LEDGER = os.path.join(ROOT, "supp_handoff", "ledgers", "real_trials.csv")
CHECK = os.path.join(ROOT, "work", "C1_check")
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

COLS = ["trial", "task", "setting", "method", "layout", "task_success", "collision", "failure_cause",
        "collision_time_s", "raw_video", "trim_start_s", "trim_end_s", "deliver", "notes"]
TASKS, SETTINGS, METHODS = {"block", "cup"}, {"carry_path", "beside_target"}, {"pi05", "ag3s"}
LABEL = {"pi05": "pi0.5 alone", "ag3s": "AG3S-VLA"}
ENC = ["-an", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "libx264", "-preset", "slow",
       "-crf", "26", "-pix_fmt", "yuv420p", "-r", "30", "-movflags", "+faststart",
       "-bsf:v", "filter_units=remove_types=6", "-fflags", "+bitexact", "-flags:v", "+bitexact",
       "-metadata", "encoder=", "-threads", "2"]


def read_sheet(raw_dir):
    p = os.path.join(raw_dir, "trial_sheet.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    bad = []
    for i, r in enumerate(rows, 2):
        miss = [c for c in COLS if c not in r]
        if miss:
            raise SystemExit(f"{p}: missing columns {miss}")
        r = {k: (v or "").strip() for k, v in r.items()}
        rows[i - 2] = r
        if r["task"] not in TASKS or r["setting"] not in SETTINGS or r["method"] not in METHODS:
            bad.append(f"line {i}: task/setting/method = {r['task']}/{r['setting']}/{r['method']}")
        for c in ("task_success", "collision", "deliver"):
            if r[c] not in ("0", "1"):
                bad.append(f"line {i}: {c} = {r[c]!r} (need 0 or 1)")
        if r["deliver"] == "1" and not os.path.isfile(os.path.join(raw_dir, r["raw_video"])):
            bad.append(f"line {i}: raw_video {r['raw_video']!r} not found")
        if r["task_success"] == "0" and not r["failure_cause"]:
            bad.append(f"line {i}: failed trial without failure_cause")
        if r["collision"] == "1" and not r["collision_time_s"]:
            bad.append(f"line {i}: collision without collision_time_s")
    ids = [r["trial"] for r in rows]
    if len(set(ids)) != len(ids):
        bad.append("duplicate trial ids")
    if bad:
        raise SystemExit("trial sheet problems:\n  " + "\n  ".join(bad))
    return rows


def out_name(r):
    return f"C1_{r['task']}_{r['setting']}_{r['method']}_{int(r['trial']):02d}.mp4"


def trim_args(r):
    a = []
    if r["trim_start_s"]:
        a += ["-ss", r["trim_start_s"]]
    if r["trim_end_s"]:
        a += ["-to", r["trim_end_s"]]
    return a


def run(cmd, dry):
    print(" ".join(cmd) if dry else f"ffmpeg -> {cmd[-1]}")
    if not dry:
        subprocess.run(cmd, check=True)


def encode_single(raw_dir, r, dry):
    src = os.path.join(raw_dir, r["raw_video"])
    dst = os.path.join(VID_OUT, out_name(r))
    vf = "scale='min(1280,iw)':-2"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *trim_args(r), "-i", src, "-vf", vf, *ENC, dst], dry)
    return dst


def encode_pair(raw_dir, p, a, layout, task, dry):
    dst = os.path.join(VID_OUT, f"C1_{task}_carry_compare_{layout}.mp4")
    lab = ("drawtext=fontfile=%s:text='%s':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8"
           % (FONT_B, "{}"))
    fc = (f"[0:v]scale=640:-2,setsar=1,{lab.format(LABEL['pi05'])}[l];"
          f"[1:v]scale=640:-2,setsar=1,{lab.format(LABEL['ag3s'])}[r];"
          f"[l][r]hstack=inputs=2:shortest=0[v]")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           *trim_args(p), "-i", os.path.join(raw_dir, p["raw_video"]),
           *trim_args(a), "-i", os.path.join(raw_dir, a["raw_video"]),
           "-filter_complex", fc, "-map", "[v]", *ENC, dst]
    run(cmd, dry)
    return dst


def probe(path):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                                  check=True, capture_output=True, text=True).stdout)
    audio = [s for s in j["streams"] if s["codec_type"] == "audio"]
    v = [s for s in j["streams"] if s["codec_type"] == "video"][0]
    tags = {k: v_ for k, v_ in (j["format"].get("tags") or {}).items()
            if k not in ("major_brand", "minor_version", "compatible_brands")}
    return dict(codec=v["codec_name"], w=v["width"], h=v["height"], seconds=float(j["format"]["duration"]),
                mb=os.path.getsize(path) / 1e6, audio=len(audio), tags=tags)


def frames(path, dur):
    os.makedirs(CHECK, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    for tag, t in (("first", 0.2), ("mid", dur / 2), ("last", max(dur - 0.5, 0))):
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", path,
                        "-frames:v", "1", os.path.join(CHECK, f"{stem}_{tag}.png")], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = read_sheet(a.raw_dir)
    os.makedirs(VID_OUT, exist_ok=True)
    made = {}
    for r in rows:
        if r["deliver"] == "1":
            made[r["trial"]] = encode_single(a.raw_dir, r, a.dry_run)
    # carry-path comparisons: one delivered pi05 row and one delivered ag3s row on the same layout
    for task in sorted(TASKS):
        for layout in sorted({r["layout"] for r in rows if r["task"] == task and r["setting"] == "carry_path"}):
            sel = [r for r in rows if r["task"] == task and r["setting"] == "carry_path" and r["layout"] == layout
                   and r["deliver"] == "1"]
            p = [r for r in sel if r["method"] == "pi05"]
            g = [r for r in sel if r["method"] == "ag3s"]
            if len(p) == 1 and len(g) == 1:
                made[f"compare_{task}_{layout}"] = encode_pair(a.raw_dir, p[0], g[0], layout, task, a.dry_run)
            elif p or g:
                print(f"note: {task} carry layout {layout}: {len(p)} pi05 / {len(g)} ag3s delivered rows, no comparison")
    # L5 ledger: every attempted trial, neutral file names only
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    out_cols = ["trial", "task", "setting", "method", "layout", "task_success", "collision", "failure_cause",
                "collision_time_s", "video", "notes"]
    if not a.dry_run:
        with open(LEDGER, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, out_cols)
            w.writeheader()
            for r in rows:
                w.writerow({**{c: r[c] for c in out_cols if c in r},
                            "video": out_name(r) if r["deliver"] == "1" else "not delivered"})
        print(f"ledger: {LEDGER} ({len(rows)} trials)")
        total = 0.0
        for k, pth in made.items():
            pr = probe(pth)
            total += pr["mb"]
            ok = pr["audio"] == 0 and not pr["tags"] and pr["codec"] == "h264"
            print(f"{'OK ' if ok else 'BAD'} {os.path.basename(pth)} {pr['w']}x{pr['h']} {pr['seconds']:.1f}s "
                  f"{pr['mb']:.1f} MB audio={pr['audio']} tags={pr['tags']}")
            frames(pth, pr["seconds"])
        print(f"real videos total {total:.1f} MB; check frames in {CHECK}")
    # summary per cell (what the request C1 needs)
    print("\ncell summary (attempted / task success / collision / delivered):")
    for task in sorted(TASKS):
        for st in sorted(SETTINGS):
            for m in sorted(METHODS):
                c = [r for r in rows if (r["task"], r["setting"], r["method"]) == (task, st, m)]
                if c:
                    print(f"  {task:5s} {st:13s} {m:4s}: {len(c)} / {sum(r['task_success'] == '1' for r in c)}"
                          f" / {sum(r['collision'] == '1' for r in c)} / {sum(r['deliver'] == '1' for r in c)}")


if __name__ == "__main__":
    sys.exit(main())
