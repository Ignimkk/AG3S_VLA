#!/usr/bin/env python3
"""Video paths for the top-4 primary failure causes of the frozen version (common_causes.json, sdm-f6 §9.37). Read-only.
usage: .venv-ag3s/bin/python paper/tools/action_head_select/cause_video_index.py OUT_DIR"""
import collections, glob, json, os, pathlib, sys
B = "/mnt/dev/AG3S_VLA-storage/results/benchmark/"
CC = "/mnt/dev/AG3S_VLA/outputs/2026-11-13_supplement_후보/07_공통원인_집계/common_causes.json"
d = json.load(open(CC))
top = [k for k, _ in sorted(d["summary"].items(), key=lambda kv: -kv[1]["episodes"])][:4]
cache = {}


def ep_rows(run_dir):
    if run_dir not in cache:
        rows = {}
        for l in open(run_dir + "/episodes.jsonl"):
            if l.strip():
                e = json.loads(l)
                rows[(int(e["task_id"]), int(e["init_state_index"]))] = e
        cache[run_dir] = rows
    return cache[run_dir]


out = pathlib.Path(sys.argv[1]); lines, tsv = [], ["cause\tsuite\tlevel\ttask\tinit\tlabel\tdisp_mm\tvideo"]
for c in top:
    eps = [e for e in d["episodes"] if (e.get("cause") or "").startswith(c.split()[0] + " ")]
    lines.append(f"\n## {c} — {len(eps)} ep\n")
    for e in sorted(eps, key=lambda e: (e["suite"], e["level"], e["task"], e["init"])):
        hits = [r for r in sorted(glob.glob(B + "2*_" + e["run"] + "*")) if os.path.isfile(r + "/episodes.jsonl")
                and (e["task"], e["init"]) in ep_rows(r)]
        v = None
        if hits:
            r = hits[-1]
            rel = ep_rows(r)[(e["task"], e["init"])].get("video")
            v = os.path.join(r, rel) if rel else None
        exists = bool(v and os.path.exists(v))
        lines.append(f"- {e['suite']} {e['level']} t{e['task']} i{e['init']} ({e['label']}, {e['disp_mm']:.0f} mm): `{v}`" + ("" if exists else " (없음)"))
        tsv.append("\t".join(map(str, [c, e["suite"], e["level"], e["task"], e["init"], e["label"], e["disp_mm"], v])))
(out / "INDEX.md").write_text("# 동결 판 실패 원인 상위 4개 — 영상 경로\n\n> 출처: " + CC + " (sdm-f6 §9.37, 원인 하나씩)." + "".join(x + "\n" for x in lines))
(out / "index.tsv").write_text("\n".join(tsv) + "\n")
print(top, {c: sum(1 for l in tsv[1:] if l.startswith(c)) for c in top})
print(sum(" (없음)" in l for l in lines), "missing")
