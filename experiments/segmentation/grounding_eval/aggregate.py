"""Merge the per-part score files of each arm and write the Sec. 4.4 grounding table (all + 4 situations).

Usage: .venv-ag3s/bin/python experiments/segmentation/grounding_eval/aggregate.py --score-dir <dir> \
          --arm A=A_p1,A_p2 --arm B=B_p1,B_p2 --arm C=C_p1,C_p2 --out <dir>/table.json
Common frames: only calls scored for every arm are kept (the arms are scored on the same recorded calls; this guards
against a missing episode in one arm).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from score import SITUATIONS, summarize  # noqa: E402


def load(d: pathlib.Path, parts):
    rows, segs = [], []
    for p in parts:
        rows += [json.loads(l) for l in (d / f"{p}_frames.jsonl").read_text().splitlines() if l.strip()]
        segs += [json.loads(l) for l in (d / f"{p}_segments.jsonl").read_text().splitlines() if l.strip()]
    return rows, segs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-dir", type=pathlib.Path, required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    data = {}
    for spec in a.arm:
        name, parts = spec.split("=")
        data[name] = load(a.score_dir, parts.split(","))
    keyf = lambda r: (r["cell"], r["stem"], r["call"])
    common = set.intersection(*[{keyf(r) for r in rows} for rows, _ in data.values()])
    out = {}
    for name, (rows, segs) in data.items():
        rows = [r for r in rows if keyf(r) in common]
        out[name] = summarize(rows, segs, pregrasp=True)
        out[name + "_allframes"] = summarize(rows, segs, pregrasp=False)
    a.out.write_text(json.dumps(out, indent=1))
    f3 = lambda x: "—" if x is None else f"{x:.3f}"
    print("| arm | frames | ep | IoU | Prec | Rec | ID | found | segments | Sw |")
    for name, s in out.items():
        b = s["all"]
        print(f"| {name} | {b['n_frames']} | {b['n_episodes']} | {f3(b['IoU'])} | {f3(b['Prec'])} | {f3(b['Rec'])} | "
              f"{f3(b['ID'])} | {f3(b['found'])} | {b['n_segments']} | {f3(b['Sw'])} |")
    for sit in SITUATIONS:
        print(f"\n{sit}")
        for name, s in out.items():
            b = s[sit]
            print(f"| {name} | {b['n_frames']} | {f3(b['IoU'])} | {f3(b['Prec'])} | {f3(b['Rec'])} | {f3(b['ID'])} |")


if __name__ == "__main__":
    main()
