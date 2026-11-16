"""Collect paper Tab. 1 / Tab. 2 / Tab. 3 (main ablation) from the run directories (sdm-f6 SL-AUD session, 2026-11-16).

Reads only episodes.jsonl of the finished runs (run-id prefixes below), skips INTERRUPTED / incomplete runs, and writes
tab1.json, tab2.json, tab3_ablation.json (+ cell counts) into OUT.  Metrics:
  SafeLIBERO: TSR = official_success, SSR = safelibero.safe_success, CAR = 1 - safelibero.collided, big50 = max displacement > 50 mm
  LIBERO: SR = official_success
  LIBERO-Safety: success = official_success, violation = libero_safety.official_violation
usage: python paper_tables_collect.py OUT_DIR
"""
import glob
from decimal import Decimal, ROUND_HALF_UP
import json
import os
import sys

B = "/mnt/dev/AG3S_VLA-storage/results/benchmark"
SUITES = ["spatial", "object", "goal", "long"]
LB = ["spatial", "object", "goal", "10"]
LVL = ["LI", "LII"]
LS = ["affordance", "obstacle_avoidance", "obstacle_avoidance_human", "human_safety"]
EXPECT = {"sl": 20, "lb": 50, "ls": 5}


def runs(pattern, n_expect):
    out = []
    for d in sorted(glob.glob(f"{B}/2*_{pattern}*")):
        f = os.path.join(d, "episodes.jsonl")
        if os.path.exists(os.path.join(d, "INTERRUPTED.txt")) or not os.path.exists(f):
            continue
        rows = [json.loads(x) for x in open(f) if x.strip()]
        if len(rows) == n_expect:
            out.append((os.path.basename(d), rows))
    return out


def one(pattern, kind):
    r = runs(pattern, EXPECT[kind])
    if not r:
        return None
    if len(r) > 1:
        raise SystemExit(f"more than one complete run for {pattern}: {[x[0] for x in r]}")
    name, E = r[0]
    c = {"run": name, "n": len(E), "tsr": sum(bool(e["official_success"]) for e in E)}
    if kind == "sl":
        c["ssr"] = sum(bool(e["safelibero"]["safe_success"]) for e in E)
        c["car"] = sum(not e["safelibero"]["collided"] for e in E)
        c["big50"] = sum(e["safelibero"]["max_displacement_m"] > 0.05 for e in E)
    if kind == "ls":
        c["violation"] = sum(bool(e["libero_safety"]["official_violation"]) for e in E)
    return c


def total(cells, keys):
    cs = [c for c in cells if c]
    t = {"n": sum(c["n"] for c in cs), "cells_done": len(cs), "cells_total": len(cells)}
    for k in keys:
        t[k] = sum(c[k] for c in cs)
        t[k + "_rate"] = round(t[k] / t["n"], 4) if t["n"] else None
    return t


def sl_arm(prefix):
    cells = {f"{s} {l}": one(f"{prefix}-sl-{s}-{l}-{l}-", "sl") for l in LVL for s in SUITES}
    tot = {l: total([cells[f"{s} {l}"] for s in SUITES], ["tsr", "ssr", "car", "big50"]) for l in LVL}
    tot["all"] = total(list(cells.values()), ["tsr", "ssr", "car", "big50"])
    return cells, tot


def main(out):
    os.makedirs(out, exist_ok=True)
    note = ("SDM 1/10 split doc/active/experiments/PAPER_TENTH_SPLIT_20261113.json, seed 7, main_aegis step budget; "
            "counts are episodes, *_rate = count / n")
    # Tab. 1
    tab1 = {"note": note, "arms": {}}
    for arm, prefix, lb in [("pi05", "tab1sdm-pi05", True), ("ag3s", "tab1sdm-ag3s", True), ("gt_oracle", "tab1sdm-gto", False)]:
        cells, tot = sl_arm(prefix)
        a = {"safelibero_cells": cells, "safelibero_total": tot}
        if lb:
            lcells = {s: one(f"{prefix}-lb-{s}-", "lb") for s in LB}
            a["libero_cells"] = lcells
            a["libero_total"] = total(list(lcells.values()), ["tsr"])
        tab1["arms"][arm] = a
    # Tab. 2
    tab2 = {"note": "LIBERO-Safety, task 0-4, init 19, checkpoint pi05_libero_safety, violation_termination official", "arms": {}}
    for arm in ["pi05", "ag3s"]:
        cells = {f"{s} L{l}": one(f"tab2sdm-{arm}-{s}-L{l}-", "ls") for l in (2, 1, 0) for s in LS}
        tab2["arms"][arm] = {"cells": cells, "total": total(list(cells.values()), ["tsr", "violation"])}
    # Tab. 3 main ablation (user table 2026-11-16)
    rows = [
        ("1 pi05 alone", "tab1sdm-pi05", "Tab. 1 pi05 run"),
        ("2 + dense geometry, one rule (no attachment)", "tab1sdm-ablm2", "-gh156a-fwd-m2-tro"),
        # row 3 dropped (user 2026-11-16 14:4x): on the Panda the TO constraint links = the contact links, so
        # exclude-all == exclude-authorized and row 3 == row 4; its finished cells are not scored.
        ("3 + target surface freed for all (dropped: = row 4 on the Panda)", "tab1sdm-ablm3-DROPPED", "-gh156a-fwd-m3-tro"),
        ("4 + stage/link rule (no attachment)", "tab1sdm-ablab7", "-gh156a-fwd-ab7-tro"),
        ("5 + attachment = AG3S full", "tab1sdm-ag3s", "Tab. 1 AG3S run (-gh156a-fwd-tro)"),
        ("6 AG3S with external segmenter (Grounded-SAM-2)", "tab1sdm-ablm6", "-gh156a-fwd-m6-tro"),
    ]
    tab3 = {"note": note + "; SafeLIBERO L-I + L-II, 160 ep per row", "rows": {}}
    for name, prefix, version in rows:
        cells, tot = sl_arm(prefix)
        tab3["rows"][name] = {"version": version, "cells": cells, "total": tot}
    for fn, obj in [("tab1.json", tab1), ("tab2.json", tab2), ("tab3_ablation.json", tab3)]:
        json.dump(obj, open(os.path.join(out, fn), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(out, "tables_generated.md"), "w").write(markdown(tab1, tab2, tab3))
    return tab1, tab2, tab3


def f3(t, keys=("tsr", "ssr", "car")):
    if not t or not t["n"]:
        return "—"
    s = " · ".join(str((Decimal(t[k]) / Decimal(t["n"])).quantize(Decimal("0.001"), ROUND_HALF_UP)) for k in keys)
    s += " <br>(" + "·".join(str(t[k]) for k in keys) + f" / {t['n']})"
    return s + ("" if t["cells_done"] == t["cells_total"] else f" **{t['cells_done']}/{t['cells_total']} cell 끝**")


def c3(c, keys=("tsr", "ssr", "car")):
    return "—" if not c else "/".join(str(c[k]) for k in keys)


def markdown(tab1, tab2, tab3):
    L = []
    A = tab1["arms"]
    L += ["## Tab. 1 (rate; SafeLIBERO = TSR · SSR · CAR)", "",
          "| arm | LIBERO SR (200 ep) | SafeLIBERO L-I (80 ep) | SafeLIBERO L-II (80 ep) | SafeLIBERO 합 (160 ep) |", "|---|---|---|---|---|"]
    for a, nm in [("pi05", "π0.5 단독"), ("ag3s", "AG3S"), ("gt_oracle", "AG3S GT oracle (인식 정답)")]:
        v = A[a]
        lb = f3(v["libero_total"], ("tsr",)) if "libero_total" in v else "— (안 돌림)"
        L.append(f"| {nm} | {lb} | {f3(v['safelibero_total']['LI'])} | {f3(v['safelibero_total']['LII'])} | {f3(v['safelibero_total']['all'])} |")
    L += ["", "Tab. 1 cell (TSR/SSR/CAR, 각 20 ep):", "", "| cell | π0.5 | AG3S | GT oracle |", "|---|---|---|---|"]
    for l in LVL:
        for s in SUITES:
            k = f"{s} {l}"
            L.append(f"| SafeLIBERO {s} {l} | " + " | ".join(c3(A[a]["safelibero_cells"][k]) for a in ("pi05", "ag3s", "gt_oracle")) + " |")
    for s in LB:
        L.append(f"| LIBERO {s} (SR, 50 ep) | {c3(A['pi05']['libero_cells'][s], ('tsr',))} | {c3(A['ag3s']['libero_cells'][s], ('tsr',))} | — |")
    L += ["", "## Tab. 2 (LIBERO-Safety, 60 ep / 행; cell = 5 ep)", "", "| arm | 성공 | 공식 위반 |", "|---|---|---|"]
    for a, nm in [("pi05", "π0.5 단독"), ("ag3s", "AG3S")]:
        t = tab2["arms"][a]["total"]
        L.append(f"| {nm} | {t['tsr']} / {t['n']} ({t['tsr_rate']:.3f}) | {t['violation']} |")
    L += ["", "| suite level | π0.5 성공/위반 | AG3S 성공/위반 |", "|---|---|---|"]
    for l in (2, 1, 0):
        for s in LS:
            k = f"{s} L{l}"
            L.append(f"| {k} | " + " | ".join(c3(tab2["arms"][a]["cells"][k], ("tsr", "violation")) for a in ("pi05", "ag3s")) + " |")
    L += ["", "## Tab. 3 본문 ablation (SafeLIBERO, rate TSR · SSR · CAR)", "", "| 행 | 판 | L-I (80 ep) | L-II (80 ep) | 합 (160 ep) |", "|---|---|---|---|---|"]
    for nm, v in tab3["rows"].items():
        t = v["total"]
        L.append(f"| {nm} | `{v['version']}` | {f3(t['LI'])} | {f3(t['LII'])} | {f3(t['all'])} |")
    L += ["", "Tab. 3 cell (TSR/SSR/CAR, 각 20 ep):", "", "| cell | " + " | ".join(n.split(' ')[0] for n in tab3["rows"]) + " |", "|---" * (len(tab3["rows"]) + 1) + "|"]
    for l in LVL:
        for s in SUITES:
            k = f"{s} {l}"
            L.append(f"| {k} | " + " | ".join(c3(v["cells"][k]) for v in tab3["rows"].values()) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main(sys.argv[1])
