#!/usr/bin/env python3
"""L2 / A7: requests.csv (one row per served request of the run-time measurement) and the per-method summary.

Sources
  outputs/2026-11-17_latency/raw/latsdm-<method>-<suite>-L<level>/   GPU-synchronised probe records (per request)
  <storage>/results/benchmark/*_latsdm-<method>-<suite>-L<level>-*/   the same runs' episode and call records
The exclusive stage times are computed by the existing outputs/2026-11-17_latency/analyze.py (imported, not copied),
so the numbers are the ones behind results/latency.json. Each probe episode is matched to the run's episodes.jsonl row
by order and the match is checked with the request count.

Outcome of a request
  AG3S   : hold -> "hold"; else corrected rows in the returned chunk -> "corrected"; else "pass"
  AEGIS / KNOWS (filter baselines): any filtered row (call_intervened) -> "corrected"; else "pass"

usage: python3 supplyment/tools/build_requests_ledger.py
"""
from __future__ import annotations

import collections
import csv
import glob
import importlib.util
import json
import os
import re
import sys

import numpy as np

REPO = "/mnt/dev/AG3S_VLA"
LAT = f"{REPO}/outputs/2026-11-17_latency"
BENCH = "/mnt/dev/AG3S_VLA-storage/results/benchmark"
OUT_LEDGER = f"{REPO}/supplyment/supp_handoff/ledgers"
OUT_ITEM = f"{REPO}/supplyment/supp_handoff/items/A7"
METHOD_NAME = {"ag3s": "AG3S", "aegis": "AEGIS", "knows": "KNOWS*"}

def neutral_run_id(rid: str) -> str:
    """Run id without the server tag (anonymity): tab1sdm- -> tab1-, tab2sdm- -> tab2-, latsdm- -> lat-."""
    return re.sub(r"\b(tab[12]|lat)sdm-", r"\1-", rid)


spec = importlib.util.spec_from_file_location("lat_analyze", f"{LAT}/analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

AG3S_KEYS = [k for k, _, _ in an.AG3S_STAGES]
BL_KEYS = [k for k, _, _ in an.BL_STAGES]
STAGE_KEYS = AG3S_KEYS + [k for k in BL_KEYS if k not in AG3S_KEYS]


def storage_run(rid: str) -> str:
    runs = sorted(p for p in glob.glob(f"{BENCH}/*_{rid}-*") if not os.path.exists(f"{p}/INTERRUPTED.txt"))
    if len(runs) != 1:
        raise SystemExit(f"{rid}: expected one completed storage run, found {len(runs)}")
    return runs[0]


def episode_calls(run: str, ep: dict) -> list[dict]:
    stem = os.path.basename(ep["npz"]).rsplit(".", 1)[0]
    path = f"{run}/episodes/{stem}_calls.jsonl"
    return [json.loads(l) for l in open(path) if l.strip()]


def method_calls(run: str) -> dict:
    """(episode order index, seq) -> baseline method-call record."""
    out = {}
    for f in glob.glob(f"{run}/method_calls/*.jsonl"):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                out[(r["episode"], r["seq"])] = r
    return out


def split_episodes(rows: list[dict]) -> list[list[int]]:
    starts = [i for i, r in enumerate(rows) if r.get("seq") == 0]
    return [list(range(a, b)) for a, b in zip(starts, starts[1:] + [len(rows)])]


def main() -> int:
    os.makedirs(OUT_LEDGER, exist_ok=True)
    os.makedirs(OUT_ITEM, exist_ok=True)
    ledger = []
    for d in sorted(glob.glob(f"{LAT}/raw/latsdm-*")):
        rid = os.path.basename(d)
        _, method, suite, lvl = rid.split("-")
        level = lvl[1:]
        run = storage_run(rid)
        eps = [json.loads(l) for l in open(f"{run}/episodes.jsonl") if l.strip()]
        if method == "ag3s":
            rows = an.load(glob.glob(d + "/ag3s_server_*.jsonl")[0])
            per = [None] * len(rows)
        else:
            rows = an.load(glob.glob(d + "/method_server_*.jsonl")[0])
            side = an.load(glob.glob(d + "/sidecar_*.jsonl")[0])
            q = [x for x in side if x.get("reset") in ("filter", "reset")]
            per = []
            for r in rows:
                n = r["counts"].get("sidecar.filter", 0) + r["counts"].get("sidecar.reset", 0)
                per.append(q[:n])
                q = q[n:]
            mcalls = method_calls(run)
        groups = split_episodes(rows)
        if len(groups) != len(eps):
            raise SystemExit(f"{rid}: {len(groups)} probe episodes vs {len(eps)} episode records")
        for ei, (idx, ep) in enumerate(zip(groups, eps)):
            if len(idx) != ep["policy_calls"]:
                raise SystemExit(f"{rid} episode {ei}: {len(idx)} probe requests vs {ep['policy_calls']} policy calls")
            calls = episode_calls(run, ep)
            if len(calls) != len(idx):
                raise SystemExit(f"{rid} episode {ei}: {len(calls)} call records vs {len(idx)} probe requests")
            for i, call in zip(idx, calls):
                r = rows[i]
                assert r["seq"] == call["seq"], (rid, ei, r["seq"], call["seq"])
                row = collections.OrderedDict(
                    method=METHOD_NAME[method], run_id=neutral_run_id(rid), benchmark="safelibero", suite=suite, level=level,
                    task_id=ep["task_id"], init_id=ep["init_state_index"], seed=ep["seed"], request_idx=r["seq"],
                    warmup=int(ei == 0))
                if method == "ag3s":
                    named, e2e, log = an.ag3s_row(r)
                    to = call.get("to") or {}
                    cv = call.get("conversion") or {}
                    eeqp = to.get("ee_action_qp") or {}
                    corrected = len(cv.get("corrected_rows") or []) > 0
                    row.update(
                        outcome="hold" if call.get("hold") else ("corrected" if corrected else "pass"),
                        clear_check_passed=int(bool((to.get("passthrough_clear") or {}).get("applied"))),
                        solver_iterations=to.get("sqp_iterations"), solver_status=to.get("status"),
                        time_budget_hit=int(bool(to.get("time_budget_hit"))),
                        slack_max_m=eeqp.get("slack_max_m"), n_filtered_rows=len(cv.get("corrected_rows") or []),
                        qp_fail="", emergency_stops="", vlm_called="", detector_called="")
                else:
                    named, e2e, log = an.bl_row(r, per[i])
                    mc = mcalls[(ei, r["seq"])]
                    row.update(
                        outcome="corrected" if mc.get("call_intervened") else "pass", clear_check_passed="",
                        solver_iterations="", solver_status="", time_budget_hit="", slack_max_m="",
                        n_filtered_rows=mc.get("n_intervened"), qp_fail=mc.get("qp_fail"),
                        emergency_stops=mc.get("emergency_stops"),
                        vlm_called=int(named["vlm"] > 1e-6), detector_called=int(named["detect"] > 1e-6))
                row["e2e_ms"] = round(e2e, 3)
                row["logging_ms_excluded"] = round(log, 3)
                for k in STAGE_KEYS:
                    row[f"t_{k}_ms"] = round(named[k], 3) if k in named else ""
                ledger.append(row)
    with open(f"{OUT_LEDGER}/requests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ledger[0].keys()))
        w.writeheader()
        w.writerows(ledger)

    # ---- per-method summary (warm-up episode of every run excluded, as in the reported numbers)
    summ, stage_rows = [], []
    for method in ("AG3S", "AEGIS", "KNOWS*"):
        R = [x for x in ledger if x["method"] == method and not x["warmup"]]
        e = np.array([x["e2e_ms"] for x in R])
        oc = collections.Counter(x["outcome"] for x in R)
        s = collections.OrderedDict(
            method=method, runs=len({x["run_id"] for x in R}),
            episodes=len({(x["run_id"], x["task_id"], x["init_id"]) for x in R}), requests=len(R),
            median_ms=round(float(np.percentile(e, 50)), 1), mean_ms=round(float(e.mean()), 1),
            p90_ms=round(float(np.percentile(e, 90)), 1), p95_ms=round(float(np.percentile(e, 95)), 1),
            min_ms=round(float(e.min()), 1), max_ms=round(float(e.max()), 1),
            n_pass=oc["pass"], n_corrected=oc["corrected"], n_hold=oc["hold"],
            vlm_calls=sum(int(x["vlm_called"] or 0) for x in R),
            detector_calls=sum(int(x["detector_called"] or 0) for x in R))
        summ.append(s)
        for k in STAGE_KEYS:
            v = np.array([x[f"t_{k}_ms"] for x in R if x[f"t_{k}_ms"] != ""], float)
            if v.size and np.abs(v).max() > 1e-9:
                stage_rows.append(collections.OrderedDict(
                    method=method, stage=k, mean_ms=round(float(v.mean()), 2), median_ms=round(float(np.median(v)), 2),
                    p95_ms=round(float(np.percentile(v, 95)), 2), min_ms=round(float(v.min()), 2),
                    max_ms=round(float(v.max()), 2), share_of_mean_pct=round(100 * float(v.mean()) / float(e.mean()), 1),
                    requests_active=int((np.abs(v) > 1e-6).sum())))
    for name, data in (("summary_by_method.csv", summ), ("stage_breakdown.csv", stage_rows)):
        with open(f"{OUT_ITEM}/{name}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    # ---- checks against the existing aggregate
    ref = json.load(open(f"{LAT}/results/latency.json"))
    ok = True
    for s, key in zip(summ, ("ag3s", "aegis", "knows")):
        e = ref[key]["all"]["e2e"]
        same = (s["requests"] == e["n"] and abs(s["median_ms"] - e["p50"]) < 0.06 and abs(s["min_ms"] - e["min"]) < 0.06)
        ok &= same
        print(f"{s['method']:7s} n {s['requests']} (ref {e['n']})  p50 {s['median_ms']} (ref {e['p50']:.1f})  "
              f"mean {s['mean_ms']}  p90 {s['p90_ms']}  p95 {s['p95_ms']}  min {s['min_ms']} max {s['max_ms']}  "
              f"pass/corr/hold {s['n_pass']}/{s['n_corrected']}/{s['n_hold']}  vlm {s['vlm_calls']} det {s['detector_calls']}"
              f"  {'OK' if same else 'MISMATCH'}")
    print(f"requests.csv rows {len(ledger)} (warm-up {sum(x['warmup'] for x in ledger)})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
