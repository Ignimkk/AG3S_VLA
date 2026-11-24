"""Trial ledger (CPU, 2026-11-23) of the real RB-Y1 cup -> basket trials with a 500 ml bottle on the carry path, 2026-11-21, for the
two reported configurations (same day, same layout, full fine-tuned pi0.5 checkpoint basket_left_full_v1/9999):
  pi05  = pi0.5 alone (plain policy server), client exec 13 steps, slow 2
  ag3s  = AG3S-VLA final configuration (server flags in ../config), client exec 8 steps (= the rows AG3S certifies), slow 2
Outcome columns come from the operator's note written right after each trial (note.txt); task_success of 071602 is read from the head
camera (cup inside the basket at the last request). Per-trial AG3S columns come from ../data/ag3s_requests_final.csv.
Also: AG3S timing from the bridge log (per request: bridge conversion, server round trip and its parts).
Writes ../data/real_trials.csv, ../data/real_summary.json and supplyment/raw_real/trial_sheet.csv (third-person video columns empty).
usage: python3 trials_ledger.py"""
import csv, json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data")
RO = "/mnt/dev/AG3S_VLA-rby1real/rollout"
BRIDGE = "/mnt/dev/AG3S_VLA-rby1real/outputs/2026-11-21_rby1_real_basket_left_live2/bridge_logs/bridge_20261121_161916.jsonl"
T = [  # trial, method, rollout dir, task_success, bottle_contact, avoidance seen by the operator
    ("071252", "pi05", "basket_left_full_off_e13/20261121_071252", 1, 0, ""),
    ("071428", "pi05", "basket_left_full_off_e13/20261121_071428", 0, 1, ""),
    ("071602", "pi05", "basket_left_full_off_e13/20261121_071602", 1, 1, ""),
    ("072751", "ag3s", "basket_left_full_on_fix_e8/20261121_072751", 1, 0, "lifted over the bottle"),
    ("072958", "ag3s", "basket_left_full_on_fix_e8/20261121_072958", 1, 1, ""),
    ("073149", "ag3s", "basket_left_full_on_fix_e8/20261121_073149", 1, 1, ""),
    ("073505", "ag3s", "basket_left_full_on_fix_e8/20261121_073505", 1, 0, "lifted over the bottle"),
    ("073934", "ag3s", "basket_left_full_on_fix_e8/20261121_073934", 1, 0, ""),
    ("074153", "ag3s", "basket_left_full_on_fix_e8/20261121_074153", 1, 0, "lifted over the bottle"),
    ("074342", "ag3s", "basket_left_full_on_fix_e8/20261121_074342", 1, 0, ""),
    ("074518", "ag3s", "basket_left_full_on_fix_e8/20261121_074518", 1, 0, "lifted over the bottle"),
]
R = list(csv.DictReader(open(os.path.join(DATA, "ag3s_requests_final.csv"))))
rows = []
for tr, m, d, ok, hit, av in T:
    full = f"20261121_{tr}"; s = {}
    if os.path.exists(f"{RO}/{d}/summary.json"):
        s = json.load(open(f"{RO}/{d}/summary.json"))
    rq = [r for r in R if r["trial"] == full]
    bad = [r for r in rq if r["held"] == "1" and float(r["held_clear_policy_mm"]) < 0]
    rows.append(dict(trial=tr, task="cup", setting="carry_path", method=m, layout="2026-11-21", task_success=ok, collision=hit,
                     collision_free_success=int(ok and not hit), avoidance_note=av,
                     exec_steps=s.get("args", {}).get("exec_steps", 8), duration_s=round(s.get("seconds", float("nan")), 1) if s else "",
                     n_requests=len(rq) if m == "ag3s" else s.get("n_infer", ""),
                     n_hold=sum(r["safe"] == "0" for r in rq) if m == "ag3s" else "",
                     n_policy_chunk_into_obstacle=len(bad) if m == "ag3s" else "",
                     n_corrected_and_executed=sum(r["safe"] == "1" and float(r["held_clear_ag3s_mm"]) >= -1 for r in bad) if m == "ag3s" else "",
                     max_tcp_lift_cm=max((float(r["tcp_lift_cm"]) for r in rq), default="") if m == "ag3s" else "",
                     record="client summary missing (frames only)" if not s else ""))
with open(os.path.join(DATA, "real_trials.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = {}
for m in ("pi05", "ag3s"):
    x = [r for r in rows if r["method"] == m]
    summ[m] = {"trials": len(x), "task_success": sum(r["task_success"] for r in x), "bottle_contact": sum(r["collision"] for r in x),
               "collision_free_success": sum(r["collision_free_success"] for r in x)}
a = [r for r in rows if r["method"] == "ag3s"]
summ["ag3s"].update(requests=sum(r["n_requests"] for r in a), hold=sum(r["n_hold"] for r in a),
                    policy_chunk_into_obstacle=sum(r["n_policy_chunk_into_obstacle"] for r in a),
                    corrected_and_executed=sum(r["n_corrected_and_executed"] for r in a), avoidance_seen_by_operator=sum(bool(r["avoidance_note"]) for r in a))
B = [json.loads(l) for l in open(BRIDGE)]; B = [b for b in B if b.get("ep") in range(4, 14) and "bridge_ms" in b]
med = lambda v: round(st.median(v), 1)
summ["ag3s_timing_ms"] = {"n": len(B), "bridge_conversion": med([b["bridge_ms"] for b in B]), "server_round_trip": med([b["upstream_ms"] for b in B]),
                          **{f"server_{k}": med([b["upstream_timing_ms"][k] for b in B if (b.get("upstream_timing_ms") or {}).get(k) is not None])
                             for k in ("infer", "ag3s", "trajopt", "total")}}
json.dump(summ, open(os.path.join(DATA, "real_summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
# trial sheet for supplyment/tools/real_footage_ingest.py (the third-person videos are the user's; fill raw_video / trim / deliver)
sheet = os.path.join(HERE, "..", "..", "raw_real", "trial_sheet.csv")
COLS = ["trial", "task", "setting", "method", "layout", "task_success", "collision", "failure_cause", "collision_time_s", "raw_video",
        "trim_start_s", "trim_end_s", "deliver", "notes"]
with open(sheet, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
    for i, r in enumerate(rows, 1):
        w.writerow(dict(trial=i, task="cup", setting="carry_path", method=r["method"], layout="L1121", task_success=r["task_success"],
                        collision=r["collision"], failure_cause="" if r["task_success"] else "stopped before release",
                        collision_time_s="", raw_video="", trim_start_s="", trim_end_s="", deliver="",
                        notes=f"rollout {r['trial']}" + (f"; {r['avoidance_note']}" if r["avoidance_note"] else "")))
print("wrote", sheet)
