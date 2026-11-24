#!/usr/bin/env python3
"""Sec. 3.4 Eq. (8) exemption timeline on the 40 stage-veto replay episodes (CPU only).

Inputs: report/demos/stage_veto/_eps_v2.npy and attempts_v2.csv (demo_stage_veto_v2.py: probe p_t, HMM b_t, grasp
state z_t per request; veto R1+guard).

Rules (paper text, fixed before the run):
  s_hat_t = argmax b_t (Eq. 7).
  attached  : z_t = HELD (recorded grasp state).
  Eq. (8)   : contact links read d^X  iff  not attached  and  s_hat_t in {approach, grasp};  arm links always read d.
  destination window (A.4.4): attached and s_hat_t in {transport, placement}; registration at the 3rd consecutive
              request of such a run ("persists over three consecutive frames").
  release   : HELD -> not HELD transition.
Level: rule-level only. These replay episodes record no per-request target geometry, so the number of
target-exempted rows cannot be counted.
Outputs: report/demos/eq8_timeline/{requests.csv, summary.json, fig_eq8_timeline.png/.pdf}
"""
import csv, json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SV = pathlib.Path("/mnt/dev/AG3S_VLA/supplyment/report/demos/stage_veto")
OUT = pathlib.Path("/mnt/dev/AG3S_VLA/supplyment/report/demos/eq8_timeline")
OUT.mkdir(parents=True, exist_ok=True)
PH = ("approach", "grasp", "lift", "transport", "placement")
LATCH = ("searching", "latched", "closing", "held", "placed")
COL = ("#7f7f7f", "#d62728", "#ff7f0e", "#1f77b4", "#2ca02c")

eps = list(np.load(SV / "_eps_v2.npy", allow_pickle=True))
att = list(csv.DictReader(open(SV / "attempts_v2.csv")))
veto = {}
for a in att:
    if a["veto_R1G_obs"]:
        veto.setdefault((a["level"], a["stem"]), []).append(int(a["veto_R1G_obs"]))

rows, per_ep = [], {}
for e in eps:
    key = (e["level"], e["stem"])
    s = np.array(e["b"]).argmax(1)
    z = list(e["z"])
    held = np.array([v == "held" for v in z])
    exempt = (~held) & np.isin(s, (0, 1))
    ever_held = np.maximum.accumulate(held)
    after_release = (~held) & ever_held
    dest_cond = held & np.isin(s, (3, 4))
    reg = np.zeros(len(s), bool)
    run = 0
    for i, c in enumerate(dest_cond):
        run = run + 1 if c else 0
        reg[i] = run >= 3
    release = np.r_[False, held[:-1] & ~held[1:]]
    per_ep[key] = dict(obs=np.array(e["obs"]), s=s, z=z, held=held, exempt=exempt, reg=reg, dest_cond=dest_cond,
                       release=release, success=e["success"], stages=e["stages_visited"])
    for i in range(len(s)):
        rows.append({"level": key[0], "stem": key[1], "obs": int(e["obs"][i]), "s_hat": PH[s[i]], "z": z[i],
                     "attached": bool(held[i]), "after_release": bool(after_release[i]),
                     "contact_link_exempt": bool(exempt[i]), "destination_condition": bool(dest_cond[i]),
                     "destination_registered": bool(reg[i]), "release": bool(release[i])})

with open(OUT / "requests.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

R = rows
na = [r for r in R if not r["attached"]]
na_pre = [r for r in na if not r["after_release"]]
na_post = [r for r in na if r["after_release"]]
on = [r for r in na if r["contact_link_exempt"]]
summ = {
    "episodes": len(eps), "requests": len(R),
    "requests_attached": sum(r["attached"] for r in R),
    "requests_not_attached": len(na),
    "requests_not_attached_before_first_attach": len(na_pre),
    "requests_not_attached_after_release": len(na_post),
    "exemption_on": len(on),
    "exemption_on_by_stage": {p: sum(r["s_hat"] == p for r in on) for p in PH[:2]},
    "exemption_off_not_attached_stage_outside": {
        "before_first_attach": sum(not r["contact_link_exempt"] for r in na_pre),
        "after_release": sum(not r["contact_link_exempt"] for r in na_post),
        "by_stage": {p: sum((not r["contact_link_exempt"]) and r["s_hat"] == p for r in na) for p in PH[2:]}},
    "exemption_on_after_release": sum(r["contact_link_exempt"] for r in na_post),
    "exemption_on_while_z_closing": sum(r["contact_link_exempt"] and r["z"] == "closing" for r in R),
    "requests_z_closing_not_attached": sum((r["z"] == "closing") for r in R),
    "episodes_with_destination_registered": len({(r["level"], r["stem"]) for r in R if r["destination_registered"]}),
    "episodes_with_attach": len({(r["level"], r["stem"]) for r in R if r["attached"]}),
    "rule_level_only": True,
}
json.dump(summ, open(OUT / "summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))

# Example selection (fixed before drawing; same rule as fig_stage_veto_v2): episodes whose s_hat visits all five
# stages and in which the guarded veto fires, sorted by (level, stem); first two.
PICK = sorted(k for k, d in per_ep.items() if len(d["stages"]) == 5 and k in veto)[:2]
print("picked", PICK)
fig, axes = plt.subplots(4, len(PICK), figsize=(6.6 * len(PICK), 6.4), sharex="col",
                         gridspec_kw={"height_ratios": [1.3, 1.1, 0.9, 0.9]}, squeeze=False)
for k, key in enumerate(PICK):
    d = per_ep[key]
    x = d["obs"]
    ax = axes[0, k]
    ax.step(x, d["s"], where="post", color="k", lw=1.0)
    ax.scatter(x, d["s"], c=[COL[i] for i in d["s"]], s=12, zorder=3)
    ax.set_yticks(range(5)); ax.set_yticklabels(PH, fontsize=7); ax.set_ylim(-0.5, 4.5)
    ax.set_ylabel("$\\hat{s}_t$ (Eq. 7)", fontsize=8)
    ax.set_title(f"{key[0].replace('LII', 'Level II').replace('LI', 'Level I')}, "
                 f"{key[1].replace('safelibero_spatial_t', 'Spatial task ').replace('_e', ', init ')} "
                 f"(episode {'success' if d['success'] else 'failure'})", fontsize=9)
    ax = axes[1, k]
    zi = [LATCH.index(v) if v in LATCH else -1 for v in d["z"]]
    ax.step(x, zi, where="post", color="k", lw=1.2)
    ax.set_yticks(range(5)); ax.set_yticklabels([v.upper() for v in LATCH], fontsize=6.5)
    ax.set_ylabel("$z_t$", fontsize=8)
    ax = axes[2, k]
    ax.fill_between(x, 1.1, 1.9, where=d["exempt"], step="post", color="#9467bd", alpha=0.8, label="contact links read $d_t^{\\setminus X}$")
    ax.fill_between(x, 0.1, 0.9, where=np.zeros(len(x), bool), step="post", color="#9467bd")
    ax.plot([x[0], x[-1]], [0.5, 0.5], color="#555", lw=4, alpha=0.5, solid_capstyle="butt", label="arm links read $d_t$ (always)")
    ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["arm links", "contact links"], fontsize=7)
    ax.set_ylim(0, 2); ax.set_ylabel("Eq. (8)", fontsize=8)
    ax.legend(fontsize=6, loc="upper right", ncol=2)
    ax = axes[3, k]
    ax.fill_between(x, 1.1, 1.9, where=d["held"], step="post", color="#2ca02c", alpha=0.6, label="attached ($z_t$=HELD)")
    ax.fill_between(x, 0.1, 0.9, where=d["dest_cond"], step="post", color="#1f77b4", alpha=0.35, label="HELD ∧ $\\hat{s}_t$∈{transport, placement}")
    if d["reg"].any():
        i0 = int(np.flatnonzero(d["reg"])[0])
        ax.scatter([x[i0]], [0.5], marker="v", color="#1f77b4", s=40, zorder=4, label="destination registered (3rd frame)")
    for i in np.flatnonzero(d["release"]):
        ax.axvline(x[i], color="#2ca02c", lw=1.2, ls="--")
    ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["destination", "attachment"], fontsize=7)
    ax.set_ylim(0, 2); ax.legend(fontsize=6, loc="upper left")
    ax.set_xlabel("observation index")
    for v in veto.get(key, []):
        for r in range(4):
            axes[r, k].axvline(v, color="m", lw=1.3)
        axes[0, k].text(v, 4.6, " veto", color="m", fontsize=7, va="bottom")
fig.text(0.5, 0.005, "Rule level: exemption = not attached ∧ $\\hat{s}_t$∈{approach, grasp} for contact links; arm links never exempt. "
         "Dashed green: release. Magenta: stage veto (A.4.3).", ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.02, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_eq8_timeline.{ext}", dpi=300)
print("ok")
