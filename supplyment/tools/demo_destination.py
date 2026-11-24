#!/usr/bin/env python3
"""Sec. 3.4 destination registration example (A.4.4), CPU only, from recorded SafeLIBERO AG3S-VLA requests.

Paper rule: while the object is held and s_hat_t is transport or placement, register as destination the candidate
region with the highest attention score that is too large to be grasped and persists over three consecutive frames.

Recorded per request (server_constraints chunk): candidate clusters with extents / graspability, destination streak,
registered destination (centroid, AABB, extents, attention score), raw cloud.  The Tab. 1 runs carry no per-request
probe output, so the stage in this figure comes from the fixed rule of the C videos (paper_revision #17; grasp state
+ end-effector travel) instead of Eq. (7).

Example selection (fixed before drawing): SafeLIBERO Spatial Level I then Level II AG3S-VLA runs, episodes in
(task, init) order; the first 'registered' destination event whose registration request and the two before it are
HELD and whose rule stage at registration is transport or placement.
Outputs: report/demos/destination/{fig_destination.png/.pdf, destination_example.json}
"""
import glob, json, os, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_overlay_video as R  # noqa: E402
import render_overlay_video_v2 as R2  # noqa: E402

OUT = pathlib.Path("/mnt/dev/AG3S_VLA/supplyment/report/demos/destination")
OUT.mkdir(parents=True, exist_ok=True)


def chunk(run, ci):
    z = np.load(f"{run}/server_constraints/run_0000/chunk_{ci:05d}.npz", allow_pickle=True)
    return z, json.loads(str(z["summary_json"]))


def find():
    for lvl in ("I", "II"):
        run = R.find_run("ag3s", "spatial", lvl)
        eps = [json.loads(l) for l in open(run + "/episodes.jsonl")]
        offs, o = {}, 0
        for e in eps:
            offs[(e["task_id"], e["init_state_index"], e["seed"])] = o
            o += int((e.get("safe_client") or {}).get("calls") or 0)
        for e in sorted(eps, key=lambda e: (e["task_id"], e["init_state_index"])):
            key = (e["task_id"], e["init_state_index"], e["seed"])
            n = int((e.get("safe_client") or {}).get("calls") or 0)
            for k in range(2, n):
                z, s = chunk(run, offs[key] + k)
                if (s.get("destination") or {}).get("event") != "registered":
                    continue
                A = R.load_episode("ag3s", "spatial", lvl, *key)
                stage, zl = R2.labels(A)
                seqs = [c["seq"] for c in A["calls"]]
                idx = [seqs.index(k - 2), seqs.index(k - 1), seqs.index(k)]
                if all(zl[i] == "HELD" for i in idx) and stage[idx[-1]] in ("transport", "placement"):
                    return lvl, key, k, run, offs[key], A, stage, zl, idx
    raise SystemExit("no example")


def main():
    lvl, key, k, run, off, A, stage, zl, idx = find()
    rows = []
    for kk in (k - 2, k - 1, k):
        z, s = chunk(run, off + kk)
        adm = s.get("admissibility") or {}
        rows.append({"request": kk, "z": zl[[c["seq"] for c in A["calls"]].index(kk)],
                     "stage_rule": stage[[c["seq"] for c in A["calls"]].index(kk)],
                     "clusters": [{"graspable": c.get("graspable"), "extents_mm": c.get("extents_mm")}
                                  for c in (adm.get("clusters") or [])],
                     "destination_streak": adm.get("destination_streak"),
                     "destination": s.get("destination")})
    z, s = chunk(run, off + k)
    D = s["destination"]
    cloud = np.asarray(z["raw_cloud"], np.float64)
    lo, hi = np.array(D["aabb_min"]), np.array(D["aabb_max"])
    inD = np.all((cloud >= lo) & (cloud <= hi), axis=1)
    call = [c for c in A["calls"] if c["seq"] == k][0]
    t = int(call["obs_index"])
    img = A["imgs"][t][::-1, ::-1]
    W = img.shape[1]
    uv_all, _, m_all = R.project(cloud, A["K"][t], A["Tbc"][t], W)
    uvD, _, _ = R.project(cloud[inD], A["K"][t], A["Tbc"][t], W)
    sph = np.asarray(z["attached_query_spheres"], np.float64).reshape(-1, 4) if "attached_query_spheres" in z.files else np.zeros((0, 4))
    uvS, _, _ = R.project(sph[:, :3], A["K"][t], A["Tbc"][t], W) if len(sph) else (np.zeros((0, 2)), None, None)

    fig = plt.figure(figsize=(11.5, 4.4))
    ax = fig.add_axes([0.01, 0.06, 0.37, 0.86])
    ax.imshow(img)
    ax.scatter(uvD[:, 0], uvD[:, 1], s=3, c="#1f77b4", alpha=0.7, label=f"registered destination: cloud points inside its recorded AABB ({int(inD.sum())})")
    ax.set_xlim(0, W - 1); ax.set_ylim(img.shape[0] - 1, 0); ax.axis("off")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"SafeLIBERO Spatial L-{lvl}, task {key[0]}, init {key[1]}, request {k}", fontsize=8)
    ax2 = fig.add_axes([0.40, 0.06, 0.59, 0.86]); ax2.axis("off")
    txt = ["Destination registration (Sec. 3.4)", ""]
    for r in rows:
        big = [c for c in r["clusters"] if c["graspable"] is False]
        e = big[0]["extents_mm"] if big else None
        txt.append(f"request {r['request']}:  z_t = {r['z']},  stage = {r['stage_rule']}")
        txt.append(f"   too-large candidate extents (mm): {e}   streak: {r['destination_streak'] if r['destination_streak'] is not None else '-'}"
                   + ("  -> REGISTERED" if (r['destination'] or {}).get('event') == 'registered' else ""))
    txt += ["", f"registered: extents {D['extents_mm']} mm (> 78 mm max opening),",
            f"attention score {D['score']:.3f}, {D['n_points']} points; geometry replaced at each update.",
            "", "stage: fixed rule of the C videos (grasp state + hand travel), paper_revision #17"]
    ax2.text(0, 1, "\n".join(txt), va="top", fontsize=7.0, family="monospace")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_destination.{ext}", dpi=300)
    json.dump({"level": lvl, "task": key[0], "init": key[1], "seed": key[2], "request": k, "obs_index": t,
               "frames": rows, "destination": D, "points_in_aabb": int(inD.sum())},
              open(OUT / "destination_example.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({"level": lvl, "key": key, "request": k, "rows": rows}, default=str)[:1500])


if __name__ == "__main__":
    main()
