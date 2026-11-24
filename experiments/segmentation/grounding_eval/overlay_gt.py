"""Eye check of the grounding GT (``render_gt.py`` output) against the recorded RGB. Python 3.11, ``.venv-ag3s``.

Per selected call, one row: for head and left_wrist -- recorded RGB (OpenCV rows), RGB with the instance map blended
(target = CATEGORICAL[1] orange, destination = [0] blue, same-category distractors = [4] pink, robot = grey, others =
light slot colours), and the target pixels with the robot (filled) vs with the robot hidden (outline) so the occluded
part shows. A ``.json`` sidecar holds the numbers printed in the titles.

usage: overlay_gt.py --gt GT_DIR --episode CELL__STEM [--calls 0,5,10] --out PNG
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from AG3S.ag3s.experiments.common import figstyle  # noqa: E402

CAMS = (("head", "obs_agentview_image"), ("left_wrist", "obs_robot0_eye_in_hand_image"))


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float64) / 255.0


def colour_table(instances):
    cat = [hex_rgb(c) for c in figstyle.CATEGORICAL]
    lut = np.zeros((256, 3))
    others = [cat[2], cat[3], cat[5], cat[6], cat[7]]
    j = 0
    for inst in instances:
        i, role = inst["id"], inst["role"]
        if role == "target":
            lut[i] = cat[1]
        elif role == "destination":
            lut[i] = cat[0]
        elif inst.get("same_category") or inst.get("same_model"):
            lut[i] = cat[4]
        elif role == "robot":
            lut[i] = (0.45, 0.45, 0.45)
        elif role in ("background",) or i == 0:
            lut[i] = (1.0, 1.0, 1.0)
        elif role == "support":
            lut[i] = (0.85, 0.85, 0.80)
        else:
            lut[i] = others[j % len(others)] * 0.6 + 0.4
            j += 1
    return lut


def outline(mask):
    m = mask.astype(bool)
    inner = m.copy()
    inner[1:] &= m[:-1]; inner[:-1] &= m[1:]; inner[:, 1:] &= m[:, :-1]; inner[:, :-1] &= m[:, 1:]
    return m & ~inner


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--episode", required=True, help="CELL__STEM (file name without .npz)")
    ap.add_argument("--calls", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if out.exists():
        raise SystemExit("refusing to overwrite {}".format(out))
    z = np.load(pathlib.Path(a.gt) / "episodes" / (a.episode + ".npz"))
    inst = json.loads(str(z["instances_json"]))
    prov = json.loads(str(z["provenance_json"]))
    run = pathlib.Path(prov["run"])
    stem = prov["stem"]
    e = np.load(run / "episodes" / (stem + ".npz"))
    rgbs = {cam: e[key] for cam, key in CAMS}
    frames = z["call_obs_index"]
    C = len(frames)
    calls = [int(x) for x in a.calls.split(",")] if a.calls else sorted(set(np.linspace(0, C - 1, 4).astype(int)))
    lut = colour_table(inst["instances"])
    t_id = [i["id"] for i in inst["instances"] if i["role"] == "target"][0]
    tags = {}
    for line in (pathlib.Path(a.gt) / "tags" / (prov["cell"] + ".jsonl")).read_text().splitlines():
        r = json.loads(line)
        if r["stem"] == stem:
            tags[r["call"]] = r
    fig, axes = plt.subplots(len(calls), 6, figsize=(18, 3.2 * len(calls)), squeeze=False)
    side = {"episode": a.episode, "calls": []}
    for row, k in enumerate(calls):
        f = int(frames[k])
        tg = tags.get(k, {})
        side["calls"].append({kk: tg.get(kk) for kk in ("call", "obs_index", "occ_frac_combined", "vis_touch_mm",
                                                        "vis_touch_neighbour", "target_visible_px_head",
                                                        "target_visible_px_left_wrist", "occluded", "touching",
                                                        "similar", "single")})
        for c, (cam, _) in enumerate(CAMS):
            rgb = rgbs[cam][f][::-1].astype(np.float64) / 255.0   # OpenCV rows, as the GT
            sr = z["seg_robot/" + cam][k]
            sn = z["seg_norobot/" + cam][k]
            ax = axes[row][3 * c]
            ax.imshow(rgb)
            ax.set_title("{} call {} (obs {})".format(cam, k, f), fontsize=9)
            ax = axes[row][3 * c + 1]
            ax.imshow(0.45 * rgb + 0.55 * lut[sr])
            ax.set_title("instances (orange target, blue dest, pink same-cat)", fontsize=8)
            ax = axes[row][3 * c + 2]
            vis = np.zeros(sr.shape + (3,)) + rgb * 0.5
            vis[sr == t_id] = hex_rgb(figstyle.CATEGORICAL[1])
            vis[outline(sn == t_id)] = (1.0, 0.0, 0.0)
            ax.imshow(vis)
            occ = tg.get("occ_frac_" + cam)
            ax.set_title("target px {} / no-robot {}  occ {}".format(
                int((sr == t_id).sum()), int((sn == t_id).sum()), "-" if occ is None else "{:.2f}".format(occ)),
                fontsize=8)
        tags_s = " ".join(n for n in ("occluded", "touching", "similar", "single") if tg.get(n))
        axes[row][0].set_ylabel("{}\n{} touch {} mm".format(tags_s, tg.get("vis_touch_neighbour"), tg.get("vis_touch_mm")),
                                fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("{}  target {}  (red outline = target with robot hidden)".format(a.episode, inst["target"]), fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    out.with_suffix(".json").write_text(json.dumps(side, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
