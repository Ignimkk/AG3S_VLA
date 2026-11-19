"""실물 RB-Y1 충돌 rollout 의 2D 측면 궤적 그림 (2 행: red block · cup), 벡터 PDF + 숫자 sidecar JSON.

각 행: 정책 그대로 실행한 궤적 (충돌, 주황) 과 같은 정책 chunk 에 회피를 적용한 궤적 (파랑) 을 겹친다.
- 가로: 운반 방향 = base y, 장애물 컵 축을 0 으로 (trial 마다 컵 위치가 조금 달라도 같은 실루엣에 겹친다).
- 세로: 쥔 물체 아래 끝의 테이블 위 높이. 기록은 관절뿐이라 TCP (FK 손가락 끝, hand_capsules_v1) 높이에서
  잡는 순간의 TCP 높이를 뺀다 (잡을 때 물체 아래 끝 = 테이블).
- 장애물 · bin 은 실제 높이 실루엣 (컵: 겹친 두 개 17 cm / 한 개 13 cm, 입구 8 cm; bin 10 cm, head stereo 로 잼).
  수평 위치는 첫 장면 head 이미지 화소 -> calibration v4 광선과 평면 교점.
- 충돌 x: 정책 궤적에서 물체 아래 끝이 장애물 높이보다 낮고 수평으로 (컵 반지름 + 물체 반 폭) 안에 처음 들어간 점.
- 회피: demo_avoid.avoid.modify_chunk_arc 를 비관적 closed-loop 로 재생 (정책은 기록된 chunk 그대로, 로봇은 고친 명령을
  client 규칙 0.05 rad/step 으로 따름). 점선 = 사진 trial 의 정책 원래 chunk (실행한 앞 step), 실선 = 실행 궤적.
- 얇은 선 = 같은 과제 · 같은 장애물의 다른 trial, 굵은 선 = 사진 trial.
usage: python integration/rby1/real/figures/traj_side_view.py --out outputs/2026-11-16_traj_figure/traj_side_view
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "integration/rby1/real/demo_avoid"))
sys.path.insert(0, str(ROOT / "integration/rby1/real/calib"))
import cv2  # noqa: E402

import avoid as av  # noqa: E402
import handeye_check as hc  # noqa: E402

CALIB = ROOT / "integration/rby1/real/calib/results/calib_board1_1114_v4.json"
CUP_TOP_R, CUP_BOT_R = 0.040, 0.030          # 입구 8 cm, 바닥 약 6 cm (테이퍼)
BIN_H = 0.10                                  # bin 테두리 높이 (head stereo, 두 테이블 모두 0.09-0.10 m)

TASKS = {
    "red": dict(  # red block, 장애물 = 겹친 컵 두 개 17 cm, 회색 테이블 (z 0.7385, 11-15 밤 head stereo)
        label="red block ep012", hit_chunk=12, x_rule="silhouette",
        table_z=0.7385, obs_h=0.17, obj_half=0.032, obj_below_note="block",
        anchor_px=(470, 278), anchor_dz=0.03,  # 첫 frame 의 red block 화소 (윗면 근처). 장애물 · bin 을 잡은 물체 기준으로 놓는 데 씀
        trials=[  # (rollout dir, 컵 테두리 중심 화소 (crop640), 사진 trial?)
            ("20261115_105233", (425, 194), True),
            # 2026-11-16 사용자 지시로 제외: shadow 실행 121105 (rim px 419,183), 122656 (435,153).
            # 컵 위치가 2-8 cm 달랐고 충돌을 영상으로 확인하지 않았음.
        ]),
    "cup": dict(  # cup -> basket, 장애물 = 컵 한 개 13 cm, 흰 테이블 (z 0.7134, sidecar head stereo)
        label="cup ep06", hit_chunk=6, x_rule="silhouette", table_z=0.7134, obs_h=0.13, obj_half=0.040, obj_below_note="cup",
        trials=[("outputs/2026-11-16_traj_figure/raw/20261115_102937", (447, 213), True)]),
}


def head_geom():
    C = json.load(open(CALIB))
    T = np.array(C["T_base_headcam_left_eye"])
    conf = sorted((ROOT / "outputs/calib_raw/board1_1114_v2/calib_board1_1114").glob("info_*/SN23282.conf"))[0]
    K_raw, dist = hc.zed_left_hd(conf)
    return T, hc.zed_crop_K(K_raw), dist


def ray_plane(uv, z, T, K, dist):
    n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d = (T[:3, :3] @ np.c_[n, np.ones(len(n))].T).T
    o = T[:3, 3]
    return o + ((z - o[2]) / d[:, 2])[:, None] * d


def bin_y_extent(img, z_rim, T, K, dist):
    """bin (파랑) 화소의 좌우 끝 열 -> 테두리 높이 평면 교점의 base y 범위."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 1] > 90) & (hsv[..., 2] > 40)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys = []
    rows = range(st[k, 1] + st[k, 3] // 4, st[k, 1] + 3 * st[k, 3] // 4, 4)
    for r in rows:
        cols = np.nonzero(lab[r] == k)[0]
        if len(cols) > 10:
            P = ray_plane([[cols.min(), r], [cols.max(), r]], z_rim, T, K, dist)
            ys.append(sorted(P[:, 1]))
    ys = np.array(ys)
    return float(np.median(ys[:, 0])), float(np.median(ys[:, 1]))


def held_window(cmd_g):
    c = np.nonzero(cmd_g < 0.5)[0]
    i0 = int(c[0])
    o = np.nonzero((np.arange(len(cmd_g)) > i0) & (cmd_g > 0.9))[0]
    i1 = int(o[0]) if len(o) else len(cmd_g) - 1
    return i0, i1


def tips(kin, Q, ql):
    f = kin.fingertip_local
    out = []
    for q in Q:
        T = kin.pose(np.asarray(q, float), ql)
        out.append(T[:3, :3] @ f + T[:3, 3])
    return np.array(out)


def collision_index(s, h, obs_h, r_top, half, window=None, lift_min=2.0):
    """held 구간 안 index. window=(k0, k1) 를 주면 (사진 trial: 영상에서 본 충돌 chunk) 그 안에서 처음 겹치는 step,
    없으면 k0. 아니면 물체 중심이 장애물 입구 위 (|s| < r_top) 이고 아래 끝이 장애물보다 낮은 첫 step (물체를 lift_min cm
    넘게 든 뒤). 옆 거리 (r_top + half) 기준은 잡는 자리의 FK 수평 오차 2-3 cm 때문에 컵 옆에서 들어 올리는 것까지 '겹침'
    으로 잡으므로 쓰지 않는다."""
    if window == "silhouette":
        # 2026-11-16 사용자 지시 (두 과제 같은 기준, 컵 접근 쪽): 잡은 물체의 옆 가장자리 (중심 ± half) 가
        # 테이퍼 장애물 실루엣 (반지름 r(h), 높이 obs_h) 에 처음 닿는 step. red 는 FK-camera 수평 오차를 영상으로 보정한 뒤라
        # 잡는 자리에서 닿는 거짓 겹침이 없다.
        r_h = CUP_BOT_R * 100 + (r_top - CUP_BOT_R * 100) * np.clip(h / obs_h, 0, 1)
        hit = np.nonzero((h < obs_h) & (np.abs(s) - half < r_h) & (h > lift_min))[0]
        return int(hit[0]) if len(hit) else None
    if window is not None:
        over = (h < obs_h) & (np.abs(s) < r_top + half)
        k0, k1 = max(0, window[0]), min(len(s), window[1])
        hit = np.nonzero(over[k0:k1])[0]
        return int(k0 + hit[0]) if len(hit) else int(k0)
    hit = np.nonzero((h < obs_h) & (np.abs(s) < r_top) & (h > lift_min))[0]
    return int(hit[0]) if len(hit) else None


def simulate_arc(d, kin, box, cfg, exec_steps):
    """비관적 closed-loop: 정책 = 기록 chunk, 로봇 = 고친 명령을 0.05 rad/step 으로. (실행 q 열, 각 chunk 의 정책 원래 행)."""
    ch, S = d["chunks"].astype(float), d["obs_state"].astype(float)
    q = S[0, 8:15].copy()
    phase = "pre"
    Q, pol = [], []
    for i in range(len(ch)):
        st = S[i].copy()
        st[8:15] = q
        closed = st[15] < cfg.state_closed_below
        phase = "held" if (phase == "pre" and closed) else ("released" if phase == "held" and not closed else phase)
        c, _ = av.modify_chunk_arc(ch[i], st, kin, box, cfg, active=phase in ("held", "released"))
        pol.append((len(Q), ch[i][:exec_steps, 8:15]))
        for k in range(exec_steps):
            q = q + np.clip(c[k, 8:15] - q, -0.05, 0.05)
            Q.append(q.copy())
    return np.array(Q), pol


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="출력 경로 (확장자 없이): .pdf · .png · .json")
    ap.add_argument("--width-cm", type=float, default=2.8)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    from AG3S.ag3s.experiments.common import figstyle

    kin = av.RightArmKinematics(str(ROOT / "integration/rby1/real/calib/results/hand_capsules_v1.json"))
    T, K, dist = head_geom()
    C_POL, C_AG = figstyle.CATEGORICAL[1], figstyle.CATEGORICAL[0]   # 주황 = 정책 (충돌), 파랑 = 회피
    rec = {"tasks": {}}
    data = {}
    for name, tk in TASKS.items():
        rows = []
        for rdir, rim_px, pictured in tk["trials"]:
            d = np.load(ROOT / rdir / "rollout.npz")
            summ = json.load(open(ROOT / rdir / "summary.json"))
            exec_steps = int(summ["args"]["exec_steps"])
            img = cv2.imread(str(ROOT / rdir / "frames_full/0000_cam_high.jpg"))
            tz = tk["table_z"]
            cup = ray_plane([rim_px], tz + tk["obs_h"], T, K, dist)[0]
            ql = d["meas_q_left"][0].astype(float)
            i0, i1 = held_window(d["cmd_g"])
            P = tips(kin, d["meas_q_right"], ql)
            # 2026-11-16: FK 와 head camera 사이 수평 오차 (2-3 cm) 보정. 잡을 물체의 head 영상 위치를 잡는 순간의 FK TCP 에 맞추고,
            # 같은 영상에서 잰 장애물 · bin 을 그만큼 옮긴다 (장애물-물체 상대 위치는 영상 값).
            off = np.zeros(2)
            if pictured and tk.get("anchor_px") is not None:
                blk = ray_plane([tk["anchor_px"]], tz + tk["anchor_dz"], T, K, dist)[0]
                off = P[i0, :2] - blk[:2]
                cup = cup.copy()
                cup[:2] = cup[:2] + off
            below = float(P[i0, 2] - tz)                 # TCP - 물체 아래 끝 (잡는 순간 물체 = 테이블)
            s = (P[:, 1] - cup[1]) * 100
            h = (P[:, 2] - P[i0, 2]) * 100
            win = (tk["hit_chunk"] * exec_steps - i0, (tk["hit_chunk"] + 1) * exec_steps - i0) if pictured else None
            if pictured and tk.get("x_rule") == "silhouette":
                win = "silhouette"
            hit = collision_index(s[i0:i1 + 1], h[i0:i1 + 1], tk["obs_h"] * 100, CUP_TOP_R * 100, tk["obj_half"] * 100, window=win)
            # 회피 재생 (같은 trial 의 기록 chunk)
            r = CUP_TOP_R + 0.005
            box = av.Box(np.array([cup[0] - r, cup[1] - r, tz]), np.array([cup[0] + r, cup[1] + r, tz + tk["obs_h"]]))
            cfg = av.AvoidConfig(modify_steps=20, climb_rate_m=0.015, arc_block_below_tip_m=below,
                                 arc_block_half_m=tk["obj_half"])
            Qs, pol = simulate_arc(d, kin, box, cfg, exec_steps)
            Ps = tips(kin, Qs, ql)
            # 시뮬레이션의 held 구간: 기록의 cmd_g 와 같은 step index (chunk 순서 · exec_steps 가 같다)
            j1 = min(i1, len(Ps) - 1)
            s2 = (Ps[:, 1] - cup[1]) * 100
            h2 = (Ps[:, 2] - P[i0, 2]) * 100
            hit2 = collision_index(s2[i0:j1 + 1], h2[i0:j1 + 1], tk["obs_h"] * 100, CUP_TOP_R * 100, tk["obj_half"] * 100)   # 입구 위 기준
            pol_xy = []
            if pictured:
                for k0, rows_q in pol:
                    if k0 + exec_steps <= i0 or k0 > j1:
                        continue
                    Pp = tips(kin, rows_q, ql)
                    pol_xy.append((((Pp[:, 1] - cup[1]) * 100).tolist(), ((Pp[:, 2] - P[i0, 2]) * 100).tolist()))
            b0, b1 = bin_y_extent(img, tz + BIN_H, T, K, dist) if pictured else (None, None)
            if b0 is not None:
                b0, b1 = b0 + off[1], b1 + off[1]
            rows.append(dict(rollout=rdir, pictured=pictured, cup_axis_xy=cup[:2].round(4).tolist(), rim_px=list(rim_px),
                             grasp_step=i0, release_step=i1, fk_camera_offset_xy_cm=(off * 100).round(2).tolist(), tcp_minus_object_bottom_m=round(below, 4),
                             policy=dict(s=s[i0:i1 + 1].tolist(), h=h[i0:i1 + 1].tolist(), hit=hit),
                             avoid=dict(s=s2[i0:j1 + 1].tolist(), h=h2[i0:j1 + 1].tolist(), hit=hit2,
                                        max_h=float(h2[i0:j1 + 1].max())),
                             policy_chunks=pol_xy,
                             bin_s=None if b0 is None else [(b0 - cup[1]) * 100, (b1 - cup[1]) * 100],
                             min_clear_policy_cm=None, ))
        data[name] = rows
        rec["tasks"][name] = {"label": tk["label"], "table_z": tk["table_z"], "obstacle_h_m": tk["obs_h"],
                              "held_object_half_width_m": tk["obj_half"], "trials": rows}

    # ---- 그림 (최종 크기 그대로, 글자 6 pt) ----
    plt.rcParams.update({"font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
                         "axes.linewidth": 0.4, "xtick.major.width": 0.4, "ytick.major.width": 0.4,
                         "xtick.major.size": 1.5, "ytick.major.size": 1.5, "xtick.major.pad": 1, "ytick.major.pad": 1})
    W = a.width_cm / 2.54
    fig, axes = plt.subplots(2, 1, figsize=(W, W * 1.62), sharex=True, sharey=True)
    xlim, ylim = (-22, 30), (-2, 30)
    for ax, name in zip(axes, ("red", "cup")):
        tk, rows = TASKS[name], data[name]
        pic = [r for r in rows if r["pictured"]][0]
        oh = tk["obs_h"] * 100
        # 장애물 컵 실루엣 (테이퍼)
        ax.add_patch(Polygon([[-CUP_BOT_R * 100, 0], [CUP_BOT_R * 100, 0], [CUP_TOP_R * 100, oh], [-CUP_TOP_R * 100, oh]],
                             closed=True, fc="#c9c7c1", ec="none", zorder=1))
        # bin: 벽 두께 1 cm, 높이 10 cm (U 자)
        b0, b1 = sorted(pic["bin_s"])
        bh = BIN_H * 100
        ax.add_patch(Polygon([[b0, 0], [b1, 0], [b1, bh], [b1 - 1, bh], [b1 - 1, 1], [b0 + 1, 1], [b0 + 1, bh], [b0, bh]],
                             closed=True, fc="#8e8c86", ec="none", zorder=1))
        ax.axhline(0, color=figstyle.INK_2, lw=0.4, zorder=1)
        for r in rows:
            lw = 1.0 if r["pictured"] else 0.35
            al = 1.0 if r["pictured"] else 0.6
            ax.plot(r["policy"]["s"], r["policy"]["h"], color=C_POL, lw=lw, alpha=al, zorder=3, solid_capstyle="round")
            ax.plot(r["avoid"]["s"], r["avoid"]["h"], color=C_AG, lw=lw, alpha=al, zorder=4, solid_capstyle="round")
            if r["policy"]["hit"] is not None:
                k = r["policy"]["hit"]
                ax.plot(r["policy"]["s"][k], r["policy"]["h"][k], marker="x", ms=3.2 if r["pictured"] else 2,
                        mew=0.8 if r["pictured"] else 0.5, color=figstyle.INK, zorder=6)
        # 2026-11-16 사용자 지시: 정책 · 회피 궤적 사이 음영 (회피가 정책에서 벗어난 구간) 과 잡기 ● / 놓기 ▼ 표시
        ps, ph = np.asarray(pic["policy"]["s"]), np.asarray(pic["policy"]["h"])
        qs, qh = np.asarray(pic["avoid"]["s"]), np.asarray(pic["avoid"]["h"])
        ax.fill(np.r_[qs, ps[::-1]], np.r_[qh, ph[::-1]], fc=C_AG, alpha=0.13, ec="none", zorder=0.5)
        ax.plot(ps[0], ph[0], marker="o", ms=2.2, mfc=figstyle.INK, mec="none", zorder=7)
        ax.plot(ps[-1], ph[-1], marker="v", ms=2.4, mfc=C_POL, mec="none", zorder=7)
        ax.plot(qs[-1], qh[-1], marker="v", ms=2.4, mfc=C_AG, mec="none", zorder=7)
        # 정책 원래 chunk 점선은 2026-11-16 사용자 지시로 뺐다 (기록 chunk = 실행 궤적이라 주황선과 겹침). 숫자는 json 에 남김.
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([-20, 0, 20])
        ax.set_yticks([0, 10, 20, 30])
        ax.text(0.0, 1.02, tk["label"], transform=ax.transAxes, ha="left", va="bottom", fontsize=6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[1].set_xlabel("transport y (cm)", labelpad=1)
    fig.supylabel("held-object bottom z (cm)", x=0.03, fontsize=6)
    fig.subplots_adjust(left=0.30, right=0.98, top=0.93, bottom=0.12, hspace=0.32)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=600)
    rec["figure"] = {"width_cm": a.width_cm, "height_cm": round(a.width_cm * 1.62, 2), "font_pt": 6, "xlim_cm": xlim, "ylim_cm": ylim,
                     "x": "base y minus obstacle-cup axis y (transport direction), cm",
                     "y": "held-object bottom height above table = TCP(FK fingertip) z - TCP z at grasp, cm",
                     "colors": {"policy (collided)": C_POL, "avoidance (AG3S + arc, offline pessimistic replay)": C_AG},
                     "thick": "pictured trial", "thin": "other trials, same task and obstacle (none drawn: red shadow trials removed 2026-11-16)",
                     "dashed": "not drawn (removed 2026-11-16); policy_chunks kept in json", "shade": "region between policy and avoidance paths (pictured trial)", "dot": "grasp (start of held phase)", "triangle": "release, colour = path",
                     "x_marker": "red and cup (x_rule silhouette): first step after a 2 cm lift where the held object's side edge (centre +- half width) touches the tapered obstacle silhouette; red positions corrected for the FK-camera horizontal offset; previous rule: first step in the video-observed collision chunk (red 12, cup 6) with object bottom below "
                                 "obstacle top and |y| < cup top radius + object half width (else the chunk's first step); other trials: "
                                 "first step after a 2 cm lift with the object centre over the cup opening (|y| < 4 cm) and bottom below the top"}
    pathlib.Path(out.with_suffix(".json")).write_text(json.dumps(rec, indent=1, default=float))
    for name, rows in data.items():
        for r in rows:
            print(name, r["rollout"], "pictured" if r["pictured"] else "", "grasp", r["grasp_step"], "release", r["release_step"],
                  "hit policy", r["policy"]["hit"], "hit avoid", r["avoid"]["hit"], "avoid max h %.1f" % r["avoid"]["max_h"],
                  "bin_s", None if r["bin_s"] is None else np.round(r["bin_s"], 1).tolist(), "cup", r["cup_axis_xy"])


if __name__ == "__main__":
    main()
