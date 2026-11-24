"""Shared loaders for the real RB-Y1 visualisations (2026-11-21 final-configuration server record + bridge requests)."""
import glob, json, os, sys
import numpy as np
WT = "/mnt/dev/AG3S_VLA-rby1real"
sys.path.insert(0, WT + "/outputs/2026-11-20_rby1_real_basket_left_ag3s")
import depth_candidates as D          # noqa: E402  (RB-Y1 FK with calib v6, joint index helpers)
RUN = "/mnt/dev/AG3S_VLA-storage/results/benchmark/20261121T161755+0900_77c8da7b2221_rby1real-ag3s-basket_left_full-on-sdm/constraints/run_0000"
BL = WT + "/outputs/2026-11-21_rby1_real_basket_left_live2/bridge_logs"
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "vis")
TZ = 0.7131
TRIALS = {"20261121_072751": (4, 41, 67), "20261121_072958": (5, 68, 90), "20261121_073149": (6, 91, 114),
          "20261121_073505": (8, 131, 159), "20261121_073934": (10, 179, 198), "20261121_074153": (11, 199, 220),
          "20261121_074342": (12, 221, 238), "20261121_074518": (13, 239, 261)}
EP = {v[0]: k for k, v in TRIALS.items()}
L = [D.names.index(f"left_arm_{k}") for k in range(7)]
FS = sorted(glob.glob(RUN + "/chunk_*.npz"))
C = dict(pol="#eb6834", ag="#2a78d6", tgt="#1baf7a", obs="#9a9990", ink="#0b0b0b", mut="#6b6a64", grid="#e4e3df", bg="#fcfcfb")


def style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": C["mut"], "axes.labelcolor": C["ink"], "xtick.color": C["mut"],
                         "ytick.color": C["mut"], "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
                         "figure.facecolor": C["bg"], "axes.facecolor": C["bg"], "savefig.facecolor": C["bg"]})


def rec(seq):
    z = np.load(FS[seq - 1], allow_pickle=True)
    return z, json.loads(str(z["summary_json"]))


def ep_of(seq):
    for t, (ep, a, b) in TRIALS.items():
        if a <= seq <= b:
            return ep
    raise KeyError(seq)


def request(seq):
    return np.load(f"{BL}/ep{ep_of(seq):03d}_requests/req{seq:05d}.npz", allow_pickle=True)


def q_full(seq):
    return np.asarray(request(seq)["raw__joints24"], float)[D.keep]


def img(req, cam="cam_high"):
    a = req[f"images__{cam}"]
    return np.transpose(a, (1, 2, 0)) if a.shape[0] == 3 else a


def tcp(q):
    T = D.chain.link_pose(q, "ee_left"); return (T @ np.array([0, 0, -0.10, 1.0]))[:3], T


def esdf_lookup(G, o, vs, S):
    ijk = np.floor((S - o) / vs).astype(int); ok = np.all((ijk >= 0) & (ijk < np.array(G.shape)), -1)
    out = np.full(S.shape[:-1], np.inf); out[ok] = G[tuple(ijk[ok].T)]; return out
