"""Grasp point of the policy and its patch in each policy image (CPU, no labels).

Conventions (from the episode `_geom.npz` `conventions_json`): T_world_cam/<cam> has OpenCV axes; K uses pixel-centre
coordinates; OpenCV image = raw[::-1]; the policy image is raw[::-1, ::-1] resized 256 -> 224, i.e.
policy256[i, j] = opencv[i, W-1-j]. Policy patch grid: 16 x 16, row-major in policy orientation (the order of the 256
image tokens of a camera block, same as `identity_centering.analyze.seg_to_patches`).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

CAMS = ("head", "left_wrist")          # token blocks 0..255, 256..511
W = 256
OCCLUSION_M = 0.03                     # observed depth this much in front of the point = occluded


def grasp_event(action: np.ndarray, gripper_qpos: np.ndarray | None = None):
    """Step index t_c of the closing that carries the object: the last open -> close transition of the gripper command
    before the final close -> open (release). LIBERO: action[:, 6] < 0 open, > 0 close. Returns None if there is none."""
    g = np.asarray(action)[:, 6] > 0
    if not g.any():
        return None
    closes = [t for t in range(1, len(g)) if g[t] and not g[t - 1]] + ([0] if g[0] else [])
    opens = [t for t in range(1, len(g)) if not g[t] and g[t - 1]]
    if not closes:
        return None
    last_open = opens[-1] if opens else len(g)
    before = [t for t in closes if t < last_open]
    return max(before) if before else None


def project(p_world: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray):
    """-> (u, v, z) in the OpenCV image (pixel centres at integers), z = depth along the optical axis."""
    pc = np.linalg.inv(T_world_cam) @ np.append(p_world, 1.0)
    z = pc[2]
    if z <= 1e-6:
        return None
    u = K[0, 0] * pc[0] / z + K[0, 2]
    v = K[1, 1] * pc[1] / z + K[1, 2]
    return float(u), float(v), float(z)


def policy_patch(u: float, v: float):
    """OpenCV pixel -> (row, col) of the 16 x 16 policy grid, or None outside the image."""
    j = (W - 1) - u                       # policy256 column
    i = v
    if not (-0.5 <= i < W - 0.5 and -0.5 <= j < W - 0.5):
        return None
    r = int(np.floor((i + 0.5) / 16))
    c = int(np.floor((j + 0.5) / 16))
    return min(max(r, 0), 15), min(max(c, 0), 15)


def episode_targets(ep_npz: pathlib.Path, geom_npz: pathlib.Path):
    """Per policy call k before the grasp: {cam: (row, col) or None, 'occluded': {cam: bool}}; plus the event record."""
    with np.load(ep_npz) as z:
        action, eef, chunk_t = z["action"], z["obs_robot0_eef_pos"], z["chunk_t"].astype(int)
    tc = grasp_event(action)
    if tc is None:
        return None, {"t_c": None}
    p_c = eef[tc]
    g = np.load(geom_npz)
    obs_index = list(int(x) for x in g["obs_index"])
    calls = []
    for k, t in enumerate(chunk_t):
        if t >= tc:
            break
        gi = obs_index.index(int(t))
        row = {"k": k, "t": int(t), "patch": {}, "occluded": {}, "uvz": {}}
        for cam in CAMS:
            pr = project(p_c, g[f"K/{cam}"][gi], g[f"T_world_cam/{cam}"][gi])
            if pr is None:
                row["patch"][cam] = None
                continue
            u, v, zc = pr
            pp = policy_patch(u, v)
            row["patch"][cam] = pp
            row["uvz"][cam] = (u, v, zc)
            if pp is not None:
                d = g[f"depth_mm/{cam}"][gi][int(round(v)), int(round(u))] / 1000.0
                row["occluded"][cam] = bool(d > 0 and d < zc - OCCLUSION_M)
        calls.append(row)
    return calls, {"t_c": int(tc), "p_c": [float(x) for x in p_c], "n_pre_calls": len(calls)}
