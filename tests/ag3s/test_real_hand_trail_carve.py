"""RBY1-REAL RHT -- the real RB-Y1 hand trail carve (`--real-hand-trail-carve`, `hand_voxel_carve` mode `real_trail`).

Why (11-15 real closed loop, analysed 2026-11-18): in the held phase the policy reference penetrated occupied fine voxels that
had no current-cloud point within 15 mm (10 of 12 violating requests: 0 %), 6-15 cm from the hand's earlier positions -- ghosts
of the real hand (larger than the model, camera-joint skew 20-83 ms) and of the object in it, which the TSDF keeps (no decay).
CPU only.

| # | property |
|---|---|
| 1 | `hand_carve_hits` real_trail: the hand now is freed as is; the trail only where this frame has no point within support_m; floor / destination / target rules kept; count of supported trail voxels kept |
| 2 | `AG3S._hand_carve_spec` real_trail: real hand links (capsules on arm_6, ee, fingers) only, current +g_cur, trail +g_tr, history cap, support points |
| 3 | CLI: off by default; section values; RB-Y1 only, needs the hand capsules, curobo + fine; value flags need the switch |
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from AG3S.ag3s.fields.curobo_builder import hand_carve_hits

VOXEL = 0.005


def _grid(lo, hi, h=VOXEL):
    axes = [np.arange(l + 0.5 * h, u, h) for l, u in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _real_spec(now, old, *, r=0.02, g_cur=0.01, g_tr=0.025, support=None, support_m=0.015, **kw):
    now, old = np.asarray(now, float).reshape(1, 3), np.asarray(old, float).reshape(1, 3)
    c = np.vstack([now, old])
    rr = np.array([r + g_cur, r + g_tr])
    base = dict(mode="real_trail", centres=c, radii=rr, z_min=np.full(2, -np.inf), destination=None, dest_pad=0.0,
                protect_ball=None, protect_points=None, protect_tol=0.0,
                current={"centres": now, "radii": np.array([r + g_cur])},
                support_points=None if support is None else np.asarray(support, float).reshape(-1, 3), support_m=support_m)
    base.update(kw)
    return base


# ============================================================================ 1 the carve rule
def test_trail_frees_only_unsupported_voxels_and_the_hand_now_as_is():
    now, old = np.array([0.15, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])
    pts = _grid((-0.06, -0.06, -0.06), (0.21, 0.06, 0.06))
    # a static obstacle seen now: observed points on the +y half of the old position's ball
    support = pts[(np.linalg.norm(pts - old, axis=1) <= 0.045) & (pts[:, 1] > 0.0)]
    hit, info = hand_carve_hits(pts, _real_spec(now, old, support=support))
    in_now = np.linalg.norm(pts - now, axis=1) <= 0.03
    in_old = np.linalg.norm(pts - old, axis=1) <= 0.045
    from scipy.spatial import cKDTree

    supported = cKDTree(support).query(pts)[0] <= 0.015
    expect = in_now | (in_old & ~supported)
    assert np.array_equal(hit, expect)
    assert (in_old & supported & ~hit).any()                                        # the seen obstacle is kept
    assert info["n_trail_supported_kept"] == int((in_old & ~in_now & supported).sum())
    assert info["n_freed"] == int(expect.sum())


def test_the_hand_now_is_freed_even_where_observed():
    now = np.array([0.0, 0.0, 0.0])
    pts = _grid((-0.04,) * 3, (0.04,) * 3)
    hit, info = hand_carve_hits(pts, _real_spec(now, [1.0, 1.0, 1.0], support=pts))   # every voxel observed now
    assert np.array_equal(hit, np.linalg.norm(pts - now, axis=1) <= 0.03)
    assert info["n_trail_supported_kept"] == 0


def test_no_cloud_frees_the_whole_trail_and_the_floor_destination_target_rules_hold():
    now, old = np.array([0.15, 0.0, 0.10]), np.array([0.0, 0.0, 0.10])
    pts = _grid((-0.06, -0.06, 0.04), (0.21, 0.06, 0.16))
    spec = _real_spec(now, old, support=None, z_min=np.array([0.08, 0.08]),
                      destination=np.array([[0.0, 0.04, 0.10]]), dest_pad=0.02,
                      protect_ball=(np.array([0.15, 0.0, 0.13]), 0.012))
    hit, info = hand_carve_hits(pts, spec)
    assert not hit[pts[:, 2] < 0.08].any()                                           # never below the floor
    assert not hit[np.linalg.norm(pts - [0.0, 0.04, 0.10], axis=1) < 0.02].any()     # never near the destination
    assert not hit[np.linalg.norm(pts - [0.15, 0.0, 0.13], axis=1) <= 0.012].any()   # never inside the target
    assert hit[np.linalg.norm(pts - [0.0, -0.03, 0.10], axis=1) < 0.004].all()       # the unsupported trail is freed
    assert info["n_trail_supported_kept"] == 0 and info["n_excluded_target"] > 0


def test_other_modes_have_no_support_rule_or_key():
    pts = _grid((-0.04,) * 3, (0.04,) * 3)
    spec = _real_spec([0, 0, 0], [1, 1, 1], support=pts)
    spec["mode"] = "current"
    hit, info = hand_carve_hits(pts, spec)
    assert "n_trail_supported_kept" not in info and hit.sum() == info["n_freed"]


# ============================================================================ 2 the pipeline's spec
class _RealHand:
    """A toy RB-Y1 self-filter model: a torso sphere, two real-hand capsule spheres (arm_6), an ee sphere, a finger sphere."""

    sphere_link_names = ("link_torso_5", "link_right_arm_6", "link_right_arm_6", "ee_right", "ee_finger_r1")
    BASE = np.array([[0.0, 0.0, 1.0], [0.5, -0.2, 0.9], [0.5, -0.2, 0.85], [0.5, -0.2, 0.82], [0.5, -0.2, 0.78]])
    RADII = np.array([0.15, 0.07, 0.06, 0.02, 0.01])

    def sphere_centers_numeric(self, q):
        return self.BASE + np.asarray(q, np.float64).reshape(1, 3), self.RADII.copy()


def _pipeline(history=(), n_hist=3):
    from AG3S.ag3s.runtime.pipeline import AG3S

    plane = types.SimpleNamespace(normal=np.array([0.0, 0.0, 1.0]), offset=0.7165)
    carve = {"mode": "real_trail", "history": n_hist, "current_grow_m": 0.010, "trail_grow_m": 0.010, "support_m": 0.015}
    fake = types.SimpleNamespace(
        hand_voxel_carve=carve, _hand_carve_history=list(history), _frame_filter_model=_RealHand(), _guard_pad=lambda: VOXEL,
        _support_plane_z=AG3S._support_plane_z, HAND_CARVE_HISTORY=AG3S.HAND_CARVE_HISTORY,
        HAND_CARVE_TRAIL_M=AG3S.HAND_CARVE_TRAIL_M, HAND_CARVE_NEAR_M=AG3S.HAND_CARVE_NEAR_M,
        HAND_CARVE_LINKS=AG3S.HAND_CARVE_LINKS, REAL_HAND_LINK_KEYS=AG3S.REAL_HAND_LINK_KEYS)
    return fake, AG3S._hand_carve_spec.__get__(fake), [plane]


def test_real_spec_is_the_real_hand_now_and_the_trail():
    past = [np.array([0.0, 0.01 * k, 0.0]) for k in range(1, 6)]
    fake, spec_fn, surfaces = _pipeline(history=past, n_hist=3)
    cloud = np.array([[0.5, -0.2, 0.75], [0.6, 0.0, 0.8]])
    spec = spec_fn(np.zeros(3), surfaces, None, None, None, observed_points=cloud)
    assert spec["mode"] == "real_trail" and spec["links"] == ["ee_finger_r1", "ee_right", "link_right_arm_6"]
    n_hand = 4                                                                        # the torso sphere is not the hand
    np.testing.assert_allclose(spec["current"]["centres"], _RealHand.BASE[1:])
    np.testing.assert_allclose(spec["current"]["radii"], _RealHand.RADII[1:] + 0.010)
    assert spec["history"] == 5 and len(spec["centres"]) == n_hand * (1 + 5)           # all 5 remembered states are used ...
    assert len(fake._hand_carve_history) == 3                                          # ... and the memory is cut to `history`
    assert sorted(np.round(spec["radii"][n_hand:], 4).tolist()) == sorted(np.round(np.tile(_RealHand.RADII[1:] + 0.010, 5), 4).tolist())
    assert spec["n_spheres_raw"] == n_hand * 6 and spec["free_weight"] == 1.0
    np.testing.assert_allclose(spec["support_points"], cloud)
    assert spec["support_m"] == 0.015 and spec["n_observed"] == 2 and spec["r_m"] == 0.010
    np.testing.assert_allclose(spec["z_min"], 0.7165 + VOXEL)                          # support plane + one fine voxel


def test_real_spec_without_history_or_cloud():
    fake, spec_fn, surfaces = _pipeline()
    spec = spec_fn(np.zeros(3), surfaces, None, None, None)
    assert spec["history"] == 0 and len(spec["centres"]) == 4 and spec["support_points"] is None and spec["n_observed"] == 0
    assert len(fake._hand_carve_history) == 1


# ============================================================================ 3 CLI
BASE = ["--config", "cfg", "--checkpoint", "/ckpt", "--model-xml", "/scene.xml"]


def _parse(*a):
    from AG3S.trajopt import serve_safe

    ap = serve_safe.build_parser()
    return ap, ap.parse_args([*BASE, *a])


HAND = "integration/rby1/real/calib/results/hand_capsules_v1.json"


def test_cli_off_by_default_and_the_section():
    from AG3S.trajopt import serve_safe

    _, off = _parse()
    assert not off.real_hand_trail_carve and serve_safe.hand_voxel_carve_section(off) == {}
    _, on = _parse("--real-hand-trail-carve")
    assert serve_safe.hand_voxel_carve_section(on) == {"mode": "real_trail", "history": 12, "current_grow_m": 0.010,
                                                       "trail_grow_m": 0.010, "support_m": 0.015}
    _, on = _parse("--real-hand-trail-carve", "--real-hand-trail-history", "6", "--real-hand-trail-grow-mm", "30",
                   "--real-hand-trail-current-mm", "5", "--real-hand-trail-support-mm", "20")
    assert serve_safe.hand_voxel_carve_section(on) == {"mode": "real_trail", "history": 6, "current_grow_m": 0.005,
                                                       "trail_grow_m": 0.030, "support_m": 0.020}


def test_cli_accepts_rby1_with_the_hand_and_refuses_the_rest(capsys):
    from AG3S.trajopt import serve_safe

    ok = ("--esdf-backend", "curobo", "--fine-voxel", "0.005", "--self-filter-hand-capsules", HAND)
    ap, args = _parse(*ok, "--real-hand-trail-carve")
    serve_safe.reject_rby1_real_flags(ap, args)
    assert serve_safe.rby1_real_record_meta(args)["real_hand_trail_carve"]["mode"] == "real_trail"
    for extra, word in (((*ok, "--real-hand-trail-carve", "--robot", "panda"), "RB-Y1"),
                        (("--esdf-backend", "curobo", "--fine-voxel", "0.005", "--real-hand-trail-carve"), "--self-filter-hand-capsules"),
                        (("--self-filter-hand-capsules", HAND, "--real-hand-trail-carve"), "curobo"),
                        ((*ok, "--real-hand-trail-grow-mm", "30"), "--real-hand-trail-carve"),
                        ((*ok, "--real-hand-trail-carve", "--real-hand-trail-support-mm", "-1"), "0 이상")):
        ap, args = _parse(*extra)
        with pytest.raises(SystemExit):
            serve_safe.reject_rby1_real_flags(ap, args)
        assert word in capsys.readouterr().err


def test_a_hand_that_did_not_move_adds_its_spheres_once():
    past = [np.zeros(3)] * 6 + [np.array([0.0, 0.05, 0.0])]
    fake, spec_fn, surfaces = _pipeline(history=past, n_hist=12)
    spec = spec_fn(np.zeros(3), surfaces, None, None, None)
    assert spec["n_spheres_raw"] == 4 * 8 and len(spec["centres"]) == 4 + 4 * 2      # 6 identical states -> one copy


def test_fast_union_is_the_numpy_union():
    from AG3S.ag3s.fields.curobo_builder import _sphere_union_fast, inside_sphere_union

    rng = np.random.default_rng(1)
    p = rng.uniform(-0.2, 0.2, (3000, 3))
    c = rng.uniform(-0.2, 0.2, (900, 3))
    r = rng.uniform(0.005, 0.03, 900)
    z = rng.uniform(-0.2, 0.0, 900)
    assert np.array_equal(_sphere_union_fast(p, c, r, z), inside_sphere_union(p, c, r, z))


# ============================================================================ 4 RBY1-REAL RHG (2026-11-21, `--real-hand-trail-held-gated`)
class _RealHandHeld(_RealHand):
    """The toy hand plus two held-object spheres (`held:ee_right`, the RCV column) under the fingers."""

    sphere_link_names = _RealHand.sphere_link_names + ("held:ee_right", "held:ee_right")
    BASE = np.vstack([_RealHand.BASE, [[0.5, -0.2, 0.74], [0.5, -0.2, 0.70]]])
    RADII = np.r_[_RealHand.RADII, 0.035, 0.035]


def _pipeline_held(gated, history=()):
    fake, spec_fn, surfaces = _pipeline(history=history)
    fake._frame_filter_model = _RealHandHeld()
    if gated:
        fake.hand_voxel_carve = {**fake.hand_voxel_carve, "held_gated": True}
    return fake, spec_fn, surfaces


def test_held_gated_moves_the_held_spheres_from_current_to_the_trail():
    _, spec_fn, surfaces = _pipeline_held(False)
    off = spec_fn(np.zeros(3), surfaces, None, None, None)
    assert len(off["current"]["centres"]) == 6 and "held_gated" not in off      # default: the held column is freed as it is
    _, spec_fn, surfaces = _pipeline_held(True)
    on = spec_fn(np.zeros(3), surfaces, None, None, None)
    np.testing.assert_allclose(on["current"]["centres"], _RealHandHeld.BASE[1:5])  # the hand only
    assert on["held_gated"] == 2 and len(on["centres"]) == 6                     # the held spheres are still in the volume (trail part)


def test_held_gated_keeps_an_observed_obstacle_touching_the_held_object():
    from scipy.spatial import cKDTree

    # an obstacle wall 3-4 cm beside the held sphere centre (0.5, -0.2, 0.74): inside the held sphere + 10 mm, observed by this frame
    wall = _grid((0.53, -0.22, 0.73), (0.545, -0.18, 0.75))
    wall = wall[np.abs(wall[:, 0] - 0.535) < 0.006]
    for gated, kept in ((False, 0), (True, len(wall))):
        _, spec_fn, surfaces = _pipeline_held(gated)
        spec = spec_fn(np.zeros(3), surfaces, None, None, None, observed_points=wall)
        hit, _ = hand_carve_hits(wall, spec)
        assert int((~hit).sum()) == kept, (gated, int((~hit).sum()))


def test_cli_held_gated_needs_the_trail_carve(capsys):
    from AG3S.trajopt import serve_safe

    ok = ("--esdf-backend", "curobo", "--fine-voxel", "0.005", "--self-filter-hand-capsules", HAND)
    ap, args = _parse(*ok, "--real-hand-trail-carve", "--real-hand-trail-held-gated")
    serve_safe.reject_rby1_real_flags(ap, args)
    assert serve_safe.hand_voxel_carve_section(args)["held_gated"] is True
    ap, args = _parse(*ok, "--real-hand-trail-held-gated")
    with pytest.raises(SystemExit):
        serve_safe.reject_rby1_real_flags(ap, args)
    assert "--real-hand-trail-carve" in capsys.readouterr().err
