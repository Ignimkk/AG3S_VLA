"""RBY1-REAL calib v6 (2026-11-19): arm joint zero offsets enter the RB-Y1 geometry at the URDF (joint origin pre-rotated
about the axis), so FK_v6(q) = FK_shipped(q + dq) for every consumer, joint space untouched.
- server: env AG3S_RBY1_JOINT_ZERO_OFFSETS (set by scripts/rby1/real_ag3s_serve.sh only); Panda URDF unaffected.
- bridge: the same offsets passed explicitly from the calib JSON; its wrist camera pose equals the one the v6 fit used."""
import json
import pathlib
import sys

import numpy as np
import pytest

from AG3S.ag3s.robot_models.urdf_sphere_chain import (
    DEFAULT_RBY1_JOINTS, JOINT_ZERO_OFFSETS_ENV, RBY1_URDF, UrdfSphereChain, parse_urdf)

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "integration/rby1/real/ag3s"))
RES = ROOT / "integration/rby1/real/calib/results"
V6 = RES / "calib_wrist3_1119_v6.json"
SHOT = ROOT / "calib_wrist3_1119/W_q2_left_001/meta.json"
OFFS = json.load(open(V6))["joint_zero_offsets_rad"]["values"]


def _q(seed=0):
    return np.random.default_rng(seed).uniform(-1.0, 1.0, len(DEFAULT_RBY1_JOINTS))


def _dq():
    d = np.zeros(len(DEFAULT_RBY1_JOINTS))
    for j, v in OFFS.items():
        d[DEFAULT_RBY1_JOINTS.index(j)] = v
    return d


def test_urdf_offsets_equal_shifted_joints():
    raw = UrdfSphereChain(parse_urdf(RBY1_URDF, joint_zero_offsets={}))
    cal = UrdfSphereChain(parse_urdf(RBY1_URDF, joint_zero_offsets=OFFS))
    for seed in range(3):
        q = _q(seed)
        for link in ("link_right_arm_6", "link_left_arm_6", "link_torso_5"):
            assert np.allclose(cal.link_pose(q, link), raw.link_pose(q + _dq(), link), atol=1e-12)
        c1, _ = cal.sphere_centers_numeric(q)
        c0, _ = raw.sphere_centers_numeric(q + _dq())
        assert np.allclose(c1, c0, atol=1e-12)
    assert not np.allclose(cal.link_pose(_q(), "link_left_arm_6"), raw.link_pose(_q(), "link_left_arm_6"))


def test_env_applies_to_rby1_only(monkeypatch):
    monkeypatch.setenv(JOINT_ZERO_OFFSETS_ENV, str(V6))
    cal = UrdfSphereChain(parse_urdf(RBY1_URDF))
    ref = UrdfSphereChain(parse_urdf(RBY1_URDF, joint_zero_offsets=OFFS))
    assert np.allclose(cal.link_pose(_q(), "link_right_arm_6"), ref.link_pose(_q(), "link_right_arm_6"))
    from AG3S.adapters.panda.model import PANDA_URDF, load_panda_urdf   # Panda URDF has none of the names -> unchanged
    if not PANDA_URDF.exists():
        pytest.skip("Panda URDF not present")
    b = load_panda_urdf()
    monkeypatch.delenv(JOINT_ZERO_OFFSETS_ENV)
    a = load_panda_urdf()
    assert all(np.array_equal(x.origin, y.origin) for x, y in zip(a.joints, b.joints))


def test_v4_json_has_no_offsets_and_partial_is_error():
    assert "joint_zero_offsets_rad" not in json.load(open(RES / "calib_board1_1114_v4.json"))
    with pytest.raises(ValueError):
        parse_urdf(RBY1_URDF, joint_zero_offsets={"right_arm_0": 0.01, "no_such_joint": 0.01})


def _cfg(name, monkeypatch):
    pytest.importorskip("cv2")   # the bridge needs OpenCV (.venv-openpi-live has it; .venv-ag3s does not)
    monkeypatch.delenv(JOINT_ZERO_OFFSETS_ENV, raising=False)
    import obs_bridge as ob
    try:
        return ob, ob.load_config(RES / name)
    except FileNotFoundError as e:   # ZED factory conf is a local capture file
        pytest.skip(str(e))


def test_bridge_default_is_v6_and_chain_has_offsets(monkeypatch):
    ob, cfg = _cfg("calib_wrist3_1119_v6.json", monkeypatch)
    assert ob.DEFAULT_CALIB.name == "calib_wrist3_1119_v6.json"
    assert np.allclose(cfg.q_offset_fk, _dq())
    raw = UrdfSphereChain(parse_urdf(RBY1_URDF, joint_zero_offsets={}))
    assert np.allclose(cfg.chain.link_pose(_q(), "link_left_arm_6"), raw.link_pose(_q() + _dq(), "link_left_arm_6"))
    ob4, cfg4 = _cfg("calib_board1_1114_v4.json", monkeypatch)
    assert not np.any(cfg4.q_offset_fk)
    assert np.allclose(cfg4.chain.link_pose(_q(), "link_left_arm_6"), raw.link_pose(_q(), "link_left_arm_6"))


@pytest.mark.skipif(not SHOT.exists(), reason="calibration capture not present")
def test_bridge_wrist_pose_matches_fit_chain(monkeypatch):
    _, cfg = _cfg("calib_wrist3_1119_v6.json", monkeypatch)
    from AG3S.ag3s.robot_models.urdf_sphere_chain import load_rby1
    m = json.load(open(SHOT))
    qd = dict(zip(m["joint_names"], m["q_before"]))
    q20 = np.array([qd[n] for n in DEFAULT_RBY1_JOINTS])
    names22 = [n for n in m["joint_names"] if not n.endswith("wheel")]
    fit_chain = load_rby1(joint_names=names22)          # what fit_wrist3.py used (shipped URDF, q + dq)
    q22 = np.array([qd[n] for n in names22])
    for j, v in OFFS.items():
        q22[names22.index(j)] += v
    for side in ("left", "right"):
        bridge = cfg.chain.link_pose(q20, f"link_{side}_arm_6") @ cfg.T_link_cam[side]
        fit = fit_chain.link_pose(q22, f"link_{side}_arm_6") @ np.array(cfg.calib[f"T_link_{side}_arm_6_cam"])
        assert np.allclose(bridge, fit, atol=1e-9)
