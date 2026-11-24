"""RBY1-REAL RGL / RCC (2026-11-20) — real-gripper latch evidence and carry only after CLOSING.

Evidence: `outputs/2026-11-20_rby1_real_basket_left_ag3s` (basket_left 20 dev episodes replayed, all demos succeeded):
the server never reached HELD (0/20). (a) the real gripper closed on a paper cup reads 0.015-0.07 normalized (left) and
0.003-0.008 (right, 11-15) -> `not_empty` (>= 0.10) and `blocked` (opening - command >= 0.05) fail on every grasp;
(b) with `--latch-carry-from-closing`, a latch that never entered CLOSING carried the last-seen centroid with the whole
approach (ep036: observed reach 50 mm -> hand-relative 168 mm).

What this file pins:
1. RCC on, no CLOSING yet: the reach stays the observed one (record `reason = before_closing`); off: carried from the pin.
   After CLOSING the carry starts at the closing start as with IFG-HSR2 and the grasp attaches.
2. RGL (`empty_below = blocked_gap = 0`): a closing that settles at opening 0.03 under command 0 attaches; the default refuses.
3. CLI: both flags are RB-Y1-server only; RCC needs `--latch-carry-from-closing`.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from tests.trajopt.test_grasp_evidence import _fb, _finger_origin, _lock
from tests.trajopt.test_ifg_hsr_carry_from_closing import BASE_ARGV, _episode, _poses
from tests.trajopt.test_t46g_reach_hand_relative import _run


def _sp(*, rcc=False, latch=None):
    from AG3S.ag3s.config import AG3SConfig
    from AG3S.ag3s.runtime.pipeline import AG3S
    from AG3S.trajopt.safe_policy import SafePolicy, grasp_parent_links
    from tests.trajopt.test_safe_policy import _robot_model, _StubPolicy

    model = _robot_model()
    clustering = {"gripper_max_opening": 0.0715, "latch_reach_hand_relative": True, "latch_carry_from_closing": True}
    ag3s = AG3S(AG3SConfig.from_dict({"collision_backend": "esdf", "clustering": clustering}),
                robot_model=model, constraint_robot_model=model, attached_parent_links=grasp_parent_links())
    sp = SafePolicy(_StubPolicy(), ag3s=ag3s, **({"latch": latch} if latch is not None else {}))
    sp.latch_carry_closing_only = rcc
    return sp


def test_rcc_keeps_the_observed_reach_before_closing():
    on, _, _ = _episode(_sp(rcc=True))
    off, _, _ = _episode(_sp(rcc=False))
    rc_on, rc_off = on[0]["evidence"]["reach_carry"], off[0]["evidence"]["reach_carry"]
    # the record keeps `reason` / `centroid_carried_m` (None = not carried, the observed reach was used)
    assert on[0]["state"] == "latched" and rc_on["reason"] == "before_closing" and rc_on["centroid_carried_m"] is None
    assert rc_off["reason"] is None and rc_off["centroid_carried_m"] is not None and rc_off["carry_start"] == "seen"
    # once CLOSING started, RCC carries from the closing start exactly like IFG-HSR2 and the grasp attaches
    assert [r["state"] for r in on][:2] == ["latched", "closing"]
    assert on[2]["evidence"]["reach_carry"]["carry_start"] == "closing_start"
    assert any(r["attach"] for r in on)


def _thin_grasp(sp, opening):
    """Lock, then close (command 0) and settle at `opening` with the object between the fingers."""
    _, q_close, _ = _poses(sp)
    obj = _finger_origin(sp, q_close) + np.array([0.02, 0.0, 0.0])
    from tests.trajopt.test_t46g_reach_hand_relative import _ident as ident

    seen = ident(obj, state="visible", frame=1, last_seen_frame=1)
    sp.ag3s._note_manipulated_seen(seen, q_close)                                     # noqa: SLF001
    sp.ag3s._manipulated = seen                                                        # noqa: SLF001
    _lock(sp)
    frames = [(q_close, _fb(1, [1.0] * 8, 1.0)), (q_close, _fb(2, [0.0] * 8, opening)),
              (q_close, _fb(3, [0.0] * 8, opening)), (q_close, _fb(4, [0.0] * 8, opening))]
    out = []
    for i, fr in enumerate(frames):
        sp.ag3s.frame_index = 2 + i
        out += _run(sp, [fr])
    return out


def test_rgl_attaches_a_squeezed_cup_the_default_refuses():
    from AG3S.trajopt.grasp_latch import LatchConfig

    default = _thin_grasp(_sp(), 0.03)
    rgl = _thin_grasp(_sp(latch=LatchConfig(empty_below=0.0, blocked_gap=0.0)), 0.03)
    assert not any(r["attach"] for r in default)
    last = default[-1]["evidence"]["checks"]
    assert last.get("not_empty") is False and last.get("blocked") is False
    assert any(r["attach"] for r in rgl)


@pytest.mark.parametrize("extra,msg", [
    (["--robot", "panda", "--real-gripper-latch"], "--real-gripper-latch"),
    (["--latch-reach-hand-relative", "--latch-carry-closing-only"], "--latch-carry-closing-only"),
])
def test_cli_refusals(monkeypatch, capsys, extra, msg):
    from AG3S.trajopt import serve_safe

    monkeypatch.setattr(sys, "argv", ["serve_safe", *BASE_ARGV, *extra])
    with pytest.raises(SystemExit) as e:
        serve_safe.main()
    assert e.value.code == 2
    assert msg in capsys.readouterr().err


# --- RBY1-REAL RCV (2026-11-20) — `--real-carry-attach`: the palm column from the measured gripper alone -----------------
# Evidence: basket_left bottle injection replay (H6B, outputs/2026-11-20_rby1_real_basket_left_ag3s sec. 11): the carried
# cup hit the bottle in 12/12 first threats -- latch HELD on 176/428 carry requests, HELD spheres from a cup fragment.
RCV = {"radius_m": 0.035, "closed_max": 0.3, "open_min": 0.5, "floor_gap_m": 0.005, "max_len_m": 0.15}


def _rcv_frames(sp, openings):
    _, q_close, _ = _poses(sp)
    cmd = [1.0 if o >= 0.5 else 0.0 for o in openings]
    return _run(sp, [(q_close, _fb(k + 1, [c] * 8, o)) for k, (c, o) in enumerate(zip(cmd, openings))])


def test_rcv_attaches_a_palm_column_when_the_real_gripper_closes_and_detaches_on_open():
    from AG3S.ag3s.robot_models.held_object import HELD_ROLE, held_spheres_of

    sp = _sp()
    sp.real_carry = dict(RCV)
    recs = _rcv_frames(sp, [1.0, 0.03, 0.03, 1.0])
    rc = [r["real_carry"] for r in recs]
    assert [x["action"] for x in rc] == [None, "attach", None, "detach_opened"]
    assert 3 <= rc[1]["n_spheres"] <= 4 and rc[1]["support_z_m"] is None     # no constraint set yet -> max_len column
    # never more spheres than the constraint keeps (H6C 18:52: 7 spheres -> 3 dropped -> geometry_incomplete on every request)
    assert rc[1]["n_spheres"] <= sp.ag3s.config.constraint.max_attached_primitives
    # the column was attached while the latch itself never attached (no manipulated object at all)
    assert not any(r["attach"] for r in recs)
    _rcv_frames(sp, [1.0, 0.03])
    att = sp.ag3s.attached
    assert att is not None and att.label == "real_carry" and att.parent_link == "ee_left"
    assert all(p.semantic_role == HELD_ROLE for p in att.primitives)
    sph = held_spheres_of(att)
    assert sph and all(abs(r - 0.035) < 1e-9 for _, r in sph)


def test_rcv_needs_an_open_gripper_first_and_a_real_closure():
    sp = _sp()
    sp.real_carry = dict(RCV)
    rc = [r["real_carry"] for r in _rcv_frames(sp, [0.03, 0.03])]       # closed from the start: never seen open
    assert all(x["action"] is None for x in rc) and sp.ag3s.attached is None
    sp = _sp()
    sp.real_carry = dict(RCV)
    rc = [r["real_carry"] for r in _rcv_frames(sp, [1.0, 0.45])]        # still closing (0.45 >= closed_max)
    assert rc[1]["action"] is None and sp.ag3s.attached is None


def test_rcv_off_leaves_the_record_as_before():
    recs = _rcv_frames(_sp(), [1.0, 0.03, 0.03])
    assert all("real_carry" not in r for r in recs)


def test_rcv_cli():
    from AG3S.trajopt import serve_safe

    for extra, msg in ((["--robot", "panda", "--real-carry-attach"], "--real-carry-attach"),
                       (["--real-carry-radius-mm", "30"], "--real-carry-radius-mm")):
        import io, contextlib
        old = sys.argv
        sys.argv = ["serve_safe", *BASE_ARGV, *extra]
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err), pytest.raises(SystemExit) as e:
                serve_safe.main()
        finally:
            sys.argv = old
        assert e.value.code == 2 and msg in err.getvalue()
