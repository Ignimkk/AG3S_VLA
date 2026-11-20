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
