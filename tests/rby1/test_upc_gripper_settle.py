"""RB-Y1 real client gripper settle wait (2026-11-21, `pi05_client.py --gripper-settle-wait-s`, default 0 = off).

Evidence: outputs/2026-11-21_rby1_real_basket_left_live_analysis §5 (11-20 real basket_left): when the observation after the
close command saw the fingers half way (opening 0.46-0.85), the policy started its chunk near that opening (0.6-0.94) and the
cup was let go: 7 of 8 such runs failed, against 4 of 15 runs whose observation saw the fingers (almost) shut.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "integration/rby1/real/upc_client"))
import rby1_real_spec as spec  # noqa: E402


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _reader(values):
    it = iter(values)
    last = [None]

    def read():
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return last[0]
    return read


def test_in_transit_on_a_recent_command_change_or_moving_fingers():
    assert spec.gripper_in_transit([1.0, 1.0, 0.4, 0.05], [0.97, 0.97, 0.97, 0.97])        # close command just went out
    assert spec.gripper_in_transit([0.0] * 6, [0.58, 0.46, 0.33, 0.21, 0.15, 0.09])          # fingers still moving
    assert not spec.gripper_in_transit([0.0] * 6, [0.03, 0.026, 0.026, 0.026, 0.026, 0.026])  # shut on the cup
    assert not spec.gripper_in_transit([1.0, 0.99, 1.01, 1.0], None)                         # open, no measurement
    assert not spec.gripper_in_transit([0.02], [np.nan])


def test_wait_returns_when_the_opening_stops_changing():
    c = _Clock()
    w, ok = spec.wait_gripper_settled(_reader([0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.04, 0.026, 0.026, 0.026, 0.026]),
                                      sleep=c.sleep, clock=c)
    assert ok and 0.45 <= w <= 0.55          # 0.026 is not the command (0): a held cup stops the fingers early


def test_wait_respects_min_and_max():
    c = _Clock()
    w, ok = spec.wait_gripper_settled(_reader([0.9]), sleep=c.sleep, clock=c)        # not moving yet: still wait min_s
    assert ok and 0.3 <= w < 0.36
    c = _Clock()
    vals = list(np.linspace(1.0, 0.0, 200))
    w, ok = spec.wait_gripper_settled(_reader(vals), max_s=1.0, eps=1e-4, sleep=c.sleep, clock=c)
    assert not ok and 1.0 <= w < 1.1


def test_wait_gives_up_without_a_measurement():
    assert spec.wait_gripper_settled(lambda: None) == (0.0, False)
