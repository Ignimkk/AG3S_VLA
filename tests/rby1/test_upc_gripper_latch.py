"""RB-Y1 real client gripper latch (2026-11-21, `pi05_client.py --gripper-latch`, default off).

Evidence: outputs/2026-11-21_rby1_real_basket_left_live_analysis (11-20 real basket_left, 31 runs): while holding, the
policy kept commanding 0.1-0.45 in the failed runs (successful runs 0.00-0.04) and the paper cup slipped.
"""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "integration/rby1/real/upc_client"))
import rby1_real_spec as spec  # noqa: E402


def test_open_values_pass_through_until_the_first_close():
    gl = spec.GripperLatch()
    assert [gl(g) for g in (1.0, 0.9, 0.7, 0.55)] == [1.0, 0.9, 0.7, 0.55]
    assert not gl.closed


def test_partial_open_commands_are_held_closed_until_a_real_open():
    gl = spec.GripperLatch()
    out = [gl(g) for g in (0.98, 0.3, 0.13, 0.41, 0.26, 0.58, 0.05, 0.61, 0.95)]
    #                       open  close  -- held closed (0.13-0.58 ignored) --  0.61 > 0.6 opens
    assert out == [0.98, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.61, 0.95]
    assert not gl.closed
    assert gl(0.2) == 0.0 and gl.closed           # a second grasp latches again


def test_thresholds_are_checked():
    with pytest.raises(ValueError):
        spec.GripperLatch(0.7, 0.6)
