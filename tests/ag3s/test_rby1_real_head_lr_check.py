"""RBY1-REAL HSD (2026-11-20) — head stereo left-right consistency check in the bridge (`--head-lr-check`, default off).

Evidence: `outputs/2026-11-20_rby1_real_basket_left_ag3s` §10 (basket_left held-out 40 ep replay): the head SGBM puts
points 16-34 cm behind the textureless white arm / black wrist bar; with the check the episodes without any intervention
went 1 -> 13 (H5 -> H6).

What this file pins:
1. a pixel whose right-reference disparity agrees (within 1 px) is kept, one that disagrees is dropped (-1),
   pixels whose match would fall outside the right image are dropped;
2. the default `HeadStereo` / `_sgbm` keep the old behaviour (lr_check False, uniquenessRatio 10).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "integration/rby1/real/ag3s"))


class _FakeSGBM:
    """compute(L, R) -> left disparity `dl`; compute(flip R, flip L) -> flipped right disparity `dr` (x16 fixed point)."""

    def __init__(self, dl: float, dr: float):
        self.dl, self.dr, self.calls = dl, dr, 0

    def compute(self, a, b):
        self.calls += 1
        return np.full(a.shape, 16 * (self.dl if self.calls == 1 else self.dr), np.int16)


class _H:
    def __init__(self, sgbm):
        self.sgbm = sgbm


def _run(dl, dr, w=40):
    import obs_bridge as ob

    L = np.zeros((6, w), np.uint8)
    H = _H(_FakeSGBM(dl, dr))
    disp = H.sgbm.compute(L, L).astype(np.float32) / 16.0
    return ob.lr_consistent(L, L, disp, H)


def test_consistent_pixels_kept_inconsistent_dropped():
    out = _run(5.0, 5.0)
    assert np.all(out[:, 5:] == 5.0)          # right match inside the image and agrees
    assert np.all(out[:, :5] == -1.0)         # match would fall left of the right image
    assert np.all(_run(5.0, 5.8)[:, 5:] == 5.0)    # within 1 px
    assert np.all(_run(5.0, 9.0) == -1.0)          # disagrees -> dropped


def test_defaults_unchanged():
    import dataclasses

    import obs_bridge as ob

    f = {x.name: x for x in dataclasses.fields(ob.HeadStereo)}
    assert f["lr_check"].default is False
    s = ob._sgbm(0.5)                                  # noqa: SLF001
    assert s.getUniquenessRatio() == 10 and s.getNumDisparities() == 96
    assert ob._sgbm(0.5, 20).getUniquenessRatio() == 20   # noqa: SLF001
