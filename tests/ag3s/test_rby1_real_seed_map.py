"""RBY1-REAL CUPID (2026-11-19): the real RB-Y1 server accepts the selected action cell as the attention-surface seed map;
the RB-Y1 sim server (no real hand capsules) and Panda keep their sets."""
from types import SimpleNamespace

from AG3S.trajopt.attention_source import parse_attention_source, seed_map_source_ok
from AG3S.trajopt.serve_safe import RBY1_REAL_SEED_MAP_LABELS, panda_seed_map_labels


def test_real_rby1_accepts_selected_action_cell():
    args = SimpleNamespace(robot="rby1", self_filter_hand_capsules="hand_capsules_v1.json")
    labels = panda_seed_map_labels(args)
    assert labels == RBY1_REAL_SEED_MAP_LABELS == ("action:last:L8H2",)
    assert seed_map_source_ok(parse_attention_source("action:last:L8H2"), labels)
    assert seed_map_source_ok(parse_attention_source("noun_target:L10H7"), labels)     # the lock's own map still works
    assert not seed_map_source_ok(parse_attention_source("action:mean:L10H7"), labels)  # only the selected cell


def test_sim_rby1_unchanged():
    args = SimpleNamespace(robot="rby1", self_filter_hand_capsules=None)
    assert panda_seed_map_labels(args) == ()
    assert not seed_map_source_ok(parse_attention_source("action:last:L8H2"), ())


def test_panda_unchanged():
    from AG3S.adapters.panda.attention import PANDA_SEED_MAP_LABELS

    assert panda_seed_map_labels(SimpleNamespace(robot="panda")) == tuple(PANDA_SEED_MAP_LABELS)
