import numpy as np

from beaverdam.clever import halving, lights_up, pick_anchors
from beaverdam.data import CAT_INDEX, SlotData
from beaverdam.defenses import Defense
from beaverdam.fastquery import make_context
from beaverdam.profiles import PROFILES, disclose, shares_matrix

P1 = "P1_all_but_leisure"


def _world():
    # Two classes, then four dining slots. Student 0 is the target.
    slots = [("CLASS", 9, "academic"), ("CLASS", 33, "academic"),
             ("D", 12, "dining"), ("D", 36, "dining"), ("D", 60, "dining"), ("D", 84, "dining")]
    X = np.array([
        [1, 1, 1, 0, 1, 0],  # target: both classes, dining slots 2 and 4
        [1, 1, 0, 1, 0, 0],  # classmate who eats at slot 3
        [0, 0, 1, 0, 0, 1],  # eats at slot 2 but is not in the class
    ], dtype=bool)
    cat = np.array([CAT_INDEX["academic"]] * 2 + [CAT_INDEX["dining"]] * 4)
    return SlotData(["T", "C", "E"], slots, X, cat), [P1] * 3


def test_anchors_let_a_single_probe_pass_the_overlap_threshold():
    data, profiles = _world()
    S = shares_matrix([PROFILES[p] for p in profiles])
    D = disclose(data.X, data.slot_cat, S)
    anchors = pick_anchors(D, data.slot_cat, D.sum(axis=0), 0, 2)
    assert sorted(anchors) == [0, 1]
    ctx = make_context(data, profiles, "gap_aware", 4.0, Defense("m", min_overlap=3), 10)
    rng = np.random.default_rng(0)
    assert lights_up(ctx, anchors, [2], 0, 6, rng)
    assert not lights_up(ctx, anchors, [3], 0, 6, rng)
    # Without anchors the same probe is blocked by the threshold.
    assert not lights_up(ctx, [], [2], 0, 6, rng)
    found, queries = halving(ctx, anchors, [2, 3, 4, 5], 0, 6, rng, chunk=4)
    assert found == {2, 4} and queries < 8


def test_private_overlap_ignores_class_anchors():
    data, profiles = _world()
    S = shares_matrix([PROFILES[p] for p in profiles])
    D = disclose(data.X, data.slot_cat, S)
    anchors = pick_anchors(D, data.slot_cat, D.sum(axis=0), 0, 2)
    ctx = make_context(data, profiles, "gap_aware", 4.0,
                       Defense("p", min_overlap=3, private_overlap=True), 10)
    assert not lights_up(ctx, anchors, [2], 0, 6, np.random.default_rng(0))
