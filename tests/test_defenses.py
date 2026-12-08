import numpy as np

from beaverdam.data import CAT_INDEX, SlotData
from beaverdam.defenses import (Defense, Probe, assign_labels, defended_scores, label_cutoffs,
                                plan_probe, run_probe)
from beaverdam.profiles import PROFILES, disclose, shares_matrix
from beaverdam.redteam import ATTACK_ALGORITHMS, attack_scores

P1 = "P1_all_but_leisure"


def _world():
    # Slots 0-2: the same dining hall at noon on three days. Slot 3: a class.
    slots = [("DINING", 12, "dining"), ("DINING", 36, "dining"), ("DINING", 60, "dining"),
             ("CLASS", 9, "academic")]
    X = np.array([
        [1, 1, 0, 1],  # visits slot 0 and its routine partner
        [1, 0, 0, 1],  # visits slot 0 only
        [0, 0, 0, 1],  # never visits the dining hall
    ], dtype=bool)
    cat = np.array([CAT_INDEX["dining"]] * 3 + [CAT_INDEX["academic"]])
    return SlotData(["A", "B", "C"], slots, X, cat), [P1] * 3, [set(), set(), set()]


def test_no_defense_matches_plain_scores():
    data, profiles, _ = _world()
    S = shares_matrix([PROFILES[p] for p in profiles])
    D = disclose(data.X, data.slot_cat, S)
    for alg in ATTACK_ALGORITHMS:
        assert np.allclose(defended_scores(alg, D, data.slot_cat, S, 4.0, Defense("none")),
                           attack_scores(alg, D, data, S, 4.0))


def test_isolate_probe_finds_visitors_without_defense():
    data, profiles, excl = _world()
    for alg in ATTACK_ALGORITHMS:
        found = run_probe(data, profiles, alg, 4.0, Defense("none"), excl, Probe((0,)), 10, 0)
        assert found == {0, 1}


def test_min_history_blocks_isolate_but_phantom_padding_gets_through():
    data, profiles, excl = _world()
    d = Defense("h", min_history=5)
    support = data.X.sum(axis=0)
    assert run_probe(data, profiles, "gap_aware", 4.0, d, excl,
                     plan_probe(data, support, 0, d, adaptive=False), 10, 0) == set()
    padded = plan_probe(data, support, 0, d, adaptive=True)
    assert padded.phantoms == 4
    assert run_probe(data, profiles, "gap_aware", 4.0, d, excl, padded, 10, 0) == {0, 1}


def test_min_overlap_blocks_isolate_and_routine_probe_finds_only_repeat_visitors():
    data, profiles, excl = _world()
    d = Defense("m", min_overlap=2)
    support = data.X.sum(axis=0)
    assert run_probe(data, profiles, "gap_aware", 4.0, d, excl, Probe((0,)), 10, 0) == set()
    routine = plan_probe(data, support, 0, d, adaptive=True)
    assert routine.base == (0, 1)
    assert run_probe(data, profiles, "gap_aware", 4.0, d, excl, routine, 10, 0) == {0}


def test_crowd_threshold_is_bypassed_by_enough_sybils():
    data, profiles, excl = _world()
    d = Defense("c", crowd=6)
    support = data.X.sum(axis=0)
    assert run_probe(data, profiles, "overlap_reference", 1.0, d, excl, Probe((0,)), 10, 0) == set()
    probe = plan_probe(data, support, 0, d, adaptive=True)
    assert probe.sybils == 6 - 1 - 2
    assert run_probe(data, profiles, "overlap_reference", 1.0, d, excl, probe, 10, 0) == {0, 1}


def test_jitter_keeps_zero_scores_zero():
    data, profiles, _ = _world()
    S = shares_matrix([PROFILES[p] for p in profiles])
    D = disclose(data.X, data.slot_cat, S)
    plain = defended_scores("gap_aware", D, data.slot_cat, S, 4.0, Defense("none"))
    noisy = defended_scores("gap_aware", D, data.slot_cat, S, 4.0, Defense("j", jitter=0.5),
                            np.random.default_rng(0))
    assert ((plain == 0) == (noisy == 0)).all()


def test_labels_use_terciles_of_shown_scores():
    scores = np.array([[0, 1, 2, 3], [1, 0, 4, 5], [2, 4, 0, 6], [3, 5, 6, 0]], dtype=float)
    lo, hi = label_cutoffs(scores, [[1, 2], [3], [3], []])
    assert lo <= hi
    assert list(assign_labels(np.array([0.0, lo, hi, 99.0]), (lo, hi))) == [0, 1, 2, 2]
