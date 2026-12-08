import numpy as np
import pandas as pd
import pytest

from beaverdam.data import CAT_INDEX, SlotData
from beaverdam.redteam import ATTACK_ALGORITHMS, attacker_list, paired_attack_vs_baseline, summarize_attack


def test_isolated_probe_finds_disclosed_visit_but_not_withheld_visit():
    slots = [("CLASS", 9, "academic"), ("CAFE", 12, "dining")]
    X = np.array([
        [1, 0],  # attacker
        [0, 1],  # discloses dining
        [0, 1],  # same dining visit, but withholds it
        [1, 0],  # no dining visit
    ], dtype=bool)
    data = SlotData(["A", "B", "C", "D"], slots, X,
                    np.array([CAT_INDEX["academic"], CAT_INDEX["dining"]]))
    profiles = ["P1_all_but_leisure", "P1_all_but_leisure",
                "P4_academic_only", "P1_all_but_leisure"]
    excluded = [set() for _ in data.students]
    probe = np.array([0, 1], dtype=bool)
    for algorithm in ATTACK_ALGORITHMS:
        seen = attacker_list(data, profiles, 0, probe, algorithm, 1, excluded, 3, 0)
        assert seen == {1}

        changed = SlotData(data.students, data.slots, X.copy(), data.slot_cat)
        changed.X[2, 1] = False
        assert attacker_list(changed, profiles, 0, probe, algorithm, 1,
                             excluded, 3, 0) == seen


def test_attack_summary_uses_visit_labels_only_for_scoring():
    rows = []
    for seed in (0, 1):
        for visited, inferred in ((True, True), (True, False),
                                  (False, True), (False, False)):
            rows.append(dict(seed=seed, algorithm="a", mode="append",
                             profile="P1", category="dining", target_discloses=True,
                             visited=visited, inferred_visit=inferred))
    out = summarize_attack(pd.DataFrame(rows))
    row = out.iloc[0]
    assert row["positive_cases"] == 4 and row["negative_cases"] == 4
    assert row["tpr"] == pytest.approx(0.5)
    assert row["fpr"] == pytest.approx(0.5)
    assert row["advantage"] == pytest.approx(0)


def test_attack_comparison_pairs_algorithms_within_seed():
    rows = []
    for seed in (0, 1):
        for algorithm in ("overlap_reference", "gap_aware"):
            # Baseline detects one of two real visits in each seed. Gap-aware
            # detects both in seed 0 and one in seed 1. Neither makes a false
            # accusation, so the paired advantage gain is (0.5 + 0) / 2.
            detections = (True, True) if algorithm == "gap_aware" and seed == 0 else (True, False)
            for visited, inferred in ((True, detections[0]), (True, detections[1]),
                                      (False, False), (False, False)):
                rows.append(dict(seed=seed, algorithm=algorithm, mode="append",
                                 target_discloses=True, visited=visited,
                                 inferred_visit=inferred))
    result = paired_attack_vs_baseline(pd.DataFrame(rows))
    row = result.iloc[0]
    assert row["algorithm"] == "gap_aware"
    assert row["n_seeds"] == 2
    assert row["advantage"] == pytest.approx(0.25)
