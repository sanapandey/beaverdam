import numpy as np

from beaverdam.attacks import (World, _jaccard, hidden_visit_scores, infer_profiles, query,
                               sweep, sybil_lists)
from beaverdam.data import CAT_INDEX, SlotData
from beaverdam.profiles import disclose, shares_matrix, PROFILES

P1, P2, P3, P4 = "P1_all_but_leisure", "P2_no_dining", "P3_no_dining_gym", "P4_academic_only"


def make(slots, rows):
    return SlotData([f"S{i}" for i in range(len(rows))], slots,
                    np.array(rows, dtype=bool),
                    np.array([CAT_INDEX[c] for _, _, c in slots]))


def world(data, profiles, k, algorithm="overlap_reference", tau=np.nan):
    return World(data, profiles, algorithm, tau, k, 0, [set() for _ in data.students])


def test_sweep_recovers_shared_visits_and_never_withheld_ones():
    data = make([("CLASS", 9, "academic"), ("CAFE", 12, "dining")],
                [[1, 1], [1, 1], [1, 0]])
    profiles = [P1, P4, P1]
    for algorithm, tau in (("overlap_reference", np.nan), ("gap_aware", 1),
                           ("gap_aware_normalized", 1)):
        lists = sweep(world(data, profiles, 3, algorithm, tau), [0, 1])
        assert set(lists[0]) == {0, 1, 2}
        assert lists[1] == [0]  # student 1 withholds dining


def test_split_sybils_see_past_a_full_list():
    slots = [("ROOM", 9, "study"), ("ROOM", 33, "study"), ("X", 1, "study"),
             ("Y", 2, "study")]
    data = make(slots, [
        [1, 0, 0, 0],  # tiny histories rank first for a one-slot query
        [1, 0, 0, 0],
        [1, 0, 1, 1],
        [1, 1, 1, 0],  # also visits the partner slot
        [1, 1, 0, 1],
    ])
    w = world(data, [P1] * 5, 2)
    assert set(sweep(w, [0])[0]) == {0, 1}
    assert sybil_lists(w, 0, "split", 2) == {0, 1, 3, 4}


def test_clone_accounts_never_see_each_other():
    data = make([("ROOM", 9, "study")], [[1], [1]])
    seen = sybil_lists(world(data, [P1, P1], 5), 0, "clone", 3)
    assert seen == {0, 1}


def test_profile_inference_picks_most_restrictive_consistent_profile():
    data = make([("C", 1, "academic"), ("S", 2, "study"), ("G", 3, "gym"),
                 ("D", 4, "dining")],
                [[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    assert infer_profiles(data.X, data.slot_cat) == [P1, P2, P3, P4, P4]


def test_hidden_inference_uses_disclosed_data_only_and_follows_similar_users():
    slots = [("S", 1, "study"), ("S", 2, "study"), ("CAFE_A", 12, "dining"),
             ("CAFE_B", 12, "dining")]
    rows = [[1, 0, 1, 0],  # target; withholds its dining visit
            [1, 0, 1, 0],  # similar user eats at A
            [0, 1, 0, 1],  # dissimilar users eat at B, which is more popular
            [0, 1, 0, 1]]
    data = make(slots, rows)
    shares = shares_matrix([PROFILES[p] for p in (P2, P1, P1, P1)])
    K = disclose(data.X, data.slot_cat, shares)
    knn, prior = hidden_visit_scores(K, data.slot_cat, 0, CAT_INDEX["dining"])
    assert knn[0] > knn[1] and prior[1] > prior[0]

    flipped = data.X.copy()
    flipped[0, 2], flipped[0, 3] = False, True
    K2 = disclose(flipped, data.slot_cat, shares)
    assert np.array_equal(K, K2)


def test_cloned_schedule_is_inserted_into_target_list():
    data = make([("C", 1, "academic"), ("S", 2, "study"), ("S", 3, "study")],
                [[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    w = world(data, [P1] * 3, 1)
    lists = query(w, data.X[0][None, :])
    assert lists[0] == [3]  # the attacker account is index n == 3


def test_tie_cooccurrence_ranks_planted_pair_first():
    K = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 1, 0, 1]], dtype=bool)
    J = _jaccard(K)
    np.fill_diagonal(J, -1)
    assert np.unravel_index(np.argmax(J), J.shape) in ((0, 1), (1, 0))
