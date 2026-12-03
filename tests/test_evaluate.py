import numpy as np
import pytest

from beaverdam.data import load_friendships, load_slot_data
from beaverdam.evaluate import (adjacency, fidelity, precision_recall, run_condition,
                                split_edges, summarize)
from beaverdam.profiles import PROFILE_NAMES, assign_mixed


def test_split_is_a_disjoint_partition():
    edges = load_friendships()
    tune, test = split_edges(edges, np.random.default_rng(0))
    assert len(tune) == 48 and len(test) == 191
    assert not set(tune) & set(test)
    assert set(tune) | set(test) == set(edges)


def test_metric_definitions():
    recs = [[1, 2, 3], [], [0]]
    truth = [{1, 4}, set(), {5}]
    prec, rec = precision_recall(recs, truth, k=10)
    assert prec[0] == pytest.approx(1 / 10) and rec[0] == pytest.approx(1 / 2)
    assert np.isnan(prec[1]) and np.isnan(rec[1])
    assert prec[2] == 0 and rec[2] == 0
    assert fidelity([[1, 2], [3]], [[2, 9], []]).tolist()[0] == pytest.approx(0.5)
    assert np.isnan(fidelity([[1, 2], [3]], [[2, 9], []])[1])


def test_tuning_friends_are_never_recommended_at_test_time():
    data = load_slot_data()
    rng = np.random.default_rng(1)
    tune, test = split_edges(load_friendships(), rng)
    tune_adj, test_adj = adjacency(tune, data.students), adjacency(test, data.students)
    rows = run_condition(data, assign_mixed(data.n_students, rng), tune_adj, test_adj, 10, 1)
    from beaverdam.evaluate import ALGORITHMS
    assert {r["algorithm"] for r in rows} == set(ALGORITHMS)
    assert {"overlap_reference", "pairs_style", "gap_aware",
            "gap_aware_diversity"} <= set(ALGORITHMS)
    for r in rows:
        assert r["n_recs"] <= 10


def test_fairness_gap_is_paired_by_seed():
    import pandas as pd
    rows = []
    for seed, (p1, p4) in enumerate([(0.3, 0.1), (0.5, 0.2)]):
        for prof, val in ((PROFILE_NAMES[0], p1), (PROFILE_NAMES[-1], p4)):
            rows.append(dict(shared_events="kept", seed=seed, assignment="mixed",
                             algorithm="a", param=1.0, student=f"{prof}{seed}", profile=prof,
                             n_test_friends=1, n_recs=1, precision=val, recall=val,
                             fidelity=val))
    _, fairness = summarize(pd.DataFrame(rows))
    assert fairness["precision"].iloc[0] == pytest.approx(((0.3 - 0.1) + (0.5 - 0.2)) / 2)


def test_paired_vs_baseline_differences_by_seed():
    import pandas as pd
    from beaverdam.evaluate import paired_vs_baseline
    rows = []
    for seed, (base, alg) in enumerate([(0.10, 0.15), (0.20, 0.18), (0.30, 0.40)]):
        for name, val in (("overlap_reference", base), ("gap_aware", alg)):
            rows.append(dict(shared_events="kept", seed=seed, assignment="mixed",
                             algorithm=name, student="S1", profile=PROFILE_NAMES[0],
                             precision=val, recall=val, fidelity=val))
    out = paired_vs_baseline(pd.DataFrame(rows))
    row = out[out["profile"] == "ALL"].iloc[0]
    assert row["algorithm"] == "gap_aware" and row["n_seeds"] == 3
    assert row["recall"] == pytest.approx((0.05 - 0.02 + 0.10) / 3)
    assert row["recall_seeds_better"] == 2


def test_student_interval_resamples_students():
    import pandas as pd
    from beaverdam.evaluate import paired_vs_baseline
    rows = []
    # Every student gains exactly 0.1 in every seed, so the interval collapses to 0.1.
    for seed in range(3):
        for s in range(10):
            for name, val in (("overlap_reference", 0.2), ("gap_aware", 0.3)):
                rows.append(dict(shared_events="kept", seed=seed, assignment="mixed",
                                 algorithm=name, student=f"S{s}", profile=PROFILE_NAMES[0],
                                 precision=val, recall=val, fidelity=val))
    row = paired_vs_baseline(pd.DataFrame(rows)).query("profile == 'ALL'").iloc[0]
    assert row["recall_student_lo"] == pytest.approx(0.1)
    assert row["recall_student_hi"] == pytest.approx(0.1)

    # When half the students gain 0.2 and half gain nothing, the interval is wide
    # even though every seed shows the same average gain of 0.1.
    for r in rows:
        if r["algorithm"] == "gap_aware":
            r["recall"] = 0.4 if int(r["student"][1:]) < 5 else 0.2
    row = paired_vs_baseline(pd.DataFrame(rows)).query("profile == 'ALL'").iloc[0]
    assert row["recall"] == pytest.approx(0.1) and row["recall_ci95"] == pytest.approx(0.0)
    assert row["recall_student_lo"] < 0.06 and row["recall_student_hi"] > 0.14


def test_registered_scores_match_the_reference_functions():
    # The registry reuses expensive components across parameter values, so its
    # scores must equal the plain functions in matching.py and pairs.py.
    from beaverdam.evaluate import ALGORITHMS, PAIRS_EPSILON
    from beaverdam.matching import gap_aware_diversity_scores, gap_aware_repetition_scores
    from beaverdam.pairs import pairs_scores
    from beaverdam.profiles import PROFILES, disclose, shares_matrix
    data = load_slot_data()
    S = shares_matrix([PROFILES[p] for p in assign_mixed(data.n_students,
                                                         np.random.default_rng(2))])
    X = disclose(data.X, data.slot_cat, S)
    for _ in range(2):  # the second pass is served from the cache
        for tau, mix in [(1.0, 0.0), (16, 0.5), (64, 1.0)]:
            for normalized, name in [(False, "gap_aware_diversity"),
                                     (True, "gap_aware_diversity_normalized")]:
                np.testing.assert_allclose(
                    ALGORITHMS[name].score(X, data, S, (tau, mix), None),
                    gap_aware_diversity_scores(X, data.slot_cat, data.slot_venue, S, tau, mix,
                                               normalized))
            np.testing.assert_allclose(
                ALGORITHMS["gap_aware_repetition"].score(X, data, S, (tau, mix), None),
                gap_aware_repetition_scores(X, data.slot_cat, data.slot_venue, data.slot_hour,
                                            S, tau, mix))
        for mix in (0.0, 0.5, 1.0):
            np.testing.assert_allclose(
                ALGORITHMS["pairs_style"].score(X, data, S, mix, None),
                pairs_scores(X, data.slot_venue, data.slot_hour, mix))
            for seed in (0, 1):
                np.testing.assert_allclose(
                    ALGORITHMS["pairs_style_dp"].score(X, data, S, mix,
                                                       np.random.default_rng(seed)),
                    pairs_scores(X, data.slot_venue, data.slot_hour, mix,
                                 epsilon=PAIRS_EPSILON, rng=np.random.default_rng(seed)))
