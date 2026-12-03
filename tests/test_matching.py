import math

import numpy as np
import pytest

from beaverdam.data import CAT_INDEX, load_checkins, load_slot_data
from beaverdam.matching import (gap_aware_diversity, gap_aware_diversity_scores,
                                gap_aware_repetition, gap_aware_repetition_scores,
                                gap_aware_scores, overlap_reference_scores, top_k)
from beaverdam.profiles import PROFILES, disclose, shares_matrix

A, D, G = CAT_INDEX["academic"], CAT_INDEX["dining"], CAT_INDEX["gym"]
# Four toy slots: two academic and two dining.
SLOT_CAT = np.array([A, A, D, D])


def _shares(*sets):
    return shares_matrix([frozenset(s) for s in sets])


def _scores(X, shares, tau):
    return gap_aware_scores(disclose(X, SLOT_CAT, shares), SLOT_CAT, shares, tau)


def test_hand_computed_example():
    # u visits both academic slots and one dining slot and shares both categories.
    # v visits one academic slot and the same dining slot but withholds dining.
    X = np.array([[1, 1, 1, 0], [1, 0, 1, 0]], dtype=bool)
    S = _shares({"academic", "dining"}, {"academic"})
    # Ω_uv covers only the academic slots, so J = 1/2 and n_uv = 2.
    assert _scores(X, S, tau=1)[0, 1] == pytest.approx(0.5)
    assert _scores(X, S, tau=4)[0, 1] == pytest.approx(0.5 * 2 / 4)
    # The overlap reference treats v's withheld dining slot as unvisited, giving 1/3.
    assert overlap_reference_scores(disclose(X, SLOT_CAT, S))[0, 1] == pytest.approx(1 / 3)


def test_withheld_values_never_affect_scores():
    S = _shares({"academic", "dining"}, {"academic"}, {"academic", "dining"})
    X = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1]], dtype=bool)
    X_changed = X.copy()
    X_changed[1, 2:] = [True, True]  # alter only user 1's withheld dining visits
    np.testing.assert_array_equal(_scores(X, S, 2), _scores(X_changed, S, 2))
    # Passing the raw matrix by mistake must still ignore withheld categories.
    np.testing.assert_array_equal(
        gap_aware_scores(X_changed, SLOT_CAT, S, 2), _scores(X, S, 2))


def test_shared_withholding_is_not_similarity():
    # Both users withhold dining and have disjoint academic slots. Identical
    # hidden dining visits must not make them look similar.
    S = _shares({"academic"}, {"academic"})
    X = np.array([[1, 0, 1, 1], [0, 1, 1, 1]], dtype=bool)
    assert _scores(X, S, 1)[0, 1] == 0.0


def test_no_shared_categories_matches_no_overlap():
    no_shared = _scores(np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=bool),
                        _shares({"academic"}, {"dining"}), tau=1)[0, 1]
    no_overlap = _scores(np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=bool),
                         _shares({"academic"}, {"academic"}), tau=1)[0, 1]
    assert no_shared == no_overlap == 0.0


def test_tau_downweights_thin_evidence():
    # Both pairs have J = 1, but the second pair has twice as much evidence.
    X = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]], dtype=bool)
    S = _shares(*[{"academic"}] * 4)
    s = _scores(X, S, tau=2)
    assert s[0, 1] == pytest.approx(0.5)
    assert s[2, 3] == pytest.approx(1.0)


def test_top_k_skips_self_zero_and_excluded():
    scores = np.array([[0, 0.9, 0.5, 0.0], [0.9, 0, 0.1, 0.2],
                       [0.5, 0.1, 0, 0.3], [0.0, 0.2, 0.3, 0]])
    recs = top_k(scores, k=3, rng=np.random.default_rng(0), exclude=[{1}, set(), set(), set()])
    assert recs[0] == [2]
    assert recs[1] == [0, 3, 2]


def test_top_k_breaks_ties_randomly_but_reproducibly():
    scores = np.zeros((6, 6))
    scores[0, 1:] = 0.5  # five candidates tied for user 0
    first = {tuple(top_k(scores, 2, np.random.default_rng(s))[0]) for s in range(30)}
    assert len(first) > 1  # the order of student IDs does not decide ties
    a = top_k(scores, 2, np.random.default_rng(4))
    b = top_k(scores, 2, np.random.default_rng(4))
    assert a == b


def test_real_data_scores_are_symmetric_and_bounded():
    data = load_slot_data()
    profiles = list(PROFILES.values())
    S = shares_matrix([profiles[i % 4] for i in range(data.n_students)])
    s = gap_aware_scores(disclose(data.X, data.slot_cat, S), data.slot_cat, S, tau=16)
    np.testing.assert_allclose(s, s.T)
    assert np.all(np.diag(s) == 0)
    assert s.min() >= 0 and s.max() <= 1


def test_loading_filters():
    all_rows = load_checkins(drop_flagged=False)
    ok = load_checkins()
    no_shared = load_checkins(drop_shared_events=True)
    assert len(all_rows) - len(ok) == 59
    assert not no_shared["event_id"].str.startswith("SH").any()
    # Exactly the 288 shared-event pings are dropped and nothing else.
    assert len(ok) - len(no_shared) == 288
    assert set(ok["checkin_id"]) - set(no_shared["checkin_id"]) == set(
        ok.loc[ok["event_id"].str.startswith("SH"), "checkin_id"])


def test_normalized_variant_keeps_the_three_guarantees():
    from beaverdam.matching import gap_aware_normalized_scores as norm
    # The third student keeps the population baselines away from zero.
    S = _shares({"academic", "dining"}, {"academic"}, {"academic", "dining"})
    X = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=bool)
    X_changed = X.copy()
    X_changed[1, 2:] = [True, True]  # alter only withheld dining visits
    base = norm(disclose(X, SLOT_CAT, S), SLOT_CAT, S, 2)
    np.testing.assert_array_equal(base, norm(disclose(X_changed, SLOT_CAT, S), SLOT_CAT, S, 2))
    no_shared = norm(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [1, 0, 1, 0]], dtype=bool), SLOT_CAT,
                     _shares({"academic"}, {"dining"}, {"academic", "dining"}), 1)[0, 1]
    no_overlap = norm(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]], dtype=bool), SLOT_CAT,
                      _shares({"academic"}, {"academic"}, {"academic"}), 1)[0, 1]
    assert no_shared == no_overlap == 0.0


def test_v2_datasets_are_valid_and_nested():
    import pandas as pd
    from beaverdam.data import DEFAULT_DATA_DIR
    from beaverdam.synth import validate
    base = DEFAULT_DATA_DIR.parent
    levels = ["v2_weak", "v2_medium", "v2_strong"]
    if not all((base / lvl).exists() for lvl in levels):
        pytest.skip("v2 datasets not built; run python -m beaverdam.synth")
    prev = set()
    for lvl in levels:
        assert validate(DEFAULT_DATA_DIR, base / lvl) == []
        ids = set(pd.read_csv(base / lvl / "routines.csv")["routine_id"])
        assert prev <= ids
        prev = ids


# Four toy slots at four different venues, two academic and two dining.
VENUE = np.array([0, 1, 2, 3])


def _div_scores(X, shares, mix=0.5, normalized=False):
    return gap_aware_diversity_scores(disclose(X, SLOT_CAT, shares), SLOT_CAT, VENUE, shares,
                                      2, mix, normalized)


def test_diversity_counts_distinct_venues_within_shared_categories():
    # u and v meet at both academic venues and at one dining venue, but v
    # withholds dining, so only the two academic venues count.
    X = np.array([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=bool)
    S = _shares({"academic", "dining"}, {"academic"})
    D = gap_aware_diversity(disclose(X, SLOT_CAT, S), SLOT_CAT, VENUE, S)
    assert D[0, 1] == pytest.approx(2.0)
    S_both = _shares({"academic", "dining"}, {"academic", "dining"})
    D_both = gap_aware_diversity(disclose(X, SLOT_CAT, S_both), SLOT_CAT, VENUE, S_both)
    assert D_both[0, 1] == pytest.approx(3.0)


@pytest.mark.parametrize("normalized", [False, True])
def test_diversity_variant_keeps_the_three_guarantees(normalized):
    S = _shares({"academic", "dining"}, {"academic"}, {"academic", "dining"})
    X = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1]], dtype=bool)
    X_changed = X.copy()
    X_changed[1, 2:] = [True, True]  # alter only user 1's withheld dining visits
    np.testing.assert_array_equal(_div_scores(X, S, normalized=normalized),
                                  _div_scores(X_changed, S, normalized=normalized))
    # Passing the raw matrix by mistake must still ignore withheld categories.
    np.testing.assert_array_equal(
        gap_aware_diversity_scores(X_changed, SLOT_CAT, VENUE, S, 2, 0.5, normalized),
        _div_scores(X, S, normalized=normalized))

    # Shared withholding: identical hidden dining visits do not create similarity.
    S2 = _shares({"academic"}, {"academic"}, {"academic"})
    X2 = np.array([[1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 0, 0]], dtype=bool)
    assert _div_scores(X2, S2, normalized=normalized)[0, 1] == 0.0

    # No shared categories scores the same as no overlap, namely zero.
    S3 = _shares({"academic"}, {"dining"}, {"academic"}, {"academic"})
    X3 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [1, 1, 0, 0]], dtype=bool)
    s3 = _div_scores(X3, S3, normalized=normalized)
    assert s3[0, 1] == s3[0, 2] == 0.0
    assert s3[0, 3] > 0


def test_diversity_mix_endpoints():
    data = load_slot_data()
    profiles = list(PROFILES.values())
    S = shares_matrix([profiles[i % 4] for i in range(data.n_students)])
    X = disclose(data.X, data.slot_cat, S)
    G = gap_aware_scores(X, data.slot_cat, S, 16)
    D = gap_aware_diversity(X, data.slot_cat, data.slot_venue, S)
    np.testing.assert_allclose(
        gap_aware_diversity_scores(X, data.slot_cat, data.slot_venue, S, 16, 1.0), G / G.max())
    np.testing.assert_allclose(
        gap_aware_diversity_scores(X, data.slot_cat, data.slot_venue, S, 16, 0.0), D / D.max())


# For the repetition tests, slots 0 and 1 are the same academic room at 09:00 on
# Monday and Tuesday, and slots 2 and 3 are the same dining hall at 12:00 on
# Monday and Tuesday, so each pair of slots is one (venue, hour of day) group.
REP_VENUE = np.array([0, 0, 1, 1])
REP_HOUR = np.array([9, 24 + 9, 12, 24 + 12])


def _rep_scores(X, shares, mix=0.5):
    return gap_aware_repetition_scores(disclose(X, SLOT_CAT, shares), SLOT_CAT, REP_VENUE,
                                       REP_HOUR, shares, 2, mix)


def test_repetition_hand_example():
    # Three students eat at the dining hall at noon on both days and a fourth
    # eats there on Monday only. Nobody else shares the room at 09:00 twice.
    venue = np.array([1, 1, 1])
    hour = np.array([12, 24 + 12, 2 * 24 + 12])
    cat = np.array([D, D, D])
    X = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 0], [1, 0, 0]], dtype=bool)
    S = _shares(*[{"dining"}] * 4)
    R = gap_aware_repetition(X, cat, venue, hour, S)
    # Three of the four students were there on at least two days, so the weight is ln(4/3).
    w = math.log(4 / 3)
    assert R[0, 1] == pytest.approx(2 * w)  # three shared days, two repeats
    assert R[0, 2] == pytest.approx(1 * w)  # two shared days, one repeat
    assert R[0, 3] == 0.0                    # one shared day is a coincidence


def test_repetition_variant_keeps_the_three_guarantees():
    S = _shares({"academic", "dining"}, {"academic"}, {"academic", "dining"}, {"academic"})
    X = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [0, 1, 1, 1], [1, 0, 0, 0]], dtype=bool)
    X_changed = X.copy()
    X_changed[1, 2:] = [True, True]  # alter only user 1's withheld dining visits
    np.testing.assert_array_equal(_rep_scores(X, S), _rep_scores(X_changed, S))
    np.testing.assert_array_equal(
        gap_aware_repetition_scores(X_changed, SLOT_CAT, REP_VENUE, REP_HOUR, S, 2, 0.5),
        _rep_scores(X, S))
    assert _rep_scores(X, S)[0, 1] > 0  # they meet in the room on both days

    # Shared withholding: identical hidden dining routines do not create similarity.
    S2 = _shares({"academic"}, {"academic"}, {"academic"})
    X2 = np.array([[1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 0, 0]], dtype=bool)
    assert _rep_scores(X2, S2)[0, 1] == 0.0

    # No shared categories scores the same as no overlap, namely zero.
    S3 = _shares({"academic"}, {"dining"}, {"academic"}, {"academic"})
    X3 = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0], [1, 1, 0, 0]], dtype=bool)
    s3 = _rep_scores(X3, S3)
    assert s3[0, 1] == s3[0, 2] == 0.0
    assert s3[0, 3] > 0


def test_repetition_mix_endpoints():
    data = load_slot_data()
    profiles = list(PROFILES.values())
    S = shares_matrix([profiles[i % 4] for i in range(data.n_students)])
    X = disclose(data.X, data.slot_cat, S)
    G = gap_aware_scores(X, data.slot_cat, S, 16)
    R = gap_aware_repetition(X, data.slot_cat, data.slot_venue, data.slot_hour, S)
    args = (X, data.slot_cat, data.slot_venue, data.slot_hour, S, 16)
    np.testing.assert_allclose(gap_aware_repetition_scores(*args, 1.0), G / G.max())
    np.testing.assert_allclose(gap_aware_repetition_scores(*args, 0.0), R / R.max())
