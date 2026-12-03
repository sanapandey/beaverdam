"""Tests for the PAIRS-style co-occurrence baseline."""

import math
from collections import Counter

import numpy as np
import pytest

from beaverdam.data import load_slot_data
from beaverdam.pairs import (OFF_HOURS_WEIGHT, entropy_sensitivity, location_entropy,
                             pairs_components, pairs_scores, time_weights)
from beaverdam.profiles import PROFILES, assign_mixed, disclose, shares_matrix

TUE_NOON = 1 * 24 + 12   # a weekday working hour
TUE_NIGHT = 1 * 24 + 21  # a weekday evening
SAT_NOON = 5 * 24 + 12   # a weekend hour


def test_time_weights():
    w = time_weights(np.array([TUE_NOON, TUE_NIGHT, SAT_NOON, 1 * 24 + 9, 1 * 24 + 17]))
    assert w.tolist() == [1.0, OFF_HOURS_WEIGHT, OFF_HOURS_WEIGHT, 1.0, OFF_HOURS_WEIGHT]


def test_hand_example():
    # Slots 0 and 1 are at venue 0 and slot 2 is at venue 1, all during working hours.
    venue = np.array([0, 0, 1])
    hour = np.array([TUE_NOON, TUE_NOON + 1, TUE_NOON])
    X = np.array([[1, 1, 1],
                  [1, 0, 1],
                  [0, 1, 0]], dtype=bool)
    D, F = pairs_components(X, venue, hour)
    # Students 0 and 1 meet once at each venue, so their diversity is exp(ln 2) = 2.
    assert D[0, 1] == pytest.approx(2.0)
    # Students 0 and 2 meet once, at venue 0 only.
    assert D[0, 2] == pytest.approx(1.0)
    # Students 1 and 2 never meet.
    assert D[1, 2] == 0 and F[1, 2] == 0
    # Venue 0 has visits 2, 1, 1 across the students, so its entropy is that of (1/2, 1/4, 1/4).
    H0 = -(0.5 * math.log(0.5) + 2 * 0.25 * math.log(0.25))
    H1 = -(2 * 0.5 * math.log(0.5))
    assert F[0, 1] == pytest.approx(math.exp(-H0) + math.exp(-H1))
    assert F[0, 2] == pytest.approx(math.exp(-H0))


def test_crowded_venues_and_working_hours_count_less():
    # Students 0 and 1 meet once at a crowded venue (0) and students 2 and 3
    # once at a quiet one (1). Students 4 to 7 crowd venue 0 at other hours.
    venue = np.array([0, 0, 1])
    hour = np.array([TUE_NOON, TUE_NOON + 1, TUE_NOON])
    X = np.zeros((8, 3), dtype=bool)
    X[[0, 1], 0] = True
    X[[2, 3], 2] = True
    X[4:, 1] = True
    _, F = pairs_components(X, venue, hour)
    assert F[2, 3] > F[0, 1]

    X2 = np.zeros((2, 2), dtype=bool)
    X2[:, :] = True
    _, F_day = pairs_components(X2[:, :1], np.array([0]), np.array([TUE_NOON]))
    _, F_night = pairs_components(X2[:, :1], np.array([0]), np.array([TUE_NIGHT]))
    assert F_night[0, 1] == pytest.approx(OFF_HOURS_WEIGHT * F_day[0, 1])


def test_withheld_slots_look_unvisited():
    data = load_slot_data()
    rng = np.random.default_rng(0)
    S = shares_matrix([PROFILES[p] for p in assign_mixed(data.n_students, rng)])
    X_disc = disclose(data.X, data.slot_cat, S)
    # The baseline sees only the disclosed matrix, so zeroing withheld slots by
    # hand must give the same scores.
    X_manual = data.X & S[:, data.slot_cat]
    a = pairs_scores(X_disc, data.slot_venue, data.slot_hour, 0.5)
    b = pairs_scores(X_manual, data.slot_venue, data.slot_hour, 0.5)
    np.testing.assert_array_equal(a, b)
    assert np.allclose(a, a.T) and (np.diag(a) == 0).all()


def test_mix_endpoints():
    data = load_slot_data()
    D, F = pairs_components(data.X, data.slot_venue, data.slot_hour)
    np.fill_diagonal(D, 0)
    np.testing.assert_allclose(pairs_scores(data.X, data.slot_venue, data.slot_hour, 0.0),
                               D / D.max())
    np.testing.assert_allclose(pairs_scores(data.X, data.slot_venue, data.slot_hour, 1.0),
                               F / F.max())
    with pytest.raises(ValueError):
        pairs_scores(data.X, data.slot_venue, data.slot_hour, 1.5)


def test_noise_is_reproducible_symmetric_and_vanishes_at_large_epsilon():
    data = load_slot_data()
    args = (data.X, data.slot_venue, data.slot_hour, 0.5)
    a = pairs_scores(*args, epsilon=1.0, rng=np.random.default_rng(3))
    b = pairs_scores(*args, epsilon=1.0, rng=np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)
    assert np.allclose(a, a.T) and (np.diag(a) == 0).all() and (a >= 0).all()
    assert not np.allclose(a, pairs_scores(*args))
    big = pairs_scores(*args, epsilon=1e9, rng=np.random.default_rng(3))
    np.testing.assert_allclose(big, pairs_scores(*args), atol=1e-6)
    with pytest.raises(ValueError):
        pairs_scores(*args, epsilon=1.0)


def _entropy(counts):
    counts = np.asarray([c for c in counts if c > 0], dtype=float)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def test_entropy_sensitivity_bound_holds():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        k = int(rng.integers(1, 40))
        M = int(rng.integers(1, 500))
        counts = rng.multinomial(M, rng.dirichlet(np.full(k, rng.choice([0.05, 0.5, 5.0]))))
        bound = entropy_sensitivity(np.array([counts.sum()]))[0]
        for j in range(k + 1):
            added = np.append(counts, 0)
            added[j] += 1
            assert abs(_entropy(added) - _entropy(counts)) <= bound + 1e-12
            if j < k and counts[j] > 0 and counts.sum() > 1:
                removed = counts.copy()
                removed[j] -= 1
                # Removing a visit from M is adding one to M - 1, so it is bounded
                # by the sensitivity at the smaller count.
                small = entropy_sensitivity(np.array([counts.sum() - 1]))[0]
                assert abs(_entropy(removed) - _entropy(counts)) <= small + 1e-12


def _reference_components(X, venue, hour, students):
    """Return D and F for the given students by looping over pairs and slots directly."""
    w = time_weights(hour)
    per_venue = {}
    for u in range(X.shape[0]):
        for s in np.flatnonzero(X[u]):
            per_venue.setdefault(venue[s], Counter())[u] += 1
    H = {l: _entropy(list(c.values())) for l, c in per_venue.items()}
    D, F = {}, {}
    for i, u in enumerate(students):
        for v in students[i + 1:]:
            q = Counter()
            for s in np.flatnonzero(X[u] & X[v]):
                q[venue[s]] += w[s]
            total = sum(q.values())
            D[u, v] = math.exp(_entropy(list(q.values()))) if total else 0.0
            F[u, v] = sum(c * math.exp(-H[l]) for l, c in q.items())
    return D, F


@pytest.mark.parametrize("dataset", ["prelim", "v2_strong"])
def test_matches_literal_reference(dataset):
    from beaverdam.data import DEFAULT_DATA_DIR
    data = load_slot_data(DEFAULT_DATA_DIR.parent / dataset)
    S = shares_matrix([PROFILES[p] for p in assign_mixed(data.n_students,
                                                         np.random.default_rng(1))])
    X = disclose(data.X, data.slot_cat, S)
    D, F = pairs_components(X, data.slot_venue, data.slot_hour)
    students = list(range(0, data.n_students, 4))
    D_ref, F_ref = _reference_components(X, data.slot_venue, data.slot_hour, students)
    for (u, v), d in D_ref.items():
        assert D[u, v] == pytest.approx(d) and D[v, u] == pytest.approx(d)
        assert F[u, v] == pytest.approx(F_ref[u, v])
