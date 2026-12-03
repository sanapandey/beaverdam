"""Check the vectorized scorers against a literal, set-based reading of the formulas.

The reference functions below deliberately share no code with
beaverdam.matching. They follow the definitions in Section 4.3 of the proposal
one pair at a time using Python sets, so any disagreement points to a bug in the
fast implementation (or in the reading of the spec).
"""

from itertools import combinations

import numpy as np
import pytest

from beaverdam.data import DEFAULT_DATA_DIR, load_slot_data
from beaverdam.matching import (gap_aware_diversity, gap_aware_normalized_scores,
                                gap_aware_repetition, gap_aware_scores,
                                overlap_reference_scores)
from beaverdam.profiles import PROFILES, disclose, shares_matrix

DATASETS = ["prelim", "v2_weak", "v2_strong"]


def _visible_sets(X, slot_cat, C):
    """A_u is the set of slots u visits in a category u shares."""
    return [{s for s in np.flatnonzero(X[u]) if slot_cat[s] in C[u]} for u in range(len(C))]


def ref_gap_aware(X, slot_cat, C, tau):
    A = _visible_sets(X, slot_cat, C)
    n = len(C)
    out = np.zeros((n, n))
    for u, v in combinations(range(n), 2):
        shared = C[u] & C[v]
        if not shared:
            continue
        Au = {s for s in A[u] if slot_cat[s] in shared}
        Av = {s for s in A[v] if slot_cat[s] in shared}
        n_uv = len(Au | Av)
        J = len(Au & Av) / n_uv if n_uv else 0.0
        out[u, v] = out[v, u] = J * min(n_uv, tau) / tau
    return out


def ref_overlap(X, slot_cat, C):
    A = _visible_sets(X, slot_cat, C)
    n = len(C)
    out = np.zeros((n, n))
    for u, v in combinations(range(n), 2):
        union = len(A[u] | A[v])
        out[u, v] = out[v, u] = len(A[u] & A[v]) / union if union else 0.0
    return out


def ref_normalized(X, slot_cat, C, tau):
    A = _visible_sets(X, slot_cat, C)
    n = len(C)

    def jaccard_on(u, v, cats):
        Au = {s for s in A[u] if slot_cat[s] in cats}
        Av = {s for s in A[v] if slot_cat[s] in cats}
        union = len(Au | Av)
        return (len(Au & Av) / union if union else 0.0), union

    baselines = {}
    out = np.zeros((n, n))
    for u, v in combinations(range(n), 2):
        M = frozenset(C[u] & C[v])
        if not M:
            continue
        if M not in baselines:
            vals = [jaccard_on(x, y, M)[0] for x, y in combinations(range(n), 2)
                    if M <= (C[x] & C[y])]
            baselines[M] = sum(vals) / len(vals)
        J, n_uv = jaccard_on(u, v, M)
        mu = baselines[M]
        lift = J / mu if mu > 0 else 0.0
        out[u, v] = out[v, u] = lift * min(n_uv, tau) / tau
    return out


def ref_diversity(X, slot_cat, slot_venue, C, normalized=False):
    """exp(entropy) of a pair's co-visited slots across (venue, category) groups in Ω_uv."""
    import math
    from collections import Counter
    A = _visible_sets(X, slot_cat, C)
    n = len(C)

    def div_on(u, v, cats):
        q = Counter((slot_venue[s], slot_cat[s]) for s in A[u] & A[v] if slot_cat[s] in cats)
        total = sum(q.values())
        if not total:
            return 0.0
        return math.exp(-sum(c / total * math.log(c / total) for c in q.values()))

    out = np.zeros((n, n))
    for u, v in combinations(range(n), 2):
        shared = C[u] & C[v]
        if not shared:
            continue
        d = div_on(u, v, shared)
        if normalized:
            eligible = [div_on(a, b, shared) for a, b in combinations(range(n), 2)
                        if shared <= C[a] and shared <= C[b]]
            mu = sum(eligible) / len(eligible)
            d = d / mu if mu > 0 else 0.0
        out[u, v] = out[v, u] = d
    return out


def ref_repetition(X, slot_cat, slot_venue, slot_hour, C):
    """Sum over (venue, hour of day, category) groups in Ω_uv of
    log(N_c / n_g) * max(shared days - 1, 0)."""
    import math
    A = _visible_sets(X, slot_cat, C)
    n = len(C)
    groups = {}
    for s in range(len(slot_cat)):
        groups.setdefault((slot_venue[s], slot_hour[s] % 24, slot_cat[s]), set()).add(s)
    weight = {}
    for g, slots in groups.items():
        sharing = [u for u in range(n) if g[2] in C[u]]
        repeaters = [u for u in sharing if len(A[u] & slots) >= 2]
        weight[g] = math.log(len(sharing) / len(repeaters)) if repeaters else 0.0
    out = np.zeros((n, n))
    for u, v in combinations(range(n), 2):
        shared = C[u] & C[v]
        total = 0.0
        for g, slots in groups.items():
            if g[2] in shared:
                total += weight[g] * max(len(A[u] & A[v] & slots) - 1, 0)
        out[u, v] = out[v, u] = total
    return out


@pytest.fixture(scope="module", params=DATASETS)
def mixed(request):
    path = DEFAULT_DATA_DIR.parent / request.param
    if not path.exists():
        pytest.skip(f"{request.param} not built; run python -m beaverdam.synth")
    data = load_slot_data(path)
    rng = np.random.default_rng(3)
    names = list(PROFILES)
    profiles = [PROFILES[names[i]] for i in rng.integers(0, len(names), data.n_students)]
    cat_names = ["academic", "study", "dining", "gym", "leisure"]
    C = [{cat_names.index(c) for c in p} for p in profiles]
    S = shares_matrix(profiles)
    return data, C, S, disclose(data.X, data.slot_cat, S)


@pytest.mark.parametrize("tau", [1, 7, 40, 500])
def test_gap_aware_matches_reference(mixed, tau):
    data, C, S, X_disc = mixed
    np.testing.assert_allclose(gap_aware_scores(X_disc, data.slot_cat, S, tau),
                               ref_gap_aware(data.X, data.slot_cat, C, tau), atol=1e-12)


def test_overlap_matches_reference(mixed):
    data, C, S, X_disc = mixed
    np.testing.assert_allclose(overlap_reference_scores(X_disc),
                               ref_overlap(data.X, data.slot_cat, C), atol=1e-12)


@pytest.mark.parametrize("tau", [1, 40])
def test_normalized_matches_reference(mixed, tau):
    data, C, S, X_disc = mixed
    np.testing.assert_allclose(gap_aware_normalized_scores(X_disc, data.slot_cat, S, tau),
                               ref_normalized(data.X, data.slot_cat, C, tau), atol=1e-9)


def test_diversity_matches_reference(mixed):
    data, C, S, X_disc = mixed
    np.testing.assert_allclose(
        gap_aware_diversity(X_disc, data.slot_cat, data.slot_venue, S),
        ref_diversity(data.X, data.slot_cat, data.slot_venue, C), atol=1e-9)


def test_normalized_diversity_matches_reference_on_a_subset(mixed):
    # The literal normalized version is slow, so it runs on 30 students.
    data, C, S, X_disc = mixed
    keep = np.arange(30)
    S_sub = S[keep]
    got = gap_aware_diversity(X_disc[keep], data.slot_cat, data.slot_venue, S_sub,
                              normalized=True)
    want = ref_diversity(data.X[keep], data.slot_cat, data.slot_venue, [C[i] for i in keep],
                         normalized=True)
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_repetition_matches_reference(mixed):
    data, C, S, X_disc = mixed
    np.testing.assert_allclose(
        gap_aware_repetition(X_disc, data.slot_cat, data.slot_venue, data.slot_hour, S),
        ref_repetition(data.X, data.slot_cat, data.slot_venue, data.slot_hour, C), atol=1e-9)
