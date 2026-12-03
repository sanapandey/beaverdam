"""Gap-aware matching (proposal Section 4.3), its variants, and the overlap reference.

All scoring functions take the *disclosed* visit matrix, which means withheld slots
have already been removed by `profiles.disclose`. They return a symmetric
(n x n) score matrix with a zero diagonal.
"""

from __future__ import annotations

import numpy as np


def _jaccard_parts(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the pairwise intersection and union sizes of the rows of X."""
    Xf = X.astype(np.float64)
    inter = Xf @ Xf.T
    sizes = Xf.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - inter
    return inter, union


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(num, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def overlap_reference_scores(X_disclosed: np.ndarray) -> np.ndarray:
    """Plain Jaccard over all disclosed slots.

    A withheld slot looks exactly like an unvisited one, so a student who shares
    more categories has a larger union and therefore a lower score against a
    student who shares fewer.
    """
    inter, union = _jaccard_parts(X_disclosed)
    J = _safe_div(inter, union)
    np.fill_diagonal(J, 0.0)
    return J


def _per_category_parts(X_disclosed: np.ndarray, slot_cat: np.ndarray,
                        shares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-category intersection and union sizes, each of shape (C, n, n).

    Entry [c, u, v] counts only slots of category c, and it is zero unless both
    u and v share c. Because Ω_uv is a union of whole categories, any Jaccard
    restricted to Ω_uv can be assembled by summing these over categories.
    """
    n, n_cats = X_disclosed.shape[0], shares.shape[1]
    inter = np.zeros((n_cats, n, n))
    union = np.zeros((n_cats, n, n))
    for c in range(n_cats):
        cols = slot_cat == c
        if not cols.any():
            continue
        both_share = np.outer(shares[:, c], shares[:, c]).astype(np.float64)
        # Masking by shares here as well as in `disclose` guarantees that a
        # slot from a withheld category can never contribute to a score, even
        # if a caller passes an undisclosed matrix by mistake.
        Xc = X_disclosed[:, cols] & shares[:, [c]]
        i_c, u_c = _jaccard_parts(Xc)
        inter[c] = both_share * i_c
        union[c] = both_share * u_c
    return inter, union


def gap_aware_components(X_disclosed: np.ndarray, slot_cat: np.ndarray,
                         shares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute |A_u ∩ A_v ∩ Ω_uv| and n_uv = |(A_u ∪ A_v) ∩ Ω_uv| for every pair,
    where Ω_uv is the set of slots whose category is in C_u ∩ C_v."""
    inter, union = _per_category_parts(X_disclosed, slot_cat, shares)
    return inter.sum(axis=0), union.sum(axis=0)


def gap_aware_scores(X_disclosed: np.ndarray, slot_cat: np.ndarray, shares: np.ndarray,
                     tau: float) -> np.ndarray:
    """score_uv = J_uv * min(n_uv, tau) / tau, computed only over Ω_uv.

    The method never estimates withheld values. It does not reward two users
    for withholding the same category, because a category that either user
    withholds is dropped from Ω_uv entirely. A pair with no shared categories
    and a pair with no overlap both score exactly zero, so the output does not
    reveal which of the two cases applies.
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    inter, n_uv = gap_aware_components(X_disclosed, slot_cat, shares)
    J = _safe_div(inter, n_uv)
    score = J * np.minimum(n_uv, tau) / tau
    np.fill_diagonal(score, 0.0)
    return score


def gap_aware_normalized_scores(X_disclosed: np.ndarray, slot_cat: np.ndarray,
                                shares: np.ndarray, tau: float) -> np.ndarray:
    """Gap-aware score with J_uv replaced by its lift over the population baseline.

    This variant is not in the proposal. It addresses the fact that a Jaccard
    computed over academic slots alone is systematically higher than one
    computed over several categories, which makes raw gap-aware scores
    incomparable across pairs whose Ω_uv differ. For a pair whose shared
    category set is M, the baseline mu(M) is the mean Jaccard restricted to the
    categories in M, taken over every pair of distinct students who both share
    all of M. The score is (J_uv / mu(M)) * min(n_uv, tau) / tau.

    The three properties of the original method still hold, because the score
    is still built only from slots in Ω_uv, and a pair with no shared category
    or no overlap still scores exactly zero. mu(M) is a population statistic and
    reveals nothing about any individual.
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    inter_c, union_c = _per_category_parts(X_disclosed, slot_cat, shares)
    J = _normalize_by_shared_set(
        shares, lambda cats: _safe_div(inter_c[cats].sum(axis=0), union_c[cats].sum(axis=0)))
    n_uv = union_c.sum(axis=0)
    score = J * np.minimum(n_uv, tau) / tau
    np.fill_diagonal(score, 0.0)
    return score


def _normalize_by_shared_set(shares: np.ndarray, value_on) -> np.ndarray:
    """Divide each pair's value by its population baseline mu(M).

    For each shared-category set M that occurs, value_on(cats) returns an
    (n x n) matrix of a pairwise quantity restricted to the categories in M.
    Pairs whose shared set is exactly M get that value divided by its mean over
    every pair of distinct students who both share all of M.
    """
    n = shares.shape[0]
    bits = shares.astype(np.int64) @ (1 << np.arange(shares.shape[1]))
    pair_mask = bits[:, None] & bits[None, :]
    off_diag = ~np.eye(n, dtype=bool)
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    out = np.zeros((n, n))
    for m in np.unique(pair_mask[off_diag]):
        if m == 0:
            continue
        cats = [c for c in range(shares.shape[1]) if m >> c & 1]
        value = value_on(cats)
        mu = value[((pair_mask & m) == m) & upper].mean()
        target = (pair_mask == m) & off_diag
        if mu > 0:
            out[target] = value[target] / mu
    return out


def _per_category_cooccurrence(X_disclosed: np.ndarray, slot_cat: np.ndarray,
                               slot_venue: np.ndarray,
                               shares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-category sums of q and q ln q over venues, each of shape (C, n, n).

    Here q is the number of slots at one venue, within category c, that both
    students visited. Entry [c, u, v] is zero unless both u and v share c, so
    the diversity of any pair over Ω_uv can be assembled by summing over the
    categories in C_u ∩ C_v.
    """
    n, n_cats = X_disclosed.shape[0], shares.shape[1]
    sum_q = np.zeros((n_cats, n, n))
    sum_qlogq = np.zeros((n_cats, n, n))
    for c in range(n_cats):
        in_cat = slot_cat == c
        if not in_cat.any():
            continue
        Xc = (X_disclosed & shares[:, [c]]).astype(np.float64)
        for venue in np.unique(slot_venue[in_cat]):
            cols = in_cat & (slot_venue == venue)
            q = Xc[:, cols] @ Xc[:, cols].T
            qlogq = np.zeros_like(q)
            np.log(q, out=qlogq, where=q > 0)
            sum_q[c] += q
            sum_qlogq[c] += q * qlogq
        both_share = np.outer(shares[:, c], shares[:, c]).astype(np.float64)
        sum_q[c] *= both_share
        sum_qlogq[c] *= both_share
    return sum_q, sum_qlogq


def _diversity(sum_q: np.ndarray, sum_qlogq: np.ndarray) -> np.ndarray:
    """Return exp(entropy) of the co-visits across venues, or 0 for no co-visits.

    With Q = sum_l q_l, the entropy is ln Q - (1/Q) sum_l q_l ln q_l.
    """
    D = np.zeros_like(sum_q)
    met = sum_q > 0
    D[met] = np.exp(np.log(sum_q[met]) - sum_qlogq[met] / sum_q[met])
    np.fill_diagonal(D, 0.0)
    return D


def gap_aware_diversity(X_disclosed: np.ndarray, slot_cat: np.ndarray, slot_venue: np.ndarray,
                        shares: np.ndarray, normalized: bool = False) -> np.ndarray:
    """Return the effective number of distinct venues where u and v meet, within Ω_uv.

    This is the diversity term of PAIRS, restricted to the categories both
    students share. With normalized=True, it is divided by the mean diversity
    over all pairs who both share the same categories, as in
    gap_aware_normalized_scores.
    """
    sum_q, sum_qlogq = _per_category_cooccurrence(X_disclosed, slot_cat, slot_venue, shares)
    if not normalized:
        return _diversity(sum_q.sum(axis=0), sum_qlogq.sum(axis=0))
    return _normalize_by_shared_set(
        shares, lambda cats: _diversity(sum_q[cats].sum(axis=0), sum_qlogq[cats].sum(axis=0)))


def gap_aware_diversity_scores(X_disclosed: np.ndarray, slot_cat: np.ndarray,
                               slot_venue: np.ndarray, shares: np.ndarray, tau: float,
                               mix: float, normalized: bool = False) -> np.ndarray:
    """Mix gap-aware matching with the PAIRS diversity term, both computed over Ω_uv.

    The score is (1 - mix) * D / max(D) + mix * G / max(G), where D is the
    diversity from gap_aware_diversity and G is the gap-aware score with the
    given tau. With normalized=True, both D and G are the population-calibrated
    versions. mix = 1 recovers gap-aware matching and mix = 0 uses diversity
    alone.

    The three guarantees still hold. Both terms are built only from slots in
    Ω_uv, so withheld data and shared withholding cannot affect a score, and a
    pair with no shared categories or no co-visits scores zero on both terms.
    The two maxima are taken over disclosed data only.
    """
    D = gap_aware_diversity(X_disclosed, slot_cat, slot_venue, shares, normalized)
    G = (gap_aware_normalized_scores if normalized else gap_aware_scores)(
        X_disclosed, slot_cat, shares, tau)
    return _mix(D, G, mix)


def _mix(extra: np.ndarray, G: np.ndarray, mix: float) -> np.ndarray:
    """Return (1 - mix) * extra / max(extra) + mix * G / max(G) with a zero diagonal."""
    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must be between 0 and 1")
    score = np.zeros_like(G)
    if extra.max() > 0:
        score += (1.0 - mix) * extra / extra.max()
    if G.max() > 0:
        score += mix * G / G.max()
    np.fill_diagonal(score, 0.0)
    return score


def gap_aware_repetition(X_disclosed: np.ndarray, slot_cat: np.ndarray, slot_venue: np.ndarray,
                         slot_hour: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """Return each pair's weighted count of repeated meetings, within Ω_uv.

    A routine is the same place at the same time on several days, but slots are
    keyed by hour of the week, so Monday's lunch and Tuesday's lunch are
    different slots and plain overlap never rewards repetition. This function
    groups slots by (venue, hour of day, category). For a group g, r_uv(g) is
    the number of days on which u and v were both there, and the pair earns
    max(r_uv(g) - 1, 0) repeated meetings, so a single coincidence earns
    nothing.

    Habitual places such as a lecture hall or a dining hall at noon are
    repeated by many students, so each group is weighted by an inverse
    document frequency, log(N_c / n_g), where N_c is the number of students who
    share the group's category and n_g is the number of those students who were
    there on at least two days. Both counts use disclosed data only.

    Only groups in categories both students share contribute, so the three
    guarantees of gap-aware matching hold: withheld data and shared withholding
    cannot affect the result, and a pair with no shared categories scores zero,
    as does a pair that never meets twice.
    """
    n = X_disclosed.shape[0]
    hour_of_day = slot_hour % 24
    R = np.zeros((n, n))
    for c in range(shares.shape[1]):
        in_cat = slot_cat == c
        n_sharing = int(shares[:, c].sum())
        if not in_cat.any() or n_sharing == 0:
            continue
        Xc = (X_disclosed & shares[:, [c]]).astype(np.float64)
        R_c = np.zeros((n, n))
        keys = np.stack([slot_venue[in_cat], hour_of_day[in_cat]], axis=1)
        cols_in_cat = np.flatnonzero(in_cat)
        for key in np.unique(keys, axis=0):
            cols = cols_in_cat[(keys == key).all(axis=1)]
            Xg = Xc[:, cols]
            n_repeaters = int((Xg.sum(axis=1) >= 2).sum())
            if n_repeaters == 0:
                continue  # nobody was there on two days, so no pair can repeat
            weight = np.log(n_sharing / n_repeaters)
            R_c += weight * np.maximum(Xg @ Xg.T - 1.0, 0.0)
        R += np.outer(shares[:, c], shares[:, c]) * R_c
    np.fill_diagonal(R, 0.0)
    return R


def gap_aware_repetition_scores(X_disclosed: np.ndarray, slot_cat: np.ndarray,
                                slot_venue: np.ndarray, slot_hour: np.ndarray,
                                shares: np.ndarray, tau: float, mix: float) -> np.ndarray:
    """Mix gap-aware matching with repeated meetings, both computed over Ω_uv.

    The score is (1 - mix) * R / max(R) + mix * G / max(G), where R comes from
    gap_aware_repetition and G is the gap-aware score with the given tau.
    mix = 1 recovers gap-aware matching and mix = 0 uses repetition alone.
    """
    R = gap_aware_repetition(X_disclosed, slot_cat, slot_venue, slot_hour, shares)
    return _mix(R, gap_aware_scores(X_disclosed, slot_cat, shares, tau), mix)


def top_k(scores: np.ndarray, k: int, rng: np.random.Generator,
          exclude: list[set[int]] | None = None) -> list[list[int]]:
    """Return each user's top-k candidates, best first.

    Candidates with a score of zero are never recommended, so a list can be
    shorter than k. Ties are broken randomly using `rng` so that the order of
    student IDs cannot influence results.
    """
    n = scores.shape[0]
    jitter = rng.random(scores.shape)
    out: list[list[int]] = []
    for u in range(n):
        s = scores[u].copy()
        s[u] = 0.0
        if exclude is not None:
            for v in exclude[u]:
                s[v] = 0.0
        order = np.lexsort((jitter[u], -s))
        out.append([int(v) for v in order[:k] if s[v] > 0])
    return out
