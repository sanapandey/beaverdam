"""A PAIRS-style co-occurrence baseline (Wang, Sinnott and Nepal, TrustCom 2018).

PAIRS has no public implementation, so this module reimplements its core
mechanism as described in the paper's abstract and in the entropy-based model
(EBM) of Pham, Shahabi and Liu (SIGMOD 2013) that it builds on. Like the overlap
reference, it treats a withheld slot as an unvisited one, because it only ever
sees the disclosed visit matrix.

For every pair of students, the method builds a co-occurrence profile, which
counts how often the two were at each venue in the same hour of the week. It
then combines two signals from that profile.

1. Diversity is exp(H), where H is the Shannon entropy of the pair's
   co-occurrences across venues. It is the effective number of distinct venues
   where the pair meets, so two people who meet in many places score higher
   than two people who keep running into each other in one lecture hall.
2. Weighted frequency is the number of co-occurrences, with each one weighted
   by exp(-H_l), where H_l is the location entropy of venue l. Crowded venues
   visited by many students have high entropy, so meeting there counts for
   less. Each co-occurrence is also weighted by time of day, so that meetings
   outside weekday working hours count OFF_HOURS_WEIGHT times as much.

The score is (1 - mix) * D / max(D) + mix * F / max(F), where mix is tuned on
the tuning friendships in the same way as tau is tuned for gap-aware matching.

With a finite epsilon, the method adds Laplace noise to the location entropies
and to the co-occurrence profile, splitting the budget equally between them.

Departures from the original are listed here so that they can be reported.

- The fixed campus venues serve as the anchors. PAIRS clusters raw geotagged
  tweets into anchors, and that step is unnecessary here because every
  check-in already names its venue.
- Two students co-occur when they visit the same venue in the same hour of
  the week, rather than within a free time window.
- Diversity uses Shannon entropy, where EBM uses a Renyi entropy whose order
  is fitted, and the diversity and frequency terms are combined by a single
  tuned weight instead of a fitted regression.
- Working hours are weekdays from 09:00 to 17:00, and the off-hours weight is
  fixed rather than learned.
- Privacy is at the level of a single co-occurrence or visit (event-level),
  not a whole user. Noisy co-occurrence counts below 0.5 are set to zero.
  The entropy sensitivity bound 2 ln(M + 1) / M uses the
  venue's observed visit count M, which is an approximation.
- PAIRS evaluates only users with at least 10 geotagged posts and pairs with
  at least two co-occurrences. This implementation scores every pair.
"""

from __future__ import annotations

import numpy as np

OFF_HOURS_WEIGHT = 2.0
WORK_START_HOUR = 9
WORK_END_HOUR = 17
NOISE_FLOOR = 0.5


def time_weights(slot_hour: np.ndarray) -> np.ndarray:
    """Return 1 for weekday working-hour slots and OFF_HOURS_WEIGHT for all others."""
    day, hour = slot_hour // 24, slot_hour % 24
    working = (day < 5) & (hour >= WORK_START_HOUR) & (hour < WORK_END_HOUR)
    return np.where(working, 1.0, OFF_HOURS_WEIGHT)


def location_entropy(X_disclosed: np.ndarray, slot_venue: np.ndarray,
                     n_venues: int) -> tuple[np.ndarray, np.ndarray]:
    """Return each venue's entropy over which students visit it, and its visit count.

    A venue visited evenly by many students has high entropy, while a venue
    visited mostly by one or two students has entropy near zero.
    """
    onehot = np.zeros((len(slot_venue), n_venues))
    onehot[np.arange(len(slot_venue)), slot_venue] = 1.0
    counts = X_disclosed.astype(np.float64) @ onehot  # (n_students, n_venues)
    total = counts.sum(axis=0)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    plogp = np.zeros_like(p)
    np.log(p, out=plogp, where=p > 0)
    return -(p * plogp).sum(axis=0), total


def entropy_sensitivity(total: np.ndarray) -> np.ndarray:
    """Return an upper bound on how much one added or removed visit can change a
    venue's entropy. It is checked numerically in tests/test_pairs.py."""
    return np.where(total > 0, 2.0 * np.log(total + 1.0) / np.maximum(total, 1.0), 0.0)


def _symmetric_laplace(n: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    noise = np.triu(rng.laplace(0.0, scale, size=(n, n)), k=1)
    return noise + noise.T


def pairs_components(X_disclosed: np.ndarray, slot_venue: np.ndarray, slot_hour: np.ndarray,
                     epsilon: float | None = None,
                     rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return the diversity D and weighted frequency F for every pair.

    The co-occurrence profile is processed one venue at a time, so memory stays
    at O(n^2) rather than O(n^2 * venues). With q_l as the pair's time-weighted
    co-occurrences at venue l and Q as their sum, the diversity entropy is
    ln Q - (1/Q) * sum_l q_l ln q_l.
    """
    if epsilon is not None and rng is None:
        raise ValueError("a random generator is needed when epsilon is set")
    n = X_disclosed.shape[0]
    n_venues = int(slot_venue.max()) + 1 if len(slot_venue) else 0
    w_time = time_weights(slot_hour)
    Xf = X_disclosed.astype(np.float64)

    H_loc, total = location_entropy(X_disclosed, slot_venue, n_venues)
    if epsilon is not None:
        eps_half = epsilon / 2.0
        H_loc = H_loc + rng.laplace(0.0, 1.0, n_venues) * entropy_sensitivity(total) / eps_half
        H_loc = np.clip(H_loc, 0.0, np.log(max(n, 2)))
    loc_weight = np.exp(-H_loc)

    sum_q = np.zeros((n, n))
    sum_qlogq = np.zeros((n, n))
    F = np.zeros((n, n))
    for venue in range(n_venues):
        cols = slot_venue == venue
        if not cols.any():
            continue
        q = (Xf[:, cols] * w_time[cols]) @ Xf[:, cols].T
        np.fill_diagonal(q, 0.0)
        if epsilon is not None:
            # One co-occurrence changes q for one pair by at most the largest time weight.
            q = q + _symmetric_laplace(n, OFF_HOURS_WEIGHT / eps_half, rng)
            # A real nonzero count is at least 1, so a noisy count below
            # NOISE_FLOOR is treated as zero. Without this, every pair would get
            # small positive counts at every venue, and diversity, which ignores
            # scale, would rate pairs who never met as meeting everywhere. This
            # is post-processing, so it does not weaken the privacy guarantee.
            q[q < NOISE_FLOOR] = 0.0
            np.fill_diagonal(q, 0.0)
        qlogq = np.zeros_like(q)
        np.log(q, out=qlogq, where=q > 0)
        sum_q += q
        sum_qlogq += q * qlogq
        F += q * loc_weight[venue]

    D = np.zeros((n, n))
    met = sum_q > 0
    log_total = np.log(sum_q, out=np.zeros_like(sum_q), where=met)
    D[met] = np.exp(log_total[met] - sum_qlogq[met] / sum_q[met])
    return D, F


def pairs_scores(X_disclosed: np.ndarray, slot_venue: np.ndarray, slot_hour: np.ndarray,
                 mix: float, epsilon: float | None = None,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Return (1 - mix) * D / max(D) + mix * F / max(F) for every pair.

    A pair that never co-occurs scores exactly zero when epsilon is None.
    """
    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must be between 0 and 1")
    D, F = pairs_components(X_disclosed, slot_venue, slot_hour, epsilon, rng)
    return pairs_mix(D, F, mix)


def pairs_mix(D: np.ndarray, F: np.ndarray, mix: float) -> np.ndarray:
    """Combine precomputed diversity and frequency into the PAIRS-style score."""
    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must be between 0 and 1")
    d_max, f_max = D.max(), F.max()
    score = np.zeros_like(D)
    if d_max > 0:
        score += (1.0 - mix) * D / d_max
    if f_max > 0:
        score += mix * F / f_max
    np.fill_diagonal(score, 0.0)
    return score
