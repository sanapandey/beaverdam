"""Fast attacker queries: score only the attacker's own row.

An output-only attacker sees only their own account's top-k list, and editing
that account changes only its row of the score matrix (and, for adjusted
gap-aware matching, the population baselines mu(M) by a tiny amount). The full
computation in `defenses.run_probe` rebuilds the whole n x n matrix for every
probe, which takes most of a second at 2,000 students. This module
precomputes the honest population once per (seed, algorithm, defense) and then
scores attacker accounts against it directly.

Every attacker account uses the most permissive allowed profile, as in
`attacks.py`. The scores match the full computation exactly
(tests/test_fastquery.py), with one documented exception: under a crowd
threshold, adjusted gap-aware matching computes mu(M) for honest pairs from the
honest population's own crowd filter, so it ignores the few slots that only
the attacker's check-ins push over the threshold. Tie-breaking and jitter use
their own random draws, so lists agree with the full computation only up to
ties and noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .attacks import ATTACK_PROFILE
from .data import CAT_INDEX, SlotData
from .defenses import Defense
from .profiles import PROFILES, disclose, shares_matrix

ATTACK_SHARES = np.zeros(5, dtype=bool)
for _c in PROFILES[ATTACK_PROFILE]:
    ATTACK_SHARES[CAT_INDEX[_c]] = True
ACADEMIC = CAT_INDEX["academic"]


@dataclass
class Context:
    """The honest population as the server holds it, for one algorithm and defense."""

    data: SlotData
    shares: np.ndarray  # (n, C) honest shares
    Xd: np.ndarray  # (n, S) honest disclosed visits
    support: np.ndarray  # (S,) honest disclosed support
    algorithm: str
    tau: float
    defense: Defense
    k: int
    base_ok: np.ndarray  # (S,) slots that pass the crowd filter on honest support alone
    size_c: np.ndarray  # (n, C) honest visits per category over base_ok slots
    mu_sum: dict  # frozenset(M) -> sum of honest J_M over pairs both sharing M
    mu_cnt: dict  # frozenset(M) -> number of such honest pairs

    @property
    def n(self) -> int:
        return self.Xd.shape[0]


def make_context(data: SlotData, profiles: list[str], algorithm: str, tau: float,
                 defense: Defense, k: int) -> Context:
    shares = shares_matrix([PROFILES[p] for p in profiles])
    Xd = disclose(data.X, data.slot_cat, shares)
    support = Xd.sum(axis=0)
    base_ok = support >= defense.crowd if defense.crowd > 1 else np.ones(len(support), bool)
    n_cats = shares.shape[1]
    size_c = np.stack([(Xd[:, (data.slot_cat == c) & base_ok]).sum(axis=1) for c in range(n_cats)],
                      axis=1).astype(float)
    mu_sum, mu_cnt = {}, {}
    if algorithm == "gap_aware_normalized":
        masks = {frozenset(np.flatnonzero(shares[u] & ATTACK_SHARES).tolist()) for u in range(len(profiles))}
        masks |= {frozenset(np.flatnonzero(ATTACK_SHARES).tolist())}
        Xf = (Xd & base_ok[None, :]).astype(np.float32)
        inter_c, union_c = {}, {}
        for c in range(n_cats):
            cols = data.slot_cat == c
            Xc = Xf[:, cols]
            i_c = Xc @ Xc.T
            s = Xc.sum(axis=1)
            inter_c[c] = i_c
            union_c[c] = s[:, None] + s[None, :] - i_c
        upper = np.triu(np.ones((len(profiles),) * 2, dtype=bool), k=1)
        for M in masks:
            if not M:
                continue
            cats = sorted(M)
            both = shares[:, cats].all(axis=1)
            pair = np.outer(both, both) & upper
            inter = sum(inter_c[c] for c in cats)
            union = sum(union_c[c] for c in cats)
            J = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            mu_sum[M] = float(J[pair].sum())
            mu_cnt[M] = int(pair.sum())
    return Context(data, shares, Xd, support, algorithm, tau, defense, k, base_ok, size_c,
                   mu_sum, mu_cnt)


def attacker_rows(ctx: Context, H: np.ndarray, phantoms: int = 0,
                  noise_rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Score attacker accounts H (m x S, real slots only) against every honest student.

    Account 0 also carries `phantoms` check-ins at venue-hours nobody else
    visits. Returns (scores, eligible): scores is (m, n), and eligible[i] says
    whether account i passes the minimum-history rule.
    """
    data, d = ctx.data, ctx.defense
    H = np.atleast_2d(H) & ATTACK_SHARES[data.slot_cat][None, :]
    m = H.shape[0]
    a_support = H.sum(axis=0)
    ok = ctx.base_ok.copy()
    if d.crowd > 1:
        ok = (ctx.support + a_support) >= d.crowd
    flipped = ok & ~ctx.base_ok  # slots only the attacker pushes over the threshold
    n_cats = ctx.shares.shape[1]
    ph = np.zeros(m)
    ph[0] = phantoms if d.crowd <= 1 else 0  # a phantom slot has one visitor
    hist = H.sum(axis=1) + np.where(np.arange(m) == 0, phantoms, 0)
    eligible = hist >= d.min_history

    inter = np.zeros((n_cats, m, ctx.n))
    union = np.zeros((n_cats, m, ctx.n))
    for c in range(n_cats):
        if not ATTACK_SHARES[c]:
            continue
        in_c = (data.slot_cat == c) & ok
        # Attacker histories are short, so sum the honest columns they touch.
        i_c = np.stack([ctx.Xd[:, np.flatnonzero(H[i] & in_c)].sum(axis=1) for i in range(m)]
                       ).astype(float)
        size_v = ctx.size_c[:, c] + ctx.Xd[:, np.flatnonzero(in_c & flipped)].sum(axis=1)
        size_a = H[:, in_c].sum(axis=1) + (ph if c == ACADEMIC else 0)
        both = ctx.shares[:, c][None, :]
        inter[c] = i_c * both
        union[c] = (size_a[:, None] + size_v[None, :] - i_c) * both
    I, U = inter.sum(axis=0), union.sum(axis=0)

    if ctx.algorithm == "overlap_reference":
        # Plain Jaccard over full disclosed rows (every slot both disclosed is in a shared category).
        size_v = ctx.size_c.sum(axis=1) + ctx.Xd[:, np.flatnonzero(flipped)].sum(axis=1)
        size_a = H[:, ok].sum(axis=1) + ph
        den = size_a[:, None] + size_v[None, :] - I
        scores = np.divide(I, den, out=np.zeros_like(I), where=den > 0)
    else:
        J = np.divide(I, U, out=np.zeros_like(I), where=U > 0)
        cap = np.minimum(U, ctx.tau) / ctx.tau
        if ctx.algorithm == "gap_aware":
            scores = J * cap
        elif ctx.algorithm == "gap_aware_normalized":
            scores = J * cap / _mu_per_pair(ctx, H, ok, ph, inter, union)
        else:
            raise ValueError(f"fast queries do not support {ctx.algorithm!r}")
    if d.min_overlap > 1:
        count = I
        if d.private_overlap:
            private = np.delete(ctx.shares & ATTACK_SHARES[None, :], ACADEMIC, axis=1).any(axis=1)
            count = np.where(private[None, :], I - inter[ACADEMIC], I)
        scores = np.where(count >= d.min_overlap, scores, 0.0)
    if d.jitter > 0:
        scores = scores * np.exp(d.jitter * noise_rng.standard_normal(scores.shape))
    return scores, eligible


def _mu_per_pair(ctx: Context, H, ok, ph, inter, union) -> np.ndarray:
    """mu(M) for each (attacker account, honest student) pair, including attacker pairs."""
    m, n = inter.shape[1], inter.shape[2]
    pair_mask = ctx.shares & ATTACK_SHARES[None, :]
    keys = [frozenset(np.flatnonzero(r).tolist()) for r in pair_mask]
    out = np.ones((m, n))
    cache = {}
    for M in set(keys):
        if not M:
            continue
        cats = sorted(M)
        both = ctx.shares[:, cats].all(axis=1)
        I = inter[cats].sum(axis=0)
        U = union[cats].sum(axis=0)
        J = np.divide(I, U, out=np.zeros_like(I), where=U > 0)
        total = ctx.mu_sum[M] + J[:, both].sum()
        count = ctx.mu_cnt[M] + m * int(both.sum())
        # Pairs of attacker accounts also count; they share every category in M.
        for i in range(m):
            for j in range(i + 1, m):
                ii = jj = uu = 0.0
                for c in cats:
                    cols = (ctx.data.slot_cat == c) & ok
                    a, b = H[i, cols], H[j, cols]
                    x = float((a & b).sum())
                    sa = a.sum() + (ph[i] if c == ACADEMIC else 0)
                    sb = b.sum() + (ph[j] if c == ACADEMIC else 0)
                    ii += x
                    uu += sa + sb - x
                total += ii / uu if uu > 0 else 0.0
                count += 1
        cache[M] = total / count if count else 0.0
    for v, M in enumerate(keys):
        if M and cache.get(M, 0) > 0:
            out[:, v] = cache[M]
        else:
            out[:, v] = np.inf  # a pair with no shared category or mu = 0 scores 0
    return out


def attacker_list(ctx: Context, H: np.ndarray, phantoms: int = 0, repeats: int = 1,
                  rng: np.random.Generator | None = None) -> set[int]:
    """Honest IDs in account 0's top-k, unioned over `repeats` recompute batches."""
    rng = rng or np.random.default_rng(0)
    seen: set[int] = set()
    for _ in range(repeats):
        scores, eligible = attacker_rows(ctx, H, phantoms, rng)
        if not eligible[0]:
            continue
        s = scores[0]
        order = np.lexsort((rng.random(len(s)), -s))[: ctx.k]
        seen |= {int(v) for v in order if s[v] > 0}
    return seen
