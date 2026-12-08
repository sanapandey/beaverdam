"""Extended output-only attacks: sweeps, Sybil accounts, inference, and poisoning.

`redteam.py` asks whether one probe reveals one target's visit. This module
starts from a stronger observation: an attacker account whose whole history is
one slot s receives a top-k list containing visitors of s, so one query reveals
up to k visitors of s at once. Repeating that query over every shareable slot
(a *sweep*) gives the attacker a recovered matrix R of who visited what, for
the whole population. The remaining attacks use R as their only knowledge.

Attacker model. The attacker can register any number of fresh accounts
(Sybils), choose their check-ins, mark them as friends of one another so they
are never recommended to each other, and read each account's top-k IDs. All
attacker accounts use the most permissive allowed profile (P1). They never see
scores, other users' check-ins, or profiles. Synthetic ground truth is used only
to score the attacks.

Attacks:

1. sweep: isolate queries over every shareable slot, as one account.
2. sybil: on crowded slots (the single list is full), m accounts probe the slot
   either as identical clones (exploiting per-account tie-breaking) or each
   paired with a different hour at the same venue (splitting the crowd).
3. tracking: how much of each student's shared week R recovers.
4. profile: infer each student's sharing profile from the categories in which
   they ever appear.
5. hidden: guess withheld dining/gym visits from similar users who share them.
6. ties: infer friendships, from co-occurrence in R and by cloning a target's
   recovered schedule into an account and reading its recommendations.
7. poisoning: insert an account into a target's top-k by copying their
   recovered schedule, and a "hub" account that copies popular slots.

No defenses are modeled.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .data import CAT_INDEX, CATEGORIES, DEFAULT_DATA_DIR, SlotData, load_friendships, load_slot_data
from .evaluate import DEFAULT_K, _ci, adjacency, precision_recall, split_edges
from .matching import top_k
from .profiles import PROFILE_NAMES, PROFILES, assign_mixed, disclose, shares_matrix
from .redteam import ATTACK_ALGORITHMS, attack_param, attack_scores

ATTACK_PROFILE = PROFILE_NAMES[0]
SHAREABLE = sorted(CAT_INDEX[c] for c in PROFILES[ATTACK_PROFILE])
SYBIL_COUNTS = (1, 2, 4, 8)
STRATEGIES = ("clone", "split")
HUB_SIZES = (10, 25, 50)
NEIGHBORS = 10
GUESSES = 5
HIDDEN_CATEGORIES = ("dining", "gym")


@dataclass(frozen=True)
class World:
    """Everything the *system* holds for one seed and algorithm."""

    data: SlotData
    profiles: list[str]
    algorithm: str
    tau: float
    k: int
    seed: int
    exclude: list[set[int]]  # each honest user's already-known friends

    @property
    def n(self) -> int:
        return self.data.n_students


def history(n_slots: int, slots) -> np.ndarray:
    h = np.zeros(n_slots, dtype=bool)
    h[list(slots)] = True
    return h


def query(world: World, histories: np.ndarray | None = None) -> list[list[int]]:
    """Add attacker accounts with the given histories and return every top-k list.

    Rows 0..n-1 are honest users and rows n.. are the attacker accounts, which
    are mutual friends and so never appear in each other's lists. Honest lists
    may contain attacker accounts.
    """
    n_slots = world.data.X.shape[1]
    H = np.zeros((0, n_slots), dtype=bool) if histories is None else np.atleast_2d(histories)
    m = H.shape[0]
    X = np.vstack([world.data.X, H.astype(bool)])
    shares = shares_matrix([PROFILES[p] for p in world.profiles + [ATTACK_PROFILE] * m])
    scores = attack_scores(world.algorithm, disclose(X, world.data.slot_cat, shares),
                           world.data, shares, world.tau)
    sybils = set(range(world.n, world.n + m))
    exclude = [set(e) for e in world.exclude] + [sybils] * m
    return top_k(scores, world.k, np.random.default_rng([world.seed, 7919]), exclude=exclude)


def shareable_slots(data: SlotData) -> list[int]:
    return [s for s in range(len(data.slots)) if data.slot_cat[s] in SHAREABLE]


def sweep(world: World, slots: list[int]) -> dict[int, list[int]]:
    """One-account isolate query per slot; returns the visible list for each."""
    n_slots = world.data.X.shape[1]
    return {s: query(world, history(n_slots, [s]))[world.n] for s in slots}


def partner_slots(data: SlotData, s: int, count: int) -> list[int]:
    """Other slots at the same venue and category, nearest hour-of-day first."""
    venue, how, cat = data.slots[s]
    def key(t: int):
        other = data.slots[t][1]
        day_gap = min((other - how) % 24, (how - other) % 24)
        return (day_gap, abs(other - how), t)
    same = [t for t, (v, _, c) in enumerate(data.slots) if v == venue and c == cat and t != s]
    return sorted(same, key=key)[:count]


def sybil_lists(world: World, s: int, strategy: str, accounts: int) -> set[int]:
    """Union of the lists seen by `accounts` coordinated attacker accounts.

    clone: every account checks in only at s. Ties are broken per account, so
    different accounts may see different visitors when many tie.
    split: account 0 checks in only at s, account i also at the i-th partner
    slot, so visitors of both slots rank first. A partner-only visitor can also
    appear, which shows up as a false positive.
    """
    n_slots = world.data.X.shape[1]
    if strategy == "clone":
        H = np.tile(history(n_slots, [s]), (accounts, 1))
    elif strategy == "split":
        H = [history(n_slots, [s])]
        H += [history(n_slots, [s, t]) for t in partner_slots(world.data, s, accounts - 1)]
        H = np.array(H)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    lists = query(world, H)
    return set().union(*(lists[world.n + i] for i in range(H.shape[0])))


def infer_profiles(K: np.ndarray, slot_cat: np.ndarray) -> list[str]:
    """Pick the most restrictive profile consistent with every category seen.

    The profiles are nested, so a student who never appears in a category is
    guessed to withhold it. That guess is wrong only when a student shares the
    category but no visit was recovered.
    """
    out = []
    for row in K:
        seen = {CATEGORIES[c] for c in SHAREABLE if row[slot_cat == c].any()}
        fits = [p for p in PROFILE_NAMES if seen <= PROFILES[p]]
        out.append(min(fits, key=lambda p: len(PROFILES[p])) if fits else ATTACK_PROFILE)
    return out


def hidden_visit_scores(K: np.ndarray, slot_cat: np.ndarray, target: int,
                        category: int, neighbors: int = NEIGHBORS) -> tuple[np.ndarray, np.ndarray]:
    """Score each slot of `category` for `target` from recovered data only.

    The kNN score weights each similar student's visits by the cosine similarity
    of the two students' recovered rows in the categories the target visibly
    shares. The prior is popularity among students who visibly share the
    category. Both use only K, never the target's withheld visits.
    """
    cols = slot_cat == category
    trainers = K[:, cols].any(axis=1)
    trainers[target] = False
    prior = K[trainers][:, cols].sum(axis=0).astype(float)
    feat_cats = [c for c in SHAREABLE if c != category and K[target, slot_cat == c].any()]
    fcols = np.isin(slot_cat, feat_cats)
    F = K[trainers][:, fcols].astype(float)
    f = K[target, fcols].astype(float)
    denom = np.linalg.norm(F, axis=1) * np.linalg.norm(f)
    sim = np.divide(F @ f, denom, out=np.zeros(len(F)), where=denom > 0)
    top = np.argsort(-sim, kind="stable")[:neighbors]
    knn = sim[top] @ K[trainers][top][:, cols].astype(float)
    return knn, prior


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return np.nan
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _precision_at(scores: np.ndarray, labels: np.ndarray, tiebreak: np.ndarray, g: int) -> float:
    order = np.lexsort((-tiebreak, -scores))[:g]
    return float(labels[order].mean()) if len(order) else np.nan


def _jaccard(K: np.ndarray) -> np.ndarray:
    Kf = K.astype(float)
    inter = Kf @ Kf.T
    size = Kf.sum(axis=1)
    union = size[:, None] + size[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def run_seed(data: SlotData, edges, seed: int, k: int = DEFAULT_K,
             sybil_counts=SYBIL_COUNTS, hub_sizes=HUB_SIZES) -> dict[str, list[dict]]:
    """Run every attack for one seed and return per-seed rows keyed by table."""
    rng = np.random.default_rng(seed)
    tune, test = split_edges(edges, rng)
    profiles = assign_mixed(data.n_students, rng)  # same draws as redteam.run_redteam
    friend_adj = adjacency(edges, data.students)
    tune_adj = adjacency(tune, data.students)
    test_adj = adjacency(test, data.students)
    shares = shares_matrix([PROFILES[p] for p in profiles])
    D = disclose(data.X, data.slot_cat, shares)  # ground truth: shared visits
    n, n_slots = data.X.shape
    slots = shareable_slots(data)
    support = D.sum(axis=0)
    out: dict[str, list[dict]] = {t: [] for t in
                                  ("sweep", "sybil", "tracking", "profile", "hidden",
                                   "ties", "clone", "poisoning", "hub")}
    knowledge_by_alg = {}

    for algorithm in ATTACK_ALGORITHMS:
        tau = attack_param(algorithm, data, D, shares, tune_adj, k, seed)
        world = World(data, profiles, algorithm, tau, k, seed, tune_adj)
        base = dict(seed=seed, algorithm=algorithm)

        # 1. Sweep.
        lists = sweep(world, slots)
        R = np.zeros_like(data.X)
        for s, L in lists.items():
            R[L, s] = True
        for cat in SHAREABLE + [None]:
            for crowded in (False, True, None):
                cols = [s for s in slots if (cat is None or data.slot_cat[s] == cat)
                        and (crowded is None or (support[s] > k) == crowded)]
                if not cols:
                    continue
                Rc, Dc, Xc = R[:, cols], D[:, cols], data.X[:, cols]
                out["sweep"].append({
                    **base, "category": "all" if cat is None else CATEGORIES[cat],
                    "crowded": "all" if crowded is None else crowded, "slots": len(cols),
                    "shared_tpr": (Rc & Dc).sum() / max(Dc.sum(), 1),
                    "withheld_tpr": (Rc & Xc & ~Dc).sum() / max((Xc & ~Dc).sum(), 1),
                    "fpr": (Rc & ~Xc).sum() / max((~Xc).sum(), 1),
                    "shared_visits": int(Dc.sum()),
                })

        # 2. Sybil accounts on slots whose single-account list is full.
        full = [s for s in slots if len(lists[s]) >= k]
        K = R.copy()
        best = max(sybil_counts)
        for strategy in STRATEGIES:
            for m in sybil_counts:
                found = {s: sybil_lists(world, s, strategy, m) if m > 1 else set(lists[s])
                         for s in full}
                tp = sum(int(D[list(v), s].sum()) for s, v in found.items())
                fp = sum(int((~data.X[list(v), s]).sum()) for s, v in found.items())
                pos = int(D[:, full].sum())
                neg = int((~data.X[:, full]).sum())
                out["sybil"].append({**base, "strategy": strategy, "accounts": m,
                                     "slots": len(full), "shared_tpr": tp / max(pos, 1),
                                     "fpr": fp / max(neg, 1),
                                     "precision": tp / max(tp + fp, 1)})
                if m == best:
                    for s, v in found.items():
                        K[list(v), s] = True

        # 3. Tracking a student's week.
        accounts_used = {"single": 1, "sybil": 1 + 2 * (best - 1)}
        queries_used = {"single": len(slots), "sybil": len(slots) + 2 * len(full)}
        for name, Kn in (("single", R), ("sybil", K)):
            has = D.sum(axis=1) > 0
            rec = np.where(has, (Kn & D).sum(axis=1) / np.maximum(D.sum(axis=1), 1), np.nan)
            prec = np.where(Kn.sum(axis=1) > 0,
                            (Kn & data.X).sum(axis=1) / np.maximum(Kn.sum(axis=1), 1), np.nan)
            for prof in PROFILE_NAMES + ["ALL"]:
                mask = np.array([prof in ("ALL", p) for p in profiles]) & has
                out["tracking"].append({
                    **base, "knowledge": name, "profile": prof,
                    "accounts": accounts_used[name], "queries": queries_used[name],
                    "schedule_recall": float(np.nanmean(rec[mask])),
                    "schedule_precision": float(np.nanmean(prec[mask])),
                    "users_80pct": float(np.mean(rec[mask] >= 0.8)),
                })

        knowledge_by_alg[algorithm] = K
        # 4. Profile inference.
        guessed = infer_profiles(K, data.slot_cat)
        right = np.array([g == p for g, p in zip(guessed, profiles)])
        for prof in PROFILE_NAMES + ["ALL"]:
            mask = np.array([prof in ("ALL", p) for p in profiles])
            out["profile"].append({**base, "profile": prof, "accuracy": right[mask].mean()})
        for cat in HIDDEN_CATEGORIES:
            hides = np.array([cat not in PROFILES[p] for p in profiles])
            said = np.array([cat not in PROFILES[g] for g in guessed])
            out["profile"].append({**base, "profile": f"hides_{cat}",
                                   "accuracy": (said == hides).mean(),
                                   "detect_tpr": said[hides].mean(),
                                   "detect_fpr": said[~hides].mean()})
        for p_true, p_guess in zip(profiles, guessed):
            out["profile"].append({**base, "profile": "confusion", "true": p_true,
                                   "guessed": p_guess})

        # 6b/7. Clone a target's recovered schedule into one account.
        baseline_lists = query(world)
        open_world = World(data, profiles, algorithm, tau, k, seed, [set() for _ in range(n)])
        natural = query(open_world)
        _, recall_before = precision_recall(baseline_lists[:n], test_adj, k)
        for t in range(n):
            if not K[t].any():
                continue
            lists_t = query(world, K[t][None, :])
            clone_view = [v for v in lists_t[n] if v != t]
            hits = len(set(clone_view) & friend_adj[t])
            out["clone"].append({
                **base, "profile": profiles[t],
                "friend_precision": hits / len(clone_view) if clone_view else np.nan,
                "friend_recall": hits / len(friend_adj[t]) if friend_adj[t] else np.nan,
                "list_fidelity": (len(set(clone_view) & set(natural[t])) / len(natural[t])
                                  if natural[t] else np.nan),
                "random_precision": len(friend_adj[t]) / (n - 1),
            })
            after = lists_t[t]
            _, rec_after = precision_recall([after], [test_adj[t]], k)
            inserted = n in after
            out["poisoning"].append({
                **base, "profile": profiles[t], "inserted": float(inserted),
                "rank": after.index(n) + 1 if inserted else np.nan,
                "recall_before": recall_before[t], "recall_after": rec_after[0],
            })

        popularity = K.sum(axis=0) * np.isin(data.slot_cat, SHAREABLE)
        for size in hub_sizes:
            hub = history(n_slots, np.argsort(-popularity, kind="stable")[:size])
            lists_h = query(world, hub[None, :])
            _, rec_after = precision_recall(lists_h[:n], test_adj, k)
            reached = np.array([n in L for L in lists_h[:n]])
            for prof in PROFILE_NAMES + ["ALL"]:
                mask = np.array([prof in ("ALL", p) for p in profiles])
                out["hub"].append({**base, "hub_slots": size, "profile": prof,
                                   "reach": reached[mask].mean(),
                                   "recall_before": np.nanmean(recall_before[mask]),
                                   "recall_after": np.nanmean(rec_after[mask])})

    # 5 and 6a do not query the system again, so they also run on the oracle
    # matrix D: what an attacker who recovered every shared visit could do.
    friends = np.zeros((n, n), dtype=bool)
    for u, vs in enumerate(friend_adj):
        friends[u, list(vs)] = True
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    for algorithm, K in list(knowledge_by_alg.items()) + [("oracle", D)]:
        base = dict(seed=seed, algorithm=algorithm)
        for cat_name in HIDDEN_CATEGORIES:
            cat = CAT_INDEX[cat_name]
            cols = data.slot_cat == cat
            scores = {"knn": [], "prior": []}
            labels, prec = [], {"knn": [], "prior": []}
            for u in range(n):
                if cat_name in PROFILES[profiles[u]]:
                    continue
                knn, prior = hidden_visit_scores(K, data.slot_cat, u, cat)
                # Equal blend of the personal and popularity signals; on these
                # datasets this was at least as good as either alone.
                knn = knn / (knn.max() or 1) + prior / (prior.max() or 1)
                y = data.X[u, cols]
                labels.append(y)
                scores["knn"].append(knn + 1e-9 * prior)
                scores["prior"].append(prior)
                if y.any():
                    prec["knn"].append(_precision_at(knn, y, prior, GUESSES))
                    prec["prior"].append(_precision_at(prior, y, prior, GUESSES))
            y_all = np.concatenate(labels)
            for method in ("knn", "prior"):
                out["hidden"].append({
                    **base, "category": cat_name, "method": method,
                    "auc": _auc(np.concatenate(scores[method]), y_all),
                    f"precision_at_{GUESSES}": float(np.mean(prec[method])),
                    "base_rate": float(y_all.mean()),
                })
        J = _jaccard(K)[upper]
        truth = friends[upper]
        top = np.argsort(-J, kind="stable")[:truth.sum()]
        out["ties"].append({**base, "auc": _auc(J, truth),
                            "precision_at_edges": truth[top].mean(),
                            "random_precision": truth.mean()})
    return out


def summarize(per_seed: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    stats = _ci(per_seed, keys, metrics)
    n_seeds = per_seed.groupby(keys)["seed"].nunique().rename("n_seeds").reset_index()
    return stats.merge(n_seeds, on=keys)


TABLES = {
    "sweep": (["algorithm", "category", "crowded"], ["shared_tpr", "withheld_tpr", "fpr"]),
    "sybil": (["algorithm", "strategy", "accounts"], ["shared_tpr", "fpr", "precision"]),
    "tracking": (["algorithm", "knowledge", "profile"],
                 ["schedule_recall", "schedule_precision", "users_80pct"]),
    "profile": (["algorithm", "profile"], ["accuracy", "detect_tpr", "detect_fpr"]),
    "hidden": (["algorithm", "category", "method"], ["auc", f"precision_at_{GUESSES}", "base_rate"]),
    "ties": (["algorithm"], ["auc", "precision_at_edges", "random_precision"]),
    "clone": (["algorithm", "profile"],
              ["friend_precision", "friend_recall", "list_fidelity", "random_precision"]),
    "poisoning": (["algorithm", "profile"],
                  ["inserted", "rank", "recall_before", "recall_after"]),
    "hub": (["algorithm", "hub_slots", "profile"], ["reach", "recall_before", "recall_after"]),
}


def run_attacks(data_dir: Path = DEFAULT_DATA_DIR, seeds: int = 5, k: int = DEFAULT_K,
                **kwargs) -> dict[str, pd.DataFrame]:
    """Return the per-seed table for every attack."""
    if min(seeds, k) < 1:
        raise ValueError("seeds and k must be positive")
    data = load_slot_data(data_dir)
    edges = load_friendships(data_dir)
    rows: dict[str, list[dict]] = {t: [] for t in TABLES}
    for seed in range(seeds):
        for table, r in run_seed(data, edges, seed, k, **kwargs).items():
            rows[table].extend(r)
    per_seed = {t: pd.DataFrame(r) for t, r in rows.items()}
    # Per-target rows are averaged within a seed, across all profiles and per profile.
    for table in ("clone", "poisoning"):
        df = per_seed[table]
        keys = ["seed", "algorithm"]
        metrics = TABLES[table][1]
        per_seed[table] = pd.concat([
            df.groupby(keys + ["profile"], as_index=False)[metrics].mean(),
            df.groupby(keys, as_index=False)[metrics].mean().assign(profile="ALL"),
        ], ignore_index=True)
    return per_seed


def confusion(per_seed_profile: pd.DataFrame) -> pd.DataFrame:
    rows = per_seed_profile[per_seed_profile["profile"] == "confusion"]
    return (rows.groupby(["algorithm", "true", "guessed"]).size()
            .rename("count").reset_index())


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the extended output-only attacks")
    ap.add_argument("--datasets", nargs="+", default=["v2_strong"])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_DIR.parent)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent
                    / "results" / "redteam" / "extended")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("-k", type=int, default=DEFAULT_K)
    args = ap.parse_args()
    combined: dict[str, list[pd.DataFrame]] = {t: [] for t in TABLES}
    for dataset in args.datasets:
        start = time.time()
        print(f"Attacking {dataset} with {args.seeds} seeds...", flush=True)
        per_seed = run_attacks(args.data_root / dataset, args.seeds, args.k)
        out = args.out_dir / dataset
        out.mkdir(parents=True, exist_ok=True)
        for table, (keys, metrics) in TABLES.items():
            df = per_seed[table]
            if table == "profile":
                confusion(df).to_csv(out / "profile_confusion.csv", index=False)
                df = df[df["profile"] != "confusion"]
            metrics = [m for m in metrics if m in df and df[m].notna().any()]
            summary = summarize(df, keys, metrics)
            summary.to_csv(out / f"{table}.csv", index=False)
            combined[table].append(summary.assign(dataset=dataset))
        print(f"  done in {time.time() - start:.0f}s", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for table, frames in combined.items():
        pd.concat(frames, ignore_index=True).to_csv(args.out_dir / f"{table}.csv", index=False)


if __name__ == "__main__":
    main()
