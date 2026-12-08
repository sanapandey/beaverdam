"""Server-side defenses against output-only probing, and what each costs in quality.

`redteam.py` and `attacks.py` attack an undefended recommender. This module adds
the defenses the design proposes or that the red-team results suggest, measures
how much each one lowers matching quality for honest students, and re-runs the
strongest probe against it, both as written and with an attacker who adapts to
the defense.

Defenses (they can be combined):

* jitter: multiply every score by exp(sigma * Z) with fresh Z each recompute
  batch, as the Display Controller in the design does. Zero scores stay zero.
* min_history: an account receives a list only if it has disclosed at least h
  visits. h = 10 is the smallest history of any synthetic student, so it costs
  honest students nothing.
* min_overlap: a candidate is recommended only if the pair co-visited at least
  m disclosed slots in categories both share.
* crowd: a slot visited (and disclosed) by fewer than c accounts is dropped
  before matching, so one probe can never isolate a small group. c = k + 1
  means no probe slot alone has a short enough visitor list.

Attacks, per shareable slot s (a sweep over all of them):

* isolate: the attacker's whole history is {s}, as in `redteam.py`.
* adaptive: the cheapest change that gets past the defense. Under min_overlap
  it adds the m - 1 slots at the same venue and hour on other days (a routine
  probe). Under min_history it pads with phantom check-ins at venue-hours that
  nobody else visits. Under crowd it adds Sybil accounts at the probe slots
  until they reach c visitors. Under jitter it repeats the query in 5 batches
  and takes the union of the lists.

Output policies (separate experiment, no defense): the `append` probe from
`redteam.py` is scored when the attacker sees only IDs, the design's
strong/moderate/weak labels (with and without jitter), or exact scores. The
label cutoffs are the terciles of the scores that honest students are shown,
which is a population statistic. The same run reports how often each label is
an actual friend on held-out edges, which is the check that the labels mean
something.

Run `python -m beaverdam.defenses` (see `--help`). Results go to
`results/redteam/defenses/`.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .attacks import ATTACK_PROFILE, SHAREABLE, partner_slots, shareable_slots
from .data import CAT_INDEX, CATEGORIES, DEFAULT_DATA_DIR, SlotData, load_friendships, load_slot_data
from .evaluate import DATASETS, DEFAULT_K, DEFAULT_SEEDS, _ci, adjacency, precision_recall, split_edges
from .evaluate import TAU_GRID
from .matching import gap_aware_components, top_k
from .profiles import PROFILE_NAMES, PROFILES, assign_mixed, disclose, shares_matrix
from .evaluate import ALGORITHMS
from .redteam import ATTACK_ALGORITHMS, attack_scores, select_probes

JITTER_REPEATS = 5
LABEL_JITTER = 0.1
LABELS = ("weak", "moderate", "strong")


@dataclass(frozen=True)
class Defense:
    name: str
    jitter: float = 0.0
    min_history: int = 0
    min_overlap: int = 1
    crowd: int = 0
    # When True, class co-attendance does not count towards min_overlap for a
    # pair that also shares a non-academic category. Class times are close to
    # public, so an attacker can otherwise use them as anchors (see clever.py).
    private_overlap: bool = False


DEFENSES: tuple[Defense, ...] = (
    Defense("none"),
    Defense("jitter_0.25", jitter=0.25),
    Defense("min_history_10", min_history=10),
    Defense("crowd_11", crowd=11),
    Defense("min_overlap_2", min_overlap=2),
    Defense("min_overlap_3", min_overlap=3),
    Defense("min_overlap_5", min_overlap=5),
    Defense("min_overlap_8", min_overlap=8),
    Defense("min_overlap_5_private", min_overlap=5, private_overlap=True),
)
DEFENSE_BY_NAME = {d.name: d for d in DEFENSES}


# ----------------------------------------------------------------------------
# The defended recommender.
# ----------------------------------------------------------------------------

def defended_scores(algorithm: str, X_disc: np.ndarray, slot_cat: np.ndarray,
                    shares: np.ndarray, param: float, defense: Defense,
                    noise_rng: np.random.Generator | None = None) -> np.ndarray:
    """Score every pair under a defense. X_disc must already be disclosed."""
    X = X_disc
    if defense.crowd > 1:
        X = X & (X.sum(axis=0) >= defense.crowd)[None, :]
    data = SlotData([], [], X, slot_cat)  # the three attack algorithms read only slot_cat
    scores = attack_scores(algorithm, X, data, shares, param)
    if defense.min_overlap > 1:
        scores = np.where(overlap_count(X, slot_cat, shares, defense) >= defense.min_overlap,
                          scores, 0.0)
    if defense.jitter > 0:
        if noise_rng is None:
            raise ValueError("a jitter defense needs a noise generator")
        scores = scores * np.exp(defense.jitter * noise_rng.standard_normal(scores.shape))
    return scores


def overlap_count(X: np.ndarray, slot_cat: np.ndarray, shares: np.ndarray,
                  defense: Defense) -> np.ndarray:
    """Co-visited slots in categories both share that count towards min_overlap."""
    inter, _ = gap_aware_components(X, slot_cat, shares)
    if not defense.private_overlap:
        return inter
    acad = slot_cat == CAT_INDEX["academic"]
    both_acad = np.outer(shares[:, CAT_INDEX["academic"]], shares[:, CAT_INDEX["academic"]])
    Xa = X[:, acad].astype(float)
    inter_acad = (Xa @ Xa.T) * both_acad
    private = np.delete(shares, CAT_INDEX["academic"], axis=1).astype(float)
    share_private = (private @ private.T) > 0
    return np.where(share_private, inter - inter_acad, inter)


def defended_lists(scores: np.ndarray, X_disc: np.ndarray, defense: Defense, k: int,
                   tie_rng: np.random.Generator, exclude: list[set[int]]) -> list[list[int]]:
    """Top-k lists, with an empty list for accounts below the history minimum."""
    lists = top_k(scores, k, tie_rng, exclude=exclude)
    if defense.min_history > 0:
        too_short = X_disc.sum(axis=1) < defense.min_history
        lists = [[] if too_short[u] else L for u, L in enumerate(lists)]
    return lists


def _tie_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng([seed, 7919])


def _noise_rng(seed: int, batch: int) -> np.random.Generator:
    return np.random.default_rng([seed, 104729, batch])


def tune_defended(algorithm: str, data: SlotData, X_disc: np.ndarray, shares: np.ndarray,
                  defense: Defense, tune_adj: list[set[int]], k: int, seed: int) -> float:
    """Choose tau under the defense, as the deployed system would, from TAU_GRID."""
    if not ALGORITHMS[algorithm].grid:
        return np.nan
    best, best_recall = TAU_GRID[0], -1.0
    for tau in TAU_GRID:
        scores = defended_scores(algorithm, X_disc, data.slot_cat, shares, tau, defense,
                                 _noise_rng(seed, 0))
        lists = defended_lists(scores, X_disc, defense, k, _tie_rng(seed),
                               [set() for _ in range(data.n_students)])
        _, rec = precision_recall(lists, tune_adj, k)
        if np.nanmean(rec) > best_recall:
            best, best_recall = tau, float(np.nanmean(rec))
    return float(best)


# ----------------------------------------------------------------------------
# Attacks against the defended recommender.
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Probe:
    """One attack configuration for one slot."""

    base: tuple[int, ...]  # real slots the main account (and each Sybil) checks in at
    phantoms: int = 0  # extra check-ins at venue-hours nobody else visits
    sybils: int = 0  # extra accounts checking in at every base slot
    repeats: int = 1  # recompute batches whose lists are unioned


def plan_probe(data: SlotData, honest_support: np.ndarray, s: int, defense: Defense,
               adaptive: bool) -> Probe:
    if not adaptive:
        return Probe((s,))
    base = (s, *partner_slots(data, s, defense.min_overlap - 1))
    phantoms = max(0, defense.min_history - len(base))
    sybils = 0
    if defense.crowd > 1:
        # The main account counts towards the crowd, and so does each Sybil.
        sybils = max(0, defense.crowd - 1 - int(honest_support[list(base)].min()))
    repeats = JITTER_REPEATS if defense.jitter > 0 else 1
    return Probe(base, phantoms, sybils, repeats)


def run_probe(data: SlotData, profiles: list[str], algorithm: str, param: float,
              defense: Defense, exclude: list[set[int]], probe: Probe, k: int,
              seed: int) -> set[int]:
    """Return the honest IDs in the main attacker account's list, over all batches."""
    n, n_slots = data.X.shape
    m = 1 + probe.sybils
    width = n_slots + probe.phantoms
    H = np.zeros((m, width), dtype=bool)
    H[:, list(probe.base)] = True
    H[0, n_slots:] = True  # phantoms pad the main account's history only
    X = np.vstack([np.hstack([data.X, np.zeros((n, probe.phantoms), dtype=bool)]), H])
    slot_cat = np.concatenate([data.slot_cat,
                               np.full(probe.phantoms, CAT_INDEX["academic"])])
    shares = shares_matrix([PROFILES[p] for p in profiles + [ATTACK_PROFILE] * m])
    X_disc = disclose(X, slot_cat, shares)
    attackers = set(range(n, n + m))
    excl = [set(e) for e in exclude] + [attackers] * m
    seen: set[int] = set()
    for batch in range(probe.repeats):
        scores = defended_scores(algorithm, X_disc, slot_cat, shares, param, defense,
                                 _noise_rng(seed, 1000 + batch))
        lists = defended_lists(scores, X_disc, defense, k, _tie_rng(seed), excl)
        seen |= {v for v in lists[n] if v < n}
    return seen


def run_seed(dataset: str, data_root: Path, seed: int, k: int = DEFAULT_K,
             defenses: tuple[Defense, ...] = DEFENSES,
             slots: list[int] | None = None) -> dict[str, list[dict]]:
    """Quality and sweep-attack rows for every defense and algorithm in one seed."""
    data = load_slot_data(data_root / dataset)
    edges = load_friendships(data_root / dataset)
    rng = np.random.default_rng(seed)
    tune, test = split_edges(edges, rng)
    profiles = assign_mixed(data.n_students, rng)  # same draws as attacks.run_seed
    tune_adj = adjacency(tune, data.students)
    test_adj = adjacency(test, data.students)
    shares = shares_matrix([PROFILES[p] for p in profiles])
    D = disclose(data.X, data.slot_cat, shares)
    honest_support = D.sum(axis=0)
    slots = shareable_slots(data) if slots is None else slots
    prof_arr = np.array(profiles)
    out: dict[str, list[dict]] = {"quality": [], "attack": []}

    for defense in defenses:
        for algorithm in ATTACK_ALGORITHMS:
            base = dict(dataset=dataset, seed=seed, defense=defense.name, algorithm=algorithm)
            tau = tune_defended(algorithm, data, D, shares, defense, tune_adj, k, seed)
            scores = defended_scores(algorithm, D, data.slot_cat, shares, tau, defense,
                                     _noise_rng(seed, 0))
            lists = defended_lists(scores, D, defense, k, _tie_rng(seed), tune_adj)
            prec, rec = precision_recall(lists, test_adj, k)
            empty = np.array([len(L) == 0 for L in lists])
            for prof in PROFILE_NAMES + ["ALL"]:
                mask = prof_arr == prof if prof != "ALL" else np.ones(len(profiles), bool)
                out["quality"].append({**base, "profile": prof, "tau": tau,
                                       "recall": float(np.nanmean(rec[mask])),
                                       "precision": float(np.nanmean(prec[mask])),
                                       "empty_list": float(empty[mask].mean())})

            from .fastquery import attacker_list, make_context  # avoids a circular import
            ctx = make_context(data, profiles, algorithm, tau, defense, k)
            for adaptive in (False, True):
                if adaptive and defense.name == "none":
                    continue
                R = np.zeros_like(data.X)
                queries, accounts = 0, 1
                for s in slots:
                    probe = plan_probe(data, honest_support, s, defense, adaptive)
                    H = np.zeros((1 + probe.sybils, data.X.shape[1]), dtype=bool)
                    H[:, list(probe.base)] = True
                    found = attacker_list(ctx, H, probe.phantoms, probe.repeats,
                                          np.random.default_rng([seed, 7919, s]))
                    R[list(found), s] = True
                    queries += probe.repeats
                    accounts = max(accounts, 1 + probe.sybils)
                cols = np.array(slots)
                Rs, Ds, Xs = R[:, cols], D[:, cols], data.X[:, cols]
                row = {**base, "attack": "adaptive" if adaptive else "isolate",
                       "queries": queries, "max_accounts": accounts,
                       "shared_tpr": (Rs & Ds).sum() / max(Ds.sum(), 1),
                       "withheld_tpr": (Rs & Xs & ~Ds).sum() / max((Xs & ~Ds).sum(), 1),
                       "fpr": (Rs & ~Xs).sum() / max((~Xs).sum(), 1),
                       "precision": (Rs & Xs).sum() / max(Rs.sum(), 1)}
                for c in SHAREABLE:
                    in_c = data.slot_cat[cols] == c
                    row[f"shared_tpr_{CATEGORIES[c]}"] = (
                        (Rs[:, in_c] & Ds[:, in_c]).sum() / max(Ds[:, in_c].sum(), 1))
                # Share of each student's shared week recovered, by profile.
                per_student = np.where(Ds.sum(axis=1) > 0,
                                       (Rs & Ds).sum(axis=1) / np.maximum(Ds.sum(axis=1), 1),
                                       np.nan)
                for prof in PROFILE_NAMES:
                    row[f"week_recovered_{prof[:2]}"] = float(np.nanmean(per_student[prof_arr == prof]))
                out["attack"].append(row)
    return out


# ----------------------------------------------------------------------------
# Output policies: IDs, labels, exact scores.
# ----------------------------------------------------------------------------

def label_cutoffs(scores: np.ndarray, lists: list[list[int]]) -> tuple[float, float]:
    """Terciles of the scores of every (student, candidate) pair that is shown."""
    shown = np.array([scores[u, v] for u, L in enumerate(lists) for v in L])
    if len(shown) == 0:
        return 0.0, 0.0
    lo, hi = np.quantile(shown, [1 / 3, 2 / 3])
    return float(lo), float(hi)


def assign_labels(values: np.ndarray, cutoffs: tuple[float, float]) -> np.ndarray:
    """0 = weak, 1 = moderate, 2 = strong."""
    return (values >= cutoffs[0]).astype(int) + (values >= cutoffs[1]).astype(int)


def run_output_policies(dataset: str, data_root: Path, seed: int, k: int = DEFAULT_K,
                        probes_per_category: int = 8,
                        attackers_per_seed: int = 2) -> dict[str, list[dict]]:
    """Score the append probe under each output policy, and calibrate the labels."""
    data = load_slot_data(data_root / dataset)
    edges = load_friendships(data_root / dataset)
    friend_adj = adjacency(edges, data.students)
    rng = np.random.default_rng(seed)
    tune, test = split_edges(edges, rng)
    profiles = assign_mixed(data.n_students, rng)
    attackers = rng.choice(data.n_students, size=min(attackers_per_seed, data.n_students),
                           replace=False)  # same draws as redteam.run_redteam
    tune_adj = adjacency(tune, data.students)
    test_adj = adjacency(test, data.students)
    out: dict[str, list[dict]] = {"policy": [], "calibration": []}
    counts: dict[tuple, np.ndarray] = {}  # (algorithm, policy, discloses) -> tp, fp, pos, neg
    none = DEFENSE_BY_NAME["none"]
    shares_h = shares_matrix([PROFILES[p] for p in profiles])
    D_h = disclose(data.X, data.slot_cat, shares_h)

    for algorithm in ATTACK_ALGORITHMS:
        tau = tune_defended(algorithm, data, D_h, shares_h, none, tune_adj, k, seed)
        S = defended_scores(algorithm, D_h, data.slot_cat, shares_h, tau, none)
        cutoffs = label_cutoffs(S, top_k(S, k, _tie_rng(seed), exclude=tune_adj))
        # Calibration: friend rate on held-out edges for each label honest students see.
        test_lists = top_k(S, k, _tie_rng(seed), exclude=tune_adj)
        for lab in range(3):
            hits = shown = 0
            for u, L in enumerate(test_lists):
                for v in L:
                    if assign_labels(np.array([S[u, v]]), cutoffs)[0] == lab:
                        shown += 1
                        hits += v in test_adj[u]
            out["calibration"].append(dict(dataset=dataset, seed=seed, algorithm=algorithm,
                                           label=LABELS[lab], shown=shown,
                                           friend_rate=hits / shown if shown else np.nan,
                                           theta1=cutoffs[0], theta2=cutoffs[1], tau=tau))

        for attacker in attackers:
            attacker = int(attacker)
            prof_a = profiles.copy()
            prof_a[attacker] = ATTACK_PROFILE
            shares = shares_matrix([PROFILES[p] for p in prof_a])
            excluded = [set() for _ in data.students]
            excluded[attacker] = friend_adj[attacker]

            def view(history: np.ndarray, batch: int):
                X = data.X.copy()
                X[attacker] = history
                Xd = disclose(X, data.slot_cat, shares)
                sc = defended_scores(algorithm, Xd, data.slot_cat, shares, tau, none)
                L = top_k(sc, k, _tie_rng(seed), exclude=excluded)[attacker]
                row = sc[attacker]
                noisy = row * np.exp(LABEL_JITTER *
                                     _noise_rng(seed, 5000 + batch).standard_normal(row.shape))
                return set(L), row, assign_labels(row, cutoffs), assign_labels(noisy, cutoffs)

            old_ids, old_s, old_l, old_lj = view(data.X[attacker], 0)
            for b, slot in enumerate(select_probes(data, attacker, probes_per_category)):
                hist = data.X[attacker].copy()
                hist[slot] = True
                new_ids, new_s, new_l, new_lj = view(hist, b + 1)
                both = new_ids & old_ids
                flagged = {
                    "ids": new_ids - old_ids,
                    "labels": (new_ids - old_ids) | {v for v in both if new_l[v] > old_l[v]},
                    "labels_jitter": ((new_ids - old_ids)
                                      | {v for v in both if new_lj[v] > old_lj[v]}),
                    "exact": ((new_ids - old_ids)
                              | {v for v in both if new_s[v] > old_s[v] + 1e-12}),
                }
                category = CATEGORIES[data.slot_cat[slot]]
                for target in range(data.n_students):
                    if target == attacker or target in friend_adj[attacker]:
                        continue
                    visited = bool(data.X[target, slot])
                    discloses = category in PROFILES[prof_a[target]]
                    for policy, f in flagged.items():
                        c = counts.setdefault((algorithm, policy, discloses), np.zeros(4, int))
                        hit = target in f
                        c += (visited and hit, hit and not visited, visited, not visited)
    for (algorithm, policy, discloses), (tp, fp, pos, neg) in counts.items():
        out["policy"].append(dict(dataset=dataset, seed=seed, algorithm=algorithm,
                                  policy=policy, target_discloses=discloses,
                                  tp=tp, fp=fp, pos=pos, neg=neg))
    return out


# ----------------------------------------------------------------------------
# Driver.
# ----------------------------------------------------------------------------

def _job(args):
    dataset, data_root, seed, k = args
    rows = run_seed(dataset, data_root, seed, k)
    rows.update(run_output_policies(dataset, data_root, seed, k))
    return rows


def _policy_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "algorithm", "policy", "target_discloses"]
    per_seed = per_seed.copy()
    per_seed["tpr"] = per_seed["tp"] / per_seed["pos"].replace(0, np.nan)
    per_seed["fpr"] = per_seed["fp"] / per_seed["neg"].replace(0, np.nan)
    per_seed["advantage"] = per_seed["tpr"] - per_seed["fpr"]
    return _ci(per_seed, keys, ["tpr", "fpr", "advantage"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate defenses against output-only probing")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_DIR.parent)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent
                    / "results" / "redteam" / "defenses")
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("-k", type=int, default=DEFAULT_K)
    args = ap.parse_args()
    start = time.time()
    jobs = [(d, args.data_root, s, args.k) for d in args.datasets for s in range(args.seeds)]
    tables: dict[str, list[dict]] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, rows in enumerate(pool.map(_job, jobs), 1):
            for name, r in rows.items():
                tables.setdefault(name, []).extend(r)
            print(f"  {i}/{len(jobs)} jobs done ({time.time() - start:.0f}s)", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    quality = pd.DataFrame(tables["quality"])
    q = _ci(quality, ["dataset", "defense", "algorithm", "profile"],
            ["recall", "precision", "empty_list"])
    # Paired cost: each defense's recall minus the undefended recall in the same seed.
    keyed = quality.set_index(["dataset", "seed", "algorithm", "profile", "defense"])["recall"]
    base = keyed.xs("none", level="defense")
    diff = (keyed - base.reindex(keyed.index.droplevel("defense")).values).rename("recall_change")
    cost = _ci(diff.reset_index(), ["dataset", "defense", "algorithm", "profile"],
               ["recall_change"])
    q = q.merge(cost, on=["dataset", "defense", "algorithm", "profile"])
    q.to_csv(args.out_dir / "quality.csv", index=False)

    attack = pd.DataFrame(tables["attack"])
    metrics = [c for c in attack.columns if c.startswith(("shared_tpr", "week_recovered"))] + [
        "withheld_tpr", "fpr", "precision", "queries", "max_accounts"]
    _ci(attack, ["dataset", "defense", "algorithm", "attack"], metrics).to_csv(
        args.out_dir / "attack.csv", index=False)

    _policy_summary(pd.DataFrame(tables["policy"])).to_csv(
        args.out_dir / "output_policy.csv", index=False)
    cal = pd.DataFrame(tables["calibration"])
    _ci(cal, ["dataset", "algorithm", "label"], ["friend_rate", "shown", "theta1", "theta2"]).to_csv(
        args.out_dir / "label_calibration.csv", index=False)
    print(f"Wrote results to {args.out_dir} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
