"""Targeted attacks that get past the minimum-overlap defense.

`defenses.py` shows that requiring m co-visited slots before recommending a
pair blocks the one-slot probe and that a routine probe (the same venue and
hour on m days) recovers little at m = 5. Those sweeps assume the attacker
knows nothing about anyone. This module models a better-informed attacker who
targets one student and already knows some of the target's visits, which is
realistic for class meetings: a classmate, or anyone who can see a course
schedule, knows when the target is in lecture or recitation.

* anchored: the attacker's history is m - 1 of the target's academic slots (the
  anchors, chosen as the least crowded ones) plus one probe slot s. The target
  already shares m - 1 slots with the attacker, so they pass the threshold
  exactly when they also visited s. The attacker flags s as a visit when the
  target appears in their list.
* halving: the same anchors plus a group of candidate slots. The target appears
  when they visited at least one slot in the group, so the attacker splits each
  group that lights up in half until single slots remain (group testing). This
  finds a target's visits in a category with far fewer queries than probing
  every slot, which matters when recommendations are recomputed once a day.

With no defense (m = 1) there are no anchors, and both attacks probe the slots
alone. All attacker accounts use the most permissive profile and see only
their own top-k IDs, as in the other modules. Withheld visits never reach the
server, so they are reported only as a check that they stay at zero.

Run `python -m beaverdam.clever` (see `--help`); results go to
`results/redteam/clever/`.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .attacks import SHAREABLE
from .data import CAT_INDEX, CATEGORIES, DEFAULT_DATA_DIR, load_friendships, load_slot_data
from .defenses import DEFENSE_BY_NAME, tune_defended
from .evaluate import DEFAULT_K, _ci, adjacency, split_edges
from .fastquery import attacker_list, make_context
from .profiles import PROFILE_NAMES, PROFILES, assign_mixed, disclose, shares_matrix
from .redteam import ATTACK_ALGORITHMS

ACADEMIC = CAT_INDEX["academic"]
CLEVER_DEFENSES = ("none", "min_overlap_3", "min_overlap_5", "min_overlap_8",
                   "min_overlap_5_private")
CHUNK = 16
PROBES = 10  # positive and negative single-slot probes per target and category


def pick_anchors(D: np.ndarray, slot_cat: np.ndarray, support: np.ndarray, target: int,
                 count: int) -> list[int] | None:
    """The target's `count` least crowded disclosed academic slots, or None if too few."""
    if count == 0:
        return []
    mine = np.flatnonzero(D[target] & (slot_cat == ACADEMIC))
    if len(mine) < count:
        return None
    return [int(s) for s in mine[np.argsort(support[mine], kind="stable")][:count]]


def lights_up(ctx, anchors: list[int], group: list[int], target: int, n_slots: int,
              rng: np.random.Generator) -> bool:
    H = np.zeros((1, n_slots), dtype=bool)
    H[0, anchors + group] = True
    return target in attacker_list(ctx, H, rng=rng)


def halving(ctx, anchors, candidates, target, n_slots, rng, chunk=CHUNK):
    """Group testing: return the slots inferred as visits and the number of queries."""
    found, queries = set(), 0
    stack = [candidates[i:i + chunk] for i in range(0, len(candidates), chunk)]
    while stack:
        group = stack.pop()
        queries += 1
        if lights_up(ctx, anchors, group, target, n_slots, rng):
            if len(group) == 1:
                found.add(group[0])
            else:
                half = len(group) // 2
                stack += [group[:half], group[half:]]
    return found, queries


def choose_targets(profiles: list[str], per_profile: int, rng: np.random.Generator) -> list[int]:
    out = []
    arr = np.array(profiles)
    for p in PROFILE_NAMES:
        members = np.flatnonzero(arr == p)
        out += [int(u) for u in rng.choice(members, size=min(per_profile, len(members)),
                                           replace=False)]
    return out


def run_seed(dataset: str, data_root: Path, seed: int, k: int = DEFAULT_K,
             per_profile: int = 10) -> dict[str, list[dict]]:
    data = load_slot_data(data_root / dataset)
    edges = load_friendships(data_root / dataset)
    rng = np.random.default_rng(seed)
    tune, _ = split_edges(edges, rng)
    profiles = assign_mixed(data.n_students, rng)  # same draws as the other red-team modules
    tune_adj = adjacency(tune, data.students)
    shares = shares_matrix([PROFILES[p] for p in profiles])
    D = disclose(data.X, data.slot_cat, shares)
    support = D.sum(axis=0)
    n_slots = data.X.shape[1]
    target_rng = np.random.default_rng([seed, 31337])
    targets = choose_targets(profiles, per_profile, target_rng)
    out: dict[str, list[dict]] = {"anchored": [], "halving": []}

    for name in CLEVER_DEFENSES:
        defense = DEFENSE_BY_NAME[name]
        for algorithm in ATTACK_ALGORITHMS:
            tau = tune_defended(algorithm, data, D, shares, defense, tune_adj, k, seed)
            ctx = make_context(data, profiles, algorithm, tau, defense, k)
            qrng = np.random.default_rng([seed, 7919, CLEVER_DEFENSES.index(name)])
            for t in targets:
                anchors = pick_anchors(D, data.slot_cat, support, t, defense.min_overlap - 1)
                base = dict(dataset=dataset, seed=seed, defense=name, algorithm=algorithm,
                            profile=profiles[t], has_anchors=anchors is not None)
                if anchors is None:
                    out["anchored"].append({**base, "category": "all"})
                    continue
                for c in SHAREABLE:
                    cat = CATEGORIES[c]
                    shared = cat in PROFILES[profiles[t]]
                    cols = np.flatnonzero((data.slot_cat == c) & ~np.isin(np.arange(n_slots), anchors))
                    visited = cols[data.X[t, cols]]
                    not_visited = cols[~data.X[t, cols]]
                    # Single-slot probes: the target's visits and plausible non-visits.
                    pos = target_rng.choice(visited, size=min(PROBES, len(visited)), replace=False) \
                        if len(visited) else []
                    w = support[not_visited] + 1.0
                    neg = target_rng.choice(not_visited, size=min(PROBES, len(not_visited)),
                                            replace=False, p=w / w.sum()) if len(not_visited) else []
                    tp = sum(lights_up(ctx, anchors, [int(s)], t, n_slots, qrng) for s in pos)
                    fp = sum(lights_up(ctx, anchors, [int(s)], t, n_slots, qrng) for s in neg)
                    out["anchored"].append({**base, "category": cat, "target_shares": shared,
                                            "positives": len(pos), "negatives": len(neg),
                                            "tp": tp, "fp": fp})
                    # Group testing over every slot of the category.
                    cand = [int(s) for s in target_rng.permutation(cols)]
                    found, queries = halving(ctx, anchors, cand, t, n_slots, qrng)
                    truth = set(int(s) for s in visited)
                    out["halving"].append({
                        **base, "category": cat, "target_shares": shared,
                        "candidates": len(cand), "queries": queries,
                        "true_visits": len(truth), "found": len(found),
                        "correct": len(found & truth),
                    })
    return out


def _job(args):
    return run_seed(*args)


def summarize(anchored: pd.DataFrame, halving: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    keys = ["dataset", "defense", "algorithm", "target_shares"]
    a = anchored[anchored["has_anchors"]]
    per_seed = a.groupby(keys + ["seed"], as_index=False)[["tp", "fp", "positives", "negatives"]].sum()
    per_seed["tpr"] = per_seed["tp"] / per_seed["positives"].replace(0, np.nan)
    per_seed["fpr"] = per_seed["fp"] / per_seed["negatives"].replace(0, np.nan)
    a_sum = _ci(per_seed, keys, ["tpr", "fpr"])
    has = (anchored.groupby(["dataset", "defense", "seed"])["has_anchors"].mean()
           .rename("targets_with_anchors").reset_index())
    a_sum = a_sum.merge(_ci(has, ["dataset", "defense"], ["targets_with_anchors"]),
                        on=["dataset", "defense"])

    h = halving.copy()
    per_seed = h.assign(rows=1).groupby(keys + ["seed"], as_index=False)[
        ["queries", "candidates", "true_visits", "found", "correct", "rows"]].sum()
    per_seed["recall"] = per_seed["correct"] / per_seed["true_visits"].replace(0, np.nan)
    per_seed["precision"] = per_seed["correct"] / per_seed["found"].replace(0, np.nan)
    per_seed["query_ratio"] = per_seed["queries"] / per_seed["candidates"]
    per_seed["queries_per_target_category"] = per_seed["queries"] / per_seed["rows"]
    h_sum = _ci(per_seed, keys, ["recall", "precision", "query_ratio", "queries_per_target_category"])

    by_cat = h.groupby(["dataset", "defense", "algorithm", "category", "target_shares", "seed"],
                       as_index=False)[["queries", "candidates", "true_visits", "correct", "found"]].sum()
    by_cat["recall"] = by_cat["correct"] / by_cat["true_visits"].replace(0, np.nan)
    by_cat["precision"] = by_cat["correct"] / by_cat["found"].replace(0, np.nan)
    by_cat = _ci(by_cat, ["dataset", "defense", "algorithm", "category", "target_shares"],
                 ["recall", "precision"])
    return a_sum, h_sum, by_cat


def main() -> None:
    ap = argparse.ArgumentParser(description="Targeted anchored and group-testing attacks")
    ap.add_argument("--datasets", nargs="+", default=["v2_strong", "campus2000"])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_DIR.parent)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent
                    / "results" / "redteam" / "clever")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--per-profile", type=int, default=10,
                    help="targets per sharing profile in each seed")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("-k", type=int, default=DEFAULT_K)
    args = ap.parse_args()
    start = time.time()
    jobs = [(d, args.data_root, s, args.k, args.per_profile)
            for d in args.datasets for s in range(args.seeds)]
    rows: dict[str, list[dict]] = {"anchored": [], "halving": []}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(_job, jobs), 1):
            for name, x in r.items():
                rows[name].extend(x)
            print(f"  {i}/{len(jobs)} jobs done ({time.time() - start:.0f}s)", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    anchored, halving_df = pd.DataFrame(rows["anchored"]), pd.DataFrame(rows["halving"])
    anchored.to_csv(args.out_dir / "anchored_raw.csv", index=False)
    halving_df.to_csv(args.out_dir / "halving_raw.csv", index=False)
    a_sum, h_sum, by_cat = summarize(anchored, halving_df)
    a_sum.to_csv(args.out_dir / "anchored.csv", index=False)
    h_sum.to_csv(args.out_dir / "halving.csv", index=False)
    by_cat.to_csv(args.out_dir / "halving_by_category.csv", index=False)
    print(f"Wrote results to {args.out_dir} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
