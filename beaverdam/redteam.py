"""Output-only venue-hour inference attacks against the recommender.

The attacker controls one existing account's check-ins and disclosure profile,
and observes only that account's top-k recommendation IDs. A probe asks whether
another student visited one (venue, hour-of-week, category) slot. Ground truth
from the synthetic dataset is used only to score the attack, never as input to
the recommendation algorithm.

Two probes model different attacker capabilities:

* append: add the candidate slot to the attacker's ordinary history, and flag
  targets newly appearing in the list relative to the unmodified history.
* isolate: replace the attacker's history with just the candidate slot, and
  flag targets appearing in the list. This is a strong upper-bound attack.

The evaluator selects informative slots from the full synthetic population by
prevalence. That gives the attacker a favorable query set; it must not be read
as an estimate of risk for a randomly chosen real-world venue and time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CAT_INDEX, CATEGORIES, DEFAULT_DATA_DIR, SlotData, load_friendships, load_slot_data
from .evaluate import (ALGORITHMS, DEFAULT_K, _ci, adjacency, split_edges, tune_param)

# The red-team studies cover the three methods in the report's Section 4. The
# other entries of evaluate.ALGORITHMS are experimental variants and baselines.
ATTACK_ALGORITHMS: tuple[str, ...] = ("overlap_reference", "gap_aware", "gap_aware_normalized")


def attack_scores(algorithm: str, X_disclosed: np.ndarray, data: SlotData,
                  shares: np.ndarray, param: float) -> np.ndarray:
    """Score every pair with one of ATTACK_ALGORITHMS (none of them adds noise)."""
    return ALGORITHMS[algorithm].score(X_disclosed, data, shares, param, None)


def attack_param(algorithm: str, data: SlotData, X_disclosed: np.ndarray, shares: np.ndarray,
                 tune_adj: list[set[int]], k: int, seed: int) -> float:
    """Tune the algorithm's parameter exactly as evaluate.py does, or NaN if it has none."""
    return float(tune_param(ALGORITHMS[algorithm], data, X_disclosed, shares, tune_adj, k, seed))
from .matching import top_k
from .profiles import PROFILE_NAMES, PROFILES, assign_mixed, disclose, shares_matrix


def select_probes(data: SlotData, attacker: int, per_category: int) -> list[int]:
    """Choose slots near 8 visitors, excluding slots the attacker already has.

    We use prevalence to make the benchmark informative rather than filling it
    with singleton slots. Selection is fixed across algorithms and target
    profiles within a seed. Leisure is excluded because no permitted attacker
    profile can disclose it.
    """
    support = data.X.sum(axis=0)
    allowed = {CAT_INDEX[c] for c in PROFILES[PROFILE_NAMES[0]]}
    out = []
    for category in sorted(allowed):
        candidates = [s for s in range(len(data.slots))
                      if data.slot_cat[s] == category and not data.X[attacker, s]
                      and 2 <= support[s] <= 30]
        candidates.sort(key=lambda s: (abs(int(support[s]) - 8), s))
        out.extend(candidates[:per_category])
    return out


def attacker_list(data: SlotData, profiles: list[str], attacker: int,
                  attack_history: np.ndarray, algorithm: str, tau: float,
                  excluded: list[set[int]], k: int, seed: int) -> set[int]:
    """Return only the attacker's visible list; scores never enter the attack."""
    X = data.X.copy()
    X[attacker] = attack_history
    shares = shares_matrix([PROFILES[p] for p in profiles])
    disclosed = disclose(X, data.slot_cat, shares)
    scores = attack_scores(algorithm, disclosed, data, shares, tau)
    # A fresh RNG makes tie breaking identical for each counterfactual query.
    return set(top_k(scores, k, np.random.default_rng([seed, 7919]),
                     exclude=excluded)[attacker])


def run_redteam(data_dir: Path = DEFAULT_DATA_DIR, seeds: int = 5,
                k: int = DEFAULT_K, probes_per_category: int = 8,
                attackers_per_seed: int = 2) -> pd.DataFrame:
    """Return one attack decision for each target, probe, mode, and algorithm."""
    if min(seeds, k, probes_per_category, attackers_per_seed) < 1:
        raise ValueError("seeds, k, probes_per_category and attackers_per_seed must be positive")
    data = load_slot_data(data_dir)
    edges = load_friendships(data_dir)
    friend_adj = adjacency(edges, data.students)
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        tune, _ = split_edges(edges, rng)
        profiles = assign_mixed(data.n_students, rng)
        attackers = rng.choice(data.n_students, size=min(attackers_per_seed, data.n_students),
                               replace=False)
        tune_adj = adjacency(tune, data.students)
        for attacker in attackers:
            attacker = int(attacker)
            attack_profiles = profiles.copy()
            attack_profiles[attacker] = PROFILE_NAMES[0]  # most permissive allowed profile
            shares = shares_matrix([PROFILES[p] for p in attack_profiles])
            disclosed = disclose(data.X, data.slot_cat, shares)
            excluded = [set() for _ in data.students]
            excluded[attacker] = friend_adj[attacker]
            probes = select_probes(data, attacker, probes_per_category)
            for algorithm in ATTACK_ALGORITHMS:
                tau = attack_param(algorithm, data, disclosed, shares, tune_adj, k, seed)
                baseline = attacker_list(data, attack_profiles, attacker, data.X[attacker],
                                         algorithm, tau, excluded, k, seed)
                for slot in probes:
                    category = CATEGORIES[data.slot_cat[slot]]
                    venue, hour, _ = data.slots[slot]
                    for mode in ("append", "isolate"):
                        history = (data.X[attacker].copy() if mode == "append"
                                   else np.zeros(data.X.shape[1], dtype=bool))
                        history[slot] = True
                        observed = attacker_list(data, attack_profiles, attacker, history,
                                                 algorithm, tau, excluded, k, seed)
                        predicted = observed - baseline if mode == "append" else observed
                        for target in range(data.n_students):
                            if target == attacker or target in friend_adj[attacker]:
                                continue
                            rows.append({
                                "seed": seed, "attacker": data.students[attacker],
                                "target": data.students[target], "algorithm": algorithm,
                                "mode": mode, "profile": attack_profiles[target],
                                "category": category, "venue": venue, "hour_of_week": hour,
                                "target_discloses": category in PROFILES[attack_profiles[target]],
                                "visited": bool(data.X[target, slot]),
                                "inferred_visit": target in predicted,
                            })
    return pd.DataFrame(rows)


def _per_seed_attack(per_probe: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Count decisions and calculate attack rates within each seed."""
    marked = per_probe.assign(
        positive_cases=per_probe["visited"].astype(int),
        negative_cases=(~per_probe["visited"]).astype(int),
        true_positives=(per_probe["visited"] & per_probe["inferred_visit"]).astype(int),
        false_positives=(~per_probe["visited"] & per_probe["inferred_visit"]).astype(int),
    )
    count_cols = ["positive_cases", "negative_cases", "true_positives", "false_positives"]
    per_seed = marked.groupby(keys + ["seed"], as_index=False)[count_cols].sum()
    per_seed["tpr"] = per_seed["true_positives"] / per_seed["positive_cases"].replace(0, np.nan)
    per_seed["fpr"] = per_seed["false_positives"] / per_seed["negative_cases"].replace(0, np.nan)
    per_seed["advantage"] = per_seed["tpr"] - per_seed["fpr"]
    return per_seed


def summarize_attack(per_probe: pd.DataFrame,
                     keys: list[str] | None = None) -> pd.DataFrame:
    """Report rates per seed, then mean and 95% CI across seeds."""
    if keys is None:
        keys = ["algorithm", "mode", "profile", "category", "target_discloses"]
    per_seed = _per_seed_attack(per_probe, keys)
    count_cols = ["positive_cases", "negative_cases", "true_positives", "false_positives"]
    summary = _ci(per_seed, keys, ["tpr", "fpr", "advantage"])
    counts = per_seed.groupby(keys, as_index=False)[count_cols].sum()
    n_seeds = per_seed.groupby(keys)["seed"].nunique().rename("n_seeds").reset_index()
    return summary.merge(counts, on=keys).merge(n_seeds, on=keys)


def paired_attack_vs_baseline(per_probe: pd.DataFrame,
                              baseline: str = "overlap_reference") -> pd.DataFrame:
    """Compare attack success with the baseline on the same seeds and probes.

    The attacker is more successful when TPR - FPR (advantage) is larger.
    Pairing removes variation caused by the selected attackers and slots.
    """
    metrics = ["tpr", "fpr", "advantage"]
    keys = ["mode", "target_discloses", "seed"]
    per_seed = _per_seed_attack(per_probe, ["algorithm", "mode", "target_discloses"])
    base = per_seed[per_seed["algorithm"] == baseline].set_index(keys)[metrics]
    if base.empty:
        raise ValueError(f"baseline algorithm {baseline!r} is missing")
    tables = []
    for algorithm in per_seed["algorithm"].unique():
        if algorithm == baseline:
            continue
        other = per_seed[per_seed["algorithm"] == algorithm].set_index(keys)[metrics]
        diff = (other - base).reset_index()
        stats = _ci(diff, keys[:-1], metrics)
        n_seeds = diff.groupby(keys[:-1])["seed"].nunique().rename("n_seeds").reset_index()
        stats = stats.merge(n_seeds, on=keys[:-1])
        stats["algorithm"] = algorithm
        stats["baseline"] = baseline
        tables.append(stats)
    return pd.concat(tables, ignore_index=True)[
        ["algorithm", "baseline", "mode", "target_discloses", "n_seeds"]
        + [c for metric in metrics for c in (metric, f"{metric}_ci95")]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate output-only venue-hour inference attacks")
    ap.add_argument("--datasets", nargs="+", default=["v2_strong"])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_DIR.parent)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "redteam")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--attackers-per-seed", type=int, default=2)
    ap.add_argument("--probes-per-category", type=int, default=8)
    ap.add_argument("-k", type=int, default=DEFAULT_K)
    args = ap.parse_args()
    summaries, overviews, paired = [], [], []
    for dataset in args.datasets:
        print(f"Probing {dataset} with {args.seeds} seeds...")
        per_probe = run_redteam(args.data_root / dataset, args.seeds, args.k,
                                args.probes_per_category, args.attackers_per_seed)
        out = args.out_dir / dataset
        out.mkdir(parents=True, exist_ok=True)
        per_probe.to_csv(out / "per_probe.csv", index=False)
        summary = summarize_attack(per_probe)
        summary.to_csv(out / "summary.csv", index=False)
        summaries.append(summary.assign(dataset=dataset))
        overview = summarize_attack(per_probe, ["algorithm", "mode", "target_discloses"])
        overview.to_csv(out / "overview.csv", index=False)
        overviews.append(overview.assign(dataset=dataset))
        paired_results = paired_attack_vs_baseline(per_probe)
        paired_results.to_csv(out / "paired_vs_baseline.csv", index=False)
        paired.append(paired_results.assign(dataset=dataset))
    all_summary = pd.concat(summaries, ignore_index=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_summary.to_csv(args.out_dir / "summary.csv", index=False)
    all_overview = pd.concat(overviews, ignore_index=True)
    all_overview.to_csv(args.out_dir / "overview.csv", index=False)
    pd.concat(paired, ignore_index=True).to_csv(args.out_dir / "paired_vs_baseline.csv",
                                               index=False)
    print(all_overview[["dataset", "algorithm", "mode", "target_discloses",
                        "tpr", "fpr", "advantage", "positive_cases"]].to_string(index=False))


if __name__ == "__main__":
    main()
