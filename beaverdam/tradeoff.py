"""Join sharing, matching quality, and one-slot probe exposure by profile.

Run `python -m beaverdam.tradeoff` after the quality and red-team evaluations.
The output is descriptive: the datasets contain the same synthetic students,
and the one-slot exposure measure covers only a particular attacker model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CATEGORIES, DEFAULT_DATA_DIR, SlotData, load_slot_data
from .evaluate import DATASETS, DEFAULT_K
from .profiles import PROFILE_NAMES, PROFILES
from .redteam import ATTACK_ALGORITHMS


def profile_exposure(data: SlotData, profile: str, k: int = DEFAULT_K) -> dict[str, float | int]:
    """Describe each student's fraction of visits hidden and open to one-slot probes.

    A shared visit is counted as potentially exposed when at most k students
    visited its slot. If a non-friend attacker can submit that one slot, every
    eligible visitor can fit in a top-k list for all three current algorithms.
    This is an opportunity measure, not the observed success rate of a fixed
    number of queries. Students with no visits are omitted from the mean.
    """
    if k < 1:
        raise ValueError("k must be positive")
    shared_categories = PROFILES[profile]
    shared = np.isin(data.slot_cat, [i for i, c in enumerate(CATEGORIES)
                                    if c in shared_categories])
    support = data.X.sum(axis=0)
    total = data.X.sum(axis=1)
    has_visits = total > 0
    if not has_visits.any():
        raise ValueError("dataset contains no student visits")
    hidden = data.X[:, ~shared].sum(axis=1)
    potential = data.X[:, shared & (support <= k)].sum(axis=1)
    return {
        "hidden_categories": len(CATEGORIES) - len(shared_categories),
        "mean_visits": float(total.mean()),
        "hidden_visit_fraction": float(np.mean(hidden[has_visits] / total[has_visits])),
        "one_slot_exposure_fraction": float(np.mean(potential[has_visits] / total[has_visits])),
    }


def build_tradeoff(data_root: Path = DEFAULT_DATA_DIR.parent,
                   results_root: Path = DEFAULT_DATA_DIR.parent.parent / "results",
                   datasets: tuple[str, ...] = DATASETS) -> pd.DataFrame:
    """Produce mixed and all-same quality rows with standardized privacy measures."""
    rows = []
    for dataset in datasets:
        data = load_slot_data(data_root / dataset)
        quality = pd.read_csv(results_root / dataset / "summary.csv")
        attack = pd.read_csv(results_root / "redteam" / dataset / "summary.csv")
        attack = attack[attack["mode"] == "isolate"]
        attack_counts = attack.groupby(["algorithm", "profile"], as_index=False)[
            ["positive_cases", "negative_cases", "true_positives", "false_positives"]].sum()
        attack_idx = attack_counts.set_index(["algorithm", "profile"])
        for profile in PROFILE_NAMES:
            exposure = profile_exposure(data, profile, DEFAULT_K)
            for algorithm in ATTACK_ALGORITHMS:
                probe = attack_idx.loc[(algorithm, profile)]
                for setting in ("mixed", "all_same"):
                    assignment = "mixed" if setting == "mixed" else f"all_{profile}"
                    quality_profile = profile if setting == "mixed" else "ALL"
                    found = quality[(quality["shared_events"] == "kept")
                                    & (quality["algorithm"] == algorithm)
                                    & (quality["assignment"] == assignment)
                                    & (quality["profile"] == quality_profile)]
                    if len(found) != 1:
                        raise ValueError(f"expected one quality row for {dataset}, {algorithm}, "
                                         f"{profile}, {setting}; found {len(found)}")
                    q = found.iloc[0]
                    rows.append({
                        "dataset": dataset, "algorithm": algorithm, "setting": setting,
                        "profile": profile, **exposure,
                        "recall": float(q["recall"]), "recall_ci95": float(q["recall_ci95"]),
                        "precision": float(q["precision"]),
                        "precision_ci95": float(q["precision_ci95"]),
                        "fidelity": float(q["fidelity"]),
                        "fidelity_ci95": float(q["fidelity_ci95"]),
                        # These attack runs used mixed profiles only. Leave the
                        # all-same rows empty rather than imply they were tested.
                        "selected_probe_detection": (
                            float(probe["true_positives"] / probe["positive_cases"])
                            if setting == "mixed" else np.nan),
                        "selected_probe_fpr": (
                            float(probe["false_positives"] / probe["negative_cases"])
                            if setting == "mixed" else np.nan),
                        "selected_probe_positive_cases": (
                            int(probe["positive_cases"]) if setting == "mixed" else np.nan),
                    })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze privacy versus matching quality")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_DIR.parent)
    ap.add_argument("--results-root", type=Path,
                    default=DEFAULT_DATA_DIR.parent.parent / "results")
    args = ap.parse_args()
    out = build_tradeoff(args.data_root, args.results_root, tuple(args.datasets))
    path = args.results_root / "privacy_quality.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {len(out)} rows to {path}")
    headline = out[(out["dataset"] == "v2_strong")
                   & (out["algorithm"] == "gap_aware")]
    print(headline[["setting", "profile", "hidden_visit_fraction",
                    "one_slot_exposure_fraction", "recall", "recall_ci95",
                    "selected_probe_detection"]].to_string(index=False))


if __name__ == "__main__":
    main()
