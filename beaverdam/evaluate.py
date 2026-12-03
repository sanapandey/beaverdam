"""Evaluate gap-aware matching against the baselines (proposal Section 4.5).

For each seed, the protocol works as follows.

1. Friendship edges are split so that 20% are used to tune each algorithm's
   parameter and 80% are held out for testing. No algorithm consumes
   friendships as input, so all of the week's behaviour stays visible to all.
2. Disclosure profiles are assigned in a mixed run (about 25 students per
   profile) and in four homogeneous runs where everyone has the same profile.
3. Each algorithm that has a parameter (tau for gap-aware matching, the
   diversity-frequency mix for the PAIRS-style baseline) has it chosen from its
   grid to maximise mean recall@k on the tuning edges.
4. On the test edges, precision@k and recall@k are computed after removing
   each user's tuning-split friends from the candidate list, since a deployed
   recommender would not suggest people who are already friends.
5. Fidelity is the fraction of a user's full-information top-k, where every
   student shares all five categories, that survives under the policy. The
   full-information list uses the same algorithm with its parameter tuned
   under full information, so it is the same reference for every policy within a seed.

The whole protocol runs twice, once keeping the planted shared-event hangouts
and once dropping them.

Run it with `python -m beaverdam.evaluate` (use `--help` for options). It prints a
short summary and writes these tables to `results/`:

- `summary_mixed.csv` gives the mean and 95% CI of each metric for every
  dataset, algorithm and profile in the mixed-profile runs.
- `paired_vs_baseline.csv` gives each algorithm's per-seed difference from
  the overlap reference and from the PAIRS-style baseline, which is the right
  test for "is it better", because every algorithm sees the same splits and
  profile assignments in a seed.
- `fairness_gap.csv` gives the P1 minus P4 difference in each metric.
- `<dataset>/` holds the same tables for one dataset, plus the homogeneous
  runs and `per_user.csv`, the raw per-student rows (large and not committed).

Every table reports two kinds of uncertainty. The `*_ci95` columns are t-based
95% CIs across seeds, which vary the friendship split and profile assignment
but always use the same 100 students. The `*_student_lo` and `*_student_hi`
columns are 95% intervals from resampling students, which also show how much a
result depends on which students happen to be in the data. The student
interval is the more conservative of the two, and a difference should only be
called clear when it excludes zero.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .data import (DEFAULT_DATA_DIR, DatasetError, SlotData, has_shared_events,
                   load_friendships, load_slot_data, validate_dataset)
from .matching import (_mix, gap_aware_diversity, gap_aware_normalized_scores,
                       gap_aware_repetition, gap_aware_scores, overlap_reference_scores,
                       top_k)
from .pairs import pairs_components, pairs_mix
from .profiles import (FULL_INFORMATION, PROFILE_NAMES, PROFILES, assign_mixed,
                       disclose, shares_matrix)

TAU_GRID = (1, 2, 4, 8, 16, 32, 64, 128)
MIX_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
# The diversity and repetition variants tune tau and mix together. With mix = 0 the score is
# diversity alone and tau has no effect, so that point is listed once.
MIXED_GRID = ((1.0, 0.0),) + tuple((tau, mix) for tau in (1, 4, 16, 64)
                                       for mix in MIX_GRID[1:])
PAIRS_EPSILON = 1.0
TUNE_FRAC = 0.2
DEFAULT_K = 10
DEFAULT_SEEDS = 20

# A score function receives the disclosed visit matrix, the full SlotData (for
# slot metadata such as category, venue and hour, never for visits), the shares
# matrix, the parameter value, and a random generator for algorithms that add
# noise. It returns an (n x n) score matrix.
ScoreFn = Callable[[np.ndarray, SlotData, np.ndarray, float, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class Algorithm:
    score: ScoreFn
    grid: tuple = ()  # parameter values to tune over, empty if none


class _ComponentCache:
    """Remember the expensive, parameter-free part of a score for recent inputs.

    Several algorithms combine a costly component, such as the diversity or
    repetition matrix, with a cheap step that depends on the tuned parameter.
    Tuning tries up to 17 parameter values on the same input, so computing the
    component once and reusing it makes large datasets several times faster.
    Entries are keyed by a hash of every input array, so a cached value is
    always the one the uncached call would have returned. Cached arrays must
    not be modified, and every combining step returns a new array.
    """

    def __init__(self, size: int = 6):
        self._store: OrderedDict[bytes, object] = OrderedDict()
        self._size = size

    def get(self, name: str, compute: Callable[[], object], *arrays: np.ndarray,
            rng: np.random.Generator | None = None):
        h = hashlib.blake2b(name.encode(), digest_size=16)
        for a in arrays:
            h.update(str(a.shape).encode())
            h.update(np.ascontiguousarray(a).tobytes())
        if rng is not None:
            # A noisy component depends on the generator's starting state.
            h.update(repr(rng.bit_generator.state).encode())
        key = h.digest()
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]
        value = compute()
        self._store[key] = value
        if len(self._store) > self._size:
            self._store.popitem(last=False)
        return value


_CACHE = _ComponentCache()


def _meta(d: SlotData) -> tuple[np.ndarray, ...]:
    return d.slot_cat, d.slot_venue, d.slot_hour


def _pairs(X, d, mix, rng=None):
    eps = None if rng is None else PAIRS_EPSILON
    D, F = _CACHE.get("pairs" if rng is None else "pairs_dp",
                      lambda: pairs_components(X, d.slot_venue, d.slot_hour, eps, rng),
                      X, *_meta(d), rng=rng)
    return pairs_mix(D, F, mix)


def _diversity_mix(X, d, S, param, normalized):
    tau, mix = param
    D = _CACHE.get(f"diversity_{normalized}",
                   lambda: gap_aware_diversity(X, d.slot_cat, d.slot_venue, S, normalized),
                   X, S, *_meta(d))
    G = (gap_aware_normalized_scores if normalized else gap_aware_scores)(X, d.slot_cat, S, tau)
    return _mix(D, G, mix)


def _repetition_mix(X, d, S, param):
    tau, mix = param
    R = _CACHE.get("repetition",
                   lambda: gap_aware_repetition(X, d.slot_cat, d.slot_venue, d.slot_hour, S),
                   X, S, *_meta(d))
    return _mix(R, gap_aware_scores(X, d.slot_cat, S, tau), mix)


# To add an algorithm, write a score function and register it here. It will
# then appear in every table. The diversity, repetition and PAIRS-style entries
# compute the same scores as gap_aware_diversity_scores,
# gap_aware_repetition_scores and pairs_scores, but reuse their expensive
# component across parameter values (tests/test_evaluate.py checks this).
ALGORITHMS: dict[str, Algorithm] = {
    "overlap_reference": Algorithm(lambda X, d, S, p, rng: overlap_reference_scores(X)),
    "pairs_style": Algorithm(lambda X, d, S, mix, rng: _pairs(X, d, mix), MIX_GRID),
    "pairs_style_dp": Algorithm(lambda X, d, S, mix, rng: _pairs(X, d, mix, rng), MIX_GRID),
    "gap_aware": Algorithm(
        lambda X, d, S, tau, rng: gap_aware_scores(X, d.slot_cat, S, tau), TAU_GRID),
    "gap_aware_normalized": Algorithm(
        lambda X, d, S, tau, rng: gap_aware_normalized_scores(X, d.slot_cat, S, tau), TAU_GRID),
    "gap_aware_diversity": Algorithm(
        lambda X, d, S, p, rng: _diversity_mix(X, d, S, p, False), MIXED_GRID),
    "gap_aware_diversity_normalized": Algorithm(
        lambda X, d, S, p, rng: _diversity_mix(X, d, S, p, True), MIXED_GRID),
    "gap_aware_repetition": Algorithm(
        lambda X, d, S, p, rng: _repetition_mix(X, d, S, p), MIXED_GRID),
}
BASELINE = "overlap_reference"
# Every algorithm is also compared, paired by seed, with each of these.
BASELINES = ("overlap_reference", "pairs_style")
DATASETS = ("prelim", "v2_weak", "v2_medium", "v2_strong")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
METRICS = ["precision", "recall", "fidelity"]


def split_edges(edges: list[tuple[str, str]], rng: np.random.Generator,
                tune_frac: float = TUNE_FRAC) -> tuple[list, list]:
    perm = rng.permutation(len(edges))
    n_tune = int(round(tune_frac * len(edges)))
    tune = [edges[i] for i in perm[:n_tune]]
    test = [edges[i] for i in perm[n_tune:]]
    return tune, test


def adjacency(edges: list[tuple[str, str]], students: list[str]) -> list[set[int]]:
    idx = {s: i for i, s in enumerate(students)}
    adj: list[set[int]] = [set() for _ in students]
    for a, b in edges:
        adj[idx[a]].add(idx[b])
        adj[idx[b]].add(idx[a])
    return adj


def precision_recall(recs: list[list[int]], truth: list[set[int]], k: int):
    """Compute per-user precision@k and recall@k, with NaN for users who have
    no ground-truth friends. Precision divides by k even when a list is shorter
    than k, so that a short list is not rewarded for being short."""
    prec = np.full(len(recs), np.nan)
    rec = np.full(len(recs), np.nan)
    for u, (r, t) in enumerate(zip(recs, truth)):
        if t:
            hits = len(set(r) & t)
            prec[u] = hits / k
            rec[u] = hits / len(t)
    return prec, rec


def fidelity(recs: list[list[int]], full_recs: list[list[int]]) -> np.ndarray:
    out = np.full(len(recs), np.nan)
    for u, (r, f) in enumerate(zip(recs, full_recs)):
        if f:
            out[u] = len(set(r) & set(f)) / len(f)
    return out


def _tie_rng(seed: int) -> np.random.Generator:
    # A fresh generator per call gives both algorithms identical tie-breaking.
    return np.random.default_rng([seed, 7919])


def _noise_rng(seed: int, stream: int = 0) -> np.random.Generator:
    # A fresh generator per call means a noisy algorithm draws the same noise
    # for every parameter value and for tuning and testing within a seed, as a
    # deployed server would release one noisy profile and reuse it. The
    # full-information reference uses a separate stream, because reusing the
    # same noise would make noise-dominated lists agree with each other and
    # inflate fidelity.
    return np.random.default_rng([seed, 104729, stream])


def tune_param(alg: Algorithm, data: SlotData, X_disc: np.ndarray, shares: np.ndarray,
               tune_adj: list[set[int]], k: int, seed: int, stream: int = 0):
    if not alg.grid:
        return np.nan
    best, best_recall = alg.grid[0], -1.0
    for param in alg.grid:
        scores = alg.score(X_disc, data, shares, param, _noise_rng(seed, stream))
        recs = top_k(scores, k, _tie_rng(seed))
        _, rec = precision_recall(recs, tune_adj, k)
        mean_rec = float(np.nanmean(rec))
        if mean_rec > best_recall:  # strict ">" keeps the first grid value on ties
            best, best_recall = param, mean_rec
    return best


def _format_param(param) -> str | float:
    """Store a tuple of parameters as text such as "tau=16 mix=0.5"."""
    if isinstance(param, tuple):
        tau, mix = param
        return f"tau={tau:g} mix={mix:g}"
    return float(param)


def full_information_recs(data: SlotData, tune_adj, k: int, seed: int,
                          algorithms: list[str] | None = None) -> dict[str, list[list[int]]]:
    """Return each algorithm's top-k lists when every student shares everything.

    These lists are the reference for fidelity. They depend only on the seed,
    not on the profile assignment, so they are computed once per seed. Each
    algorithm gets its own parameter, tuned under full information, so that the
    reference list does not move with the policy.
    """
    full_shares = shares_matrix([FULL_INFORMATION] * data.n_students)
    X_full = disclose(data.X, data.slot_cat, full_shares)
    out = {}
    for name in algorithms or ALGORITHMS:
        alg = ALGORITHMS[name]
        full_param = tune_param(alg, data, X_full, full_shares, tune_adj, k, seed, stream=1)
        full_scores = alg.score(X_full, data, full_shares, full_param, _noise_rng(seed, 1))
        out[name] = top_k(full_scores, k, _tie_rng(seed))
    return out


def run_condition(data: SlotData, profiles: list[str], tune_adj, test_adj, k: int,
                  seed: int, full_recs: dict[str, list[list[int]]] | None = None,
                  algorithms: list[str] | None = None) -> list[dict]:
    algorithms = list(algorithms or ALGORITHMS)
    if full_recs is None:
        full_recs = full_information_recs(data, tune_adj, k, seed, algorithms)
    shares = shares_matrix([PROFILES[p] for p in profiles])
    X_disc = disclose(data.X, data.slot_cat, shares)

    rows = []
    for name in algorithms:
        alg = ALGORITHMS[name]
        param = tune_param(alg, data, X_disc, shares, tune_adj, k, seed)

        scores = alg.score(X_disc, data, shares, param, _noise_rng(seed))
        test_recs = top_k(scores, k, _tie_rng(seed), exclude=tune_adj)
        prec, rec = precision_recall(test_recs, test_adj, k)

        policy_recs = top_k(scores, k, _tie_rng(seed))
        fid = fidelity(policy_recs, full_recs[name])

        for u, student in enumerate(data.students):
            rows.append({
                "algorithm": name, "param": _format_param(param), "student": student, "profile": profiles[u],
                "n_test_friends": len(test_adj[u]), "n_recs": len(test_recs[u]),
                "precision": prec[u], "recall": rec[u], "fidelity": fid[u],
            })
    return rows


def run_all(data_dir: Path = DEFAULT_DATA_DIR, seeds: int = DEFAULT_SEEDS,
            k: int = DEFAULT_K, algorithms: list[str] | None = None,
            mixed_only: bool = False, hangout_ablation: bool = True,
            progress: bool = False) -> pd.DataFrame:
    """Run the protocol on one dataset folder and return one row per student,
    seed, condition and algorithm.

    mixed_only skips the four runs in which every student has the same
    profile, which cuts the work by about two thirds. hangout_ablation also
    runs everything with the planted hangouts dropped, and it is skipped
    automatically when the dataset marks no hangouts.
    """
    algorithms = list(algorithms or ALGORITHMS)
    edges = load_friendships(data_dir)
    settings = ["kept"]
    if hangout_ablation and has_shared_events(data_dir):
        settings.append("dropped")
    rows = []
    for shared_events in settings:
        data = load_slot_data(data_dir, drop_shared_events=(shared_events == "dropped"))
        for seed in range(seeds):
            start = time.perf_counter()
            rng = np.random.default_rng(seed)
            tune, test = split_edges(edges, rng)
            tune_adj = adjacency(tune, data.students)
            test_adj = adjacency(test, data.students)
            full_recs = full_information_recs(data, tune_adj, k, seed, algorithms)
            assignments = {"mixed": assign_mixed(data.n_students, rng)}
            if not mixed_only:
                for p in PROFILE_NAMES:
                    assignments[f"all_{p}"] = [p] * data.n_students
            for assignment, profiles in assignments.items():
                for r in run_condition(data, profiles, tune_adj, test_adj, k, seed,
                                       full_recs, algorithms):
                    r.update(shared_events=shared_events, seed=seed, assignment=assignment)
                    rows.append(r)
            if progress:
                print(f"  hangouts {shared_events}, seed {seed + 1}/{seeds} took "
                      f"{time.perf_counter() - start:.1f}s", flush=True)
    cols = ["shared_events", "seed", "assignment", "algorithm", "param", "student", "profile",
            "n_test_friends", "n_recs", "precision", "recall", "fidelity"]
    return pd.DataFrame(rows)[cols]


def _t_crit(n: int) -> float:
    return float(student_t.ppf(0.975, n - 1)) if n > 1 else np.nan


def _ci(per_seed: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    """Return the mean and the half-width of a t-based 95% CI across seeds."""
    g = per_seed.groupby(keys)[metrics]
    mean, sd, n = g.mean(), g.std(ddof=1), g.count()
    out = mean.copy()
    for m in metrics:
        half = sd[m] / np.sqrt(n[m]) * n[m].map(_t_crit)
        out[f"{m}_ci95"] = half
    return out[[c for m in metrics for c in (m, f"{m}_ci95")]].reset_index()


STUDENT_BOOTSTRAP = 2000


def _bootstrap_means(vals: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return STUDENT_BOOTSTRAP means of vals resampled with replacement."""
    if len(vals) < 2:
        return np.full(STUDENT_BOOTSTRAP, np.nan)
    return vals[rng.integers(0, len(vals), (STUDENT_BOOTSTRAP, len(vals)))].mean(axis=1)


def _student_interval(per_student: pd.DataFrame, keys: list[str],
                      metrics: list[str]) -> pd.DataFrame:
    """Return a 95% percentile interval for each metric by resampling students.

    The seed-based CI only varies the friendship split and profile assignment
    over a fixed population of students. This interval resamples the students
    themselves (each student's value is their mean over seeds), so it also
    reflects how much the result depends on which students are in the data.
    """
    rng = np.random.default_rng(0)
    rows = []
    for key, g in per_student.groupby(keys):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        for m in metrics:
            boots = _bootstrap_means(g[m].dropna().to_numpy(), rng)
            row[f"{m}_student_lo"], row[f"{m}_student_hi"] = np.percentile(boots, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def paired_vs_baseline(per_user: pd.DataFrame, baseline: str = BASELINE) -> pd.DataFrame:
    """Compare each algorithm with the baseline seed by seed in the mixed runs.

    For every seed, the per-user mean of each metric is differenced against the
    baseline's mean in the same seed, and the table reports the mean
    difference, its 95% CI across seeds, and how many seeds favoured the
    algorithm. It also reports a 95% interval from resampling students, in
    which each student's value is their own difference averaged over seeds. A
    difference is clear when the student interval excludes zero.
    """
    mixed = per_user[per_user["assignment"] == "mixed"]
    both = pd.concat([mixed.assign(profile="ALL"), mixed])
    keys = ["shared_events", "profile", "seed"]
    per_seed = both.groupby(["algorithm"] + keys)[METRICS].mean()
    base = per_seed.xs(baseline, level="algorithm")
    tables = []
    for alg in per_seed.index.get_level_values("algorithm").unique():
        if alg == baseline:
            continue
        diff = (per_seed.xs(alg, level="algorithm") - base).reset_index()
        stats = _ci(diff, keys[:-1], METRICS)
        wins = diff.groupby(keys[:-1])[METRICS].agg(lambda s: int((s > 0).sum()))
        wins.columns = [f"{m}_seeds_better" for m in METRICS]
        n_seeds = diff.groupby(keys[:-1])["seed"].nunique().rename("n_seeds")
        user_keys = ["shared_events", "profile", "seed", "student"]
        per_user_diff = (both[both["algorithm"] == alg].set_index(user_keys)[METRICS]
                         - both[both["algorithm"] == baseline].set_index(user_keys)[METRICS])
        per_student = per_user_diff.groupby(["shared_events", "profile", "student"]).mean()
        student = _student_interval(per_student.reset_index(), keys[:-1], METRICS)
        stats = (stats.merge(wins.reset_index(), on=keys[:-1])
                 .merge(n_seeds.reset_index(), on=keys[:-1])
                 .merge(student, on=keys[:-1]))
        tables.append(stats.assign(algorithm=alg, baseline=baseline))
    out = pd.concat(tables)
    first = ["shared_events", "algorithm", "baseline", "profile"]
    return out[first + [c for c in out if c not in first]].reset_index(drop=True)


def summarize(per_user: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average users within each seed, then report the mean ± 95% CI across seeds.

    Returns the summary table and the fairness-gap table (P1 minus P4, paired
    by seed, in the mixed runs).
    """
    metrics = METRICS
    base = ["shared_events", "assignment", "algorithm"]

    overall = per_user.assign(profile="ALL")
    both = pd.concat([overall, per_user])
    per_seed = both.groupby(base + ["profile", "seed"])[metrics].mean().reset_index()
    params = per_user.groupby(base)["param"].agg(lambda s: ",".join(
        t if isinstance(t, str) else f"{t:g}"
        for t in sorted(set(s.dropna()), key=str))).rename("params_chosen").reset_index()
    per_student = both.groupby(base + ["profile", "student"])[metrics].mean().reset_index()
    student = _student_interval(per_student, base + ["profile"], metrics)
    summary = (_ci(per_seed, base + ["profile"], metrics)
               .merge(student, on=base + ["profile"]).merge(params, on=base))
    # The homogeneous runs have only one profile, so their "ALL" row duplicates it.
    summary = summary[(summary["assignment"] == "mixed") | (summary["profile"] == "ALL")]

    mixed = per_seed[(per_seed["assignment"] == "mixed")]
    p1 = mixed[mixed["profile"] == PROFILE_NAMES[0]].set_index(base + ["seed"])[metrics]
    p4 = mixed[mixed["profile"] == PROFILE_NAMES[-1]].set_index(base + ["seed"])[metrics]
    gap = (p1 - p4).reset_index()
    fairness = _ci(gap, base, metrics).merge(_fairness_student_interval(per_student, base),
                                             on=base)
    return summary.reset_index(drop=True), fairness


def _fairness_student_interval(per_student: pd.DataFrame, base: list[str]) -> pd.DataFrame:
    """Resample P1 students and P4 students separately and difference the means."""
    rng = np.random.default_rng(0)
    mixed = per_student[per_student["assignment"] == "mixed"]
    rows = []
    for key, g in mixed.groupby(base):
        row = dict(zip(base, key))
        p1 = g[g["profile"] == PROFILE_NAMES[0]]
        p4 = g[g["profile"] == PROFILE_NAMES[-1]]
        for m in METRICS:
            boots = (_bootstrap_means(p1[m].dropna().to_numpy(), rng)
                     - _bootstrap_means(p4[m].dropna().to_numpy(), rng))
            row[f"{m}_student_lo"], row[f"{m}_student_hi"] = np.percentile(boots, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def _first(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols + [c for c in df if c not in cols]]


def _print_grid(df: pd.DataFrame, metric: str, title: str, signed: bool = False,
                students: bool = False) -> None:
    """Print a dataset-by-algorithm grid for one metric.

    Each cell is 'mean ± seed CI', or 'mean [student interval]' when students
    is True.
    """
    if students:
        cells = df.assign(cell=["{:+.3f} [{:+.3f}, {:+.3f}]".format(m, lo, hi) for m, lo, hi in
                                zip(df[metric], df[f"{metric}_student_lo"],
                                    df[f"{metric}_student_hi"])])
    else:
        fmt = "{:+.3f} ± {:.3f}" if signed else "{:.3f} ± {:.3f}"
        cells = df.assign(cell=[fmt.format(m, c)
                                for m, c in zip(df[metric], df[f"{metric}_ci95"])])
    grid = cells.pivot(index="dataset", columns="algorithm", values="cell")
    grid = grid.reindex([d for d in DATASETS if d in grid.index]
                        + [d for d in grid.index if d not in DATASETS])
    print(f"\n{title}\n")
    print(grid.to_string())


def resolve_dataset(arg: str, data_root: Path) -> tuple[str, Path]:
    """Turn a --datasets entry into a (name, folder) pair.

    An entry can be the name of a folder under data_root, such as v2_strong,
    or a path to any folder, such as ~/Downloads/big_dataset. The folder's own
    name labels its results.
    """
    path = Path(arg).expanduser()
    if path.is_dir():
        return path.resolve().name, path.resolve()
    if (data_root / arg).is_dir():
        return arg, data_root / arg
    available = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    raise DatasetError(f"no dataset folder called {arg!r}. Pass a path to a folder, or one "
                       f"of the names under {data_root}: {', '.join(available)}")


def _merge_into(path: Path, new: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Replace the rows for the given datasets in an existing combined table.

    Rows for datasets that were not re-run are kept, so evaluating a new
    dataset adds it to the combined tables instead of erasing the others.
    """
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old["dataset"].isin(names)]
        new = pd.concat([old, new], ignore_index=True)
    order = {d: i for i, d in enumerate(DATASETS)}
    known = list(dict.fromkeys(new["dataset"]))
    rank = {d: order.get(d, len(order) + known.index(d)) for d in known}
    return new.sort_values("dataset", key=lambda s: s.map(rank), kind="stable")


def evaluate_datasets(datasets: list[tuple[str, Path]], out_dir: Path = RESULTS_DIR,
                      seeds: int = DEFAULT_SEEDS, k: int = DEFAULT_K,
                      algorithms: list[str] | None = None, mixed_only: bool = False,
                      hangout_ablation: bool = True, progress: bool = False):
    """Evaluate each (name, folder) pair and write its tables to out_dir/name/.

    The combined tables in out_dir are updated in place, and the function
    returns them as (summary, fairness gap, paired differences).
    """
    algorithms = list(algorithms or ALGORITHMS)
    baselines = [b for b in BASELINES if b in algorithms]
    summaries, gaps, paired = [], [], []
    for name, folder in datasets:
        info = validate_dataset(folder)
        print(f"Evaluating {name} ({info['students']} students, {info['friendships']} "
              f"friendships) with {seeds} seeds...", flush=True)
        per_user = run_all(folder, seeds, k, algorithms, mixed_only, hangout_ablation, progress)
        summary, fairness = summarize(per_user)
        out = out_dir / name
        out.mkdir(parents=True, exist_ok=True)
        per_user.to_csv(out / "per_user.csv", index=False)
        summary.to_csv(out / "summary.csv", index=False)
        fairness.to_csv(out / "fairness_gap.csv", index=False)
        summaries.append(summary[summary["assignment"] == "mixed"].assign(dataset=name))
        gaps.append(fairness.assign(dataset=name))
        if baselines:
            vs_base = pd.concat([paired_vs_baseline(per_user, b) for b in baselines],
                                ignore_index=True)
            vs_base.to_csv(out / "paired_vs_baseline.csv", index=False)
            paired.append(vs_base.assign(dataset=name))

    names = [name for name, _ in datasets]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_all = _first(pd.concat(summaries).drop(columns="assignment"),
                         ["dataset", "shared_events", "algorithm", "profile"])
    gaps_all = _first(pd.concat(gaps).drop(columns="assignment"), ["dataset"])
    summary_all = _merge_into(out_dir / "summary_mixed.csv", summary_all, names)
    gaps_all = _merge_into(out_dir / "fairness_gap.csv", gaps_all, names)
    summary_all.to_csv(out_dir / "summary_mixed.csv", index=False)
    gaps_all.to_csv(out_dir / "fairness_gap.csv", index=False)
    paired_all = pd.DataFrame()
    if paired:
        paired_all = _merge_into(out_dir / "paired_vs_baseline.csv",
                                 _first(pd.concat(paired), ["dataset"]), names)
        paired_all.to_csv(out_dir / "paired_vs_baseline.csv", index=False)
    return summary_all, gaps_all, paired_all


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate the matching algorithms on one or more datasets.",
        epilog="To evaluate a new dataset, first run with --check to validate it, then "
               "run with --mixed-only --seeds 5 to see how long it takes.")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    help="folder names under --data-root or paths to dataset folders "
                         "(default: the four bundled datasets)")
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                    help=f"number of random seeds (default: {DEFAULT_SEEDS}; use 5 for a quick run)")
    ap.add_argument("-k", type=int, default=DEFAULT_K, help="length of each recommendation list")
    ap.add_argument("--algorithms", nargs="+", choices=list(ALGORITHMS), default=None,
                    help="evaluate only these algorithms (default: all of them)")
    ap.add_argument("--mixed-only", action="store_true",
                    help="skip the runs where every student has the same profile")
    ap.add_argument("--no-hangout-ablation", action="store_true",
                    help="skip the rerun with planted hangouts dropped")
    ap.add_argument("--check", action="store_true",
                    help="validate the datasets and print their sizes without evaluating")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_DIR.parent)
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    try:
        datasets = [resolve_dataset(d, args.data_root) for d in args.datasets]
        if args.check:
            for name, folder in datasets:
                info = validate_dataset(folder)
                print(f"{name} ({folder}) is ready to evaluate.")
                for key, value in info.items():
                    print(f"  {key.replace('_', ' ')}: {value}")
            return
        summary_all, gaps_all, paired_all = evaluate_datasets(
            datasets, args.out_dir, args.seeds, args.k, args.algorithms, args.mixed_only,
            not args.no_hangout_ablation, progress=True)
    except DatasetError as e:
        sys.exit(f"error: {e}")

    # The console shows the headline view: mixed profiles, planted hangouts
    # kept, all students together, for every dataset in the combined tables.
    kept_all = summary_all[(summary_all["shared_events"] == "kept")
                           & (summary_all["profile"] == "ALL")]
    print(f"\nMixed profiles, planted hangouts kept, k={args.k}, "
          f"mean ± 95% CI over seeds.")
    _print_grid(kept_all, "recall", "Recall@k")
    _print_grid(kept_all, "fidelity", "Fidelity")
    for b in BASELINES:
        if paired_all.empty or b not in set(paired_all["baseline"]):
            continue
        _print_grid(paired_all[(paired_all["shared_events"] == "kept")
                               & (paired_all["profile"] == "ALL")
                               & (paired_all["baseline"] == b)],
                    "recall", f"Recall@k difference from {b}, paired by seed, with the "
                    "95% interval from resampling students", students=True)
    _print_grid(gaps_all[gaps_all["shared_events"] == "kept"], "recall",
                f"Fairness gap in recall@k ({PROFILE_NAMES[0]} minus {PROFILE_NAMES[-1]}), "
                "with the 95% interval from resampling students", students=True)
    print(f"\nFull tables are in {args.out_dir}/")


if __name__ == "__main__":
    main()
