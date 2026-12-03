# BeaverDam: finding students with similar routines, privately

BeaverDam helps MIT students find other students whose weekly routines overlap
with theirs, such as someone in the same lectures who also studies in the same
library on Monday evenings, even when each student hides some categories of
their routine from the system. This repository implements the part that decides
who is similar to whom. It contains the gap-aware matching method from Section
4.3 of our 6.1850 proposal and four variants of it, and it evaluates them
against two baselines, the overlap reference and a reimplementation of the core
of PAIRS, using the quality metrics from Section 4.5. Everything runs on
synthetic data for 100 students over one week, and a full evaluation takes
about three minutes on a laptop.

## Quickstart

```bash
pip install -e ".[dev]"          # installs numpy, pandas, scipy and pytest
python -m pytest                 # runs the 68 tests in a few seconds
python -m beaverdam.evaluate     # re-runs every experiment and rewrites results/
```

`python -m beaverdam.evaluate --datasets v2_strong --seeds 5` gives a quicker run
on one dataset while you iterate. `python -m beaverdam.synth` rebuilds the v2
datasets from the prelim data, which you only need to do if you change the
generator.

## Evaluating a new dataset

A dataset is a folder of CSV files, and it can live anywhere on disk. Only three
files are required, and extra columns are ignored.

| File | Required columns |
|---|---|
| `students_nodes.csv` | `student_id` |
| `friendships_full.csv` | `student_id_1` and `student_id_2`, with one row per friendship |
| `checkins_full.csv` | `student_id`, `timestamp` (ISO 8601 with the UTC offset, such as `2026-10-05T08:00:00-04:00`), `venue_id`, and `activity_category` (one of `academic`, `study`, `dining`, `gym`, or `leisure`) |

Two inputs are optional. If `checkins_full.csv` has a `quality_flag` column,
only rows flagged `ok` are used. If the folder has an `activities_full.csv` that
marks planted hangouts in a `shared_event_id` column, and the check-ins have an
`event_id` column linking to it, the evaluation also reruns everything with the
hangouts dropped. The prelim dataset has all of these files, so a larger dataset
from the same generator can be used as it is. The data can cover any number of
students. It can also cover several weeks, but each visit is mapped to its hour
of the week, so the same hour in different weeks counts as one slot.

Three commands take a new folder from raw files to results.

```bash
# 1. Validate the folder. Every problem is reported at once, in plain language.
python -m beaverdam.evaluate --check --datasets ~/path/to/big_dataset

# 2. Time a short run. Each seed prints how long it took.
python -m beaverdam.evaluate --datasets ~/path/to/big_dataset --seeds 2 --mixed-only

# 3. Run the full protocol.
python -m beaverdam.evaluate --datasets ~/path/to/big_dataset
```

The results for a folder called `big_dataset` go to `results/big_dataset/`, and
its rows are added to the combined tables in `results/` alongside the bundled
datasets, whose rows are kept. To keep a large run separate from the committed
results, add `--out-dir results_big`. Datasets under `data/` can be named
directly, as in `--datasets v2_strong`, and several datasets can be evaluated
in one command.

Runtime grows with the square of the number of students. The table gives
measured times on a laptop for datasets built by stacking copies of prelim.

| Students | One seed, `--mixed-only --no-hangout-ablation` | 20 seeds, mixed only | 20 seeds, full protocol |
|---|---|---|---|
| 100 | about 0.3 seconds | about 6 seconds | under 1 minute |
| 500 | about 6 seconds | about 2 minutes | about 12 minutes |
| 1,000 | about 27 seconds | about 9 minutes | about 1 hour |

Three options cut the work. `--mixed-only` skips the four runs in which every
student has the same profile, which saves about two thirds of the time but
leaves out the per-profile comparisons in finding 6. `--no-hangout-ablation`
skips the rerun without planted hangouts, which halves the time, and
`--algorithms gap_aware overlap_reference pairs_style` evaluates only the listed
algorithms. Keep `overlap_reference` and `pairs_style` in the list if you want
the paired comparison tables, because those compare every algorithm with them.

If you also want versions of the new dataset in which friends share routines,
like the v2 datasets, run
`python -m beaverdam.synth --src ~/path/to/big_dataset --out-base ~/path/to/big_variants`.
This writes `v2_weak`, `v2_medium`, and `v2_strong` folders under the output
path, and it needs the `activities_full.csv` file.

## What is where

```
beaverdam/
  data.py        loads check-ins and turns them into (venue, hour-of-week) slots
  profiles.py    the four disclosure profiles and the step that removes withheld data
  matching.py    the overlap reference, the gap-aware scorers, and top-k selection
  pairs.py       the PAIRS-style co-occurrence baseline, with optional differential privacy
  evaluate.py    the evaluation protocol, statistics and command-line entry point
  synth.py       builds the v2 datasets by giving friend pairs shared routines
data/            the prelim dataset and three v2 variants (see data/README.md)
results/         summary tables from the last full run (see "Reading the results")
tests/           unit tests, a slow reference implementation, evaluation tests,
                 and an end-to-end test on a new dataset folder
```

## The algorithms

Each student's week becomes a set of slots, where a slot is a venue in a given
hour of the week, such as Maseeh dining hall on Tuesday from 12:00 to 13:00.
Every slot belongs to one category: academic, study, dining, gym, or leisure.
Each student shares some categories and withholds the rest, and withheld slots
are removed before any algorithm sees the data.

The **overlap reference** (`overlap_reference_scores`) scores a pair by the
Jaccard overlap of their visible slots. A withheld slot looks exactly like an
unvisited one, so a student who shares more categories looks less similar to a
student who shares fewer.

The **PAIRS-style baseline** (`pairs_scores` in `pairs.py`) reimplements the
core of PAIRS (Wang, Sinnott and Nepal, 2018), which has no public code. For
each pair it counts co-occurrences, meaning visits to the same venue in the
same hour, and combines two signals. Diversity is the effective number of
distinct venues where the pair meets, and weighted frequency counts their
meetings, with meetings at crowded venues counting for less and meetings
outside weekday working hours counting double. A tuned weight mixes the two.
Like the overlap reference, it treats a withheld slot as an unvisited one.
`pairs_style` runs it without noise, and `pairs_style_dp` adds Laplace noise to
the location entropies and co-occurrence counts with ε = 1 at the level of a
single visit. The module docstring lists every place where it departs from the
paper.

**Gap-aware matching** (`gap_aware_scores`) compares two students only on the
categories both of them share. With Ω_uv as the slots in those shared
categories, J_uv is the Jaccard overlap restricted to Ω_uv, and n_uv is the
number of slots in Ω_uv that either student visited. The score is
J_uv · min(n_uv, τ) / τ, where the second factor down-weights pairs with little
comparable evidence and τ is tuned. The three guarantees from the proposal are
each tested. Withheld data never changes a score, two students hiding the same
category does not make them look similar, and "no shared categories" scores
exactly the same as "no overlap", namely zero.

**Normalized gap-aware** (`gap_aware_normalized_scores`) is 
not in the proposal. Overlaps computed over different category sets are not on
a common scale. Academic-only overlaps average about 0.33, while overlaps across
four categories average about 0.12, so plain gap-aware fills the lists of
students who share a lot with academic-only students. This variant divides each
pair's J_uv by the average J over all pairs who share the same categories, and
then applies the same τ factor. It keeps all three guarantees.

**Gap-aware with diversity** (`gap_aware_diversity_scores`) is also not in the
proposal. It borrows the diversity term from PAIRS, which is the effective
number of distinct venues where two students meet, but counts only meetings in
categories both students share. The score is a tuned mix of that diversity and
the gap-aware score, with both scaled to a maximum of 1, and τ and the mix are
tuned together. `gap_aware_diversity` uses plain gap-aware matching, and
`gap_aware_diversity_normalized` uses the normalized version of both terms. Both
keep all three guarantees.

**Gap-aware with repetition** (`gap_aware_repetition_scores`) is also not in the
proposal. A routine is the same place at the same time on several days, but
slots are keyed by hour of the week, so Monday's lunch and Tuesday's lunch are
different slots and no other method rewards repetition. This variant groups
slots by venue and hour of the day, and a pair earns one repeated meeting for
every day beyond the first on which both were in the same group, so a single
coincidence earns nothing. Each group is weighted by log(N / n), where N is the
number of students who share its category and n is the number who were there
on at least two days, so habitual places like a lecture hall or a dining hall at
noon count for little. Only categories both students share contribute, so it
keeps all three guarantees, and the score is a tuned mix with the gap-aware
score, as for the diversity variant.

## The evaluation

The four disclosure profiles adapt the proposal's ladder to this dataset, which
has no dorm category, so leisure takes the place of dorms. P1 shares everything
except leisure, P2 also withholds dining, P3 also withholds gym, and P4 shares
academic locations only.

Each seed randomly splits the friendships into 20% for tuning τ and 80% for
testing, and it assigns profiles so that about 25 students have each one. Each
algorithm recommends 10 people to every student, excluding friends from the
tuning split. Three metrics are measured. Recall@10 is the fraction of a
student's test friends who appear in their list, and precision@10 is the
fraction of the list who are test friends. Fidelity is the fraction of the list
the student would have received under full information that survives under
their profile. The evaluation also runs each profile on its own, and it runs
everything with and without the 43 planted hangouts in the data.

Every number is a mean over 20 seeds, and the tables give two 95% intervals.
The seed interval (`*_ci95`) varies the friendship split and profile assignment
but always uses the same 100 students. The student interval (`*_student_lo` and
`*_student_hi`) resamples the students themselves, so it also shows how much a
result depends on which 100 students happen to be in the data. The student
interval is wider, and this README only calls a difference clear when its
student interval excludes zero.

## Main results

These numbers come from the committed `results/` folder (mixed profiles, planted
hangouts kept, 20 seeds), and each is shown with its seed interval. Recall@10 at
chance is about 0.10.

| Dataset | Overlap reference | PAIRS-style | PAIRS-style, ε = 1 | Gap-aware | Normalized gap-aware | Gap-aware with diversity | Normalized with diversity | Gap-aware with repetition |
|---|---|---|---|---|---|---|---|---|
| prelim | 0.104 ± 0.009 | 0.131 ± 0.009 | 0.104 ± 0.011 | 0.116 ± 0.008 | 0.114 ± 0.008 | 0.124 ± 0.010 | 0.125 ± 0.009 | 0.106 ± 0.008 |
| v2_weak | 0.113 ± 0.006 | 0.134 ± 0.010 | 0.103 ± 0.011 | 0.124 ± 0.010 | 0.128 ± 0.010 | 0.134 ± 0.009 | 0.131 ± 0.010 | 0.134 ± 0.011 |
| v2_medium | 0.130 ± 0.007 | 0.146 ± 0.009 | 0.107 ± 0.010 | 0.150 ± 0.010 | 0.144 ± 0.009 | 0.149 ± 0.008 | 0.142 ± 0.011 | 0.151 ± 0.011 |
| v2_strong | 0.143 ± 0.008 | 0.151 ± 0.011 | 0.106 ± 0.009 | 0.164 ± 0.011 | 0.163 ± 0.011 | 0.165 ± 0.010 | 0.157 ± 0.013 | 0.167 ± 0.010 |

In short, no single method wins everywhere, and with 100 students most
differences between neighbouring rows are not clear. Gap-aware matching with
diversity is the most reliable, because it is the only method that clearly beats
the overlap reference on all four datasets. Gap-aware matching with repetition
is the most accurate when students share their routines, but on v2_medium and
v2_strong it is one of only two methods, with the overlap reference, that
clearly favour students who share more. The PAIRS-style baseline is competitive without noise and falls to
chance with it. Normalization improves fidelity on the weaker datasets without
changing recall.

In the findings below, the bracketed ranges are student intervals for paired
differences.

1. Gap-aware matching beats the overlap reference on recall on every dataset,
   by 0.01 to 0.02, but the difference is clear only where friends share
   routines strongly enough, at +0.019 [+0.005, +0.035] on v2_medium and
   +0.021 [+0.007, +0.038] on v2_strong. On prelim and v2_weak the student
   intervals include zero.
2. The gain goes almost entirely to students who withhold categories. On every
   dataset, academic-only students have recall of about 0.10 to 0.11 under the
   overlap reference and about 0.14 under gap-aware matching, while students who
   share nearly everything see no change. On v2_strong, the overlap reference's
   recall gap between P1 and P4 students is 0.073 [0.033, 0.118], while gap-aware
   matching's is 0.044 [-0.009, 0.094], which cannot be distinguished from zero.
   On v2_medium and v2_strong, the overlap reference and gap-aware matching
   with repetition are the only methods whose gap is clearly above zero.
3. Plain gap-aware matching keeps less of the full-information list than the
   overlap reference on prelim and v2_weak (fidelity of 0.443 against 0.500 on
   prelim). The normalized variant fixes this (0.515) without losing recall.
4. The PAIRS-style baseline without noise tends to lead where shared routines
   are weak or absent, and gap-aware matching tends to lead as they strengthen,
   but with only 100 students most of these differences are not clear. Gap-aware
   recall minus PAIRS-style recall is -0.015 [-0.032, +0.002] on prelim and
   +0.013 [-0.003, +0.031] on v2_strong. PAIRS-style's strength on prelim comes
   almost entirely from its diversity term. With ε = 1 noise, PAIRS-style recall
   and fidelity both fall to chance on every dataset.
5. Adding diversity to gap-aware matching helps where shared routines are weak.
   It is the only method that clearly beats the overlap reference on all four
   datasets, and PAIRS-style never clearly beats it. The normalized version with
   diversity loses 0.03 to 0.06 fidelity against normalized gap-aware matching
   without a consistent recall gain, so it is not worth keeping.
6. Adding repetition is the strongest method whenever the routines are visible
   to the matcher, but it widens the fairness gap. When every student shares
   the same profile, it adds +0.056 [+0.027, +0.088] recall over gap-aware
   matching for P1 on v2_strong, and about +0.02 to +0.03 for P2 and P3 on
   v2_medium and v2_strong. It adds nothing for P4, because the planted routines
   are in dining and study. In the mixed runs a routine counts only when both
   friends share its category, so the overall gain shrinks to +0.004 on
   v2_strong. That gain goes to P1 students (+0.023 [+0.003, +0.048]), and the
   P1 minus P4 gap grows to 0.079 [0.028, 0.122], as large as the overlap
   reference's. Repetition rewards exactly the information that cautious
   students withhold.
7. The prelim data alone cannot show the benefit of gap-aware matching
   clearly, because friendship is not tied to routines there. That is why the
   v2 datasets exist.

All recall values are low in absolute terms, and that is mostly a property of
the data rather than of the number of students. Even under full information,
plain gap-aware matching places a friend with a planted routine in the top 10
only about 25% of the time on v2_strong. That is because a coupled friend pair
shares a median of 13 slots while strangers share a median of 10, since
strangers attend the same classes and eat in the same dining halls. The small
population mainly limits certainty. Resolving differences of 0.005 in recall
would take roughly 400 to 1,100 students.

## Reading the results

| File | Contents |
|---|---|
| `results/summary_mixed.csv` | This has the mean, seed interval, and student interval of every metric for each dataset, algorithm, profile, and hangout setting, along with the parameter values tuning chose. Rows with `profile` set to `ALL` cover every student. |
| `results/paired_vs_baseline.csv` | This has each algorithm's difference from each baseline (the `baseline` column is either `overlap_reference` or `pairs_style`), paired by seed, with both intervals and how many seeds favoured it. A difference is clear when its student interval (`*_student_lo` to `*_student_hi`) excludes zero. |
| `results/fairness_gap.csv` | This has the P1 minus P4 difference in each metric, with both intervals. A positive value means students who share more get better recommendations. |
| `results/<dataset>/` | This has the same tables for one dataset, including the runs where every student has the same profile. |
| `results/<dataset>/per_user.csv` | This has the raw per-student rows. It is not committed, but running the evaluation recreates it. |

## Common tasks

**Adding an algorithm.** Write a function that returns an n × n score matrix
from the disclosed visit matrix, and register it in `ALGORITHMS` at the top of
`evaluate.py` as an `Algorithm` whose score function takes
`(X_disclosed, data, shares, param, rng)`. Give it a grid of parameter values
if it has a parameter to tune. It will then appear in every table. Adding a literal reference version to `tests/test_reference.py` is
the easiest way to make sure the fast version is right.

**Changing the disclosure profiles.** Edit `PROFILES` in `profiles.py`. The
fairness gap always compares the first profile with the last one.

**Adding a dataset.** See "Evaluating a new dataset" above. A folder can be passed
by path, or placed under `data/` and passed by name.

## Decisions worth knowing about

Slots are built from the GPS check-ins rather than the clean schedule, because
that is what a deployed app would see, and the 59 pings flagged as physically
implausible are dropped. Category is part of the slot key, because three cafes
are logged as dining on some visits and leisure on others. As a result, 16 cafe
venue-hours appear under both labels, and two students recorded under different
labels there are not counted as co-located.

There is only one week of data, so the proposal's split by weeks is replaced by
a split of friendship edges. Neither algorithm uses friendships as input, so the
split only affects tuning and scoring.

Each algorithm's parameter is tuned on the same tuning friendships, and the
chosen values are in the `params_chosen` column of the summary tables. For the
noisy PAIRS-style variant, the noise is drawn once per seed and reused for
tuning and testing, as a server would release one noisy profile, while the
full-information list used for fidelity gets an independent draw.

Tuning τ mostly chooses between two behaviours. Any τ smaller than a pair's
n_uv leaves the score equal to plain Jaccard, while a large τ turns it into a
count of shared slots. For plain gap-aware matching, tuning picks τ = 1 in about
half of the prelim seeds, and it picks 32 to 128 in 19 of the 20 v2_strong seeds.

The planted hangouts carry little signal. Each is a single 45-minute visit, 28 of
the 43 are in leisure or dining, which most profiles withhold, and keeping or
dropping them barely changes any result.

The privacy attacks from Section 4.4, the exact and category output policies
from Section 4.2, and the MDyGSI baseline are not implemented in this
repository yet.
