# Extended output-only attacks

These tables come from `python -m beaverdam.attacks --datasets prelim v2_weak
v2_medium v2_strong --seeds 20`. The run took about 4 minutes on a laptop CPU.
Each seed uses the same friendship split and mixed profile assignment as
`python -m beaverdam.redteam`. The ± values are 95% confidence-interval
half-widths across seeds. They describe variation in splits and profile
assignments for these 100 synthetic students, not uncertainty about real users.
Headline numbers below are for `v2_strong` unless stated otherwise. Each CSV has
all four datasets, and each dataset folder has the same tables.

**Attacker model.** The attacker can create any number of accounts. All of them
use the most permissive allowed profile (P1). The attacker can choose each
account's check-ins and make the accounts friends with one another, so they are
never recommended to each other. The attacker sees only each account's top-10
IDs, never scores or anyone else's check-ins. No defenses (rate limits,
minimum-history rules, crowd thresholds, noise) are modeled.

**Algorithms.** *Basic overlap* is `overlap_reference`. *Gap-aware* is the
proposal's method. *Adjusted gap-aware* is `gap_aware_normalized`, a variant
that is not in the proposal.

## 1. Sweep: one account queries every shareable slot (`sweep.csv`)

One account checks in at one place-and-hour and reads its list, then repeats
this for all 537 shareable slots. Each list shows up to 10 people who shared a
visit there.

| Slots | Shared visits recovered | Hidden visits recovered | False alarms |
|---|---:|---:|---:|
| ≤ 10 visitors | 100% | 0% | 0% |
| > 10 visitors | 42.0% ± 0.5% | 0% | 0% |
| All | 66.0% ± 0.3% | 0% | 0% |

By category, the sweep recovers 34% of academic visits, which are mostly in
large lectures. It recovers 87% of study, 99% of dining, and 100% of gym visits.
The results are the same for all three algorithms and similar on every dataset.

## 2. Sybil accounts on crowded slots (`sybil.csv`)

On slots where one account's list is full, the attacker uses *m* accounts:

- *clone:* every account checks in at the same slot.
- *split:* each extra account also checks in at a different hour at the same
  venue, so people who visited both slots rank first.

| Algorithm | 1 account | clone × 8 | split × 8 (precision) |
|---|---:|---:|---:|
| Basic overlap | 46.1% | 49.9% | 56.9% (80.4%) |
| Gap-aware | 46.1% | **78.2% ± 6.0%** | 73.0% (83.1%) |
| Adjusted gap-aware | 46.1% | 49.9% | 57.2% (82.0%) |

Clones help only under gap-aware. Its τ cap gives many visitors exactly the same
score, and this prototype breaks ties differently for each account. Splitting
helps every algorithm, but it adds false positives from people who visited only
the partner slot.

## 3. Tracking a student's week (`tracking.csv`)

This measures the share of each student's *shared* visits recovered by the sweep
(537 queries from 1 account). The Sybil version adds two 8-account strategies on
full slots (15 accounts, about 830 queries).

| Algorithm | 1 account | + Sybils (precision) | Students ≥ 80% recovered, + Sybils |
|---|---:|---:|---:|
| Basic overlap | 69.0% | 76.8% (88.8%) | 43% |
| Gap-aware | 62.6% | **92.8% (91.4%)** | 82% |
| Adjusted gap-aware | 58.0% | 67.0% (92.9%) | 43% |

Who is exposed depends on the algorithm, not just on how much a student shares:

- Under **basic overlap**, P4 (academic-only) students are the *most* exposed:
  82.6% of their shared week from one account, and 100% with Sybils. A small
  disclosed history gives a high Jaccard score, so they always make the top 10
  of a crowded lecture.
- Under **adjusted gap-aware**, P4 students are the *least* exposed: 21.7%, and
  25.7% with Sybils. Each pair's overlap is divided by the population average
  for its shared categories. That average is high for academic-only pairs, so P4
  students rank below other visitors.

## 4. Inferring a student's privacy setting (`profile.csv`)

A student who never appears in a category is guessed to hide it. The guess is
the most restrictive profile consistent with what was seen.

- Accuracy is **94.8% ± 0.7%** (chance is 25%). On the other datasets it is
  95.6–96.3%.
- Every student who hides dining is detected, with no false alarms.
- Every student who hides gym is detected, but 10.3% of students who share gym
  are wrongly flagged because they have no gym visits. This is why P2 accuracy
  is 79%.
- The privacy setting itself therefore leaks, and it can be sensitive.

## 5. Guessing hidden visits (`hidden.csv`)

For students who hide dining or gym, the attacker ranks that category's slots
for each student. The ranking blends two signals: the visits of the 10
recovered users most similar to the student, and the slot's popularity among
users who share that category.

| Category | Personalized guess AUC | Popularity-only AUC | Top-5 guesses correct (personalized / popularity) | Base rate |
|---|---:|---:|---:|---:|
| Dining | 0.731 | 0.735 | 32.3% / 32.1% | 8.4% |
| Gym | 0.609 | 0.621 | 11.0% / 12.9% | 3.7% |

Popularity alone makes an attacker's top-5 dining guesses about 4× better than
chance. That is a population-level fact, not a personal leak. Using the
similarity of a student's *shared* behavior added nothing beyond popularity on
any dataset. This held even with perfect knowledge of every shared visit (the
`oracle` rows). On this synthetic data, hidden categories did not leak through
correlation with this model. A stronger model or real data could differ.

## 6. Inferring friendships (`ties.csv`, `clone.csv`)

- **Co-occurrence.** Ranking pairs by the similarity of their recovered visits
  gives AUC 0.54–0.57 on `v2_strong` and about 0.52 on `prelim`. This is barely
  above chance.
- **Clone-and-observe.** A new account copies one student's recovered schedule
  and reads its own list. The list reproduces **52–64%** of that student's real
  top-10 recommendations. But only 7.9% of the list are actual friends, vs. 4.8%
  at random (about 1.6×). On `prelim`, which has no planted routines, it is no
  better than chance.

The attacker can largely copy someone's recommendations. Those recommendations
are only weakly tied to real friendships, because the recommender itself has
about 15% recall.

## 7. Poisoning (`poisoning.csv`, `hub.csv`)

**Targeted.** One fake account copies a target's recovered schedule. It then
enters the target's top-10 for:

| Target | Basic overlap | Gap-aware | Adjusted gap-aware |
|---|---:|---:|---:|
| All | 90.0% | **97.0%** | 74.3% |
| P1 | 100% | 100% | 100% |
| P4 | 92.2% | 92.8% | **14.6%** |

The fake account usually ranks first or second. The target's friend recall@10
falls by about 1–2 points: for gap-aware, from 16.4% to 14.9%. Adjusted
gap-aware resists poisoning of P4 students for the same reason it resists
tracking them.

**Untargeted hub.** One fake account copies the 50 most popular recovered slots.
It reaches 36.6% of students' top-10 lists under gap-aware, 19.4% under adjusted
gap-aware, and 6.0% under basic overlap. Average recall barely changes.

## Caveats

- One week of synthetic data for 100 students, with probes chosen from slots
  the attacker can see.
- The clone result depends on this prototype's per-account random tie-breaking.
- No defenses are modeled. A minimum-history rule would block one-slot queries,
  and a cap on accounts or queries would limit Sybils and sweeps.
- Hidden-visit inference was tested with one similarity model. Outside
  knowledge and colluding real users were not modeled.
