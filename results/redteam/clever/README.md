# Targeted attacks on the minimum-overlap defense

Produced by `python -m beaverdam.clever`. The small datasets use 20 seeds:
`--datasets prelim v2_weak v2_medium v2_strong --seeds 20`, about 6 minutes.
`campus2000/` uses 5 seeds, about 7 minutes. Each seed picks 10 target students per sharing
profile (40 in all) and attacks each of them under every defense and
algorithm. The ± values are 95% confidence-interval half-widths across seeds.

Files: `anchored.csv` and `halving.csv` summarize the two attacks by defense,
algorithm, and whether the target shares the probed category.
`halving_by_category.csv` breaks group testing down by category. The `*_raw.csv`
files have one row per target and category.

## Attacker model

The `defenses.py` sweeps assume an attacker who knows nothing about anyone.
Here the attacker targets one student and knows some of the target's class
meetings. That is realistic: a classmate, or anyone who can see a course
schedule, knows when the target is in lecture or recitation. As before, the
attacker sees only their own account's top-10 IDs.

- **Anchored probe.** The attacker checks in at m − 1 of the target's classes
  (the least crowded ones) plus one probe slot. Under a minimum overlap of m,
  the target already shares m − 1 slots with the attacker, so the target
  appears exactly when they also visited the probe slot. With no defense there
  are no anchors, and the probe slot is checked in alone.
- **Halving (group testing).** The same anchors plus a group of 16 candidate
  slots. When the target appears, the attacker splits the group in half and
  repeats until single slots remain. Every slot of a category is covered in
  groups.
- **Private overlap** is a new defense variant (`min_overlap_5_private` in
  `defenses.py`). Class co-attendance does not count towards the threshold for
  a pair that also shares a non-academic category. Class times are close to
  public, so this removes the anchors.

## Results

Each cell is the share of the target's shared visits the attack confirms. False
alarms were 0% in every cell, and withheld visits were never found. The rows
are for gap-aware matching; basic overlap and adjusted gap-aware are within
about one point for the anchored probe and within five points for halving.

| Defense | Anchored, v2_strong | Anchored, campus2000 | Halving, v2_strong | Halving, campus2000 | Recall cost (v2_strong / campus2000) |
|---|---:|---:|---:|---:|---:|
| None | 65.4% | 20.0% | 18.0% | 0.3% | n/a |
| Minimum overlap 3 | 98.9% | 100% | 67.7% | 63.0% | 0 / 0 |
| Minimum overlap 5 | 99.2% | 100% | 80.1% | 97.5% | 0 / 0 |
| Minimum overlap 8 | 99.3% | 100% | 86.4% | 99.8% | −0.4 / 0.0 pts |
| Minimum overlap 5, private | 11.2% | 12.5% | 8.8% | 10.0% | −0.4 ± 1.0 / −0.0 ± 0.1 pts |

The anchored probe gives the same results on all four small datasets (within
1 point). By target profile under private overlap (`anchored_raw.csv`):
P1–P3 targets 0%, P4 targets 100%. P4 students share only academic visits, and
their class schedule is what the attacker started with.

Findings:

- **The minimum-overlap defense helps a targeted attacker.** Without a
  defense, the probe is lost in crowded slots (65% found at 100 students, 20%
  at 2,000). With a threshold, the anchors filter out everyone except the
  target, so a single query confirms a visit almost every time. A larger m
  does not help, because the attacker simply uses more classes as anchors.
- **Group testing makes it cheap.** On campus2000, halving under a minimum
  overlap of 5 or 8 recovers 97–100% of a target's shared visits in a category
  while using about 27% of the queries that probing every slot would need
  (about 115 queries per category instead of about 430). Without a defense it
  finds almost nothing, because groups of 16 slots attract crowds.
- **Private overlap closes the hole for private categories** at no measurable
  recall cost. An attacker would now need m − 1 of the target's private
  visits, such as their meals, before learning more.
- **Hidden visits stay hidden.** No attack found a withheld visit in any
  configuration, because withheld data never reaches the server.

## Limits

The attacker is assumed to know the target's academic schedule. Under private
overlap, an attacker who already knows several of a target's private visits
could anchor on those instead, which is not tested. Queries are counted, but
no rate limit or batching delay is modeled; at daily recomputation, about 115
queries per category means about four months per target category for one
account.
