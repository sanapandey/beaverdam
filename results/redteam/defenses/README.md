# Defenses against output-only probing

Produced by `python -m beaverdam.defenses --seeds 20` (all four datasets; about
2 minutes on 8 laptop cores). `campus2000/` holds the same tables for the
2,000-student dataset, from `--datasets campus2000 --seeds 5`. Each seed uses the same friendship split and
mixed profile assignment as `redteam.py` and `attacks.py`. The ± values are 95%
confidence-interval half-widths across the 20 seeds. Headline numbers are for
`v2_strong` and gap-aware matching unless stated otherwise.

Files:

- `quality.csv`: recall@10 and precision@10 under each defense, by profile,
  plus `recall_change`, the paired (same-seed) difference from no defense.
- `attack.csv`: the sweep attack (one probe per shareable slot, 537 slots)
  under each defense, as written (`isolate`) and adapted to the defense
  (`adaptive`), with queries and accounts used.
- `output_policy.csv`: the add-one-visit probe when the attacker sees IDs only,
  strong/moderate/weak labels, labels with jitter, or exact scores.
- `label_calibration.csv`: the label cutoffs θ1, θ2 and how often each label is
  a real friend on held-out edges.

## 1. Cost and protection of each defense

| Defense | Recall@10 (change, paired) | Sweep, as written | Sweep, adapted | What the adapted attacker needs |
|---|---:|---:|---:|---|
| None | 16.4% ± 1.1% | 66.0% | n/a | 1 account, 537 queries |
| Score jitter (σ = 0.25) | 13.5% (−2.9 ± 1.3 pts) | 66.0% | **84.1%** | repeat each query in 5 batches |
| Minimum history (10 visits) | 16.4% (0) | 0% | 66.0% | pad with check-ins at empty venue-hours |
| Crowd threshold (slot needs 11 visitors) | 14.2% (−2.1 ± 0.9 pts) | 29.1% | 66.0% | up to 11 accounts per probe |
| Minimum overlap 2 | 16.4% (0) | 0% | 39.0% | probe a slot plus the same hour on another day |
| Minimum overlap 3 | 16.4% (0) | 0% | 26.6% | same, 3 days |
| Minimum overlap 5 | 16.4% (0) | 0% | 10.5% | same, 5 days |
| Minimum overlap 8 | 16.0% (−0.4 ± 0.2 pts) | 0% | 2.9% | same, 8 days |
| Minimum overlap 5, classes not counted* | 16.0% (−0.4 ± 1.0 pts) | 0% | 10.3% | same, 5 days |

\* For a pair that also shares a non-academic category, class co-attendance does
not count towards the threshold. This variant was added after the targeted
attacks in `../clever/` broke plain minimum overlap.

"Sweep" is the share of all shared visits the attacker recovers. Every attack
had 0% false alarms and recovered 0% of withheld visits under every defense.

Findings:

- **Jitter makes things worse.** It does not change who appears for a one-slot
  probe, because every visitor's score is still positive. On crowded slots,
  redrawing the noise each batch shows different visitors, so repeating the
  query recovers *more* (84% vs 66%). It also costs about 3 points of recall.
  The same holds for all three algorithms (overlap: 75.7%, adjusted: 82.6%).
- **Minimum history alone does nothing.** It blocks the one-slot probe, but
  check-ins at venue-hours nobody visits pad the history without adding any
  competitors to the list.
- **A crowd threshold is costly and bypassable.** It drops the rare slots that
  carry friend routines (recall −2.1 points, −4.5 for P1 students), and 11
  colluding accounts restore the full attack. MIT authentication makes that
  harder but does not prevent it.
- **Minimum overlap is the one that works against an attacker who knows
  nothing about the target**, but see `../clever/README.md`: an attacker who
  knows a few of the target's class times uses them as anchors and defeats it
  completely. The "classes not counted" variant fixes that for private
  categories.
- **Minimum overlap is free.** Every pair the recommender shows
  already shares at least 6 visits, so requiring 2–5 costs no recall at all on
  any dataset. The attacker must then probe whole routines (the same
  venue and hour on m days) and only learns about students who visited all of
  them. At m = 5 the adapted sweep recovers 10.5% of shared visits (11.0–13.6%
  on the other datasets); at m = 8 it recovers 2.9%, for a recall cost of 0.4
  points that falls mostly on P4 students (−1.5 ± 0.8).
- Results are nearly identical on all four datasets (see `attack.csv`) and for
  all three algorithms. Recall costs are smaller on `prelim` and `v2_weak`.

The adapted attacks are a lower bound on a determined attacker. For example,
under minimum overlap an attacker could probe other combinations of slots.

## 2. What it costs the attacker in time

The design recomputes recommendations in batches every *D* days, so each
account sees one new list per batch. A full sweep needs 537 probe queries.

| Attacker | No batching | Daily batches | Weekly batches |
|---|---:|---:|---:|
| 1 account | minutes | 537 days | about 10 years |
| 5 colluding accounts | minutes | 108 days | about 2 years |
| 1 account, one semester (~100 days, daily) | n/a | 19% of slots, about 12% of shared visits | n/a |

With daily batching, one account sweeps about a fifth of campus in a semester.
Targeting is cheaper: to check one known routine, the attacker needs one query.
Batching slows a sweep but does not stop a targeted probe.

## 3. Output policy: IDs, labels, or exact scores

These numbers are for the add-one-visit probe on shared visits (`v2_strong`, gap-aware). The attacker
compares their list before and after.

| What the attacker sees | Visits found | False alarms | Advantage |
|---|---:|---:|---:|
| IDs only | 2.8% | 0.11% | 2.7 ± 0.7 pts |
| Labels (θ at terciles) | 3.5% | 0.11% | 3.4 ± 0.9 pts |
| Labels with jitter (σ = 0.1) | 4.2% | 1.27% | 3.0 ± 0.8 pts |
| Exact scores | 10.5% | 0.11% | 10.4 ± 1.7 pts |

Exact scores roughly quadruple what this probe learns (overlap: 10.3% vs
3.0%). Labels leak only slightly more than IDs. Jitter on labels mostly adds
false alarms. Withheld visits stay at chance under every policy. For adjusted
gap-aware, exact scores also produce 4.1% false alarms, because one attacker
edit shifts the population baseline μ(M) for everyone. Coarse output matters
for this probe, but not for the one-slot probe, which needs only IDs.

## 4. Do the labels mean anything?

The cutoffs θ1 and θ2 are the terciles of the scores honest students are shown
(gap-aware on `v2_strong`: θ1 = 0.24, θ2 = 0.32). On held-out friendships, the
share of each label that is a real friend is:

| Algorithm | Weak | Moderate | Strong |
|---|---:|---:|---:|
| Basic overlap | 6.2% | 6.7% | 3.7% |
| Gap-aware | 6.2% | 5.9% | 6.8% |
| Adjusted gap-aware | 5.1% | 6.4% | 6.8% |

Within a top-10 list, a "strong" label is barely more likely to be a friend
than a "weak" one. For basic overlap it is *less* likely. The labels are safe
to show, but on this data they do not tell students which matches are better.

## 5. At campus scale (`campus2000/`, 2,000 students, 5 seeds)

Recall@10 is much lower at this scale (2.5% for gap-aware vs 16.4% on
`v2_strong`), because each student's roughly 9 friends are hidden among 1,999
others. A random top-10 list would find 0.5%. Slots are also far more crowded
(median 33 visitors per venue-hour, versus about 5 at 100 students), which
changes the attacks.

| Defense | Recall@10 change | Sweep, as written | Sweep, adapted |
|---|---:|---:|---:|
| None | 2.5% (baseline) | 21.3% | n/a |
| Score jitter (σ = 0.25) | −0.55 ± 0.20 pts (−22%) | 21.3% | **50.7%** |
| Minimum history 10 | 0 | 0% | 21.3% |
| Crowd threshold 11 | −0.04 ± 0.06 pts | 17.6% | 21.3% (11 accounts) |
| Minimum overlap 2 / 3 / 5 / 8 | 0 / 0 / 0 / 0.00 pts | 0% | 11.1% / 7.6% / 4.6% / 2.0% |
| Minimum overlap 5, classes not counted | −0.02 ± 0.10 pts | 0% | 3.9% |

- One account checking every slot alone recovers 21% of shared visits (the
  sweep needs 1,884 queries). Crowding protects lectures (10% recovered) much
  more than the gym (72%) or dining (40%).
- Jitter is even more harmful here: repeating each query over five batches
  more than doubles what the attacker recovers, while costing a fifth of the
  recall.
- The crowd threshold is nearly free at this scale, because most slots already
  have more than 11 visitors, but for the same reason it protects little.
- The ordering of defenses is the same as on the small datasets, and the three
  algorithms leak identically except under jitter (overlap 39%, gap-aware 51%).
- **Output policy.** At this scale the add-one-visit probe finds under 1.2% of
  visits under every output policy, and none of the differences between IDs,
  labels and exact scores is clear (all 95% intervals overlap).
- **Labels.** As on the small datasets, a "strong" label is barely more likely
  to be a friend than a "weak" one (1.95% vs 1.56% for gap-aware; 1.21% vs
  1.80% for basic overlap).
