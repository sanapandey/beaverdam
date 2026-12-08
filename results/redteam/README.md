# Venue-hour inference probe results

These tables come from `python -m beaverdam.redteam --datasets prelim v2_weak
v2_medium v2_strong --seeds 20 --attackers-per-seed 2
--probes-per-category 8`. Each seed assigns 25 students to each privacy
profile and chooses two attacker accounts. Each attacker probes up to eight
synthetic slots per shareable category. The reported target/probe counts are
repeated observations of the same 100 synthetic students; confidence intervals
describe variation across seeds, not uncertainty about real users.

## Main result

The `isolate` attack uses a one-slot attacker history. A positive score is then
possible only if the target both visited and disclosed that slot. For the
selected slots, at most 10 eligible students visited any one slot, so the
top-10 list includes every eligible visitor. Across all four datasets and all
three algorithms, this gave **100% TPR and 0% FPR for disclosed visits** and
**0% TPR and 0% FPR for withheld visits**. This is a serious disclosure of
*shared* venue-hour visits through recommendation IDs, even though the API
does not reveal raw check-ins or scores. It does not show an inference of
withheld visits.

The `append` attack keeps the attacker's existing history and adds one slot.
It is less effective because a target must cross the top-10 boundary to be
flagged. On `v2_strong`:

| Algorithm | Target category | TPR | FPR | TPR − FPR (95% CI half-width) |
|---|---|---:|---:|---:|
| Overlap reference | Disclosed | 2.96% | 0.05% | 2.91% ± 0.74% |
| Gap-aware | Disclosed | 2.82% | 0.13% | 2.69% ± 0.70% |
| Normalized gap-aware | Disclosed | 3.20% | 0.15% | 3.05% ± 0.91% |
| Overlap reference | Withheld | 0.00% | 0.04% | −0.04% ± 0.08% |
| Gap-aware | Withheld | 0.08% | 0.09% | −0.01% ± 0.06% |
| Normalized gap-aware | Withheld | 0.28% | 0.20% | 0.08% ± 0.24% |

The new `paired_vs_baseline.csv` tables compare each algorithm's attack rates
with the overlap reference within the same seed, attacker accounts, and probe
slots. On `v2_strong`, the added-visit attack advantage (TPR minus FPR) differed
from overlap by −0.21 ± 1.04 percentage points for gap-aware and +0.14 ± 0.90
points for normalized gap-aware. Neither comparison shows a clear difference.
The single-slot attack had identical outcomes under all three algorithms.

Small nonzero flags for withheld visits in `append` come from changes in the
other candidates' rankings; the target's withheld visit cannot enter its pair
score. None of the withheld-category advantages in this table has a 95%
interval excluding zero. The probe does not test statistical inference from
correlated public behavior, outside information, collusion, score access, or
the proposal's unimplemented output policies.

## Comparing quality and exposure

The existing quality evaluation on `v2_strong` with mixed profiles and kept
hangouts gives this quality and exposure comparison for gap-aware matching:

| Target profile | Shared categories | Recall@10 | Withheld categories tested by the isolate probe |
|---|---|---:|---|
| P1 | Academic, study, dining, gym | 0.183 | None; leisure cannot be probed |
| P2 | Academic, study, gym | 0.160 | Dining: 0% detected |
| P3 | Academic, study | 0.169 | Dining, gym: 0% detected |
| P4 | Academic | 0.139 | Study, dining, gym: 0% detected |

P4 shares only academic visits and has lower recall than P1. P1 shares more
and gets higher recall, but its disclosed visits can be recovered by the
isolate attack. The category and profile breakdown is in
`v2_strong/summary.csv`; the same results for the other datasets are in their
folders.

The attack does not probe leisure, because all allowed profiles withhold it,
including the attacker's most permissive profile. The probe slots are chosen
using synthetic population prevalence, which favors the attacker; a random
venue-hour query would often have no visitor to identify.
