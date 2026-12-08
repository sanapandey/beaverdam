# Privacy versus matching quality

Run `python -m beaverdam.tradeoff` to reproduce
[`privacy_quality.csv`](privacy_quality.csv). The analysis covers all four
synthetic datasets, three matching algorithms, and four sharing profiles. It
uses the committed 20-seed quality and red-team evaluations, with planted
hangouts kept. `mixed` means students have a mixture of profiles; `all_same`
means every student has the profile in the row.

We use three distinct privacy measures:

- **Hidden visit fraction** is the mean, across the 100 students, of the
  fraction of each student's observed venue-hour visits in withheld categories.
  Each profile is applied to every student when calculating this fraction, so
  profiles are compared on the same underlying visits.
- **Potential one-slot exposure** is the fraction of all visits that fall in a
  shared category and a slot visited by at most 10 students. A non-friend
  attacker who can submit a one-slot check-in and enumerate these slots can
  fit all eligible visitors in a top-10 list under the current algorithms.
  Crowded slots are not counted, even though some may also leak. This measures
  an attack opportunity in the fixed dataset, not the observed success of a
  limited-query attacker.
- **Selected probe detection** is the fraction of true visits identified in
  the earlier `isolate` attack's selected venue-hours. It is measured only in
  mixed-profile runs. Those venue-hours were selected using synthetic
  population prevalence and exclude leisure, so this percentage is not an
  estimate for a random visit.

## Gap-aware matching on the strongest routine dataset

| Profile | Visits hidden | Potential one-slot exposure | Mixed recall@10 | All-same recall@10 | Selected probe detection |
|---|---:|---:|---:|---:|---:|
| P1: shares academic, study, dining, gym | 4.1% | 28.5% | 18.3% ± 1.9% | 19.4% ± 0.6% | 100.0% |
| P2: also hides dining | 36.4% | 18.0% | 16.0% ± 2.5% | 19.2% ± 0.7% | 75.5% |
| P3: also hides gym | 41.4% | 14.1% | 16.9% ± 2.1% | 18.8% ± 0.8% | 50.8% |
| P4: shares academic only | 72.6% | 2.8% | 13.9% ± 1.7% | 13.6% ± 0.8% | 24.8% |

The ± values are 95% confidence interval half-widths across random seeds for
matching recall. The privacy percentages are descriptive measures of this
fixed synthetic population. For P1 through P4, potential one-slot exposure
decreases steadily as more visits are hidden. In mixed runs, the P1–P4 recall
difference is 4.4 ± 2.3 percentage points (paired 95% interval). P2 and P3
have similar recall within the displayed uncertainty. When everyone uses the
same profile, recall stays near 19% for P1–P3, then drops to 13.6% for P4.
Counting hidden categories alone misses their unequal sizes: hiding dining
raises the hidden-visit fraction by about 32 points, while additionally hiding
gym raises it by only about 5 points on this dataset.
The CSV also contains precision and fidelity, which measure recommendation
accuracy and stability in different ways. In the mixed `v2_strong` run, P1 to
P4 precision@10 falls from 7.0% to 5.5%, and fidelity falls from 56.1% to
35.7%. The one-slot exposure values are the same for all three matching
algorithms because a positive one-slot match identifies a shared visit under
each current score rule.

## Dependence on the dataset

The matching side is not a universal monotonic curve. For gap-aware matching
in mixed runs, P1 versus P4 recall@10 is 11.0% versus 14.1% on `prelim`,
10.4% versus 14.0% on `v2_weak`, 16.1% versus 13.9% on `v2_medium`, and
18.3% versus 13.9% on `v2_strong`. The added friend routines make the shared
dining and study data more useful on the stronger datasets. The privacy
opportunity declines with withholding in every dataset because fewer visit
categories can contribute to a one-slot match.

These datasets contain the same 100 synthetic students over one week, with
different amounts of planted routine signal. The confidence intervals capture
random friendship splits and, in mixed runs, profile assignments; they do not
capture variation across real
populations. The attack analysis tests direct venue-hour probes and does not
measure inference of withheld visits from correlated shared behavior.
