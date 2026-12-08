## Matching quality at different privacy settings

We tested how well BeaverDam recommends friends when students share different amounts of location information. The tests use one week of simulated activity for 100 students and were repeated 20 times. The table compares **three matching methods at each privacy setting**. Each number is the average share of a student's friends found among their top 10 suggestions, called **recall@10**. The ± values show uncertainty across the runs.

| Privacy setting | Visits hidden | Basic overlap | Gap-aware | Adjusted gap-aware |
|---|---:|---:|---:|---:|
| P1: hides leisure | 4.1% | 17.9% ± 2.0% | 18.3% ± 1.9% | 17.9% ± 1.9% |
| P2: also hides dining | 36.4% | 14.3% ± 2.1% | 16.0% ± 2.5% | 16.2% ± 2.4% |
| P3: also hides gym | 41.4% | 14.0% ± 2.0% | 16.9% ± 2.1% | 17.0% ± 2.1% |
| P4: shares class visits only | 72.6% | 10.6% ± 2.1% | 13.9% ± 1.7% | 13.8% ± 1.7% |

These are results from the dataset with the strongest shared routines between friends, with students using a mix of privacy settings. All settings hide leisure. Basic overlap compares the check-ins users chose to share; gap-aware compares only types of places both students share; adjusted gap-aware also accounts for differences between those place types.

The two gap-aware methods helped most when students shared less information. For P4, they found about 13.9% of friends, compared with 10.6% for basic overlap. Match quality did not decline evenly from one privacy setting to the next: P2 and P3 performed similarly, while P4 had the clearest drop. On datasets where friends shared fewer routines, this pattern changed, so we cannot claim that hiding more always causes worse matches.

## Simulating a malicious user

We also tested what a student could learn about other people by changing their own check-ins. The attacker could see only their own top 10 recommendations. They could not see another student's location history or the scores behind the recommendations.

We tried two approaches. First, the attacker replaced their check-in history with a single visit to a chosen place at a chosen hour, then looked at who was recommended. Second, they kept their usual history, added one visit, and looked for people newly appearing in the list.

The single-visit approach correctly identified **every tested visit that the other student had chosen to share**, with no incorrect guesses. It identified **none of the visits in categories the student had hidden**. This held across all four datasets and all three matching methods. The tested places and times were relatively uncrowded and chosen to favor the attacker, so “every tested visit” does not mean every visit in the dataset.

Adding one visit to a normal history was much less effective. The table compares the three methods on the strongest-routine dataset. Each cell shows the percentage of real visits found, followed by the percentage of non-visits incorrectly flagged.

| Matching method | Shared category: found / false alarm | Hidden category: found / false alarm |
|---|---:|---:|
| Basic overlap | 2.96% / 0.05% | 0.00% / 0.04% |
| Gap-aware | 2.82% / 0.13% | 0.08% / 0.09% |
| Adjusted gap-aware | 3.20% / 0.15% | 0.28% / 0.20% |

For hidden categories, none of the methods found visits more reliably than they made false alarms. The small differences between methods in this table were not clear in a comparison that used the same attacker accounts and places for each method.

These results show that hidden categories resisted this direct test, but shared visits can be revealed through recommendations if someone can fake their own check-ins and ask repeated questions. The data is simulated, and we have not tested whether someone could infer hidden visits from other shared behavior, outside knowledge, or multiple accounts.

## Compute

The prototype runs locally on a CPU using Python, NumPy, Pandas, and SciPy; it does not require a GPU or cloud service. Each dataset has 100 students and about 620 place-and-hour combinations. The main visit table and pairwise score table are small, so we can repeat the experiments across many privacy settings and random splits. A full matching evaluation covering four datasets and 20 runs per dataset took about 33 seconds in our local test. This shows the experiments are inexpensive to reproduce at their current size. It does not establish how fast the system would be for a whole campus: comparing every pair of users becomes more costly as the number of users grows.

## System evaluation and why we chose it

The app would show up to 10 recommendations, so we measured how many real friends appeared in those lists, how many recommendations were friends, and how much the lists changed when users hid information. We tested the three matching methods on the same friendship splits and privacy settings so their results could be compared fairly. We also tested datasets with different amounts of shared routine signal and repeated the evaluation with planted hangouts removed to see whether those events drove the results. The malicious-user tests ask a separate question: whether recommendation lists reveal another student's visits. We counted both correct guesses and false alarms. These tests cover matching usefulness and direct privacy leakage in this prototype; one week of simulated data cannot establish how either would behave with real students over time.
