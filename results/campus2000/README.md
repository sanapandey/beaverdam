# Matching quality on the 2,000-student dataset

Produced by `python -m beaverdam.evaluate --datasets campus2000 --seeds 5
--mixed-only` (about 30 minutes on a laptop). Each seed takes 2-3 minutes for all eight algorithms. The
dataset is described in `data/README.md`. Mixed profiles only, with about 500
students per profile. The ± values are 95% intervals across 5 seeds.

| Algorithm | Recall@10 | Precision@10 | Fidelity |
|---|---:|---:|---:|
| Basic overlap | 2.18% ± 0.17% | 1.54% | 19.5% |
| Gap-aware | 2.51% ± 0.17% | 1.76% | 20.6% |
| Adjusted gap-aware | 2.40% ± 0.22% | 1.70% | 19.7% |
| PAIRS-style | 2.50% ± 0.19% | 1.72% | 17.9% |
| PAIRS-style with DP (ε = 1) | 0.50% ± 0.10% | 0.39% | 0.5% |
| Random top-10 (expected) | 0.50% | 0.37% | n/a |

- Recall is low because each student's roughly 9 friends are among 1,999
  others; relative to random, gap-aware finds 5× as many friends (at 100
  students the ratio is about 1.6×).
- Gap-aware beats basic overlap by 0.3 points (paired 95% interval from
  resampling students: +0.2 to +0.5), the same direction as on the small
  datasets. It is level with PAIRS-style (−0.2 to +0.2).
- **Differential privacy at ε = 1 is exactly random at this scale**, as on
  the small datasets.
- By profile (gap-aware): P1 2.91%, P2 2.56%, P3 2.65%, P4 1.94%. The P1 − P4
  gap is 1.0 points for gap-aware vs 1.2 for basic overlap (`fairness_gap.csv`);
  relative to the recall level, P4 students lose a third of their matches.
- The "hangouts dropped" rows match the "kept" rows exactly, because every
  planted hangout in this dataset is at a café (leisure), which all four
  profiles withhold. The ablation is uninformative here.
