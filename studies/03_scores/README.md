# 3 Scores

**Question.** How accurate and how well calibrated is each arm and how far apart are the families?

**What the study measures.**
- For every arm the mean over the repetitions of R², the mean absolute error in index points, the calibration slope,
  calibration-in-the-large, and the integrated calibration index and E90 of a loess calibration curve (Austin and
  Steyerberg 2019). The median over the repetitions stands beside each mean.
- For each pair of families the difference of their mean R² and of their median R².
- The training-fold mean, the featureless baseline, is scored beside the families.

**Unit of resampling.** The patient. Each interval comes from 4000 resamples of patients with the predictions held
fixed. A difference and its interval come from the same resamples.

**What withdraws a claim.** This study estimates and invents no threshold. It refuses to score when an arm lacks a
repeat that another arm holds or when the runs rest on another mirror. On the
real mirror it refuses any number of repetitions other than 10. Each interval is a lower bound on the uncertainty of
the procedure because the fitted models stay fixed.

**Run.** With the finished run folders of the study 02_families.

```bash
uv run python studies/03_scores/study.py runs/02_families_elastic_net_r000-010/<run> ...
```
