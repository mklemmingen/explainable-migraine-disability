# 7 Stability

**Question.** How far do the rankings of the predictors agree between families and repeats and patient resamples?

**What the study measures.** It reads the runs of the study 06_importance for every arm. A predictor's importance in
one repeat is its rise in mean squared error over all patients of that repeat. A family's ranking orders the
predictors by that importance averaged over the repeats. For the rise by switching it measures four things.
- Spearman's rank correlation for every pair of arms.
- Spearman's rank correlation between every pair of repeats of one arm, summarised by its mean and median.
- The stability of the top 10 sets over all repeats, corrected for chance (Nogueira et al. 2018), with its 95 percent
  interval.
- Spearman's rank correlation between the ranking on each patient resample and the ranking on all patients.

It also averages what 06_importance measured per fold and computes no further ranking statistic from it.
- Each survey block's rise when the block is switched whole and when the model is refitted without it, averaged over
  the patients of each repeat and then over the repeats. The block's size stands beside it.
- Each predictor's change of its accumulated local effect from the lower to the upper quartile of the answers,
  averaged over the folds. Its direction is the sign of that mean, reported with the share of folds that agree.
  Okoli's ALE deviation is averaged over the folds as well.

**What is saved.** Every arm's importance per repeat, every resampled importance and each block's two rises per
repeat.

**Unit of resampling.** The patient with 4000 resamples.

**What withdraws a claim.** This study estimates and invents no threshold. It refuses runs on another mirror. On the real mirror it refuses fewer than 10 repeats of an arm.

**Run.** After the study 06_importance has measured every fold of every arm.

```bash
uv run python studies/07_stability/study.py runs/06_importance_*/*
```
