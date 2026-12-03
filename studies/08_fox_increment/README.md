# 8 Fox increment

**Question.** How much do catastrophizing, fear of attacks and depressiveness add to each model family out of fold?

**What the study measures.**
- Each family's out-of-fold R² on Fox et al.'s Model 1 (8 of their 9 demographic and clinical predictors) and on
  Model 2 (Model 1 with the three constructs as sums) with the same folds and seeds.
- The gain in R² of Model 2 over Model 1 with its 95 percent interval over patient resamples and its Monte Carlo
  error over the repeats.
  The gain of a full over a reduced model on held-out data is the variable importance of Williamson et al. 2023.

**What is saved.** Every fold's predictions, settings and search errors for both blocks, every repeat's predictions
and the resampled gains.

**Run.**

```bash
uv run python studies/08_fox_increment/study.py run elastic_net 0 10
uv run python studies/08_fox_increment/study.py summarise runs/08_fox_increment_elastic_net_r000-010/<run> ...
```
