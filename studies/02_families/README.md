# 2 Families

**Question.** How accurately does each model family predict the Pain Disability Index of patients it never saw?

**What the study measures.**
- The out-of-fold prediction of every patient in each of 10 repetitions of a 10-fold cross-validation. The folds are
  the same for every arm.
- The arms are the elastic net, the random forest, CatBoost, TabM and TabPFN in its default setting. The
  training-fold mean runs beside them as the featureless baseline.
- The settings each fitted model used. The fitted model itself is kept for the random forest, CatBoost, TabM and
  TabPFN. The elastic net is rebuilt from its settings, its fold and its seed.

**Unit of resampling.** None in this study, which saves predictions for the study 03_scores to score.

**What withdraws a claim.** This study estimates and states no score and no threshold. A fold that fails raises and
nothing is substituted. A repeat counts only when all 10 of its folds are saved.

**Run.** One arm on a share of the repeats.

```bash
uv run python studies/02_families/study.py run elastic_net 0 10
```

With `--folds` a run fits only those folds of each repeat, so a long benchmark can run in smaller pieces. The step
`assemble` gathers the folds of many runs into complete repeats.

```bash
uv run python studies/02_families/study.py run elastic_net 0 1 --folds 3
uv run python studies/02_families/study.py assemble elastic_net runs/02_families_elastic_net_r000-001_f3/<run> ...
```
