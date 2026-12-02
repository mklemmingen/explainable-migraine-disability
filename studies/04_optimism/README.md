# 4 Optimism

**Question.** How optimistic is the elastic net's fit on the patients it was fitted on once the optimism is subtracted?

**What the study measures.**
- The apparent R² and calibration slope of the elastic net's whole procedure fitted and scored on all patients.
- The optimism of each of 500 bootstrap samples. The procedure, its search included, is refitted on the sample and
  scored on the sample and on the original patients.
- The corrected R² and calibration slope as the apparent value minus the mean optimism, and beside it the .632+ estimate
  of R² (Efron and Tibshirani 1997) from the errors on the patients each sample left out.
- The instability of the predictions (Riley and Collins 2023). Each bootstrap model predicts every original patient
  and the mean absolute distance to the prediction of the model fitted on all patients is saved for each patient.

**Why the elastic net alone.** Zhang et al. 2026 found that every bootstrap optimism correction overestimated the
performance of nonparametric models whatever the sample size while it was accurate for parametric ones. The study
runs the elastic net alone.

**Unit of resampling.** The patient. The copies of one patient in a bootstrap sample stay together in every inner
fold and every set of held-back rows.

**What withdraws a claim.** This study estimates and invents no threshold. Its estimate stands beside the
cross-validated one of the study 03_scores and is never read alone because bootstrap estimators can be biased at
small samples. The step summarise refuses an arm that lacks its apparent fit or a sample. On the real mirror it
refuses any number of samples other than 500. A share stopped by a time limit or a kill still counts the samples whose two arrays it saved, and the record names it among the stopped runs.

**Run.** Shares of the samples can run separately. The share that starts at sample 0 also fits on all
patients.

```bash
uv run python studies/04_optimism/study.py fit elastic_net 0 500
uv run python studies/04_optimism/study.py summarise runs/04_optimism_elastic_net_s000-500/<run> ...
```
