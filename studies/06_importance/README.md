# 6 Importance

**Question.** How much does each predictor matter to each model family and in which direction does it move a
prediction?

**What the study measures.** It reads every saved fold of one arm of the study 02_families. For every predictor it
measures two things.
- The rise in squared error on the held-out patients when the predictor's answer is swapped between every pair of
  them (Fisher et al. 2019).
- The prediction of every training row at the two answers around its own, saved as `neighbour_curves`. Accumulated
  local effects (Apley and Zhu 2020) follow from these predictions as in the authors' package ALEPlot. The direction
  is the sign of their change over the middle half of the answers (Harrell 2015). The spread of the rows' local
  effects in each bin indicates how far patients differ (Gkolemis et al. 2023). Each curve also gets its ALE range
  and ALE deviation (Okoli 2023, a preprint, included as a precaution).

A single-choice question kept as one 0 or 1 column per code counts as one predictor. Its columns are swapped and set
together, so every row keeps exactly one code. Its codes are first ordered by how alike the rest of their rows are,
as in Apley and Zhu's Appendix E. Its effect is reported per code because a nominal question has no direction.

Each block of the survey is also measured as one group (Au et al. 2022), by the rise when the block is switched whole
and by the rise when the chosen candidate is refitted without it (Lei et al. 2018). The size of each block is saved
beside it because larger groups tend to score higher. Refitting runs by block because a single item's correlated
partners take its place when it alone is left out (Hooker et al. 2021, p. 11; Verdinelli and Wasserman 2024, p. 10
of the arXiv copy). Both measures run in every repeat for every family.

Each fold is rebuilt first. Its saved model is loaded, except for the elastic net, which is refitted. The rebuilt
model must reproduce the fold's saved predictions within a tolerance that `config.toml` fixes before any rebuild. A
rebuild on another model of graphics card (`--another-card`) is held to its own wider tolerance, and each fold
records which one applied. With `--beyond-tolerance` a fold that misses its tolerance is measured anyway and marked
`rebuild_within_tolerance: false`.

**What is saved.** Every per-patient value is saved. For each held-out patient these are the switched squared error
and the switched prediction. For each predictor they are its grid, its accumulated local effects, the number of rows
behind each local effect and their spread. Every repeat also keeps the prediction of every switched pair, of every
refit without a block and of every training row at the answers around its own. A ranking, an interval or a figure
therefore needs no rerun.

**Unit of resampling.** The patient. The study saves the per-patient values that later intervals resample.

**What withdraws a claim.** This study estimates and invents no threshold. It refuses a fold whose rebuilt model does
not reproduce its saved predictions and a run of another arm or mirror.

**Run.** One run of the study 02_families at a time, such as one fold unit.

```bash
uv run python studies/06_importance/study.py tabm runs/02_families_tabm_r000-001_f0/<run>
```
