# explainable-migraine-disability

A machine learning benchmark on one migraine survey. It predicts the Pain Disability Index total, a disability score from 0
to 70, of 543 migraine patients out of fold, each patient by a model fitted without them. Five model families compete, the
elastic net, a random forest, CatBoost, TabM and TabPFN, beside a baseline that predicts the training mean. The benchmark
answers three research questions.

1. How well do model families predict migraine disability for patients they were not fitted to and how do they compare at this sample size?
2. Does adding catastrophizing and fear of attacks and depressiveness, the predictors of the Fear-Avoidance Model, to demographics and migraine characteristics improve the prediction for new patients in each model family, and by how much?
3. Which predictors does each model family rely on most and how far do these rankings agree across families?

Author: Martin Lauterbach (School of Informatics at Reutlingen University).

## Studies

The studies run in the order of their numbers. Number 05 is not used.

- `studies/01_data` counts the cohort and its predictor columns and compares dropouts with completers.
- `studies/02_families` runs the family benchmark for question 1, every family on the same patients and folds.
- `studies/03_scores` scores every arm and the paired differences between the families.
- `studies/04_optimism` corrects the apparent fit of the elastic net by the bootstrap and measures the instability
  of its predictions.
- `studies/06_importance` measures for question 3 how much each predictor matters to each family and in which
  direction it moves a prediction.
- `studies/07_stability` compares those rankings between families, repeats and patient resamples.
- `studies/08_fox_increment` measures for question 2 what catastrophizing, fear of attacks and depressiveness add to
  each family out of fold, on the two predictor blocks of Fox et al.

Each study folder holds a README with its question, what it saves and the command that runs it, such as
`uv run python studies/01_data/study.py`. PlantUML activity diagrams in `diagrams/` draw the model of each family and the
steps of the evaluation and of the importance study. Steps on the training rows of a fold are blue, while steps on the
held-out patients are orange.

## Licence

Code under MIT (`LICENSE`). Documentation and diagrams under CC BY 4.0 (`LICENSE-docs`).
