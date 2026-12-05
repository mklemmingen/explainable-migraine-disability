<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="explainable-migraine-disability" width="573">
  </picture>
</h1>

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

## Data

The survey data stay with the data holder and never enter this repository. The survey is described by Fox et al. 2026
(https://doi.org/10.1111/head.14988). The data holder reports written informed consent of every participant and an exemption
from ethical review for anonymous questionnaires (Fox et al. 2026 p. 911).

A private step turns the data holder's export into a frozen mirror, a fixed copy with English column names, because the
export layout belongs to the data holder. This repository starts at that mirror. Its column names and the declared answers
of each column are public as the data scheme of the package. To reproduce the results, a reader asks the data holder for the
data, fits them to the scheme and saves them at `data/mirror.csv`. Git ignores `data/`. A mirror kept elsewhere is read from
`data.csv` in the folder that `EMD_MIRROR_DIR` names.

Without that file every study runs on a synthetic stand-in and warns on every load. The stand-in draws random answers within
each column's declared set, so its outputs claim nothing. They go to `results-synthetic/` and never to `results/`.

## Setup

```bash
uv sync
uv run ruff check .
uv run pytest
```

The tests run on the synthetic stand-in and need no data. There is one test per requirement of the thesis, each named
by its requirement, such as `test_model_3_...` for the predictor importance.

Each method that its authors publish in code is checked against that code. Where the code is a maintained Python package
the software calls it. Otherwise the authors' numbers are frozen in the tests as the reference. `tests/oracles/` holds the R
scripts and the locked R environment that produced them.

## Running on a cluster

Each study saves one fold or one bootstrap sample at a time, so its units run side by side. `dachs.py` runs them as Slurm
array jobs on a bwHPC cluster such as DACHS. It stages the repository at its current commit, the mirror and the inputs,
builds the environment from `uv.lock`, submits one task per unit, pulls the results back and removes everything from the
cluster. Every transfer is checked by sha256. Its docstring lists the steps.

## Licence

Code under MIT (`LICENSE`). Documentation and diagrams under CC BY 4.0 (`LICENSE-docs`). Citation in `CITATION.cff`.
