"""How well does a model predict patients it never saw?

I am splitting the patients into 10 folds and redrawing the split 10 times with one fixed seed. Each model
family fits every step on the training rows of a fold and predicts the held-out patients. Each patient is held
out once in every repeat. Each repeat therefore yields one out-of-fold prediction for every patient, made by a
model that never saw that patient. I standardise the outcome with the training rows of each fold before any
family sees it. Every prediction is then mapped back to index points.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold

from explainable_migraine_disability.record import RunRecord, save_an_array

# Ten folds follow Kohavi 1995 in the IJCAI proceedings (p. 1141) and Rodriguez et al. 2010
# https://doi.org/10.1109/tpami.2009.187 (p. 575). Steyerberg et al. 2001
# https://doi.org/10.1016/S0895-4356(01)00341-9 found ten repetitions of ten-fold cross-validation the best of
# the variants they tested (p. 778). Kim 2009 https://doi.org/10.1016/j.csda.2009.04.009 shows that repetition
# removes only the variance of the partition (pp. 5 and 6). I choose ten repetitions so that five tuned
# families stay affordable and the scores study reports the Monte Carlo error of every mean over them. The
# thesis requirement MODEL-1 sets the 10 folds and the 10 repetitions.
FOLD_COUNT = 10
REPEAT_COUNT = 10
# Hollmann et al. 2025 https://doi.org/10.1038/s41586-024-08328-6 (p. 323) and Pargent et al. 2023
# https://doi.org/10.1177/25152459231162559 (p. 13) tune their models in five inner folds that split only the
# training rows of an outer fold. Iba et al. 2021 https://doi.org/10.1186/s12874-020-01201-w find tuning by
# cross-validation unstable at small samples. I choose five inner folds because ten would double the cost of
# every search and would not remove that instability.
INNER_FOLD_COUNT = 5


@dataclass(frozen=True)
class Fold:
    """Holds the positions of the training rows and of the held-out patients of one fold."""

    repeat: int
    number: int
    train_positions: np.ndarray
    test_positions: np.ndarray


@dataclass(frozen=True)
class FoldRows:
    """Holds what a model family may see in one fold.

    Attributes:
        train_predictors: The training rows with NaN for a missing answer.
        train_outcome: The outcome of the training rows.
        test_predictors: The held-out rows without their outcome.
        train_groups: The patient of each training row where one patient fills several rows, or None where
            every row is its own patient.
    """

    train_predictors: np.ndarray
    train_outcome: np.ndarray
    test_predictors: np.ndarray
    train_groups: np.ndarray | None = None


@dataclass(frozen=True)
class FoldFit:
    """Holds the predictions of one fitted model for its held-out patients and the settings it used.

    Attributes:
        predictions: The predictions for the held-out rows.
        hyperparameters: The settings the fitted model used.
        model: The fitted model where its family keeps it for explanation or None where the family is rebuilt
            from its settings.
        search_trace: Every candidate of the family's search with its error in every inner fold or None for
            an arm without a search.
    """

    predictions: np.ndarray
    hyperparameters: dict = field(default_factory=dict)
    model: object | None = None
    search_trace: object | None = None


FitAndPredict = Callable[[FoldRows, int], FoldFit]


def make_the_folds(patient_count: int, seed: int, repeat_count: int = REPEAT_COUNT) -> list[Fold]:
    """I am drawing 10 folds and redrawing them in each repeat so every patient is held out once per repeat.

    Args:
        patient_count: The number of patients.
        seed: The seed of the fold assignment.
        repeat_count: The number of repeats. Tests set it lower to stay quick.

    Returns:
        The folds in repeat order.
    """
    splitter = RepeatedKFold(n_splits=FOLD_COUNT, n_repeats=repeat_count, random_state=seed)
    positions = np.arange(patient_count)
    return [
        Fold(
            repeat=index // FOLD_COUNT, number=index % FOLD_COUNT, train_positions=train, test_positions=test
        )
        for index, (train, test) in enumerate(splitter.split(positions))
    ]


def make_the_inner_folds(
    row_count: int, seed: int, groups: np.ndarray | None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """I am splitting the training rows of a fold into 5 inner folds.

    Copies of one patient, which a bootstrap sample can hold, stay in one inner fold. Varoquaux et al. 2017
    https://doi.org/10.1016/j.neuroimage.2016.10.038 (p. 166) ask that cross-validation runs on full blocks of
    correlated data.

    Args:
        row_count: The number of training rows.
        seed: The seed of the inner split.
        groups: The patient of each row or None when every row is its own patient.

    Returns:
        The positions of the inner training rows and of the inner validation rows of each inner fold.
    """
    positions = np.arange(row_count)
    if groups is None:
        splitter = KFold(n_splits=INNER_FOLD_COUNT, shuffle=True, random_state=seed)
        return list(splitter.split(positions))
    splitter = GroupKFold(n_splits=INNER_FOLD_COUNT, shuffle=True, random_state=seed)
    return list(splitter.split(positions, groups=groups))


def fit_on_the_standardised_outcome(fit_and_predict: FitAndPredict, rows: FoldRows, seed: int) -> FoldFit:
    """I am standardising the outcome with the training rows and mapping the predictions back to points.

    A linear rescaling leaves no retransformation bias, a systematic error of predictions mapped back to
    points, because that bias arises only when a transformation is not linear (Duan 1983
    https://doi.org/10.1080/01621459.1983.10478017 p. 606). Holzmueller et al. 2024
    https://doi.org/10.52202/079017-0837 (pp. 7 and 48 of arXiv:2407.04491v3) standardise the labels of every
    network and note that tree ensembles do not change under such a rescaling. I choose this rescaling for
    every family because the networks need it and the trees lose nothing. In exchange I give up a transform
    that would make a skewed outcome symmetric.

    Args:
        fit_and_predict: The family's own fit on training rows.
        rows: What the family may see in this fold with the outcome in points.
        seed: The seed handed to the family.

    Returns:
        The predictions in points with the settings and the two values of the rescaling.
    """
    # 1. Measuring the mean and the spread of the training outcome.
    centre = float(rows.train_outcome.mean())
    spread = float(rows.train_outcome.std())
    # 2. Fitting the family on the standardised outcome.
    standardised = replace(rows, train_outcome=(rows.train_outcome - centre) / spread)
    fitted = fit_and_predict(standardised, seed)
    # 3. Mapping the predictions back to points and recording the scale beside the settings.
    hyperparameters = {**fitted.hyperparameters, "outcome_mean": centre, "outcome_sd": spread}
    return FoldFit(
        predictions=fitted.predictions * spread + centre,
        hyperparameters=hyperparameters,
        model=fitted.model,
        search_trace=fitted.search_trace,
    )


def predict_the_training_mean(rows: FoldRows, seed: int) -> FoldFit:
    """I am predicting the mean training outcome for every held-out patient as the featureless baseline.

    This applies the thesis requirement MODEL-7. Pargent et al. 2023
    https://doi.org/10.1177/25152459231162559 (p. 22) compare models against such a featureless learner.
    """
    return FoldFit(predictions=np.full(len(rows.test_predictors), float(rows.train_outcome.mean())))


def evaluate_one_fold(
    predictors: np.ndarray, outcome: np.ndarray, fit_and_predict: FitAndPredict, fold: Fold, seed: int
) -> FoldFit:
    """I am fitting one model family on the training rows of one fold and predicting its held-out patients.

    This applies the thesis requirements MODEL-1 and EVAL-2.

    Args:
        predictors: One row per patient with NaN for a missing answer.
        outcome: The outcome of each patient in points.
        fit_and_predict: The family's own fit on training rows.
        fold: The fold.
        seed: The study seed from which the fold's seed is derived.

    Returns:
        The predictions in points for the held-out patients with the settings and the model where it is kept.

    Raises:
        ValueError: The family returned a wrong number of predictions.
    """
    train, test = fold.train_positions, fold.test_positions
    rows = FoldRows(predictors[train], outcome[train], predictors[test])
    fitted = fit_on_the_standardised_outcome(fit_and_predict, rows, seed_of_the_fold(seed, fold))
    if fitted.predictions.shape != (len(test),):
        raise ValueError(f"Fold {fold.repeat}.{fold.number} returned {fitted.predictions.shape} predictions")
    return fitted


def check_every_prediction(predictions: np.ndarray) -> None:
    """I am refusing a set of out-of-fold predictions where some patient lacks a finite prediction.

    Raises:
        ValueError: Some prediction is missing or not finite.
    """
    if not np.isfinite(predictions).all():
        raise ValueError("Some patient lacks a finite out-of-fold prediction in some repeat")


def seed_of_the_fold(seed: int, fold: Fold) -> int:
    """I am deriving one seed per fold so every family sees the same inner folds in the same outer fold."""
    return seed + FOLD_COUNT * fold.repeat + fold.number


def fold_name(repeat: int, number: int) -> str:
    """I am naming one fold the way every saved file of a fold is named."""
    return f"repeat_{repeat:03d}_fold_{number}"


def save_the_fold(  # noqa: PLR0913 (one fold's evidence written in one place)
    run: RunRecord,
    name: str,
    test_positions: np.ndarray,
    fitted: FoldFit,
    patient_count: int,
    candidates: bool = True,
) -> None:
    """I am saving one fold's predictions at full length, its settings and its search.

    The predictions carry NaN for the patients outside the fold, so a fold file says which patients it
    predicted. The search keeps every candidate's error in every inner fold and, with candidates, the settings
    of each candidate, so another choice can be drawn from the saved fold without a rerun.
    """
    full_length = np.full(patient_count, np.nan)
    full_length[test_positions] = fitted.predictions
    save_an_array(run, f"fold_predictions_{name}", full_length)
    (run.folder / f"fold_settings_{name}.json").write_text(
        json.dumps(fitted.hyperparameters, default=str) + "\n"
    )
    trace = fitted.search_trace
    if trace is None:
        return
    if candidates:
        record = {
            "chosen": trace.chosen,
            "inner_fold_sizes": trace.inner_fold_sizes.tolist(),
            "candidates": [
                {
                    **candidate.settings,
                    "encoding": candidate.preparation.encoding,
                    "missing": candidate.preparation.missing,
                    "scaling": candidate.preparation.scaling,
                }
                for candidate in trace.candidates
            ],
        }
        (run.folder / f"search_candidates_{name}.json").write_text(json.dumps(record, default=str) + "\n")
    save_an_array(run, f"search_inner_fold_mse_{name}", trace.inner_fold_mse)


def write_the_repeat(run: RunRecord, label: str, predictions: np.ndarray, settings: list[dict]) -> None:
    """I am writing one complete repeat, every patient's out-of-fold prediction and every fold's settings."""
    check_every_prediction(predictions[None, :])
    save_an_array(run, f"oof_predictions_{label}", predictions)
    (run.folder / f"hyperparameters_{label}.json").write_text(json.dumps(settings, default=str) + "\n")
