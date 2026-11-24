"""Helpers that only the tests use: a whole cross-validation in memory and a whole optimism correction.

The studies save fold by fold and sample by sample instead, so these live beside the tests.
"""

from dataclasses import dataclass

import numpy as np

from explainable_migraine_disability.evaluation import (
    FitAndPredict,
    Fold,
    check_every_prediction,
    evaluate_one_fold,
)
from explainable_migraine_disability.optimism import (
    RESAMPLE_COUNT,
    OptimismCorrection,
    draw_the_bootstrap_samples,
    fit_on_everyone,
    measure_the_optimism_of_one_sample,
    subtract_the_mean_optimism,
)
from explainable_migraine_disability.scoring import Scores, score_one_set


@dataclass(frozen=True)
class Evaluation:
    """Holds the out-of-fold predictions with one row per repeat and the settings of every fitted model."""

    predictions: np.ndarray
    hyperparameters: list[dict]


def evaluate_out_of_fold(
    predictors: np.ndarray, outcome: np.ndarray, fit_and_predict: FitAndPredict, folds: list[Fold], seed: int
) -> Evaluation:
    """I am fitting one model family in every fold and collecting its predictions for the held-out patients.

    The family receives only the training rows with their standardised outcome and the held-out rows without
    their outcome.

    Args:
        predictors: One row per patient with NaN for a missing answer.
        outcome: The outcome of each patient in points.
        fit_and_predict: The family's own fit on training rows that returns predictions for held-out rows.
        folds: The folds of the evaluation.
        seed: The seed from which every fit's seed is derived.

    Returns:
        The predictions in points with one row per repeat in repeat order and the settings of every
        fitted model. When the folds hold only a share of the repeats, each keeps the seeds it would have in
        a run of all repeats.

    Raises:
        ValueError: A patient lacks a prediction in some repeat or a prediction is not finite.
    """
    row_of_repeat = {repeat: row for row, repeat in enumerate(sorted({fold.repeat for fold in folds}))}
    predictions = np.full((len(row_of_repeat), len(outcome)), np.nan)
    hyperparameters = []
    for fold in folds:
        # 1. Fitting on the training rows and predicting the held-out patients of this fold.
        fitted = evaluate_one_fold(predictors, outcome, fit_and_predict, fold, seed)
        predictions[row_of_repeat[fold.repeat], fold.test_positions] = fitted.predictions
        hyperparameters.append({"repeat": fold.repeat, "fold": fold.number, **fitted.hyperparameters})
    # 2. Checking that every patient got exactly one finite prediction in every repeat.
    check_every_prediction(predictions)
    return Evaluation(predictions=predictions, hyperparameters=hyperparameters)


def correct_for_optimism(
    predictors: np.ndarray,
    outcome: np.ndarray,
    fit_and_predict: FitAndPredict,
    seed: int,
    resample_count: int = RESAMPLE_COUNT,
) -> OptimismCorrection:
    """I am estimating the optimism of one family's whole procedure by refitting it on bootstrap samples.

    A bootstrap sample holds some patients more than once. Each fit receives the patient of every row so its
    inner folds and its held-back rows keep the copies of one patient together.

    Args:
        predictors: One row per patient with NaN for a missing answer.
        outcome: The outcome of each patient in points.
        fit_and_predict: The family's own fit on training rows.
        seed: The seed of the resamples and of every fit.
        resample_count: The number of bootstrap samples. Tests set it lower to stay quick.

    Returns:
        The apparent and the corrected R² and calibration slope with the optimism of every resample.
    """
    # 1. Fitting on all patients and scoring on them for the apparent fit.
    apparent = measure_the_apparent_fit(predictors, outcome, fit_and_predict, seed)
    # 2. Refitting on each bootstrap sample and scoring on that sample and on the original patients.
    samples = draw_the_bootstrap_samples(len(outcome), seed, resample_count)
    optimism = np.array(
        [
            measure_the_optimism_of_one_sample(
                predictors, outcome, fit_and_predict, samples, number, seed
            ).optimism
            for number in range(resample_count)
        ]
    )
    # 3. Subtracting the mean optimism from the apparent fit.
    return subtract_the_mean_optimism(apparent, optimism)


def measure_the_apparent_fit(
    predictors: np.ndarray, outcome: np.ndarray, fit_and_predict: FitAndPredict, seed: int
) -> Scores:
    """I am fitting the procedure on all patients and scoring it on the same patients."""
    return score_one_set(outcome, fit_on_everyone(predictors, outcome, fit_and_predict, seed))
