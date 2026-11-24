"""How optimistic is a model family's fit on the patients it was fitted on?

This applies the thesis requirement MODEL-8.

I am drawing 500 bootstrap samples of patients with replacement and running the whole procedure of one
family, its search included, on each sample. Each refitted model is scored on its own bootstrap sample and on
the original patients. The optimism, the mean gap between the two scores, is subtracted from the apparent fit,
which is the family's fit on all patients scored on those same patients. I am correcting R² and the
calibration slope this way to set them beside the cross-validated estimates. Steyerberg et al. 2001
https://doi.org/10.1016/s0895-4356(01)00341-9 (p. 778) found that cross-validation on a tenth of the sample
overestimates exactly these two measures. Each refitted model's predictions for the original patients are
kept, so the instability of the predictions can be measured as Riley and Collins 2023
https://doi.org/10.1002/bimj.202200302 propose.
"""

from dataclasses import dataclass

import numpy as np

from explainable_migraine_disability.evaluation import (
    FitAndPredict,
    FoldRows,
    fit_on_the_standardised_outcome,
)
from explainable_migraine_disability.scoring import Scores, score_one_set

# Collins et al. 2024 https://doi.org/10.1136/bmj-2023-074819 (p. 6 and Box 2) ask for at least 500 bootstrap
# samples with every modelling step repeated in each.
RESAMPLE_COUNT = 500


@dataclass(frozen=True)
class OneSample:
    """Holds what one bootstrap sample yields.

    Attributes:
        optimism: The optimism of R² and of the calibration slope.
        on_original: The refitted model's prediction for each original patient in points.
    """

    optimism: tuple[float, float]
    on_original: np.ndarray


@dataclass(frozen=True)
class OptimismCorrection:
    """Holds the apparent fit and the optimism and the corrected fit for R² and the calibration slope.

    Attributes:
        apparent_r2: R² of the procedure fitted on all patients and scored on them.
        apparent_slope: The calibration slope of the same fit.
        optimism_r2: R² on each bootstrap sample minus R² on the original patients for each resample.
        optimism_slope: The same difference for the calibration slope.
        corrected_r2: The apparent R² minus the mean optimism.
        corrected_slope: The apparent slope minus the mean optimism.
    """

    apparent_r2: float
    apparent_slope: float
    optimism_r2: np.ndarray
    optimism_slope: np.ndarray
    corrected_r2: float
    corrected_slope: float


def draw_the_bootstrap_samples(patient_count: int, seed: int, resample_count: int) -> np.ndarray:
    """I am drawing the patient positions of every bootstrap sample at once so a share of them can run alone.

    Returns:
        One row of patient positions per bootstrap sample.
    """
    generator = np.random.default_rng(seed)
    return generator.integers(0, patient_count, size=(resample_count, patient_count))


def fit_on_everyone(
    predictors: np.ndarray, outcome: np.ndarray, fit_and_predict: FitAndPredict, seed: int
) -> np.ndarray:
    """I am fitting the procedure on all patients and predicting the same patients in points."""
    everyone = FoldRows(predictors, outcome, predictors)
    return fit_on_the_standardised_outcome(fit_and_predict, everyone, seed).predictions


def estimate_the_632_plus(
    outcome: np.ndarray, original: np.ndarray, on_original: np.ndarray, samples: np.ndarray
) -> float:
    """I am estimating R² by the .632+ bootstrap beside the ordinary optimism correction.

    Efron and Tibshirani 1997 https://doi.org/10.1080/01621459.1997.10474007 weight the apparent error and
    the leave-one-out bootstrap error by a weight that grows with the overfitting. The leave-one-out error
    averages each patient's error over the samples that left the patient out and then over the patients
    (Eq. 17 on p. 550). A patient that no sample left out does not enter it. Zhang et al. 2026
    https://doi.org/10.1016/j.jclinepi.2025.112101 (p. 5) state it for a performance measure and found it the
    most accurate estimator for parametric models at small samples (p. 6). I am applying it to the mean
    squared error and turning the result into R². The no-information error, the error of predictions unrelated
    to the outcome, pairs every outcome with every prediction. I cap the left-out error at the no-information
    error so that the share of overfitting stays between 0 and 1.

    Args:
        outcome: The outcome of each patient in points.
        original: The prediction of the model fitted on all patients for each patient.
        on_original: One row per bootstrap sample holding its model's prediction for each patient.
        samples: The patient positions of each bootstrap sample.

    Returns:
        The .632+ estimate of R².
    """
    apparent = float(((outcome - original) ** 2).mean())
    # 1. Averaging each patient's error over the samples that left the patient out, then over the patients
    #    (the leave-one-out bootstrap error of Eq. 17 on p. 550).
    left_out = np.ones(on_original.shape, dtype=bool)
    for row, positions in enumerate(samples):
        left_out[row, np.unique(positions)] = False
    errors = (on_original - outcome[None, :]) ** 2
    times_left_out = left_out.sum(axis=0)
    ever = times_left_out > 0
    per_patient = (errors * left_out).sum(axis=0)[ever] / times_left_out[ever]
    no_information = float((outcome**2).mean() - 2 * outcome.mean() * original.mean() + (original**2).mean())
    out_error = min(float(per_patient.mean()), no_information)
    if out_error > apparent and no_information > apparent:
        overfitting = (out_error - apparent) / (no_information - apparent)
    else:
        overfitting = 0.0
    weight = 0.632 / (1 - 0.368 * overfitting)
    error = (1 - weight) * apparent + weight * out_error
    return 1 - error / float(((outcome - outcome.mean()) ** 2).mean())


def measure_the_instability(original: np.ndarray, on_original: np.ndarray) -> tuple[np.ndarray, float]:
    """I am measuring how far the bootstrap models' predictions stray from the model fitted on all patients.

    Riley and Collins 2023 https://doi.org/10.1002/bimj.202200302 define the mean absolute prediction error as
    the mean absolute difference between each patient's original and bootstrap predictions and plot the
    bootstrap predictions against the original ones.

    Args:
        original: The prediction of the model fitted on all patients for each patient.
        on_original: One row per bootstrap sample holding its model's prediction for each patient.

    Returns:
        The mean absolute prediction error of each patient and its mean over the patients.
    """
    per_patient = np.abs(on_original - original[None, :]).mean(axis=0)
    return per_patient, float(per_patient.mean())


def measure_the_optimism_of_one_sample(  # noqa: PLR0913 (one sample of a shared draw)
    predictors: np.ndarray,
    outcome: np.ndarray,
    fit_and_predict: FitAndPredict,
    samples: np.ndarray,
    number: int,
    seed: int,
) -> OneSample:
    """I am refitting the procedure on one bootstrap sample and measuring how much better it scores there.

    Args:
        predictors: One row per patient with NaN for a missing answer.
        outcome: The outcome of each patient in points.
        fit_and_predict: The family's own fit on training rows.
        samples: The patient positions of every bootstrap sample.
        number: Which sample to refit on.
        seed: The study seed from which the sample's fit seed is derived.

    Returns:
        The optimism of R² and of the calibration slope on this sample and the refitted model's prediction for
        each original patient.
    """
    positions = samples[number]
    rows = FoldRows(
        train_predictors=predictors[positions],
        train_outcome=outcome[positions],
        test_predictors=np.vstack([predictors[positions], predictors]),
        train_groups=positions,
    )
    fitted = fit_on_the_standardised_outcome(fit_and_predict, rows, seed + 1 + number)
    on_sample = score_one_set(outcome[positions], fitted.predictions[: len(outcome)])
    on_original = score_one_set(outcome, fitted.predictions[len(outcome) :])
    return OneSample(
        optimism=(
            on_sample.r2 - on_original.r2,
            on_sample.calibration_slope - on_original.calibration_slope,
        ),
        on_original=fitted.predictions[len(outcome) :],
    )


def subtract_the_mean_optimism(apparent: Scores, optimism: np.ndarray) -> OptimismCorrection:
    """I am subtracting the mean optimism of R² and of the slope from the apparent fit.

    A constant prediction such as the mean baseline has no calibration slope. Its slope stays NaN and is never
    replaced by a number.

    Args:
        apparent: The scores of the procedure fitted and scored on all patients.
        optimism: One row per bootstrap sample holding the optimism of R² and of the slope.

    Returns:
        The apparent and the corrected values with the optimism of every sample.
    """
    return OptimismCorrection(
        apparent_r2=apparent.r2,
        apparent_slope=apparent.calibration_slope,
        optimism_r2=optimism[:, 0],
        optimism_slope=optimism[:, 1],
        corrected_r2=apparent.r2 - float(optimism[:, 0].mean()),
        corrected_slope=apparent.calibration_slope - float(optimism[:, 1].mean()),
    )
