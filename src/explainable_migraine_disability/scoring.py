"""How accurate and how well calibrated are the out-of-fold predictions?

This applies the thesis requirement EVAL-1.

I am scoring each repeat on its own and summarising the scores over the repeats by their mean with their
median beside it. Each repeat holds one complete set of predictions from one fitted procedure, so the summary
describes that procedure and not an average of models. Each interval comes from resampling patients with the
predictions held fixed.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
from skmisc.loess import loess

from explainable_migraine_disability.bootstrap import percentile_interval

# R² and calibration-in-the-large and the calibration slope are key performance measures for a continuous
# outcome (Archer et al. 2021 https://doi.org/10.1002/sim.8766 p. 144). The ideal slope is 1 (p. 135). The
# mean absolute error states the accuracy in index points. Repeated k-fold cross-validation is averaged
# (Collins et al. 2024 https://doi.org/10.1136/bmj-2023-074819 p. 7). The median beside the mean shows whether
# single repeats pull it. Harrell 2015 https://doi.org/10.1007/978-3-319-19425-7_5 (p. 105) adds a calibration
# curve by a nonparametric smoother. Austin and Steyerberg 2019 https://doi.org/10.1002/sim.8281 summarise its
# distance to the diagonal by the integrated calibration index and by its 90th percentile E90.
SCORE_NAMES = (
    "r2",
    "mae_points",
    "calibration_slope",
    "calibration_in_the_large_points",
    "integrated_calibration_index_points",
    "e90_calibration_points",
)


@dataclass(frozen=True)
class Scores:
    """Holds the scores of one set of predictions or one summary of them.

    Attributes:
        r2: One minus the squared error over the spread of the outcome around its own mean.
        mae_points: The mean absolute error in index points.
        calibration_slope: The slope of the outcome regressed on the predictions with 1 as its ideal.
        calibration_in_the_large_points: The mean outcome minus the mean prediction in index points.
        integrated_calibration_index_points: The mean distance between each prediction and the smoothed
            outcome at that prediction in index points.
        e90_calibration_points: The 90th percentile of the same distances.
    """

    r2: float
    mae_points: float
    calibration_slope: float
    calibration_in_the_large_points: float
    integrated_calibration_index_points: float
    e90_calibration_points: float


@dataclass(frozen=True)
class RepeatSummary:
    """Holds the mean and the median of each score over the repeats."""

    mean: Scores
    median: Scores


@dataclass(frozen=True)
class ResampledScores:
    """Holds for each score name its mean and its median over the repeats on every patient resample."""

    mean: dict[str, np.ndarray]
    median: dict[str, np.ndarray]


def score_one_set(outcome: np.ndarray, predictions: np.ndarray) -> Scores:
    """I am computing the scores of one set of predictions against the outcome."""
    return Scores(*(float(value) for value in score_each_repeat(outcome, predictions[None, :])[0]))


def r2_of_each_repeat(outcome: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """I am computing the R² of every repeat at once, which `score_each_repeat` reports as its first score."""
    return 1 - ((outcome - predictions) ** 2).sum(axis=1) / ((outcome - outcome.mean()) ** 2).sum()


def score_each_repeat(outcome: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """I am computing the scores of every repeat at once.

    Args:
        outcome: The outcome of each patient.
        predictions: The out-of-fold predictions with one row per repeat.

    Returns:
        One row per repeat and one column per score in the order of SCORE_NAMES.
    """
    errors = outcome - predictions
    outcome_centred = outcome - outcome.mean()
    predictions_centred = predictions - predictions.mean(axis=1, keepdims=True)
    slope = (predictions_centred * outcome_centred).sum(axis=1) / (predictions_centred**2).sum(axis=1)
    return np.column_stack(
        [
            r2_of_each_repeat(outcome, predictions),
            np.abs(errors).mean(axis=1),
            slope,
            errors.mean(axis=1),
            *np.array([estimate_the_calibration_errors(outcome, row) for row in predictions]).T,
        ]
    )


def estimate_the_calibration_errors(outcome: np.ndarray, predictions: np.ndarray) -> tuple[float, float]:
    """I am computing the integrated calibration index and E90 of one set of predictions in points.

    Austin and Steyerberg 2019 https://doi.org/10.1002/sim.8281 give their R code in the appendix (p. 4065):
    loess(Y ~ P), its prediction at each P, and the mean (ICI) and 90th percentile (E90) of the absolute
    distance to P. Harrell 2015 (p. 105) names the same loess smoother for the calibration curve. The loess
    of scikit-misc wraps the netlib loess that R uses and runs at R's defaults (span 0.75, degree 2). These
    lines therefore reproduce the appendix code, and tests/test_scoring.py holds R's values as the reference.
    Predictions that do not vary leave loess no curve to smooth. Both measures are then undefined and
    come back as NaN.

    Returns:
        The integrated calibration index and the 90th percentile E90 of the distances in points.
    """
    try:
        model = loess(predictions, outcome, span=0.75, degree=2, family="gaussian")
        model.fit()
        distances = np.abs(model.predict(predictions).values - predictions)
    except ValueError:
        return float("nan"), float("nan")
    if not np.all(np.isfinite(distances)):
        return float("nan"), float("nan")
    return float(distances.mean()), float(np.quantile(distances, 0.9))


def score_the_repeats(outcome: np.ndarray, predictions: np.ndarray) -> RepeatSummary:
    """I am scoring each repeat on its own and taking the mean and the median of each score over the repeats.

    Args:
        outcome: The outcome of each patient.
        predictions: The out-of-fold predictions with one row per repeat.

    Returns:
        The mean and the median of the scores over the repeats.
    """
    per_repeat = score_each_repeat(outcome, predictions)
    return RepeatSummary(
        mean=Scores(*(float(value) for value in per_repeat.mean(axis=0))),
        median=Scores(*(float(value) for value in np.median(per_repeat, axis=0))),
    )


def estimate_the_monte_carlo_error(per_repeat: np.ndarray) -> np.ndarray:
    """I am estimating the Monte Carlo standard error of a mean over the repeats.

    Koehler et al. 2009 https://doi.org/10.1198/tast.2009.0030 ask that the error left by a finite number of
    random repetitions be reported. Each repeat draws its own partition, so the repeats are independent. The
    error is therefore their standard deviation over the square root of their number. Koehler et al. note
    (p. 158) that this estimate is only as good as the repeats it is computed from. With few repeats it
    detects a large error and cannot resolve a small one.

    Args:
        per_repeat: One row per repeat and one column per score.

    Returns:
        The Monte Carlo standard error of each column's mean.
    """
    return per_repeat.std(axis=0, ddof=1) / np.sqrt(len(per_repeat))


def resample_the_scores(
    outcome: np.ndarray, predictions: np.ndarray, resamples: np.ndarray
) -> ResampledScores:
    """I am recomputing the mean and the median of the scores on every patient resample.

    The predictions stay fixed.

    Args:
        outcome: The outcome of each patient.
        predictions: The out-of-fold predictions with one row per repeat.
        resamples: The patient positions of each resample.

    Returns:
        For each score name its mean and its median on every resample.
    """
    # Each resample is scored on its own, so the processes return in order the same array one process gives.
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        per_resample = np.array(
            list(
                pool.map(
                    score_each_repeat,
                    (outcome[positions] for positions in resamples),
                    (predictions[:, positions] for positions in resamples),
                    chunksize=100,
                )
            )
        )
    means, medians = per_resample.mean(axis=1), np.median(per_resample, axis=1)
    return ResampledScores(
        mean={name: means[:, index] for index, name in enumerate(SCORE_NAMES)},
        median={name: medians[:, index] for index, name in enumerate(SCORE_NAMES)},
    )


def summarise_the_scores(
    point: RepeatSummary, draws: ResampledScores
) -> dict[str, dict[str, float | list[float]]]:
    """I am pairing each mean and each median with its percentile interval from the same resamples."""
    return {
        name: {
            "mean": getattr(point.mean, name),
            "mean_interval": list(percentile_interval(draws.mean[name])),
            "median": getattr(point.median, name),
            "median_interval": list(percentile_interval(draws.median[name])),
        }
        for name in SCORE_NAMES
    }
