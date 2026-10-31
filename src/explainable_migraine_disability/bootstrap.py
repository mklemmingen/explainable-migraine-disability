"""How uncertain is an estimate when other patients could have answered the survey?

I am resampling whole patients with replacement and recomputing a statistic on each resample while the
predictions stay fixed. The interval therefore covers patient sampling only. Because no model is refitted,
it is a lower bound on the uncertainty of the fitted procedure.
"""

from collections.abc import Callable

import numpy as np

# Each limit of a percentile interval carries a Monte Carlo error that falls with the square root of the
# resample count (Andrews and Buchinsky 2000 https://doi.org/10.1111/1468-0262.00092 p. 37 and Jonsson and
# Nyberg 2022 https://doi.org/10.1002/psp4.12790). I choose 3000 resamples as the minimum because at that
# count the error stays within 5 percent of the bootstrap standard deviation for a 95 percent limit. The
# thesis requirement EVAL-3 sets this minimum.
RESAMPLE_COUNT_MINIMUM = 3000
INTERVAL_LEVEL = 0.95


def draw_patient_resamples(patient_count: int, resample_count: int, seed: int) -> np.ndarray:
    """I am drawing patient positions with replacement for every resample.

    Args:
        patient_count: The number of patients.
        resample_count: The number of resamples.
        seed: The seed of the random generator.

    Returns:
        An integer array with one row per resample and one column per patient.

    Raises:
        ValueError: The resample count lies below RESAMPLE_COUNT_MINIMUM.
    """
    # A guard that raises keeps a study from quoting an interval whose limits are mostly Monte Carlo noise.
    if resample_count < RESAMPLE_COUNT_MINIMUM:
        raise ValueError(f"{resample_count} resamples lie below the minimum of {RESAMPLE_COUNT_MINIMUM}")
    generator = np.random.default_rng(seed)
    return generator.integers(0, patient_count, size=(resample_count, patient_count))


def resample_a_statistic(statistic: Callable[[np.ndarray], float], resamples: np.ndarray) -> np.ndarray:
    """I am computing one statistic on every resample of patient positions.

    Args:
        statistic: A function of an array of patient positions that returns one number.
        resamples: The patient positions of each resample.

    Returns:
        The statistic on each resample.
    """
    return np.array([statistic(positions) for positions in resamples], dtype=float)


def percentile_interval(draws: np.ndarray, level: float = INTERVAL_LEVEL) -> tuple[float, float]:
    """I am taking the equal-tailed percentile interval of the resampled statistic.

    Args:
        draws: The statistic on each resample.
        level: The coverage of the interval.

    Returns:
        The lower and upper limit.
    """
    tail_percent = 100 * (1 - level) / 2
    low, high = np.percentile(draws, [tail_percent, 100 - tail_percent])
    return float(low), float(high)
