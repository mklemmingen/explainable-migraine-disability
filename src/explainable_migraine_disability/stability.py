"""How stable is the set of the highest-ranked predictors when the model is fitted again and again?

This serves the thesis requirement MODEL-4.

Nogueira and Sechidis and Brown 2018 in JMLR volume 18 https://jmlr.org/papers/v18/17-514.html define a
stability estimator for selected sets of features that is corrected for chance (Definition 4 on p. 13).
They give its variance and an approximate confidence interval (Theorem 7 and Corollary 8 on p. 15). A
ranking becomes such a set by taking its top k, as the authors note (p. 4). The functions below follow those
definitions term by term.
"""

import numpy as np
from scipy.stats import norm

INTERVAL_LEVEL = 0.95


def estimate_the_stability(selected: np.ndarray) -> float:
    """I am computing the stability of M selected sets over d features as in Definition 4.

    Args:
        selected: A 0 or 1 matrix with one row per fit and one column per feature.

    Returns:
        One minus the mean unbiased variance of each feature's selection over its expectation under random
        selection of sets of the same mean size.

    """
    fits, features = selected.shape
    frequency = selected.mean(axis=0)
    mean_size = frequency.sum()
    expected = (mean_size / features) * (1 - mean_size / features)
    return float(1 - (fits / (fits - 1)) * np.mean(frequency * (1 - frequency)) / expected)


def estimate_its_interval(selected: np.ndarray, level: float = INTERVAL_LEVEL) -> tuple[float, float, float]:
    """I am computing the stability with its approximate confidence interval as in Theorem 7 and Corollary 8.

    Returns:
        The stability and the lower and upper limits of its interval.
    """
    fits, features = selected.shape
    stability = estimate_the_stability(selected)
    frequency = selected.mean(axis=0)
    mean_size = frequency.sum()
    sizes = selected.sum(axis=1)
    expected = (mean_size / features) * (1 - mean_size / features)
    per_fit = (
        np.mean(selected * frequency, axis=1)
        - sizes * mean_size / features**2
        + stability / 2 * (2 * mean_size * sizes / features**2 - sizes / features - mean_size / features + 1)
    ) / expected
    variance = 4 / fits**2 * np.sum((per_fit - per_fit.mean()) ** 2)
    half_width = float(norm.ppf(1 - (1 - level) / 2) * np.sqrt(variance))
    return stability, stability - half_width, stability + half_width


def select_the_top(importance: np.ndarray, count: int) -> np.ndarray:
    """I am marking the count highest predictors of each row of importances as one selected set per row."""
    selected = np.zeros(importance.shape, dtype=int)
    highest = np.argsort(-importance, axis=1)[:, :count]
    np.put_along_axis(selected, highest, 1, axis=1)
    return selected
