"""How does the random forest fit and predict inside one fold?

I am searching the package default first and then 100 configurations drawn at random from the space of
Hollmann et al. 2025 https://doi.org/10.1038/s41586-024-08328-6 (Extended Data Table 5). The count of 100
follows the tuning tool of Probst, Wright and Boulesteix 2019 https://doi.org/10.1002/widm.1301 (p. 8). The
trees route missing answers themselves, sending the rows with a gap to the side of a split that fits better,
as in the missing incorporated in attribute method that Josse et al. 2024
https://doi.org/10.1007/s00362-024-01550-4 (p. 5447) recommend for trees. The steps follow the diagram
`diagrams/model_random_forest.puml`.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from explainable_migraine_disability import search
from explainable_migraine_disability.evaluation import FoldFit, FoldRows
from explainable_migraine_disability.preprocessing import (
    ENCODING_METRIC,
    ENCODING_ONE_HOT,
    MISSING_NATIVE,
    SCALING_NONE,
    Levels,
    Preparation,
    PreparedRows,
)

CONFIGURATION_COUNT = 100
TREE_COUNT_LOW = 20
TREE_COUNT_HIGH = 200
MAX_FEATURES_CHOICES = ("log2", "sqrt")
MAX_DEPTH_LOW = 1
MAX_DEPTH_HIGH = 45
MIN_SAMPLES_SPLIT_CHOICES = (5, 10)
# Because trees can split the level numbers in order (Pargent et al. 2022
# https://doi.org/10.1007/s00180-022-01207-6 p. 2676), metric is one choice beside one-hot.
ENCODINGS = (ENCODING_METRIC, ENCODING_ONE_HOT)
MISSING_OPTIONS = (MISSING_NATIVE,)
SCALINGS = (SCALING_NONE,)
DEFAULT_SETTINGS: dict = {}  # RandomForestRegressor() of scikit-learn with 100 trees.


def fit_and_predict_random_forest(
    rows: FoldRows, seed: int, levels: Levels, configuration_count: int = CONFIGURATION_COUNT
) -> FoldFit:
    """I am searching and fitting the random forest on the training rows and predicting the held-out patients.

    Args:
        rows: What the forest may see in this fold.
        seed: The seed of the random search, the inner folds and the trees.
        levels: For each column its ordered levels or None.
        configuration_count: The number of random configurations after the default.

    Returns:
        The predictions for the held-out rows with the chosen candidate.
    """
    candidates = make_the_candidates(configuration_count, seed)
    result = search.search_and_predict(
        rows, candidates, predict_with_each_setting, levels, seed, fit_the_chosen
    )
    return FoldFit(
        predictions=result.predictions,
        hyperparameters=search.record_the_choice(result),
        model=result.model,
        search_trace=result.trace,
    )


def make_the_candidates(configuration_count: int, seed: int) -> list[search.Candidate]:
    """I am listing the default and then configurations drawn from the published space."""
    generator = np.random.default_rng(seed)
    default = search.Candidate(
        DEFAULT_SETTINGS, Preparation(ENCODING_METRIC, MISSING_NATIVE, scaling=SCALING_NONE)
    )
    drawn = [
        search.Candidate(
            {
                "n_estimators": int(generator.integers(TREE_COUNT_LOW, TREE_COUNT_HIGH + 1)),
                "max_features": str(generator.choice(MAX_FEATURES_CHOICES)),
                "max_depth": int(generator.integers(MAX_DEPTH_LOW, MAX_DEPTH_HIGH + 1)),
                "min_samples_split": int(generator.choice(MIN_SAMPLES_SPLIT_CHOICES)),
            },
            search.draw_a_preparation(generator, ENCODINGS, MISSING_OPTIONS, SCALINGS),
        )
        for _ in range(configuration_count)
    ]
    return [default, *drawn]


def predict_with_each_setting(
    settings: list[dict], prepared: PreparedRows, outcome: np.ndarray, groups: np.ndarray | None, seed: int
) -> np.ndarray:
    """I am fitting one forest per setting on one thread and predicting the other rows with each."""
    return np.vstack([fit_the_chosen(setting, prepared, outcome, groups, seed)[1] for setting in settings])


def fit_the_chosen(
    setting: dict, prepared: PreparedRows, outcome: np.ndarray, groups: np.ndarray | None, seed: int
) -> tuple[RandomForestRegressor, np.ndarray]:
    """I am fitting one forest with one setting and returning it with its predictions for the other rows."""
    forest = RandomForestRegressor(random_state=seed, n_jobs=1, **setting).fit(prepared.train, outcome)
    return forest, forest.predict(prepared.other)


def save_the_model(model: RandomForestRegressor, path_stem: Path) -> Path:
    """I am saving a fitted forest with joblib as scikit-learn recommends for its estimators."""
    path = path_stem.with_suffix(".joblib")
    joblib.dump(model, path)
    return path


def load_the_model(path: Path) -> RandomForestRegressor:
    """I am loading a forest saved by save_the_model."""
    return joblib.load(path)
