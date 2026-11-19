"""Which fit and which saved model belong to each arm of the family comparison?

An arm is one model family with its own search, or the training-fold mean as the featureless baseline. The
families are the elastic net, the random forest, CatBoost, TabM and TabPFN in its default setting. Each family
stands for one category of the comparison.
"""

import functools
import os
from pathlib import Path

import numpy as np

from explainable_migraine_disability import (
    elastic_net,
    gradient_boosting,
    random_forest,
    tabm_model,
    tabpfn_model,
)
from explainable_migraine_disability.evaluation import FitAndPredict, predict_the_training_mean
from explainable_migraine_disability.mirror import Mirror, read_the_mirror
from explainable_migraine_disability.search import FitTheChosen

# The thesis requirement MODEL-5 asks for one family from each category.
FAMILIES = ("elastic_net", "random_forest", "gradient_boosting", "tabm", "tabpfn_default")
REPORTED_BESIDE = ("training_mean",)
ARMS = FAMILIES + REPORTED_BESIDE
# I am keeping the fitted model for explanation where a rebuild on a graphics card may not be exact or where
# the model is small. The elastic net rebuilds exactly and quickly from its settings, while the baseline has
# no model.
ARMS_THAT_SAVE_A_MODEL = ("random_forest", "gradient_boosting", "tabm", "tabpfn_default")
PREDICTION_ROWS = 10000  # Chosen for memory when an explanation predicts many rows with one model.


# Each family's module holds its fit, its refit of one chosen setting and, where it keeps a model, its save
# and load.
MODULE_OF = {
    "elastic_net": elastic_net,
    "random_forest": random_forest,
    "gradient_boosting": gradient_boosting,
    "tabm": tabm_model,
    "tabpfn_default": tabpfn_model,
}
FIT_OF = {
    "elastic_net": elastic_net.fit_and_predict_elastic_net,
    "random_forest": random_forest.fit_and_predict_random_forest,
    "gradient_boosting": gradient_boosting.fit_and_predict_gradient_boosting,
    "tabm": tabm_model.fit_and_predict_tabm,
    "tabpfn_default": tabpfn_model.fit_and_predict_tabpfn_default,
}


def choose_the_fit(arm: str, levels: tuple) -> FitAndPredict:
    """I am binding the ordered levels to the family's own fit for one arm."""
    if arm == "training_mean":
        return predict_the_training_mean
    return functools.partial(FIT_OF[arm], levels=levels)


def save_the_model(arm: str, model: object, path_stem: Path) -> Path:
    """I am saving one fitted model in the format of its family."""
    return MODULE_OF[arm].save_the_model(model, path_stem)


def fit_the_chosen_of(arm: str) -> FitTheChosen:
    """I am returning the family's refit of one chosen setting on prepared rows."""
    return MODULE_OF[arm].fit_the_chosen


def load_the_model(arm: str, path: Path) -> object:
    """I am loading one saved model in the format of its family."""
    return MODULE_OF[arm].load_the_model(path)


def predict_with_the_model(arm: str, model: object, rows: np.ndarray) -> np.ndarray:
    """I am predicting prepared rows with a fitted model of the arm on the standardised outcome.

    The rows go in chunks, which bound the memory of a prediction over tens of thousands of rows. Every family
    predicts each row on its own, so the chunks change no prediction.
    """
    if arm == "tabm":
        return tabm_model.predict_with_the_network(model, rows)
    chunks = [
        np.asarray(model.predict(rows[start : start + PREDICTION_ROWS]), dtype=float)
        for start in range(0, len(rows), PREDICTION_ROWS)
    ]
    return np.concatenate(chunks)


def read_the_chosen_mirror() -> Mirror:
    """I am reading the mirror in the folder that EMD_MIRROR_DIR names.

    Without that variable I am reading the repository's own mirror or the stand-in.
    """
    folder = os.environ.get("EMD_MIRROR_DIR")
    if folder:
        return read_the_mirror(Path(folder) / "data.csv")
    return read_the_mirror()
