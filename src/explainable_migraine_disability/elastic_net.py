"""How does the elastic net fit and predict inside one fold?

I am searching the package default first and then the grid of Zou and Hastie 2005
https://doi.org/10.1111/j.1467-9868.2005.00503.x (p. 310). Each of six ridge penalties, the weights on the
squared coefficients, gets a path of 100 lasso penalties, the weights on the absolute coefficients. Every grid
point is crossed with each encoding and each filling defined for the elastic net. The search in `search.py`
scores every candidate in an inner 5-fold cross-validation and refits the best on all training rows. The steps
follow the diagram `diagrams/model_elastic_net.puml`.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet

from explainable_migraine_disability import search
from explainable_migraine_disability.evaluation import FoldFit, FoldRows
from explainable_migraine_disability.preprocessing import (
    ENCODING_METRIC,
    ENCODING_ONE_HOT,
    ENCODING_SPLIT,
    MISSING_MEAN,
    MISSING_MEDIAN,
    MISSING_MODEL,
    SCALING_STANDARD,
    Levels,
    Preparation,
    PreparedRows,
)

# Because Zou and Hastie standardise every predictor (p. 303), the search standardises every column. With
# columns of unit variance, the ridge weight of scikit-learn, alpha times one minus l1_ratio, equals their
# lambda2.
RIDGE_PENALTIES = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)
# Friedman et al. 2010 https://doi.org/10.18637/jss.v033.i01 (p. 5) run 100 penalties on a log scale from the
# smallest penalty that sets every coefficient to zero down to 0.001 of it.
LASSO_PATH_LENGTH = 100
LASSO_PATH_DECADES = 3.0
ENCODINGS = (ENCODING_METRIC, ENCODING_ONE_HOT, ENCODING_SPLIT)
MISSING_OPTIONS = (MISSING_MEDIAN, MISSING_MEAN, MISSING_MODEL)
DEFAULT_SETTINGS = {"default": True}  # ElasticNet() of scikit-learn with alpha 1 and l1_ratio 0.5.
DEFAULT_PREPARATION = Preparation(encoding=ENCODING_METRIC, missing=MISSING_MEDIAN, scaling=SCALING_STANDARD)
MAX_ITERATIONS = 10000


def fit_and_predict_elastic_net(
    rows: FoldRows, seed: int, levels: Levels, lasso_path_length: int = LASSO_PATH_LENGTH
) -> FoldFit:
    """I am searching and fitting the elastic net on the training rows and predicting the held-out patients.

    Args:
        rows: What the elastic net may see in this fold.
        seed: The seed of the inner folds and of the model-based filling.
        levels: For each column its ordered levels or None.
        lasso_path_length: The number of lasso penalties per ridge penalty, which tests set lower for speed.

    Returns:
        The predictions for the held-out rows with the chosen candidate.
    """
    candidates = make_the_candidates(lasso_path_length)
    result = search.search_and_predict(
        rows, candidates, predict_with_each_setting, levels, seed, fit_the_chosen
    )
    # Because the search silences the convergence notes of its candidates, the record says whether coordinate
    # descent, the solver of scikit-learn's elastic net, converged for the chosen fit.
    hyperparameters = {**search.record_the_choice(result), "converged": result.model.converged}
    return FoldFit(predictions=result.predictions, hyperparameters=hyperparameters, search_trace=result.trace)


def make_the_candidates(lasso_path_length: int) -> list[search.Candidate]:
    """I am listing the default and then every grid point crossed with every encoding and every filling.

    A lasso position is the penalty in decades below the smallest penalty that sets every coefficient to zero.
    Because that smallest penalty depends on the rows, a position relative to it keeps its meaning across
    folds of different patients.
    """
    candidates = [search.Candidate(DEFAULT_SETTINGS, DEFAULT_PREPARATION)]
    lasso_positions = np.linspace(0.0, -LASSO_PATH_DECADES, lasso_path_length)
    for encoding in ENCODINGS:
        for missing in MISSING_OPTIONS:
            preparation = Preparation(encoding=encoding, missing=missing, scaling=SCALING_STANDARD)
            candidates.extend(
                search.Candidate({"ridge_penalty": ridge, "lasso_position": float(position)}, preparation)
                for ridge in RIDGE_PENALTIES
                for position in lasso_positions
            )
    return candidates


def predict_with_each_setting(
    settings: list[dict], prepared: PreparedRows, outcome: np.ndarray, groups: np.ndarray | None, seed: int
) -> np.ndarray:
    """I am fitting every setting on the prepared training rows and predicting the other rows with each.

    The settings of one ridge penalty are fitted from the largest lasso penalty down, so each fit starts from
    the previous solution as glmnet, the package of Friedman et al. 2010, does along its path.

    Args:
        settings: The settings to fit.
        prepared: The prepared rows.
        outcome: The standardised outcome of the training rows.
        groups: Unused because a penalised fit has no held-back rows.
        seed: Unused because coordinate descent is deterministic.

    Returns:
        One row of predictions per setting in the order given.
    """
    # 1. Finding the smallest lasso weight that sets every coefficient to zero on these rows.
    predictions = np.zeros((len(settings), len(prepared.other)))
    largest_lasso = np.abs(prepared.train.T @ (outcome - outcome.mean())).max() / len(outcome)
    # 2. Ordering the settings along the path of each ridge penalty.
    path_order = sorted(range(len(settings)), key=lambda index: order_along_the_path(settings[index]))
    model = ElasticNet(max_iter=MAX_ITERATIONS, warm_start=True)
    previous_ridge = None
    # 3. Fitting each setting from the previous solution of its ridge penalty.
    for index in path_order:
        setting = settings[index]
        if setting.get("default"):
            predictions[index] = fit_the_default(prepared, outcome)
            continue
        if setting["ridge_penalty"] != previous_ridge:
            model = ElasticNet(max_iter=MAX_ITERATIONS, warm_start=True)
            previous_ridge = setting["ridge_penalty"]
        predictions[index] = solve_one_grid_point(model, prepared, outcome, setting, largest_lasso).predict(
            prepared.other
        )
    return predictions


def order_along_the_path(setting: dict) -> tuple[float, float]:
    """I am ordering settings by ridge penalty and then from the largest lasso penalty down."""
    if setting.get("default"):
        return (-1.0, 0.0)
    return (setting["ridge_penalty"], -setting["lasso_position"])


def fit_the_default(prepared: PreparedRows, outcome: np.ndarray) -> np.ndarray:
    """I am fitting the package default of scikit-learn and predicting the other rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return ElasticNet(max_iter=MAX_ITERATIONS).fit(prepared.train, outcome).predict(prepared.other)


@dataclass(frozen=True)
class LinearFit:
    """Holds one fitted elastic net as its coefficients on the prepared columns and its intercept.

    Attributes:
        coefficients: The coefficients on the prepared columns.
        intercept: The intercept.
        converged: Whether coordinate descent stopped before its iteration cap.
    """

    coefficients: np.ndarray
    intercept: float
    converged: bool = True

    def predict(self, rows: np.ndarray) -> np.ndarray:
        """I am predicting prepared rows with the coefficients and the intercept."""
        return rows @ self.coefficients + self.intercept


def fit_the_chosen(
    setting: dict, prepared: PreparedRows, outcome: np.ndarray, groups: np.ndarray | None, seed: int
) -> tuple[LinearFit, np.ndarray]:
    """I am refitting one setting as the search refits its best and returning the fit with its predictions.

    The search refits its best setting alone on a fresh model, so this refit repeats it exactly. An
    explanation rebuilds the elastic net this way instead of loading a saved model.

    Args:
        setting: The chosen setting.
        prepared: The prepared rows.
        outcome: The standardised outcome of the training rows.
        groups: Unused because a penalised fit has no held-back rows.
        seed: Unused because coordinate descent is deterministic.

    Returns:
        The fitted coefficients and intercept with the predictions for the other rows.
    """
    # 1. Refitting the package default where it was chosen.
    if setting.get("default"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = ElasticNet(max_iter=MAX_ITERATIONS).fit(prepared.train, outcome)
        fit = LinearFit(model.coef_.copy(), float(model.intercept_), bool(model.n_iter_ < MAX_ITERATIONS))
        return fit, model.predict(prepared.other)
    # 2. Refitting the chosen grid point alone on a fresh model.
    largest_lasso = np.abs(prepared.train.T @ (outcome - outcome.mean())).max() / len(outcome)
    model = ElasticNet(max_iter=MAX_ITERATIONS, warm_start=True)
    fit = solve_one_grid_point(model, prepared, outcome, setting, largest_lasso)
    return fit, fit.predict(prepared.other)


def solve_one_grid_point(
    model: ElasticNet, prepared: PreparedRows, outcome: np.ndarray, setting: dict, largest_lasso: float
) -> LinearFit:
    """I am fitting the naive elastic net at one grid point and rescaling it as Zou and Hastie do.

    The objective of scikit-learn weighs the lasso part by alpha times l1_ratio and the ridge part by alpha
    times one minus l1_ratio. Zou and Hastie multiply the naive estimate, the coefficients before rescaling,
    by one plus lambda2 (eq. 12 on p. 307). The intercept follows from the training means, so the rescaled
    line still passes through them.

    Args:
        model: An elastic net that keeps its last solution as the start of the next fit.
        prepared: The standardised rows.
        outcome: The standardised outcome of the training rows.
        setting: The ridge penalty and the lasso position.
        largest_lasso: The smallest lasso weight that sets every coefficient to zero on these rows.

    Returns:
        The rescaled coefficients with the intercept.
    """
    # 1. Turning the grid point into the weights of scikit-learn's objective.
    ridge = setting["ridge_penalty"]
    lasso = largest_lasso * 10.0 ** setting["lasso_position"]
    model.set_params(alpha=lasso + ridge, l1_ratio=lasso / (lasso + ridge))
    # 2. Fitting the naive elastic net from the previous solution.
    with warnings.catch_warnings():
        # I am silencing convergence notes because the inner error ranks such fits.
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(prepared.train, outcome)
    # 3. Rescaling the coefficients and passing the line through the training means.
    coefficients = (1.0 + ridge) * model.coef_
    intercept = outcome.mean() - prepared.train.mean(axis=0) @ coefficients
    return LinearFit(coefficients, float(intercept), bool(model.n_iter_ < MAX_ITERATIONS))
