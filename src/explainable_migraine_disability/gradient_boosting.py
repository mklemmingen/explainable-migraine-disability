"""How does gradient boosting with CatBoost fit and predict inside one fold?

I am searching the package default first and then 100 configurations drawn at random from the CatBoost space
of Hollmann et al. 2025 https://doi.org/10.1038/s41586-024-08328-6 (Extended Data Table 5). Koster and Sigrist
2026 https://doi.org/10.1016/j.mlwa.2026.100969 find that "using less than approximately 100 trials often
yields inaccurate models" and that early stopping, which ends the boosting once the error on held-back rows
stops falling, should set the number of trees (p. 1). The trees treat
missing answers themselves as Perez-Lebel et al. 2022 https://doi.org/10.1093/gigascience/giac013 (p. 1)
recommend. The steps follow the diagram `diagrams/model_gradient_boosting.puml`.
"""

from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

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
LEARNING_RATE_LOG_LOW = -5.0  # Natural log bounds as Hollmann et al. print them.
LEARNING_RATE_LOG_HIGH = 0.0
RANDOM_STRENGTH_LOW, RANDOM_STRENGTH_HIGH = 1, 20
L2_LEAF_REG_LOG_LOW, L2_LEAF_REG_LOG_HIGH = 0.0, float(np.log(10.0))
LEAF_ESTIMATION_ITERATIONS_LOW, LEAF_ESTIMATION_ITERATIONS_HIGH = 1, 20
# Early stopping replaces the tree count of the published space. The cap is the top of that space's range.
TREE_COUNT_CAP = 4000
# Holzmueller et al. 2024 https://doi.org/10.52202/079017-0837 find that regression "only deteriorate[s]
# slightly for low patiences of 10 or 20 iterations" (p. 23 of arXiv:2407.04491v3). In their Figure B.2
# (p. 25) CatBoost's regression error rises by about 0.6 percent at a patience of 10 and 0.2 percent at 20.
# It is level from 50 on, which makes 50 the lowest patience without a visible loss.
EARLY_STOPPING_ROUNDS = 50
# Koster and Sigrist hold back a fifth of the training rows to stop on and then retrain on all of them (p. 2).
HELD_BACK_SHARE = 0.2
# The bagging temperature of the published space acts only with the Bayesian bootstrap (CatBoost's parameter
# reference for bagging_temperature). CatBoost 1.2 bootstraps by MVS on the CPU by default, where it drops the
# temperature without a warning. Every drawn configuration therefore names the Bayesian bootstrap.
BOOTSTRAP_OF_THE_SPACE = "Bayesian"
ENCODINGS = (ENCODING_METRIC, ENCODING_ONE_HOT)
MISSING_OPTIONS = (MISSING_NATIVE,)
SCALINGS = (SCALING_NONE,)
DEFAULT_SETTINGS: dict = {}  # CatBoostRegressor() with its own 1000 trees and no early stopping.


def fit_and_predict_gradient_boosting(
    rows: FoldRows, seed: int, levels: Levels, configuration_count: int = CONFIGURATION_COUNT
) -> FoldFit:
    """I am searching and fitting CatBoost on the training rows and predicting the held-out patients.

    Args:
        rows: What the booster may see in this fold.
        seed: The seed of the random search, the inner folds and the boosting.
        levels: For each column its ordered levels or None.
        configuration_count: The number of random configurations after the default.

    Returns:
        The predictions for the held-out rows with the chosen candidate.
    """
    candidates = make_the_candidates(configuration_count, seed)
    result = search.search_and_predict(
        rows,
        candidates,
        predict_with_each_setting,
        levels,
        seed,
        fit_the_chosen,
        stop_on_the_scored_rows=True,
    )
    # The record names the trees the chosen booster kept after its early stopping.
    hyperparameters = {**search.record_the_choice(result), "trees": int(result.model.tree_count_)}
    return FoldFit(
        predictions=result.predictions,
        hyperparameters=hyperparameters,
        model=result.model,
        search_trace=result.trace,
    )


def make_the_candidates(configuration_count: int, seed: int) -> list[search.Candidate]:
    """I am listing the default and then configurations drawn from the published space with its log draws."""
    generator = np.random.default_rng(seed)
    default = search.Candidate(
        DEFAULT_SETTINGS, Preparation(ENCODING_METRIC, MISSING_NATIVE, scaling=SCALING_NONE)
    )
    drawn = [
        search.Candidate(
            {
                "learning_rate": float(
                    np.exp(generator.uniform(LEARNING_RATE_LOG_LOW, LEARNING_RATE_LOG_HIGH))
                ),
                "random_strength": int(generator.integers(RANDOM_STRENGTH_LOW, RANDOM_STRENGTH_HIGH + 1)),
                "l2_leaf_reg": float(np.exp(generator.uniform(L2_LEAF_REG_LOG_LOW, L2_LEAF_REG_LOG_HIGH))),
                "bootstrap_type": BOOTSTRAP_OF_THE_SPACE,
                "bagging_temperature": float(generator.uniform(0.0, 1.0)),
                "leaf_estimation_iterations": int(
                    generator.integers(LEAF_ESTIMATION_ITERATIONS_LOW, LEAF_ESTIMATION_ITERATIONS_HIGH + 1)
                ),
            },
            search.draw_a_preparation(generator, ENCODINGS, MISSING_OPTIONS, SCALINGS),
        )
        for _ in range(configuration_count)
    ]
    return [default, *drawn]


def predict_with_each_setting(  # noqa: PLR0913 (the search passes the scored outcome only to stop on it)
    settings: list[dict],
    prepared: PreparedRows,
    outcome: np.ndarray,
    groups: np.ndarray | None,
    seed: int,
    validation_outcome: np.ndarray,
) -> np.ndarray:
    """I am fitting one booster per setting and predicting the other rows with each.

    In the search a drawn setting is fitted on all the rows it is given. It stops adding trees once the error
    on the scored rows has not fallen for 50 rounds. Koster and Sigrist 2026
    https://doi.org/10.1016/j.mlwa.2026.100969 choose the rounds "by monitoring a validation loss on the
    validation data sets" (p. 3) that score each setting (p. 2). The default fits CatBoost's own count on all
    the rows.

    Args:
        settings: The settings to fit.
        prepared: The prepared rows.
        outcome: The standardised outcome of the training rows.
        groups: The patient of each training row, which keeps the copies of one patient on one side.
        seed: The seed of the held-back rows and the boosting.
        validation_outcome: The standardised outcome of the other rows to stop on.

    Returns:
        One row of predictions per setting in the order given.
    """
    return np.vstack(
        [stop_on_the_scored_rows(one, prepared, outcome, validation_outcome, seed) for one in settings]
    )


def stop_on_the_scored_rows(
    setting: dict, prepared: PreparedRows, outcome: np.ndarray, validation_outcome: np.ndarray, seed: int
) -> np.ndarray:
    """I am fitting one booster on all the given rows, stopping on the scored rows and predicting them."""
    if not setting:
        return build_one_booster(setting, seed).fit(prepared.train, outcome).predict(prepared.other)
    booster = build_one_booster(setting, seed, TREE_COUNT_CAP)
    booster.fit(
        prepared.train,
        outcome,
        eval_set=(prepared.other, validation_outcome),
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        use_best_model=True,
    )
    return booster.predict(prepared.other)


def fit_the_chosen(
    setting: dict, prepared: PreparedRows, outcome: np.ndarray, groups: np.ndarray | None, seed: int
) -> tuple[CatBoostRegressor, np.ndarray]:
    """I am fitting one booster with one setting and returning it with its predictions for the other rows.

    The held-back rows depend on the seed and the groups alone, so every setting of one search stops on the
    same rows.
    """
    if not setting:
        booster = build_one_booster(setting, seed).fit(prepared.train, outcome)
        return booster, booster.predict(prepared.other)
    # 1. Finding the number of trees by early stopping on the held-back rows.
    fit_rows, stop_rows = search.hold_back_rows(len(outcome), groups, HELD_BACK_SHARE, seed)
    stopped = build_one_booster(setting, seed, TREE_COUNT_CAP)
    stopped.fit(
        prepared.train[fit_rows],
        outcome[fit_rows],
        eval_set=(prepared.train[stop_rows], outcome[stop_rows]),
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    )
    tree_count = stopped.get_best_iteration() + 1
    # 2. Refitting on all the rows with that number of trees.
    refitted = build_one_booster(setting, seed, tree_count).fit(prepared.train, outcome)
    return refitted, refitted.predict(prepared.other)


def save_the_model(model: CatBoostRegressor, path_stem: Path) -> Path:
    """I am saving a fitted booster in CatBoost's own binary format."""
    path = path_stem.with_suffix(".cbm")
    model.save_model(str(path))
    return path


def load_the_model(path: Path) -> CatBoostRegressor:
    """I am loading a booster saved by save_the_model."""
    return CatBoostRegressor().load_model(str(path))


def build_one_booster(setting: dict, seed: int, tree_count: int | None = None) -> CatBoostRegressor:
    """I am building one quiet booster on one thread without the scratch files CatBoost writes."""
    trees = {"iterations": tree_count} if tree_count else {}
    return CatBoostRegressor(
        **setting,
        **trees,
        loss_function="RMSE",
        random_seed=seed,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
