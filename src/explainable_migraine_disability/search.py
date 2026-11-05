"""How does a model family choose its settings inside the training rows of one fold?

The search fits every step on the training rows of a fold, as the thesis requirement EVAL-2 asks. Tsamardinos
et al. 2015 https://doi.org/10.1142/s0218213015400230 (p. 1540023-4) count the methods of imputation and the
other preparation steps among the choices of one configuration with the model. I therefore let the inner folds
judge the encoding, the filling and the scaling together with the model settings. At small samples a longer
search can overfit the folds it is scored on (Schneider et al. 2025 in PMLR volume 293 p. 9). The outer folds
measure what such overfitting costs.

I am scoring every candidate of a family by its mean squared error over 5 inner folds, a cross-validation
within the training rows of one outer fold. A candidate is one setting of the model with one filling of
missing answers, one encoding and one scaling. The package default comes first as in Hollmann et al. 2025
https://doi.org/10.1038/s41586-024-08328-6 (Methods under Metrics and cross-validation). The family's random
or listed candidates follow, because randomly chosen trials are more efficient than trials on a grid (Bergstra
and Bengio 2012 in JMLR volume 13 p. 281). The best candidate is refitted on all training rows and predicts
the held-out patients. A tie goes to the earlier candidate, so the default wins a tie.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from explainable_migraine_disability.evaluation import FoldRows, make_the_inner_folds
from explainable_migraine_disability.preprocessing import (
    Levels,
    Preparation,
    PreparedRows,
    encode_and_scale,
    fill_the_missing_answers,
    find_the_categorical_columns,
    prepare_the_rows,
)


@dataclass(frozen=True)
class Candidate:
    """Holds one candidate of a search.

    Attributes:
        settings: The keyword values of the model as the family's own fit reads them.
        preparation: The filling, the encoding and the scaling of the rows.
    """

    settings: dict
    preparation: Preparation


@dataclass(frozen=True)
class SearchResult:
    """Holds what a search chose and what the chosen candidate predicts.

    Attributes:
        best: The chosen candidate.
        inner_mse: Its mean squared error over the inner folds on the standardised outcome.
        candidate_count: The number of candidates scored.
        predictions: Its predictions for the held-out rows on the standardised outcome.
        model: The chosen candidate refitted on all training rows, or None for a family that keeps no model.
        trace: Every candidate with its error in every inner fold.
    """

    best: Candidate
    inner_mse: float
    candidate_count: int
    predictions: np.ndarray
    model: object | None = None
    trace: object | None = None


@dataclass(frozen=True)
class SearchTrace:
    """Holds every candidate of one search with its scores, so the search can be drawn without a rerun.

    Attributes:
        candidates: Every candidate in search order.
        inner_fold_mse: The mean squared error of each candidate in each inner fold, with one row per inner
            fold.
        inner_fold_sizes: The number of validation rows of each inner fold.
        chosen: The position of the chosen candidate.
    """

    candidates: list
    inner_fold_mse: np.ndarray
    inner_fold_sizes: np.ndarray
    chosen: int


# A family predicts with each of several settings on rows prepared one way. It returns one row of predictions
# per setting. A family whose settings share work, such as a penalty path, fits them together.
PredictWithEachSetting = Callable[[list[dict], PreparedRows, np.ndarray, np.ndarray | None, int], np.ndarray]
# A family that keeps its model refits the chosen setting with this and returns the model and its predictions.
FitTheChosen = Callable[[dict, PreparedRows, np.ndarray, np.ndarray | None, int], tuple[object, np.ndarray]]


def draw_a_preparation(
    generator: np.random.Generator,
    encodings: tuple[str, ...],
    missing_options: tuple[str, ...],
    scalings: tuple[str, ...],
) -> Preparation:
    """I am drawing one encoding, one filling and one scaling with equal chances among the family's own."""
    encoding = encodings[int(generator.integers(len(encodings)))]
    missing = missing_options[int(generator.integers(len(missing_options)))]
    scaling = scalings[int(generator.integers(len(scalings)))]
    return Preparation(encoding=encoding, missing=missing, scaling=scaling)


def search_and_predict(  # noqa: PLR0913 (each argument is one part of the search)
    rows: FoldRows,
    candidates: list[Candidate],
    predict_with_each_setting: PredictWithEachSetting,
    levels: Levels,
    seed: int,
    fit_the_chosen: FitTheChosen,
    stop_on_the_scored_rows: bool = False,
) -> SearchResult:
    """I am choosing the candidate with the smallest inner error and predicting the held-out rows with it.

    Args:
        rows: What the family may see in this fold.
        candidates: The default first and then the family's other candidates.
        predict_with_each_setting: The family's own fit and predict for several settings.
        levels: For each column its ordered levels or None.
        seed: The seed of the inner folds and of every fit.
        fit_the_chosen: The family's own fit of one setting that returns the fitted model, or None for a
            family that keeps no model, and the predictions for the held-out rows.
        stop_on_the_scored_rows: Whether the family receives the outcome of each inner validation fold to stop
            its boosting on, as Koster and Sigrist 2026 https://doi.org/10.1016/j.mlwa.2026.100969 stop on the
            validation rows they score (pp. 2, 3).

    Returns:
        The chosen candidate with its inner error, its predictions for the held-out rows and its model where
        it is kept.

    """
    # 1. Scoring every candidate in every inner fold and pooling the errors over the inner folds.
    squared_errors, fold_sizes = score_the_candidates(
        rows, candidates, predict_with_each_setting, levels, seed, stop_on_the_scored_rows
    )
    inner_errors = squared_errors.sum(axis=0) / len(rows.train_outcome)
    best = int(np.argmin(inner_errors))
    # 2. Refitting the best candidate on all training rows and predicting the held-out patients.
    prepared = prepare_the_rows(
        rows.train_predictors, rows.test_predictors, candidates[best].preparation, levels, seed
    )
    model, predictions = fit_the_chosen(
        candidates[best].settings, prepared, rows.train_outcome, rows.train_groups, seed
    )
    return SearchResult(
        best=candidates[best],
        inner_mse=float(inner_errors[best]),
        candidate_count=len(candidates),
        predictions=predictions,
        model=model,
        trace=SearchTrace(
            candidates=candidates,
            inner_fold_mse=squared_errors / fold_sizes[:, None],
            inner_fold_sizes=fold_sizes,
            chosen=best,
        ),
    )


def score_the_candidates(  # noqa: PLR0913 (stopping on the scored rows is the one optional step)
    rows: FoldRows,
    candidates: list[Candidate],
    predict_with_each_setting: PredictWithEachSetting,
    levels: Levels,
    seed: int,
    stop_on_the_scored_rows: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """I am computing each candidate's summed squared error in each inner fold of the training rows.

    Each inner fold prepares its rows once per preparation. Every candidate of that preparation is then scored
    on the same prepared rows. The inner validation rows shape no fitted value, except the number of boosting
    rounds of a family that stops on them.

    Args:
        rows: What the family may see in this fold.
        candidates: The candidates of the search.
        predict_with_each_setting: The family's own fit and predict for several settings.
        levels: For each column its ordered levels or None.
        seed: The seed of the inner folds and of every fit.
        stop_on_the_scored_rows: Whether the family receives the outcome of the inner validation rows to stop
            on.

    Returns:
        The summed squared error of each candidate with one row per inner fold and the size of each inner
        fold.
    """
    # 1. Drawing the inner folds and grouping the candidates that share one preparation.
    inner_folds = make_the_inner_folds(len(rows.train_outcome), seed, rows.train_groups)
    by_preparation = group_the_candidates_by_preparation(candidates)
    squared_errors = np.zeros((len(inner_folds), len(candidates)))
    fold_sizes = np.array([len(inner_valid) for _, inner_valid in inner_folds])
    # 2. Preparing each inner fold once per preparation and scoring every candidate of it on the same rows.
    for fold_number, (inner_train, inner_valid) in enumerate(inner_folds):
        train_rows, valid_rows = rows.train_predictors[inner_train], rows.train_predictors[inner_valid]
        inner_groups = None if rows.train_groups is None else rows.train_groups[inner_train]
        filled_by_kind = {}
        for preparation, positions in by_preparation.items():
            # The filling depends on the encoding only through which columns are categorical, so each pair of
            # a filling and a set of categorical columns is fitted once per inner fold.
            categorical = find_the_categorical_columns(train_rows, levels, preparation.encoding)
            key = (preparation.missing, categorical.tobytes())
            if key not in filled_by_kind:
                filled_by_kind[key] = fill_the_missing_answers(
                    train_rows, valid_rows, preparation.missing, seed, categorical
                )
            prepared = encode_and_scale(*filled_by_kind[key], preparation, levels, seed)
            settings = [candidates[position].settings for position in positions]
            scored = rows.train_outcome[inner_valid]
            stopping = {"validation_outcome": scored} if stop_on_the_scored_rows else {}
            predictions = predict_with_each_setting(
                settings, prepared, rows.train_outcome[inner_train], inner_groups, seed, **stopping
            )
            errors = ((rows.train_outcome[inner_valid] - predictions) ** 2).sum(axis=1)
            squared_errors[fold_number, positions] = errors
    # 3. Returning the summed errors with the size of each inner fold.
    return squared_errors, fold_sizes


def group_the_candidates_by_preparation(candidates: list[Candidate]) -> dict[Preparation, list[int]]:
    """I am listing the positions of the candidates that share each preparation in their search order."""
    groups: dict[Preparation, list[int]] = {}
    for position, candidate in enumerate(candidates):
        groups.setdefault(candidate.preparation, []).append(position)
    return groups


def hold_back_rows(
    row_count: int, groups: np.ndarray | None, held_back_share: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """I am splitting the rows of one fit into those it learns from and those its early stopping watches.

    Args:
        row_count: The number of rows the fit is given.
        groups: The patient of each row, which keeps the copies of one patient on one side, or None.
        held_back_share: The share of rows held back.
        seed: The seed of the split.

    Returns:
        The positions of the rows to learn from and of the held-back rows.
    """
    positions = np.arange(row_count)
    if groups is None:
        splitter = ShuffleSplit(n_splits=1, test_size=held_back_share, random_state=seed)
        return next(splitter.split(positions))
    splitter = GroupShuffleSplit(n_splits=1, test_size=held_back_share, random_state=seed)
    return next(splitter.split(positions, groups=groups))


def record_the_choice(result: SearchResult) -> dict:
    """I am writing the chosen candidate as one flat record of settings for the run summary.

    This serves the thesis requirement EVAL-1, which asks for the values each fitted model used.
    """
    return {
        **result.best.settings,
        "encoding": result.best.preparation.encoding,
        "missing": result.best.preparation.missing,
        "scaling": result.best.preparation.scaling,
        "inner_mse_standardised": result.inner_mse,
        "candidates_scored": result.candidate_count,
    }
