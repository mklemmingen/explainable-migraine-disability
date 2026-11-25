"""Which predictors does one fitted model lean on and in which direction do they move its predictions?

This applies the thesis requirement MODEL-3.

Shuffling one predictor's answers between patients measures how much a fitted model relies on them. Hooker et
al. 2021 https://doi.org/10.1007/s11222-021-10057-z (p. 4) find that shuffling alone makes a flexible model
extrapolate where predictors correlate. They ask for refitting beside it, and I am therefore measuring both.
The shuffle follows Fisher and Rudin and Dominici 2019 in JMLR volume 20 https://jmlr.org/papers/v20/18-760.html
(p. 8 of arXiv:1801.01489v5), who swap the answer over every pair of patients instead of drawing random
shuffles. Removing a predictor and refitting is leave-one-covariate-out as Lei et al. 2018
https://doi.org/10.1080/01621459.2017.1307116 define it. Both rises in error are measured on the held-out
patients of the fold.

The direction of an effect comes from accumulated local effects, which average the differences between
neighbouring answers among the rows that gave those answers, so each training row is set only to the answers
around its own. Apley and Zhu 2020 https://doi.org/10.1111/rssb.12377 (p. 1059) show that partial dependence,
which sets every row to every answer, can mislead when predictors correlate while accumulated local effects do
not. A single-choice question kept as one 0 or 1 column per code counts as one predictor. Its columns are
swapped and set together. Its codes are ordered as Apley and Zhu order the levels of a nominal predictor. The
steps follow the diagram `diagrams/importance.puml`.
"""

from dataclasses import dataclass, replace

import numpy as np

from explainable_migraine_disability.arms import fit_the_chosen_of, predict_with_the_model
from explainable_migraine_disability.preprocessing import (
    FittedPreparation,
    Levels,
    Preparation,
    PreparedRows,
    fit_the_preparation,
)
from explainable_migraine_disability.scheme import SCHEME_BY_NAME

# The record of a fold's chosen candidate holds these keys beside the model's own settings.
RECORD_KEYS = (
    "encoding",
    "missing",
    "scaling",
    "inner_mse_standardised",
    "candidates_scored",
    "outcome_mean",
    "outcome_sd",
    "arm",
    "model_version",
    "trees",
    "converged",
)
# TabPFN in its default setting reads the rows as they are, so its record names no preparation.
AS_GIVEN = Preparation(encoding="metric", missing="native", scaling="none")
# Chosen for memory. A block of 50000 rows of 223 answers takes about 90 MB before it is encoded.
ROWS_PER_BLOCK = 50000


@dataclass(frozen=True)
class RebuiltFold:
    """Holds one fold of the family comparison with the model it fitted.

    Attributes:
        arm: The arm of the family comparison.
        setting: The chosen settings of the model.
        preparation: The chosen filling and encoding and scaling.
        levels: For each column its ordered levels or None.
        seed: The seed the fold's fit used.
        train_rows: The training rows with NaN for a missing answer.
        train_outcome: The outcome of the training rows in points.
        test_rows: The held-out rows.
        test_outcome: The outcome of the held-out patients in points.
        model: The fitted model.
        prepared: The fold's preparation fitted once on its training rows or None until it is fitted.
    """

    arm: str
    setting: dict
    preparation: Preparation
    levels: Levels
    seed: int
    train_rows: np.ndarray
    train_outcome: np.ndarray
    test_rows: np.ndarray
    test_outcome: np.ndarray
    model: object
    prepared: FittedPreparation | None = None

    @property
    def outcome_scale(self) -> tuple[float, float]:
        """The mean and the standard deviation that standardised the training outcome."""
        return float(self.train_outcome.mean()), float(self.train_outcome.std())


def read_the_chosen_candidate(record: dict) -> tuple[dict, Preparation]:
    """I am splitting a fold's record into the model's settings and its preparation."""
    setting = {key: value for key, value in record.items() if key not in RECORD_KEYS}
    if "encoding" not in record:
        return setting, AS_GIVEN
    return setting, Preparation(record["encoding"], record["missing"], record["scaling"])


def refit_the_chosen(fold: RebuiltFold) -> tuple[object, np.ndarray]:
    """I am refitting the chosen candidate on the training rows and predicting the held-out patients.

    The elastic net is rebuilt this way. The other families load the model their fold saved. The fold's
    preparation, when fitted by fit_its_preparation, is reused here.
    """
    mean, spread = fold.outcome_scale
    fitted = fold.prepared or fit_its_preparation(fold).prepared
    prepared = PreparedRows(fitted.train, fitted.apply(fold.test_rows))
    standardised = (fold.train_outcome - mean) / spread
    model, predictions = fit_the_chosen_of(fold.arm)(fold.setting, prepared, standardised, None, fold.seed)
    return model, predictions * spread + mean


def fit_its_preparation(fold: RebuiltFold) -> RebuiltFold:
    """I am fitting the fold's filling and encoding and scaling once on its training rows.

    The fit is the one prepare_the_rows makes, so every row is prepared exactly as the fold prepared it.
    Fitting once pays because a model-based filling takes minutes to fit while an explanation predicts many
    blocks of rows with one fold.
    """
    fitted = fit_the_preparation(fold.train_rows, fold.preparation, fold.levels, fold.seed)
    return replace(fold, prepared=fitted)


def predict_in_points(fold: RebuiltFold, rows: np.ndarray) -> np.ndarray:
    """I am preparing rows with values from the training rows and predicting them with the fold's model.

    Every filling and encoding and scaling is fitted on the training rows and applied to each row on its own.
    The blocks therefore change no prediction. A fold whose preparation is not yet fitted is fitted here.
    """
    fitted = fold.prepared or fit_its_preparation(fold).prepared
    mean, spread = fold.outcome_scale
    predictions = []
    for start in range(0, len(rows), ROWS_PER_BLOCK):
        block = fitted.apply(rows[start : start + ROWS_PER_BLOCK])
        predictions.append(predict_with_the_model(fold.arm, fold.model, block))
    return np.concatenate(predictions) * spread + mean


def check_the_rebuild(rebuilt: np.ndarray, saved: np.ndarray, tolerance: float) -> float:
    """I am refusing a rebuilt fold whose predictions differ from the saved ones by more than the tolerance.

    Returns:
        The largest absolute difference in points.

    Raises:
        ValueError: A prediction differs by more than the tolerance.
    """
    difference = float(np.max(np.abs(rebuilt - saved)))
    if not difference <= tolerance:
        raise ValueError(f"The rebuilt fold differs from its saved predictions by {difference} points")
    return difference


def switch_every_pair(test_rows: np.ndarray, column: int | np.ndarray) -> np.ndarray:
    """I am giving each held-out patient the answer of every other held-out patient in one column or a group.

    A group of columns is swapped together, as the grouped permutation importance of Au et al. 2022
    https://doi.org/10.1007/s10618-022-00840-5 asks, so the partner's answers to all items of the group
    arrive at once.

    Returns:
        One row per ordered pair of distinct patients in the order of `arrange_the_pairs`.
    """
    count = len(test_rows)
    patient, partner = np.nonzero(~np.eye(count, dtype=bool))
    rows = test_rows[patient].copy()
    rows[:, column] = test_rows[partner][:, column]
    return rows


def arrange_the_pairs(predictions: np.ndarray, count: int) -> np.ndarray:
    """I am placing the switched predictions with the patient in the row and the partner in the column.

    The diagonal stays NaN where a patient would keep their own answer.
    """
    patient, partner = np.nonzero(~np.eye(count, dtype=bool))
    switched = np.full((count, count), np.nan)
    switched[patient, partner] = predictions
    return switched


def summarise_the_switches(switched: np.ndarray, outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """I am averaging each patient's switched predictions and switched squared errors over their partners.

    The partners are every other patient or the patient's partner in each shuffle.

    Returns:
        The mean switched squared error and the mean switched prediction of each patient.
    """
    squared = (outcome[:, None] - switched) ** 2
    return np.nanmean(squared, axis=1), np.nanmean(switched, axis=1)


def refit_without(fold: RebuiltFold, column: int | np.ndarray) -> np.ndarray:
    """I am refitting the chosen candidate without one column or a group and predicting the held-out patients.

    Leaving a whole group out is the leave-one-group-out importance of Au et al. 2022
    https://doi.org/10.1007/s10618-022-00840-5.
    """
    kept = ~np.isin(np.arange(fold.train_rows.shape[1]), np.atleast_1d(column))
    reduced = RebuiltFold(
        arm=fold.arm,
        setting=fold.setting,
        preparation=fold.preparation,
        levels=tuple(level for level, keep in zip(fold.levels, kept, strict=True) if keep),
        seed=fold.seed,
        train_rows=fold.train_rows[:, kept],
        train_outcome=fold.train_outcome,
        test_rows=fold.test_rows[:, kept],
        test_outcome=fold.test_outcome,
        model=None,
    )
    return refit_the_chosen(reduced)[1]


def measure_the_spread_of_local_effects(
    curves: np.ndarray, values: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    """I am measuring how far the rows' local effects in each bin stray from the bin's mean effect.

    Gkolemis et al. 2023 https://doi.org/10.3233/faia230354 measure the heterogeneity of accumulated local
    effects by the standard deviation of the rows' local effects. A large spread suggests that the average
    direction does not hold for many patients. The bins are those of `accumulate_local_effects`.

    Returns:
        The standard deviation of the local effects in each bin with NaN where a bin holds fewer than two
        rows. The first bin stands at the second grid answer.
    """
    spread = np.full(len(grid), np.nan)
    if len(grid) < 2:
        return spread
    observed = ~np.isnan(values)
    bins = np.clip(np.searchsorted(grid, values[observed], side="left"), 1, len(grid) - 1)
    rows = np.flatnonzero(observed)
    for k in range(1, len(grid)):
        in_bin = rows[bins == k]
        if len(in_bin) > 1:
            spread[k] = float(np.std(curves[in_bin, k] - curves[in_bin, k - 1], ddof=1))
    return spread


def group_the_columns(columns: list[str]) -> dict[str, np.ndarray]:
    """I am grouping the model columns by the block of the survey each one comes from.

    Au et al. 2022 https://doi.org/10.1007/s10618-022-00840-5 group features by knowledge where the data
    define the groups. The blocks of the scheme, the survey's instruments and topics, are fixed before any
    outcome is seen. A one-hot column carries its question's name before the equals sign. A pooled
    free-text column carries the prefix of the questions it pools and ends on _rare.

    Raises:
        ValueError: A column belongs to no declared question or a pool spans two blocks.
    """
    groups: dict[str, list[int]] = {}
    for position, column in enumerate(columns):
        groups.setdefault(find_the_block_of(column), []).append(position)
    return {block: np.array(positions) for block, positions in groups.items()}


def find_the_block_of(column: str) -> str:
    """I am finding the block of the question a model column comes from."""
    # 1. Reading the question name before an equals sign.
    base = column.split("=")[0]
    if base in SCHEME_BY_NAME:
        return SCHEME_BY_NAME[base].block
    # 2. Reading a pool by the prefix of the questions it pools.
    prefix = base.removesuffix("_rare")
    return next(scheme.block for name, scheme in SCHEME_BY_NAME.items() if name.startswith(prefix))


def measure_the_effect_size(grid: np.ndarray, effects: np.ndarray, answers: np.ndarray) -> tuple:
    """I am summarising an accumulated-effect curve by its deviation and its range in points.

    Okoli 2023 https://doi.org/10.48550/arXiv.2310.09877 (a preprint, Eq. 1 and 2) defines the ALE range by
    the lowest and the highest effect. The ALE deviation is the mean absolute effect weighted by how many
    rows give each answer.

    Returns:
        The ALE deviation and the lowest and the highest effect.
    """
    given = answers[~np.isnan(answers)]
    counts = np.array([(given == answer).sum() for answer in grid], dtype=float)
    deviation = float((np.abs(effects) * counts).sum() / counts.sum())
    return deviation, float(effects.min()), float(effects.max())


def change_over_the_quartiles(grid: np.ndarray, effects: np.ndarray, answers: np.ndarray) -> float:
    """I am reading the accumulated effect's change from the lower to the upper quartile of the answers.

    Harrell 2015 https://doi.org/10.1007/978-3-319-19425-7_5 (p. 104) summarises an effect over the span from
    the 0.25 to the 0.75 quantile because it "contains half of the sample values". Where both quartiles fall
    on one answer the span holds no change. I then take the lowest to the highest answer as Harrell does for a
    binary predictor (p. 104).

    Args:
        grid: The answers of the curve without padding.
        effects: The accumulated effect at each answer.
        answers: The training answers of the predictor with NaN for a missing answer.

    Returns:
        The effect at the upper end of the span minus the effect at the lower end.
    """
    given = answers[~np.isnan(answers)]
    lower, upper = np.quantile(given, [0.25, 0.75])
    if upper == lower:
        lower, upper = given.min(), given.max()
    return float(np.interp(upper, grid, effects) - np.interp(lower, grid, effects))


def place_the_grid(values: np.ndarray) -> np.ndarray:
    """I am taking every distinct answer the training rows gave to a predictor as its grid.

    The data fix the grid, so no number of grid points is chosen. Apley and Zhu's estimator is meaningful for
    discrete predictors (p. 1067), and its bins may be as fine as the data.
    """
    return np.unique(values[~np.isnan(values)])


def find_the_neighbouring_answers(values: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """I am listing the predictions that accumulated local effects need from each training row.

    A row whose answer lies in the k-th bin is predicted at the bin's two grid answers, k - 1 and k, as
    Apley and Zhu's Eq. 15 and their package ALEPlot 1.1 evaluate each row at the two edges of its interval.
    A row with a missing answer falls in no bin and is predicted nowhere. The bins are those of
    `accumulate_local_effects`.

    Args:
        values: The training rows' answers to this predictor with NaN where missing.
        grid: The grid answers in rising order.

    Returns:
        The training row and the grid position of each prediction, two for every answered row.
    """
    if len(grid) < 2:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    rows = np.flatnonzero(~np.isnan(values))
    bins = np.clip(np.searchsorted(grid, values[rows], side="left"), 1, len(grid) - 1)
    return np.repeat(rows, 2), np.column_stack([bins - 1, bins]).ravel()


def set_the_answers(
    train_rows: np.ndarray, column: int, grid: np.ndarray, rows: np.ndarray, places: np.ndarray
) -> np.ndarray:
    """I am copying the listed training rows with the grid answer at each listed place put into one column."""
    chosen = train_rows[rows].copy()
    chosen[:, column] = grid[places]
    return chosen


def place_the_predictions(
    predictions: np.ndarray, rows: np.ndarray, places: np.ndarray, count: int, width: int
) -> np.ndarray:
    """I am placing predictions with one row per training row and one column per grid answer.

    A cell that was not predicted holds NaN. The effects read only the cells their bins need.
    """
    curves = np.full((count, width), np.nan)
    curves[rows, places] = predictions
    return curves


def accumulate_local_effects(curves: np.ndarray, values: np.ndarray, grid: np.ndarray) -> tuple:
    """I am accumulating the local effects of one predictor from its per-row predictions at each grid answer.

    The bins follow Apley and Zhu 2020 https://doi.org/10.1111/rssb.12377 (Eq. 15). The k-th bin holds the
    rows whose answer lies above the (k-1)-th grid answer and up to the k-th. The first bin also holds the
    lowest answer. Each bin's local effect is the mean difference of its rows' predictions between the bin's
    two grid answers. The accumulated effects are centred as the authors' package ALEPlot 1.1 centres them, by
    the midpoint of each bin weighted by its rows. Their Eq. 16 weights the upper end of each bin instead. The
    two differ by one constant. It shifts the curve and its range while every difference along the curve
    stays as it is. A row with a missing answer falls in no bin.

    Args:
        curves: The predictions with one row per training row and one column per grid answer.
        values: The training rows' answers to this predictor with NaN where missing.
        grid: The grid answers in rising order.

    Returns:
        The centred accumulated effect at each grid answer and the number of rows in each bin. The first bin
        count stands at the second grid answer.
    """
    counts = np.zeros(len(grid))
    effects = np.zeros(len(grid))
    if len(grid) < 2:
        return effects, counts
    observed = ~np.isnan(values)
    bins = np.clip(np.searchsorted(grid, values[observed], side="left"), 1, len(grid) - 1)
    rows = np.flatnonzero(observed)
    for k in range(1, len(grid)):
        in_bin = rows[bins == k]
        counts[k] = len(in_bin)
        if len(in_bin):
            effects[k] = float(np.mean(curves[in_bin, k] - curves[in_bin, k - 1]))
    accumulated = np.cumsum(effects)
    if counts[1:].sum() == 0:
        return accumulated, counts
    centre = np.sum((accumulated[:-1] + accumulated[1:]) / 2 * counts[1:]) / counts[1:].sum()
    return accumulated - centre, counts


@dataclass(frozen=True)
class Predictor:
    """Holds one predictor as the survey asked it, with the model columns that carry its answer.

    Attributes:
        name: The question's name, or the column's name where the column stands alone.
        positions: The model columns of the predictor in column order.
        nominal: Whether the predictor is a single-choice question kept as one 0 or 1 column per code. Its
            columns are switched and set together, so every row keeps exactly one code.
    """

    name: str
    positions: np.ndarray
    nominal: bool


def group_the_predictors(columns: list[str]) -> list[Predictor]:
    """I am joining the one 0 or 1 column per code of each nominal question into one predictor.

    The importance of a predictor coded as one column per answer is measured over all its columns together.
    Every other column stands alone. The predictors keep the order of their first column.
    """
    joined: dict[str, list[int]] = {}
    nominal: dict[str, bool] = {}
    for position, column in enumerate(columns):
        base = column.split("=")[0]
        scheme = SCHEME_BY_NAME.get(base)
        is_nominal = "=" in column and scheme is not None and scheme.answers.is_nominal
        name = base if is_nominal else column
        joined.setdefault(name, []).append(position)
        nominal[name] = is_nominal
    return [Predictor(name, np.array(positions), nominal[name]) for name, positions in joined.items()]


def read_the_codes(rows: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """I am reading which code each row gave to a nominal question as an index into its columns.

    Returns:
        The index of the column that holds 1 in each row, NaN where the question is unanswered.
    """
    block = rows[:, positions]
    answered = ~np.isnan(block).any(axis=1)
    codes = np.full(len(rows), np.nan)
    codes[answered] = np.argmax(block[answered], axis=1)
    return codes


def order_the_codes(train_rows: np.ndarray, predictor: Predictor, predictors: list[Predictor]) -> np.ndarray:
    """I am ordering the codes of a nominal question so that neighbouring codes have similar rows.

    An accumulated effect differences the model across neighbouring answers, whereas a nominal question has
    no order of its own. Apley and Zhu 2020 https://doi.org/10.1111/rssb.12377 order the levels "based on how
    dissimilar the sample values" of the other predictors are across them, by the first coordinate of
    multidimensional scaling of a dissimilarity summed over the other predictors (Appendix E, pp. 40 and 41
    of arXiv:1612.08468v2). The distances are those of their package ALEPlot 1.1. A nominal predictor adds
    half the summed difference of its code shares. Any other predictor adds the Kolmogorov-Smirnov distance,
    the largest gap between two cumulative distributions, over 100 quantiles of its answers. Codes no
    training row gave are left out. Missing answers of another predictor are left out of its distance.

    Returns:
        The indices of the given codes into the predictor's columns in their order.
    """
    codes = read_the_codes(train_rows, predictor.positions)
    given = np.unique(codes[~np.isnan(codes)]).astype(int)
    if len(given) < 2:
        return given
    distances = np.zeros((len(given), len(given)))
    members = [codes == code for code in given]
    for other in predictors:
        if other is predictor:
            continue
        if other.nominal:
            other_codes = read_the_codes(train_rows, other.positions)
            shares = np.array(
                [
                    [(other_codes[rows] == code).sum() / rows.sum() for code in range(len(other.positions))]
                    for rows in members
                ]
            )
            distances += np.abs(shares[:, None, :] - shares[None, :, :]).sum(axis=2) / 2
            continue
        values = train_rows[:, other.positions[0]]
        observed = ~np.isnan(values)
        if not observed.any():
            continue
        quantiles = np.quantile(values[observed], np.linspace(0, 1, 100))
        cumulative = []
        for rows in members:
            level_values = np.sort(values[rows & observed])
            cumulative.append(
                np.searchsorted(level_values, quantiles, side="right") / len(level_values)
                if len(level_values)
                else None
            )
        for first in range(len(given)):
            for second in range(first + 1, len(given)):
                if cumulative[first] is None or cumulative[second] is None:
                    continue
                distance = np.abs(cumulative[first] - cumulative[second]).max()
                distances[first, second] += distance
                distances[second, first] += distance
    return given[np.argsort(scale_to_one_dimension(distances), kind="stable")]


def scale_to_one_dimension(distances: np.ndarray) -> np.ndarray:
    """I am placing items on a line by classical multidimensional scaling of their distances.

    The coordinate is the leading eigenvector of the double-centred squared distances scaled by the root of
    its eigenvalue, as R's cmdscale with k = 1 computes it. Its sign is arbitrary because reversing the order
    reverses no accumulated effect per code.
    """
    count = len(distances)
    centring = np.eye(count) - np.full((count, count), 1 / count)
    inner = -0.5 * centring @ (distances**2) @ centring
    values, vectors = np.linalg.eigh(inner)
    return vectors[:, -1] * np.sqrt(max(values[-1], 0.0))


def find_the_neighbouring_codes(codes: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """I am listing the predictions that the effects of a nominal question need from each training row.

    A row whose code stands at place r of the order belongs to the steps from r - 1 to r and from r to r + 1
    in `accumulate_code_effects`, so it is predicted at the places r - 1, r and r + 1 that exist. A row
    without an answer is predicted nowhere.

    Returns:
        The training row and the place in the order of each prediction.
    """
    if len(order) < 2:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    place = np.full(len(codes), -1)
    for rank, code in enumerate(order):
        place[codes == code] = rank
    rows, places = [], []
    for shift in (-1, 0, 1):
        answered = np.flatnonzero((place >= 0) & (place + shift >= 0) & (place + shift < len(order)))
        rows.append(answered)
        places.append(place[answered] + shift)
    return np.concatenate(rows), np.concatenate(places)


def set_the_codes(
    train_rows: np.ndarray, positions: np.ndarray, order: np.ndarray, rows: np.ndarray, places: np.ndarray
) -> np.ndarray:
    """I am copying the listed training rows with the code at each listed place put into a nominal question.

    The question's columns become 0 except the code's column, which becomes 1.
    """
    chosen = train_rows[rows].copy()
    chosen[:, positions] = 0.0
    chosen[np.arange(len(rows)), positions[order[places]]] = 1.0
    return chosen


def accumulate_code_effects(curves: np.ndarray, codes: np.ndarray, order: np.ndarray) -> tuple:
    """I am accumulating the local effects of a nominal question across its ordered codes.

    As in ALEPlot 1.1, the step between two neighbouring codes averages the change of the prediction from the
    lower to the upper code over the rows that gave either of the two. The accumulated effects start at 0 and
    are centred by each code's share of the rows. Rows without an answer fall in no step.

    Args:
        curves: The predictions with one row per training row and one column per code in the given order.
        codes: Each training row's code as an index into the question's columns, NaN where unanswered.
        order: The codes in their order.

    Returns:
        The centred accumulated effect at each code, the number of rows behind each step and the standard
        deviation of the rows' changes in each step. A step stands at its upper code, as in
        `accumulate_local_effects`.
    """
    effects, counts, spread = np.zeros(len(order)), np.zeros(len(order)), np.full(len(order), np.nan)
    place = np.full(len(codes), -1)
    for rank, code in enumerate(order):
        place[codes == code] = rank
    for step in range(1, len(order)):
        rows = np.flatnonzero((place == step - 1) | (place == step))
        changes = curves[rows, step] - curves[rows, step - 1]
        counts[step] = len(rows)
        effects[step] = changes.mean()
        if len(rows) > 1:
            spread[step] = float(np.std(changes, ddof=1))
    accumulated = np.cumsum(effects)
    shares = np.array([(place == rank).sum() for rank in range(len(order))], dtype=float)
    return accumulated - (accumulated * shares).sum() / shares.sum(), counts, spread
