"""Which values does a fold learn from its training rows before a model sees them?

This applies the thesis requirement EVAL-2.

I am filling missing answers, encoding ordered answers and then scaling the columns. Each step is fitted on
the training rows alone, whereas the held-out rows only receive the fitted values. The search of a model
family treats the filling, the encoding and the scaling as settings, so its inner folds choose them.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (the import unlocks IterativeImputer)
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import QuantileTransformer, StandardScaler

# The encodings of an ordered answer. Treating the levels as numbers can predict well but assumes equal
# distances, whereas one column per level ignores the order (Tutz and Gertheiss 2014
# https://doi.org/10.1007/s11336-013-9343-3 online first pp. 1 and 2). Split coding sets one column per level
# above the lowest to 1 when the answer reaches that level. A lasso on split-coded columns penalises the
# differences between adjacent levels (Gertheiss and Tutz 2010 https://doi.org/10.1214/10-AOAS355 p. 2158).
ENCODING_METRIC = "metric"
ENCODING_ONE_HOT = "one_hot"
ENCODING_SPLIT = "split"
# The handling of missing answers. Native leaves the gaps for a model that treats them itself. Median and mean
# fill a constant, which is consistent for prediction when the gaps carry no information (Josse et al. 2024
# https://doi.org/10.1007/s00362-024-01550-4 p. 5447). Model predicts each missing answer from the other
# answers by a chained regression, which regresses each column on the others in turn.
MISSING_NATIVE = "native"
MISSING_MEDIAN = "median"
MISSING_MEAN = "mean"
MISSING_MODEL = "model"
MODEL_IMPUTATION_ROUNDS = 10  # The default number of rounds of scikit-learn's IterativeImputer.
ORDERED_LEVELS_MINIMUM = 3  # An answer with two levels is already one 0 or 1 column in every encoding.
# A categorical column is filled with a category. The constant filling takes its most frequent value, while
# the model filling takes the class of a k-nearest-neighbour classifier as in Jaeger et al. 2021
# https://doi.org/10.3389/fdata.2021.693674 (p. 5). A column is categorical when it holds at most two values
# in the training rows or when its ordered answer is encoded as one-hot or split-coded columns. The neighbour
# count is the default of scikit-learn.
CATEGORICAL_VALUES_MAXIMUM = 2
NEIGHBOUR_COUNT = 5
# The scalings of the prepared columns. Standard rescales every column with the training mean and deviation
# (Kadra et al. 2021 in NeurIPS volume 34 p. 5). Quantile maps each column with more than two values to normal
# scores, the quantiles of a standard normal distribution, and leaves the other columns as they are
# (Gorishniy et al. 2025 at ICLR p. 18). The quantile count and the small noise follow the authors' example
# notebook of the package tabm.
SCALING_NONE = "none"
SCALING_STANDARD = "standard"
SCALING_QUANTILE = "quantile"
QUANTILE_NOISE_SD = 1e-5
QUANTILE_ROWS_PER_QUANTILE = 30
QUANTILE_COUNT_LOW, QUANTILE_COUNT_HIGH = 10, 1000


@dataclass(frozen=True)
class Preparation:
    """Holds how the rows of a fold are prepared for one candidate of a search.

    Attributes:
        encoding: One of the ENCODING names.
        missing: One of the MISSING names.
        scaling: One of the SCALING names.
    """

    encoding: str
    missing: str
    scaling: str


@dataclass(frozen=True)
class PreparedRows:
    """Holds the prepared training rows and the prepared other rows of one fold.

    Attributes:
        train: The prepared training rows.
        other: The prepared rows that only received the fitted values.
    """

    train: np.ndarray
    other: np.ndarray


Levels = tuple[tuple[int, ...] | None, ...]


def find_the_categorical_columns(train_rows: np.ndarray, levels: Levels, encoding: str) -> np.ndarray:
    """I am marking the columns that are filled with a category.

    Args:
        train_rows: The training rows with NaN for a missing answer.
        levels: For each column its ordered levels or None.
        encoding: One of the ENCODING names.

    Returns:
        One boolean per column.
    """
    two_valued = np.array(
        [len(np.unique(column[~np.isnan(column)])) <= CATEGORICAL_VALUES_MAXIMUM for column in train_rows.T]
    )
    encoded_as_categories = encoding in (ENCODING_ONE_HOT, ENCODING_SPLIT)
    ordered = np.array([is_ordered(column_levels) for column_levels in levels])
    return two_valued | (ordered & encoded_as_categories)


def prepare_the_rows(
    train_rows: np.ndarray, other_rows: np.ndarray, preparation: Preparation, levels: Levels, seed: int
) -> PreparedRows:
    """I am filling, encoding and scaling both sets of rows with values learned from the training rows.

    Args:
        train_rows: The rows every step is fitted on, with NaN for a missing answer.
        other_rows: Rows that only receive the fitted values.
        preparation: The filling, the encoding and the scaling.
        levels: For each column its ordered levels, or None when the column is no ordered answer.
        seed: The seed of the model-based filling.

    Returns:
        The prepared rows.
    """
    fitted = fit_the_preparation(train_rows, preparation, levels, seed)
    return PreparedRows(fitted.train, fitted.apply(other_rows))


@dataclass(frozen=True)
class FittedFilling:
    """Holds what the filling of missing answers learned from the training rows.

    Attributes:
        missing: One of the MISSING names.
        train_rows: The training rows with NaN for a missing answer.
        categorical: One boolean per column that marks the columns filled with a category.
        imputer: The imputer of the numerical columns or None for native handling.
        modes: The most frequent value of each categorical column under a constant filling or None.
        inputs: The scaler of the neighbours' inputs under the model-based filling or None.
        classifiers: The k-nearest-neighbour classifier of each categorical column with an observed answer
            under the model-based filling, fitted once on the training rows, or None.
    """

    missing: str
    train_rows: np.ndarray
    categorical: np.ndarray
    imputer: object | None
    modes: object | None
    inputs: StandardScaler | None
    classifiers: dict[int, KNeighborsClassifier] | None

    def fill(self, rows: np.ndarray) -> np.ndarray:
        """I am filling the gaps of any rows with the values learned from the training rows.

        Each row is filled from its own answers and the fitted values alone, so rows can be filled in any
        groups.
        """
        # 1. Leaving the gaps for a model with native handling.
        if self.imputer is None:
            return rows
        # 2. Filling the numerical columns.
        with warnings.catch_warnings():
            # I am silencing the imputer's note that its rounds ended before it converged, because the inner
            # error judges the filled rows.
            warnings.simplefilter("ignore", ConvergenceWarning)
            filled = self.imputer.transform(rows)
        # 3. Replacing the gaps of categorical columns with a category.
        if self.missing == MISSING_MODEL:
            return self.classify_the_categorical_gaps(rows, filled)
        if self.modes is not None:
            filled[:, self.categorical] = self.modes.transform(rows[:, self.categorical])
        return filled

    def classify_the_categorical_gaps(self, rows: np.ndarray, filled: np.ndarray) -> np.ndarray:
        """I am predicting each gap of a categorical column with its k-nearest-neighbour classifier.

        The classifiers are fitted on the training rows only. The neighbours are found on the other columns
        after the chained regression filling, standardised with the training rows as Jaeger et al. 2021
        prepare the inputs of their imputers (p. 5).

        Args:
            rows: The rows with NaN for a missing answer.
            filled: The same rows after the chained regression filling.

        Returns:
            The rows with every categorical gap replaced by a predicted class.
        """
        filled = filled.copy()
        row_inputs = self.inputs.transform(filled)
        for position, classifier in self.classifiers.items():
            gaps = np.isnan(rows[:, position])
            if gaps.any():
                others = np.arange(self.train_rows.shape[1]) != position
                filled[gaps, position] = classifier.predict(row_inputs[gaps][:, others])
        return filled


def fit_the_filling(
    train_rows: np.ndarray, missing: str, seed: int, categorical: np.ndarray
) -> FittedFilling:
    """I am fitting the filling of missing answers on the training rows.

    A numerical column receives the median, the mean or the value of a chained regression. A categorical
    column receives its most frequent value under a constant filling, whereas under the model-based filling it
    receives the class of a k-nearest-neighbour classifier.

    Args:
        train_rows: The rows the imputers are fitted on.
        missing: One of the MISSING names.
        seed: The seed of the model-based filling.
        categorical: One boolean per column that marks the columns filled with a category.

    Returns:
        The fitted filling.

    Raises:
        ValueError: The handling is unknown.
    """
    # 1. Leaving the gaps for a model with native handling.
    if missing == MISSING_NATIVE:
        return FittedFilling(missing, train_rows, categorical, None, None, None, None)
    # 2. Choosing the imputer for the numerical columns.
    if missing in (MISSING_MEDIAN, MISSING_MEAN):
        imputer = SimpleImputer(strategy=missing, keep_empty_features=True)
    elif missing == MISSING_MODEL:
        imputer = IterativeImputer(
            max_iter=MODEL_IMPUTATION_ROUNDS, random_state=seed, keep_empty_features=True
        )
    else:
        raise ValueError(f"Unknown handling of missing answers {missing}")
    # 3. Fitting the imputer of the numerical columns on the training rows.
    with warnings.catch_warnings():
        # The imputer's note that its rounds ended before it converged is silenced as in FittedFilling.fill.
        warnings.simplefilter("ignore", ConvergenceWarning)
        imputer.fit(train_rows)
        train_filled = imputer.transform(train_rows)
    # 4. Fitting the category filling from the neighbours' inputs or from the most frequent values.
    if missing == MISSING_MODEL:
        inputs = StandardScaler().fit(train_filled)
        train_inputs = inputs.transform(train_filled)
        classifiers = {}
        for position in np.flatnonzero(categorical):
            observed = ~np.isnan(train_rows[:, position])
            if observed.any():
                others = np.arange(train_rows.shape[1]) != position
                neighbours = min(NEIGHBOUR_COUNT, int(observed.sum()))
                classifiers[int(position)] = KNeighborsClassifier(n_neighbors=neighbours).fit(
                    train_inputs[observed][:, others], train_rows[observed, position]
                )
        return FittedFilling(missing, train_rows, categorical, imputer, None, inputs, classifiers)
    modes = None
    if categorical.any():
        modes = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
        modes.fit(train_rows[:, categorical])
    return FittedFilling(missing, train_rows, categorical, imputer, modes, None, None)


def fill_the_missing_answers(
    train_rows: np.ndarray, other_rows: np.ndarray, missing: str, seed: int, categorical: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """I am filling missing answers in both sets of rows with imputers fitted on the training rows.

    Args:
        train_rows: The rows the imputers are fitted on.
        other_rows: Rows that only receive the fitted values.
        missing: One of the MISSING names.
        seed: The seed of the model-based filling.
        categorical: One boolean per column that marks the columns filled with a category.

    Returns:
        Both sets of rows without missing values, or unchanged under native handling.

    Raises:
        ValueError: The handling is unknown.
    """
    filling = fit_the_filling(train_rows, missing, seed, categorical)
    return filling.fill(train_rows), filling.fill(other_rows)


@dataclass(frozen=True)
class FittedScaling:
    """Holds what the scaling learned from the encoded training rows.

    Attributes:
        scaler: The fitted scaler or None when the columns stay as they are.
        numerical: The columns the scaler maps or None for every column.
    """

    scaler: object | None
    numerical: tuple[int, ...] | None

    def scale(self, rows: np.ndarray) -> np.ndarray:
        """I am scaling any encoded rows with the values learned from the training rows."""
        if self.scaler is None:
            return rows
        if self.numerical is None:
            return self.scaler.transform(rows)
        scaled = rows.copy()
        scaled[:, list(self.numerical)] = self.scaler.transform(rows[:, list(self.numerical)])
        return scaled


def fit_the_scaling(train_rows: np.ndarray, scaling: str, seed: int) -> FittedScaling:
    """I am fitting the scaling on the encoded training rows.

    Args:
        train_rows: The encoded training rows.
        scaling: One of the SCALING names.
        seed: The seed of the small noise added to the training rows before the quantiles are fitted.

    Returns:
        The fitted scaling.

    Raises:
        ValueError: The scaling is unknown.
    """
    # 1. Leaving the columns as they are or standardising them.
    if scaling == SCALING_NONE:
        return FittedScaling(None, None)
    if scaling == SCALING_STANDARD:
        return FittedScaling(StandardScaler().fit(train_rows), None)
    if scaling != SCALING_QUANTILE:
        raise ValueError(f"Unknown scaling {scaling}")
    # 2. Finding the numerical columns that the quantile scaling maps.
    # A column with at most two values in the training rows stays as it is.
    distinct_counts = [len(np.unique(column[~np.isnan(column)])) for column in train_rows.T]
    numerical = tuple(position for position, count in enumerate(distinct_counts) if count > 2)
    if not numerical:
        return FittedScaling(None, None)
    # 3. Fitting the quantiles on the training rows with a small noise that breaks ties.
    quantile_count = max(
        min(len(train_rows) // QUANTILE_ROWS_PER_QUANTILE, QUANTILE_COUNT_HIGH), QUANTILE_COUNT_LOW
    )
    scaler = QuantileTransformer(
        n_quantiles=quantile_count, output_distribution="normal", subsample=10**9, random_state=seed
    )
    noise = np.random.default_rng(seed).normal(0.0, QUANTILE_NOISE_SD, (len(train_rows), len(numerical)))
    scaler.fit(train_rows[:, list(numerical)] + noise)
    return FittedScaling(scaler, numerical)


@dataclass(frozen=True)
class FittedEncoding:
    """Holds the encoding of the ordered answers and the scaling learned from the training rows.

    Attributes:
        preparation: The filling, the encoding and the scaling.
        levels: For each column its ordered levels or None.
        scaling: The fitted scaling.
    """

    preparation: Preparation
    levels: Levels
    scaling: FittedScaling

    def encode(self, rows: np.ndarray) -> np.ndarray:
        """I am encoding and scaling any filled rows with the values learned from the training rows."""
        if self.preparation.encoding == ENCODING_METRIC:
            return self.scaling.scale(rows)
        return self.scaling.scale(expand_the_ordered_columns(rows, self.levels, self.preparation.encoding))


def fit_the_encoding(
    train_rows: np.ndarray, preparation: Preparation, levels: Levels, seed: int
) -> FittedEncoding:
    """I am fitting the encoding and the scaling on the filled training rows.

    Raises:
        ValueError: The levels do not match the columns, or the encoding or the scaling is unknown.
    """
    # 1. Checking that every column has its level entry.
    if len(levels) != train_rows.shape[1]:
        raise ValueError(f"{len(levels)} level entries for {train_rows.shape[1]} columns")
    # 2. Encoding the ordered columns.
    if preparation.encoding == ENCODING_METRIC:
        train_encoded = train_rows
    elif preparation.encoding in (ENCODING_ONE_HOT, ENCODING_SPLIT):
        train_encoded = expand_the_ordered_columns(train_rows, levels, preparation.encoding)
    else:
        raise ValueError(f"Unknown encoding {preparation.encoding}")
    # 3. Fitting the scaling on the encoded training rows.
    return FittedEncoding(preparation, levels, fit_the_scaling(train_encoded, preparation.scaling, seed))


def encode_and_scale(
    train_rows: np.ndarray, other_rows: np.ndarray, preparation: Preparation, levels: Levels, seed: int
) -> PreparedRows:
    """I am encoding the ordered answers and then scaling the columns with values from the training rows.

    Args:
        train_rows: The filled training rows.
        other_rows: The filled other rows.
        preparation: The encoding and the scaling.
        levels: For each column its ordered levels or None.
        seed: The seed of the small noise of the quantile scaling.

    Returns:
        The prepared rows.

    Raises:
        ValueError: The levels do not match the columns, or the encoding or the scaling is unknown.
    """
    fitted = fit_the_encoding(train_rows, preparation, levels, seed)
    return PreparedRows(fitted.encode(train_rows), fitted.encode(other_rows))


@dataclass(frozen=True)
class FittedPreparation:
    """Holds a whole preparation fitted once on the training rows of a fold.

    An explanation predicts hundreds of thousands of changed rows with one fold's model. Fitting the filling
    once and applying it to each group of rows gives the same rows as a fresh fit per group and takes a
    fraction of the time.

    Attributes:
        filling: The fitted filling of missing answers.
        encoding: The fitted encoding and scaling.
        train: The prepared training rows.
    """

    filling: FittedFilling
    encoding: FittedEncoding
    train: np.ndarray

    def apply(self, rows: np.ndarray) -> np.ndarray:
        """I am preparing any rows with the values learned from the training rows."""
        return self.encoding.encode(self.filling.fill(rows))


def fit_the_preparation(
    train_rows: np.ndarray, preparation: Preparation, levels: Levels, seed: int
) -> FittedPreparation:
    """I am fitting the filling and the encoding and the scaling on the training rows of a fold.

    Args:
        train_rows: The rows every step is fitted on, with NaN for a missing answer.
        preparation: The filling, the encoding and the scaling.
        levels: For each column its ordered levels, or None when the column is no ordered answer.
        seed: The seed of the model-based filling and of the quantile scaling.

    Returns:
        The fitted preparation with the prepared training rows.
    """
    categorical = find_the_categorical_columns(train_rows, levels, preparation.encoding)
    filling = fit_the_filling(train_rows, preparation.missing, seed, categorical)
    train_filled = filling.fill(train_rows)
    encoding = fit_the_encoding(train_filled, preparation, levels, seed)
    return FittedPreparation(filling, encoding, encoding.encode(train_filled))


def is_ordered(column_levels: tuple[int, ...] | None) -> bool:
    """I am reporting whether a column is an ordered answer with enough levels to encode."""
    return column_levels is not None and len(column_levels) >= ORDERED_LEVELS_MINIMUM


def expand_the_ordered_columns(rows: np.ndarray, levels: Levels, encoding: str) -> np.ndarray:
    """I am replacing each ordered column by one column per level or by its split-coded columns.

    One-hot marks the level of each answer. A filled value between two levels counts as the nearest level.
    Split coding marks each level above the lowest that the answer reaches. A missing answer stays missing in
    every new column, so a model with native handling still sees the gap.

    Args:
        rows: The rows to expand.
        levels: For each column its ordered levels or None.
        encoding: ENCODING_ONE_HOT or ENCODING_SPLIT.

    Returns:
        The expanded rows with the columns of each answer in place of its column.
    """
    # 1. Building one block of columns for each column.
    blocks = []
    for position, column_levels in enumerate(levels):
        values = rows[:, [position]]
        if not is_ordered(column_levels):
            blocks.append(values)
            continue
        level_values = np.asarray(column_levels, dtype=float)
        if encoding == ENCODING_ONE_HOT:
            nearest = level_values[np.abs(values - level_values).argmin(axis=1)][:, None]
            block = (nearest == level_values).astype(float)
        else:
            block = (values >= level_values[1:]).astype(float)
        block[np.isnan(values[:, 0])] = np.nan
        blocks.append(block)
    # 2. Joining the blocks in column order.
    return np.hstack(blocks)
