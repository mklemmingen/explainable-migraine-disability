"""Which patients and which predictors does every model see?

I am building the model frame from the mirror. The frame holds the cohort, the migraine patients who gave an
attack count and answered all seven items of the Pain Disability Index. Each patient carries the index total
as the outcome beside every predictor column. Nothing in this module looks at the outcome when it chooses
columns. Every step that learns a value from the data, such as imputation, stays inside the training rows of
each fold.
"""

from dataclasses import dataclass

import pandas as pd

from explainable_migraine_disability.mirror import Mirror
from explainable_migraine_disability.scheme import (
    OUTCOME_ITEMS,
    ROLE_PREDICTOR,
    SCHEME,
    SCHEME_BY_NAME,
)

COHORT_SIZE = 543  # The mirror holds 543 migraine patients with an attack count and all seven index items.
MIGRAINE_GROUP_CODE = 1
OUTCOME_HIGH = 70  # Seven items, each from 0 to 10.
MIN_MENTIONS = 5  # Chosen. A free-text category mentioned by fewer cohort patients joins its question's pool.

# Klan et al. 2020 https://doi.org/10.1177/0333102420928076 (p. 1244) list items 1 to 4, 21 to 24, 29 to 33
# and 36 of the Cluster Headache Scale as inverted. I am reversing those among the predictors so a high value
# means the same direction on every item of the scale.
REVERSED_ITEMS = (
    "chs_01_treatment_satisfied",
    "chs_02_treatment_effective",
    "chs_03_medication_tolerated",
    "chs_04_acute_medication_reliable",
    "chs_21_can_influence_illness",
    "chs_22_lifestyle_influences_frequency",
    "chs_23_behaviour_influences_intensity",
    "chs_36_can_afford_treatment",
)
CHS_REVERSAL_SUM = 6  # The scale runs from 1 to 5, so a reversed answer is 6 minus the answer.
FREE_TEXT_PREFIXES = ("info_text", "comorb_text", "psych_text")
PREDICTORS = tuple(column.name for column in SCHEME if column.role == ROLE_PREDICTOR)


@dataclass(frozen=True)
class ModelFrame:
    """Holds what every model of the benchmark sees.

    Attributes:
        predictors: One row per cohort patient and one column per predictor with NaN for a missing answer.
        outcome: The Pain Disability Index total of each cohort patient from 0 to 70.
        pooled: For each free-text question, the categories joined into its pooled column.
        dropped: The columns dropped up front because they are empty or constant in the cohort.
        is_synthetic: True when the frame rests on the synthetic stand-in.
        input_sha256: The checksum of the mirror behind the frame.
    """

    predictors: pd.DataFrame
    outcome: pd.Series
    pooled: dict[str, list[str]]
    dropped: list[str]
    is_synthetic: bool
    input_sha256: str


def build_the_model_frame(mirror: Mirror) -> ModelFrame:
    """I am building the cohort, its outcome and its predictor columns from the mirror.

    Args:
        mirror: The mirror as the loader returns it.

    Returns:
        The model frame.
    """
    table = mirror.table
    # 1. Selecting the cohort. The real mirror must give the published count.
    cohort_rows = select_the_cohort(table)
    if not mirror.is_synthetic and len(cohort_rows) != COHORT_SIZE:
        raise ValueError(f"The cohort holds {len(cohort_rows)} patients and the scheme expects {COHORT_SIZE}")
    # 2. Summing the outcome.
    outcome = sum_the_outcome(table, cohort_rows)
    # 3. Expanding the predictors and pooling rare free-text categories counted in the cohort.
    expanded = expand_the_predictors(table)
    pooled = choose_the_free_text_pools(expanded.loc[cohort_rows])
    expanded = apply_the_free_text_pools(expanded, pooled)
    # 4. Dropping the columns empty or constant in the cohort up front, so no imputer drops one inside a fold.
    predictors = expanded.loc[cohort_rows]
    dropped = [name for name in predictors.columns if predictors[name].nunique(dropna=True) < 2]
    predictors = predictors.drop(columns=dropped)
    # 5. Checking the leakage boundary.
    check_no_disability_item_among_predictors(list(predictors.columns))
    return ModelFrame(
        predictors=predictors,
        outcome=outcome,
        pooled=pooled,
        dropped=dropped,
        is_synthetic=mirror.is_synthetic,
        input_sha256=mirror.input_sha256,
    )


def select_the_cohort(table: pd.DataFrame) -> pd.Index:
    """I am selecting migraine patients who gave an attack count and answered all seven index items.

    This applies the thesis requirement DATA-1.

    Args:
        table: The mirror table.

    Returns:
        The row labels of the cohort.
    """
    is_migraine = table["respondent_group"] == MIGRAINE_GROUP_CODE
    has_attack_count = table["mig_attacks_4wk"].notna()
    has_all_items = table[list(OUTCOME_ITEMS)].notna().all(axis=1)
    return table.index[is_migraine & has_attack_count & has_all_items]


def sum_the_outcome(table: pd.DataFrame, rows: pd.Index) -> pd.Series:
    """I am summing the seven index items of each cohort patient.

    Args:
        table: The mirror table.
        rows: The cohort rows.

    Returns:
        The index total named pdi_total.

    Raises:
        ValueError: A total is missing or lies outside 0 to 70.
    """
    outcome = (
        table.loc[rows, list(OUTCOME_ITEMS)].sum(axis=1, min_count=len(OUTCOME_ITEMS)).rename("pdi_total")
    )
    if outcome.isna().any() or outcome.min() < 0 or outcome.max() > OUTCOME_HIGH:
        raise ValueError("An index total is missing or lies outside 0 to 70")
    return outcome


def expand_the_predictors(table: pd.DataFrame) -> pd.DataFrame:
    """I am turning every predictor of every row into model columns.

    A nominal answer, one whose codes name categories without an order, becomes one 0 or 1 column per declared
    code. Each of these columns stays missing when the answer is missing. A reversed item becomes its reversed
    answer. Every other predictor keeps its value.

    Args:
        table: The mirror table.

    Returns:
        One row per respondent and one column per model column.
    """
    columns = {}
    for name in PREDICTORS:
        answers = SCHEME_BY_NAME[name].answers
        values = table[name]
        if answers.is_nominal:
            for code in answers.codes:
                columns[f"{name}={code}"] = (values == code).astype(float).where(values.notna())
        elif name in REVERSED_ITEMS:
            columns[name] = CHS_REVERSAL_SUM - values
        else:
            columns[name] = values
    return pd.DataFrame(columns, index=table.index)


def choose_the_free_text_pools(cohort_columns: pd.DataFrame) -> dict[str, list[str]]:
    """I am choosing which rare free-text categories join the one pooled column of their question.

    Args:
        cohort_columns: The expanded predictors of the cohort rows.

    Returns:
        For each free-text question, the categories mentioned by fewer than MIN_MENTIONS cohort patients.
    """
    mentions = (cohort_columns == 1).sum()
    return {
        prefix: [
            name
            for name in cohort_columns.columns
            if name.startswith(prefix) and mentions[name] < MIN_MENTIONS
        ]
        for prefix in FREE_TEXT_PREFIXES
    }


def apply_the_free_text_pools(expanded: pd.DataFrame, pooled: dict[str, list[str]]) -> pd.DataFrame:
    """I am replacing the rare categories of each question by one column that marks any mention of them.

    Args:
        expanded: The expanded predictors of any rows.
        pooled: The pools chosen on the cohort.

    Returns:
        The predictors with each pool in place of its categories.
    """
    pool_columns = {}
    for prefix, members in pooled.items():
        if not members:
            continue
        stacked = expanded[members]
        pool_columns[f"{prefix}_rare"] = stacked.max(axis=1).where(stacked.notna().any(axis=1))
    members_of_any_pool = [name for members in pooled.values() for name in members]
    kept = expanded.drop(columns=members_of_any_pool)
    return pd.concat([kept, pd.DataFrame(pool_columns, index=expanded.index)], axis=1)


def encode_rows_like_the_frame(table: pd.DataFrame, frame: ModelFrame) -> pd.DataFrame:
    """I am encoding any rows of the mirror into exactly the columns of the model frame.

    Args:
        table: The mirror table or a subset of its rows.
        frame: The model frame whose columns and pools I am reusing.

    Returns:
        The rows with the frame's predictor columns in the frame's order.
    """
    expanded = apply_the_free_text_pools(expand_the_predictors(table), frame.pooled)
    return expanded[list(frame.predictors.columns)]


def read_the_ordered_levels(column_names: list[str]) -> tuple[tuple[int, ...] | None, ...]:
    """I am reading from the scheme the ordered levels of each model column for the encodings of a search.

    A one-hot column of a nominal answer carries None. So does a pooled free-text column or a count. A
    reversed item keeps its levels because reversing maps the scale onto itself.

    Args:
        column_names: The model columns in the order of the predictor matrix.

    Returns:
        For each column its ordered levels or None.
    """
    levels = []
    for column_name in column_names:
        declared = SCHEME_BY_NAME.get(column_name)
        is_ordered_answer = (
            declared is not None and declared.answers.codes and not declared.answers.is_nominal
        )
        levels.append(declared.answers.codes if is_ordered_answer else None)
    return tuple(levels)


def check_no_disability_item_among_predictors(column_names: list[str]) -> int:
    """I am checking every model column against the scheme so no disability item becomes a predictor.

    This applies the thesis requirement DATA-2.

    Kapoor and Narayanan 2023 https://doi.org/10.1016/j.patter.2023.100804 (p. 4) name the use of features
    that are not legitimate as a leakage type of its own. The check reads the role of each source column from
    the scheme and never from the frame it checks.

    Args:
        column_names: The model columns.

    Returns:
        The number of columns checked.

    Raises:
        ValueError: A column comes from an outcome item, from an excluded item or from no declared column.
    """
    for column_name in column_names:
        source = column_name.split("=")[0]
        if source.removesuffix("_rare") in FREE_TEXT_PREFIXES:
            continue
        declared = SCHEME_BY_NAME.get(source)
        if declared is None:
            raise ValueError(f"Model column {column_name} comes from no declared column")
        if declared.role != ROLE_PREDICTOR:
            raise ValueError(f"Model column {column_name} has the role {declared.role} and may not predict")
    return len(column_names)


# Fear of attacks sums three Cluster Headache Scale items, since the survey holds no Fear of
# Attacks in Migraine Inventory. Catastrophizing sums the 13 items of the Pain Catastrophizing
# Scale, depressiveness the 7 depression items of the DASS-21.
FEAR_ITEMS = ("chs_09_fear_attack", "chs_10_panic_next_attack", "chs_11_worry_next_attack")
PCS_ITEM_COUNT = 13
DEPRESSION_ITEM_COUNT = 7


def find_the_construct_items(columns: list[str]) -> dict[str, list[str]]:
    """I am finding the items of catastrophizing, fear of attacks and depressiveness among the columns.

    Raises:
        ValueError: An instrument lost an item, so a sum would run over a short list.
    """
    pcs_items = [name for name in columns if name.startswith("pcs_")]
    depression_items = [name for name in columns if name.startswith("dass_") and "_d_" in name]
    absent_fear_items = [name for name in FEAR_ITEMS if name not in columns]
    if (len(pcs_items), len(depression_items)) != (
        PCS_ITEM_COUNT,
        DEPRESSION_ITEM_COUNT,
    ) or absent_fear_items:
        raise ValueError(
            f"PCS holds {len(pcs_items)} items and DASS depression {len(depression_items)} "
            f"and these fear items are missing {absent_fear_items}"
        )
    return {
        "catastrophizing": pcs_items,
        "fear_of_attacks": list(FEAR_ITEMS),
        "depressiveness": depression_items,
    }
