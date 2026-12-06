"""Who is analysed and do the patients who stopped before the index differ from those who finished?

This applies the thesis requirements DATA-1 and DATA-2.

I am counting the cohort and its predictor columns. I then check that no disability item is among the
predictors. Next I am training a classifier to tell the dropouts, the migraine patients who answered no item
of the Pain Disability Index, from the completers who answered all seven. It sees only the questions most
dropouts reached. Each patient is scored by a model that never saw them. An AUC near 0.5, the value of
guessing, would suggest that the two groups look alike on those questions.

I am also describing the cohort for its table of participant characteristics. I count the columns of each
survey block by their role. Both describe the 543 patients alone and carry no threshold or verdict. The
shape of the index total is given by its skewness and the patients at 0 and at 70. Last, I count every
respondent by the survey's routing question and find the page on which the index begins.
"""

import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from explainable_migraine_disability.arms import read_the_chosen_mirror
from explainable_migraine_disability.bootstrap import (
    draw_patient_resamples,
    percentile_interval,
    resample_a_statistic,
)
from explainable_migraine_disability.frame import (
    MIGRAINE_GROUP_CODE,
    OUTCOME_HIGH,
    ModelFrame,
    build_the_model_frame,
    check_no_disability_item_among_predictors,
    encode_rows_like_the_frame,
    find_the_construct_items,
)
from explainable_migraine_disability.mirror import MIRROR_PATH
from explainable_migraine_disability.record import RunRecord, finish_the_run, save_an_array, start_the_run
from explainable_migraine_disability.scheme import (
    OUTCOME_ITEMS,
    RESPONDENT_GROUP,
    ROLE_PREDICTOR,
    SCHEME,
    SCHEME_BY_NAME,
    SEX,
    AnswerSet,
)

STUDY = "01_data"
CONFIG_PATH = Path(__file__).with_name("config.toml")
SINGLE_COLUMNS_SHOWN = 8
AURA_SYMPTOM_COLUMNS = (
    "mig_aura_zigzag",
    "mig_aura_visual_loss",
    "mig_aura_tingling",
    "mig_aura_unilateral_weakness",
    "mig_aura_speech",
)
# The level names of ISCED 2011 (UNESCO Institute for Statistics 2012) for the codes the answers reach.
EDUCATION_LABELS = {
    2: "lower secondary",
    3: "upper secondary",
    6: "bachelor's or equivalent",
    7: "master's or equivalent",
    8: "doctoral or equivalent",
}
# The survey's answers to how long the headaches have existed. None of them lies between one and three months.
DURATION_LABELS = {
    1: "one month or less",
    2: "three to six months",
    3: "six to twelve months",
    4: "one to two years",
    5: "two to five years",
    6: "five to ten years",
    7: "ten years or more",
}
YES_NO_LABELS = {1: "yes", 0: "no"}


@dataclass(frozen=True)
class DropoutGroups:
    """Holds the migraine patients split by how many index items they answered."""

    rows: pd.Index
    is_dropout: np.ndarray
    partial_count: int
    non_starter_count: int


@dataclass(frozen=True)
class ScreenedColumns:
    """Holds the dropout check's columns and the count left after each screening step."""

    table: pd.DataFrame
    counts: dict[str, int]
    removed: dict[str, list[str]]


def main(output_root: Path | None = None) -> dict:
    """I am running the data chapter and returning its estimates."""
    # 1. Reading the configuration and the mirror, then building the frame.
    config = tomllib.loads(CONFIG_PATH.read_text())
    mirror = read_the_chosen_mirror()
    frame = build_the_model_frame(mirror)
    run = start_the_run(STUDY, mirror.is_synthetic, mirror.input_sha256, output_root)
    # 2. Counting the cohort and checking the leakage boundary.
    estimates = count_the_cohort(mirror.table, frame)
    estimates["excluded_by_reason"] = count_the_excluded_by_reason(mirror.table)
    estimates["respondents_by_routing_answer"] = count_the_routing_answers(mirror.table)
    if not mirror.is_synthetic:
        estimates["index_pages"] = find_the_index_pages(mirror.table)
    estimates["leakage_check_columns"] = check_no_disability_item_among_predictors(
        list(frame.predictors.columns)
    )
    estimates["cohort_characteristics"] = describe_the_cohort(mirror.table, frame)
    estimates["columns_by_block"] = count_the_columns_by_block(frame)
    # 3. Comparing dropouts with completers on the questions most dropouts reached.
    groups = split_the_migraine_patients(mirror.table, frame)
    screened = screen_the_dropout_columns(mirror.table, frame, groups, config)
    scores = predict_dropout_out_of_fold(screened.table, groups.is_dropout, config)
    estimates |= estimate_the_dropout_auc(scores, groups.is_dropout, config, run)
    estimates |= {"dropouts": int(groups.is_dropout.sum()), "completers": int((~groups.is_dropout).sum())}
    estimates |= {"partial_answers": groups.partial_count, "screen_counts": screened.counts}
    estimates["dropouts_who_never_started"] = groups.non_starter_count
    estimates |= {"screen_removed": screened.removed}
    estimates["single_column_auc"] = rank_the_single_columns(screened.table, groups.is_dropout)
    # 4. Printing and recording the estimates.
    print_the_estimates(estimates, mirror.is_synthetic)
    finish_the_run(run, estimates)
    return estimates


def count_the_excluded_by_reason(table: pd.DataFrame) -> dict[str, int]:
    """I am counting the respondents outside the cohort by the first rule each one fails.

    The reasons follow the cohort rule of the thesis requirement DATA-1 in its order.

    Args:
        table: The mirror table.

    Returns:
        The number of respondents excluded for each reason.
    """
    items_answered = table[list(OUTCOME_ITEMS)].notna().sum(axis=1)
    item_count = len(OUTCOME_ITEMS)
    in_the_branch = table["respondent_group"] == MIGRAINE_GROUP_CODE
    return {
        "outside_the_migraine_branch": int((~in_the_branch).sum()),
        "no_index_item_answered": int((in_the_branch & (items_answered == 0)).sum()),
        "some_index_items_missing": int((in_the_branch & items_answered.between(1, item_count - 1)).sum()),
    }


def count_the_routing_answers(table: pd.DataFrame) -> dict[str, int]:
    """I am counting the respondents by their answer to the routing question, with no answer as a group."""
    answers = table["respondent_group"]
    counts = {label: int((answers == code).sum()) for code, label in RESPONDENT_GROUP.labels.items()}
    counts["no answer"] = int(answers.isna().sum())
    return counts


def find_the_index_pages(table: pd.DataFrame) -> dict[str, float]:
    """I am bracketing the page on which the index begins by the last page each migraine patient reached.

    The page is survey metadata outside the scheme, so I read it from the mirror file itself.
    """
    folder = os.environ.get("EMD_MIRROR_DIR")
    path = Path(folder) / "data.csv" if folder else MIRROR_PATH
    last_page = pd.read_csv(path, usecols=["meta_last_page"])["meta_last_page"]
    items_answered = table[list(OUTCOME_ITEMS)].notna().sum(axis=1)
    in_the_branch = table["respondent_group"] == MIGRAINE_GROUP_CODE
    return {
        "survey_last_page": float(last_page.max()),
        "highest_last_page_without_an_index_item": float(
            last_page[in_the_branch & (items_answered == 0)].max()
        ),
        "lowest_last_page_with_every_index_item": float(
            last_page[in_the_branch & (items_answered == len(OUTCOME_ITEMS))].min()
        ),
    }


def count_the_cohort(table: pd.DataFrame, frame: ModelFrame) -> dict:
    """I am counting the respondents, the cohort and the predictor columns of the frame.

    Args:
        table: The mirror table.
        frame: The model frame.

    Returns:
        The counts with the dropped and pooled columns.
    """
    return {
        "respondents": len(table),
        "migraine_branch": int((table["respondent_group"] == MIGRAINE_GROUP_CODE).sum()),
        "cohort": len(frame.outcome),
        "predictor_columns": frame.predictors.shape[1],
        "dropped_columns": frame.dropped,
        "pooled_categories": {prefix: len(members) for prefix, members in frame.pooled.items()},
        "missing_cell_share": float(frame.predictors.isna().to_numpy().mean()),
        "outcome_mean": float(frame.outcome.mean()),
        "outcome_sd": float(frame.outcome.std()),
    }


def describe_the_cohort(table: pd.DataFrame, frame: ModelFrame) -> dict:
    """I am describing the cohort for its table of participant characteristics.

    Args:
        table: The mirror table.
        frame: The model frame whose rows are the cohort.

    Returns:
        The patient count, sex counts, summaries of age, migraine frequency and the outcome, the aura counts
        and the missing predictor cells. Then education, years with migraine and two treatments, each counted
        with its missing answers, the three constructs of the second research question and the outcome by sex.
    """
    cohort = table.loc[frame.outcome.index]
    # 1. Counting sex by its declared labels. A missing answer gets its own count.
    sex_counts = {SEX.labels[code]: int((cohort["demo_sex"] == code).sum()) for code in SEX.codes}
    sex_counts["missing"] = int(cohort["demo_sex"].isna().sum())
    # 2. Counting aura from the ticks of the aura question. The question allows several ticks, so an unticked
    # box alone says nothing. A patient counts with aura when at least one symptom box is ticked.
    symptoms = cohort[list(AURA_SYMPTOM_COLUMNS)]
    some_aura = (symptoms == 1).any(axis=1)
    no_aura = (cohort["mig_aura_none"] == 1) & ~some_aura
    aura_counts = {"some_aura": int(some_aura.sum()), "no_aura": int(no_aura.sum())}
    aura_counts["both_ticked"] = int(((cohort["mig_aura_none"] == 1) & some_aura).sum())
    aura_counts["nothing_ticked"] = int(len(cohort) - some_aura.sum() - no_aura.sum())
    # 3. Summarising the numeric answers, the outcome and the gaps in the predictors.
    return {
        "patients": len(cohort),
        "sex": sex_counts,
        "age_years": summarise_a_numeric_column(cohort["demo_age_years"]),
        "younger_than_18": int((cohort["demo_age_years"] < 18).sum()),
        "migraine_days_per_month": summarise_a_numeric_column(cohort["mig_days_per_month"]),
        "attacks_in_4_weeks": summarise_a_numeric_column(cohort["mig_attacks_4wk"]),
        "aura": aura_counts,
        "pdi_total": summarise_a_numeric_column(frame.outcome),
        "pdi_total_distribution": describe_the_outcome_distribution(frame.outcome),
        "missing_predictor_cell_share": float(frame.predictors.isna().to_numpy().mean()),
        "patients_with_a_missing_predictor": int(frame.predictors.isna().any(axis=1).sum()),
        "education": count_the_answers(cohort["demo_education_isced"], EDUCATION_LABELS),
        "years_with_migraine": count_the_answers(cohort["hx_duration"], DURATION_LABELS),
        "daily_preventive": count_the_answers(cohort["tx_daily_preventive"], YES_NO_LABELS),
        "acute_medication_10_or_more_days": count_the_answers(
            cohort["tx_acute_med_10plus_days"], YES_NO_LABELS
        ),
        **summarise_the_constructs(frame.predictors),
        "pdi_total_by_sex": summarise_the_outcome_by_sex(cohort["demo_sex"], frame.outcome),
    }


def count_the_answers(values: pd.Series, labels: dict[int, str]) -> dict[str, int]:
    """I am counting the cohort's answers of one column per labelled code and the missing answers."""
    counts = {label: int((values == code).sum()) for code, label in labels.items()}
    counts["missing"] = int(values.isna().sum())
    return counts


def summarise_the_constructs(predictors: pd.DataFrame) -> dict[str, dict]:
    """I am summarising the three constructs of the second research question, summed as study 08 sums them.

    A total exists only for a patient who answered every item of it.

    Raises:
        ValueError: An item of a construct is missing from the frame.
    """
    items = find_the_construct_items(list(predictors.columns))
    constructs = {
        "catastrophizing_pcs_total": (items["catastrophizing"], 0, 4),
        "fear_of_attacks": (items["fear_of_attacks"], 1, 5),
        "depressiveness_dass_depression": (items["depressiveness"], 0, 3),
    }
    summaries = {}
    for name, (items, item_low, item_high) in constructs.items():
        total = predictors[items].sum(axis=1, min_count=len(items)).rename(name)
        summaries[name] = summarise_a_numeric_column(total) | {
            "missing": int(total.isna().sum()),
            "possible_range": [item_low * len(items), item_high * len(items)],
            "items": items,
        }
    return summaries


def summarise_the_outcome_by_sex(sex: pd.Series, outcome: pd.Series) -> dict:
    """I am summarising the outcome for women and for men.

    The diverse patients are too few to summarise, so I count them apart.
    """
    by_sex = {SEX.labels[code]: summarise_a_numeric_column(outcome[sex == code]) for code in (1, 2)}
    by_sex["diverse_counted_not_summarised"] = int((sex == 3).sum())
    return by_sex


def describe_the_outcome_distribution(outcome: pd.Series) -> dict:
    """I am describing the shape of the outcome by its skewness and the patients at its two bounds.

    The skewness is the adjusted Fisher-Pearson coefficient G1 that scipy computes with bias=False. A value
    near 0 means a symmetric distribution. The bounds are the lowest and the highest total the seven items
    allow. Patients piled up at a bound would show a floor or a ceiling.

    Args:
        outcome: The index total of each patient of the cohort.

    Returns:
        The skewness and the count and share of patients at 0 and at 70.
    """
    totals = outcome.to_numpy(float)
    at_floor = int((totals == 0).sum())
    at_ceiling = int((totals == OUTCOME_HIGH).sum())
    return {
        "skewness_g1": float(skew(totals, bias=False)),
        "at_0": at_floor,
        "at_70": at_ceiling,
        "share_at_0": at_floor / len(totals),
        "share_at_70": at_ceiling / len(totals),
    }


def summarise_a_numeric_column(values: pd.Series) -> dict:
    """I am summarising one numeric column by its mean, SD, median, quartiles and count.

    Args:
        values: The answers of the cohort with NaN for a missing answer.

    Returns:
        The summary with the number of patients who answered.
    """
    answered = values.dropna().to_numpy(float)
    quartile_1, median, quartile_3 = np.percentile(answered, [25, 50, 75])
    return {
        "answered": len(answered),
        "mean": float(answered.mean()),
        "sd": float(answered.std(ddof=1)),
        "median": float(median),
        "quartile_1": float(quartile_1),
        "quartile_3": float(quartile_3),
    }


def count_the_columns_by_block(frame: ModelFrame) -> list[dict]:
    """For each block and role, I am counting its mirror columns and the model columns they give.

    A model column traces back to its mirror column by the name before its code. A pooled free-text column
    traces back to its question by its prefix.

    Args:
        frame: The model frame.

    Returns:
        One row per block and role, with its mirror columns, model columns and answer scales.
    """
    rows: dict[tuple[str, str], dict] = {}
    # 1. Counting the declared mirror columns of each block and role.
    for column in SCHEME:
        key = (column.block, column.role)
        row = rows.setdefault(key, {"block": column.block, "role": column.role, "mirror_columns": 0})
        row["mirror_columns"] += 1
        row.setdefault("model_columns", 0)
        scales = row.setdefault("answer_scales", [])
        scale = describe_an_answer_scale(column.answers)
        if scale not in scales:
            scales.append(scale)
    # 2. Counting each predictor column of the frame under the block of its mirror column.
    for name in frame.predictors.columns:
        rows[(block_of_a_model_column(name), ROLE_PREDICTOR)]["model_columns"] += 1
    return sorted(rows.values(), key=lambda row: (row["role"], row["block"]))


def describe_an_answer_scale(answers: AnswerSet) -> str:
    """I am naming the answers one column may take in words a reader of the table understands.

    Args:
        answers: The declared answer set of the column.

    Returns:
        "unordered codes" or "count" or "yes or no" or the range of an ordered scale such as "1 to 5".
    """
    if answers.is_nominal:
        return "unordered codes"
    if answers.codes is None:
        return "count"
    if answers.codes == (0, 1):
        return "yes or no"
    return f"{min(answers.codes)} to {max(answers.codes)}"


def block_of_a_model_column(name: str) -> str:
    """I am finding the survey block of one model column of the frame."""
    source = name.split("=")[0]
    if source in SCHEME_BY_NAME:
        return SCHEME_BY_NAME[source].block
    if source.endswith("_rare"):
        prefix = source.removesuffix("_rare")
        for column in SCHEME:
            if column.name.startswith(prefix):
                return column.block
    return None


def split_the_migraine_patients(table: pd.DataFrame, frame: ModelFrame) -> DropoutGroups:
    """I am labelling migraine patients with no index item as dropouts and the cohort as completers.

    Patients with one to six index items belong to neither group. I count them and leave them out because
    the comparison is between those who stopped and those analysed. A
    dropout who answered no demographic question never started the survey. Such a patient leaves every column
    empty in the dropout group alone. That would break the screen for questions one group never saw. I count
    these non-starters apart and compare only the dropouts who started.

    Args:
        table: The mirror table.
        frame: The model frame whose cohort are the completers.

    Returns:
        The rows of both groups with a dropout label and the count of rows left out.
    """
    # 1. Finding the migraine patients without an index item and those without a demographic answer.
    is_migraine = table["respondent_group"] == MIGRAINE_GROUP_CODE
    answered_items = table[list(OUTCOME_ITEMS)].notna().sum(axis=1)
    demographics = [name for name in table.columns if name.startswith("demo_")]
    started = table[demographics].notna().any(axis=1)
    no_item = is_migraine & (answered_items == 0)
    # 2. Comparing the dropouts who started with the cohort and counting the rest apart.
    dropout_rows = table.index[no_item & started]
    completer_rows = frame.outcome.index
    rows = dropout_rows.append(completer_rows)
    non_starter_count = int((no_item & ~started).sum())
    partial_count = int(is_migraine.sum()) - len(rows) - non_starter_count
    is_dropout = np.r_[np.ones(len(dropout_rows), bool), np.zeros(len(completer_rows), bool)]
    return DropoutGroups(
        rows=rows, is_dropout=is_dropout, partial_count=partial_count, non_starter_count=non_starter_count
    )


def screen_the_dropout_columns(
    table: pd.DataFrame, frame: ModelFrame, groups: DropoutGroups, config: dict
) -> ScreenedColumns:
    """I am keeping the frame's columns that most dropouts answered and that do not encode the label.

    A question one group never saw leaves empty cells in that group alone. Its empty-cell rates then differ
    between the groups. Every column of such a question separates them without saying anything about the
    patients.

    Args:
        table: The mirror table.
        frame: The model frame.
        groups: The dropouts and completers.
        config: The study configuration.

    Returns:
        The screened columns with the count after each step and the removed column names.
    """
    encoded = encode_rows_like_the_frame(table.loc[groups.rows], frame)
    dropout_part, completer_part = encoded[groups.is_dropout], encoded[~groups.is_dropout]
    # 1. Keeping columns answered by more than the minimum share of dropouts.
    reached = [
        name
        for name in encoded.columns
        if dropout_part[name].notna().mean() > config["observed_share_minimum"]
    ]
    # 2. Removing columns whose empty-cell rates differ between the groups.
    gap = (dropout_part[reached].isna().mean() - completer_part[reached].isna().mean()).abs()
    conditional = list(gap.index[gap > config["empty_rate_difference_maximum"]])
    kept = [name for name in reached if name not in conditional]
    # 3. Removing constants and columns whose gaps alone separate the groups.
    constant = [name for name in kept if encoded[name].nunique(dropna=True) < 2]
    kept = [name for name in kept if name not in constant]
    separating = [name for name in kept if gaps_separate_the_groups(encoded[name], groups.is_dropout, config)]
    kept = [name for name in kept if name not in separating]
    counts = {"frame": encoded.shape[1], "reached": len(reached), "screened": len(kept)}
    removed = {"conditional": conditional, "constant": constant, "separating_by_gaps": separating}
    return ScreenedColumns(table=encoded[kept], counts=counts, removed=removed)


def gaps_separate_the_groups(values: pd.Series, is_dropout: np.ndarray, config: dict) -> bool:
    """I am testing whether the empty cells of one column alone tell dropouts from completers."""
    is_empty = values.isna().to_numpy(float)
    if len(np.unique(is_empty)) < 2:
        return False
    return abs(roc_auc_score(is_dropout, is_empty) - 0.5) > config["missingness_separation_maximum"]


def predict_dropout_out_of_fold(columns: pd.DataFrame, is_dropout: np.ndarray, config: dict) -> np.ndarray:
    """I am predicting each patient's dropout probability from a model that never saw that patient.

    The imputer and the scaler sit inside the pipeline, so each fold fits them on its training rows alone.

    Args:
        columns: The screened columns.
        is_dropout: The dropout label.
        config: The study configuration.

    Returns:
        The out-of-fold dropout probability of each patient.
    """
    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("classify", LogisticRegression(C=config["logistic_inverse_penalty"], max_iter=3000)),
        ]
    )
    folds = StratifiedKFold(n_splits=config["fold_count"], shuffle=True, random_state=config["seed"])
    probabilities = cross_val_predict(
        pipeline, columns.to_numpy(float), is_dropout, cv=folds, method="predict_proba"
    )
    return probabilities[:, 1]


def estimate_the_dropout_auc(
    scores: np.ndarray, is_dropout: np.ndarray, config: dict, run: RunRecord
) -> dict:
    """I am estimating the out-of-fold AUC with a patient interval and a reference from permuting the label.

    Args:
        scores: The out-of-fold dropout probabilities.
        is_dropout: The dropout label.
        config: The study configuration.
        run: The run record that keeps the arrays.

    Returns:
        The AUC with its interval, the permutation reference, whether the interval clears that reference and
        the leak alarm.
    """
    auc = roc_auc_score(is_dropout, scores)
    resamples = draw_patient_resamples(len(scores), config["resample_count"], config["seed"])
    draws = resample_a_statistic(
        lambda positions: roc_auc_score(is_dropout[positions], scores[positions]), resamples
    )
    generator = np.random.default_rng(config["seed"] + 1)
    # The permutation reference holds the scores fixed, so its spread is narrower than that of a refitted one.
    permuted = np.array(
        [roc_auc_score(generator.permutation(is_dropout), scores) for _ in range(config["permutation_count"])]
    )
    save_an_array(run, "oof_dropout_probability", scores)
    save_an_array(run, "resampled_auc", draws)
    save_an_array(run, "permuted_auc", permuted)
    return {
        "dropout_auc": float(auc),
        "dropout_auc_interval": percentile_interval(draws),
        "permuted_auc_mean": float(permuted.mean()),
        "permuted_auc_95th_percentile": float(np.percentile(permuted, 95)),
        "difference_detected": bool(percentile_interval(draws)[0] > np.percentile(permuted, 95)),
        "leak_alarm": bool(auc > config["leak_alarm_auc"]),
    }


def rank_the_single_columns(columns: pd.DataFrame, is_dropout: np.ndarray) -> list[list]:
    """I am measuring how well each screened column alone separates the groups in either direction.

    Args:
        columns: The screened columns.
        is_dropout: The dropout label.

    Returns:
        The columns with their AUC from the most separating down.
    """
    ranked = []
    for name in columns.columns:
        values = columns[name].fillna(columns[name].median()).to_numpy(float)
        if len(np.unique(values)) < 2:
            continue
        auc = roc_auc_score(is_dropout, values)
        ranked.append([name, float(max(auc, 1 - auc))])
    return sorted(ranked, key=lambda pair: pair[1], reverse=True)


def print_the_estimates(estimates: dict, is_synthetic: bool) -> None:
    """I am printing the estimates with their counts and an interval for the AUC."""
    if is_synthetic:
        print("SYNTHETIC STAND-IN. These numbers describe random answers and claim nothing about the survey.")
    print(f"respondents {estimates['respondents']}  migraine branch {estimates['migraine_branch']}")
    print(f"cohort {estimates['cohort']}  predictor columns {estimates['predictor_columns']}")
    print(f"excluded by reason {estimates['excluded_by_reason']}")
    print(f"respondents by routing answer {estimates['respondents_by_routing_answer']}")
    print(f"index pages {estimates.get('index_pages')}")
    print(f"dropped up front {estimates['dropped_columns']}  pooled {estimates['pooled_categories']}")
    print(f"leakage check looked at {estimates['leakage_check_columns']} columns")
    print(f"cohort characteristics {estimates['cohort_characteristics']}")
    print(f"index total distribution {estimates['cohort_characteristics']['pdi_total_distribution']}")
    diverse = estimates["cohort_characteristics"]["pdi_total_by_sex"]["diverse_counted_not_summarised"]
    print(f"index total by sex leaves out the {diverse} diverse patients as too few to summarise apart")
    for row in estimates["columns_by_block"]:
        counts = f"mirror {row['mirror_columns']}  model {row['model_columns']}"
        print(f"block {row['block']}  role {row['role']}  {counts}")
    print(f"dropouts {estimates['dropouts']}  completers {estimates['completers']}")
    print(f"migraine patients left out {estimates['partial_answers']}")
    print(f"columns after each screen {estimates['screen_counts']}")
    low, high = estimates["dropout_auc_interval"]
    print(f"dropout AUC {estimates['dropout_auc']:.4f} [{low:.4f} {high:.4f}]")
    print(f"permuted AUC mean {estimates['permuted_auc_mean']:.4f}")
    print(f"permuted AUC 95th percentile {estimates['permuted_auc_95th_percentile']:.4f}")
    print(f"difference between dropouts and completers detected {estimates['difference_detected']}")
    shown = estimates["single_column_auc"][:SINGLE_COLUMNS_SHOWN]
    print("single columns " + "  ".join(f"{name} {auc:.4f}" for name, auc in shown))
    if estimates["leak_alarm"]:
        print("The AUC lies above the leak alarm so a column still encodes the label.")
        print("The AUC therefore carries no reading.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
