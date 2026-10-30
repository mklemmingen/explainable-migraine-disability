"""Does the software meet each requirement of the thesis it serves? One test per requirement.

The tests run on the synthetic stand-in and need no data. Where an author publishes code, the test compares
with that code's own numbers, produced by the R scripts in `tests/oracles/`.
"""

import warnings
import pytest

from explainable_migraine_disability import (
    frame,
    mirror,
)


def quietly(call, *arguments, **options):
    """I am running a call on the synthetic stand-in without its warning on every load."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", mirror.SyntheticDataWarning)
        return call(*arguments, **options)


def stand_in() -> mirror.Mirror:
    return quietly(mirror.read_the_mirror, mirror.REPOSITORY_ROOT / "tests" / "absent.csv")


def test_data_1_the_cohort_holds_the_migraine_patients_with_all_seven_index_items():
    stand = stand_in()
    built = frame.build_the_model_frame(stand)
    rows = stand.table.loc[built.outcome.index]
    assert (rows["respondent_group"] == 1).all()
    assert rows[list(frame.OUTCOME_ITEMS)].notna().all().all()
    assert built.outcome.between(0, 70).all()


def test_data_2_a_disability_question_never_enters_the_predictors():
    with pytest.raises(ValueError, match="role excluded"):
        frame.check_no_disability_item_among_predictors(["demo_age_years", "sf12_01_general_health"])
