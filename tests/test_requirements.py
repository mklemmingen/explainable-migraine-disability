"""Does the software meet each requirement of the thesis it serves? One test per requirement.

The tests run on the synthetic stand-in and need no data. Where an author publishes code, the test compares
with that code's own numbers, produced by the R scripts in `tests/oracles/`.
"""

import functools
import importlib.util
import tomllib
import warnings

import numpy as np
import pytest
import support
from sklearn.neighbors import KNeighborsRegressor

from explainable_migraine_disability import (
    arms,
    bootstrap,
    elastic_net,
    evaluation,
    frame,
    importance,
    mirror,
    random_forest,
    scoring,
    stability,
)
from explainable_migraine_disability import preprocessing as pre
from explainable_migraine_disability.record import finish_the_run, save_an_array, start_the_run


def quietly(call, *arguments, **options):
    """I am running a call on the synthetic stand-in without its warning on every load."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", mirror.SyntheticDataWarning)
        return call(*arguments, **options)


def load_the_study(folder: str):
    path = mirror.REPOSITORY_ROOT / "studies" / folder / "study.py"
    spec = importlib.util.spec_from_file_location(f"study_{folder}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stand_in() -> mirror.Mirror:
    return quietly(mirror.read_the_mirror, mirror.REPOSITORY_ROOT / "tests" / "absent.csv")


def planted_signal(patient_count: int, seed: int):
    generator = np.random.default_rng(seed)
    predictors = generator.normal(size=(patient_count, 6))
    predictors[:, 5] = generator.integers(1, 6, patient_count)  # One ordered answer with five levels.
    outcome = 30 + 5 * predictors[:, 0] - 4 * predictors[:, 1] + 2 * (predictors[:, 5] >= 4)
    outcome = outcome + generator.normal(0, 2, patient_count)
    predictors[generator.random(predictors.shape) < 0.05] = np.nan
    return predictors, outcome


def write_a_benchmark_run(output_root, arm, predictions):
    """I am writing a finished benchmark run with given predictions, as study 02 leaves it."""
    stand = stand_in()
    run = start_the_run(f"02_families_{arm}", stand.is_synthetic, stand.input_sha256, output_root)
    for repeat, row in enumerate(predictions):
        save_an_array(run, f"oof_predictions_repeat_{repeat:03d}", row)
    finish_the_run(run, {"arm": arm, "repeats_saved": list(range(len(predictions)))})
    return run.folder


def write_an_importance_run(output_root, arm, order):
    """I am writing a finished importance run of two repeats whose rises follow a given order."""
    stand = stand_in()
    patient_count = len(frame.build_the_model_frame(stand).outcome)
    seed = tomllib.loads((mirror.REPOSITORY_ROOT / "studies" / "06_importance" / "config.toml").read_text())[
        "seed"
    ]
    run = start_the_run(f"06_importance_{arm}", stand.is_synthetic, stand.input_sha256, output_root)
    generator = np.random.default_rng(len(arm))
    folds = []
    for fold in evaluation.make_the_folds(patient_count, seed, repeat_count=2):
        name = evaluation.fold_name(fold.repeat, fold.number)
        outcome = generator.normal(30, 10, len(fold.test_positions))
        rises = np.asarray(order, float)[:, None] + generator.normal(0, 0.01, (len(order), len(outcome)))
        save_an_array(run, f"test_positions_{name}", fold.test_positions)
        save_an_array(run, f"test_outcome_{name}", outcome)
        save_an_array(run, f"reference_predictions_{name}", outcome - 1.0)
        save_an_array(run, f"switched_squared_error_{name}", rises + 1.0)
        folds.append(
            {
                "repeat": fold.repeat,
                "fold": fold.number,
                "groups": ["first block", "second block"],
                "group_sizes": [2, 3],
                "group_rise_by_switching": [1.0, 2.0],
                "group_rise_by_refitting": [3.0, 0.5],
                "change_over_the_quartiles": [2.0] * len(order),
                "direction": [1.0] * len(order),
                "effect_size": [[0.5, -1.0, 1.0]] * len(order),
            }
        )
    finish_the_run(run, {"arm": arm, "folds": folds})
    return run.folder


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


def test_model_1_each_patient_is_held_out_once_in_each_of_10_repetitions_of_10_folds():
    folds = evaluation.make_the_folds(patient_count=103, seed=1)
    assert len(folds) == evaluation.FOLD_COUNT * evaluation.REPEAT_COUNT == 100
    for repeat in range(evaluation.REPEAT_COUNT):
        held_out = np.concatenate([fold.test_positions for fold in folds if fold.repeat == repeat])
        assert sorted(held_out) == list(range(103))
    for fold in folds:
        assert not set(fold.train_positions) & set(fold.test_positions)


def test_model_2_the_gain_of_the_three_constructs_is_zero_for_a_model_that_ignores_them(
    tmp_path, monkeypatch
):
    # The training-fold mean predicts the same for both blocks, so Model 2 can gain nothing over Model 1.
    study = load_the_study("08_fox_increment")
    monkeypatch.setattr(study, "choose_the_fit", lambda arm, levels: evaluation.predict_the_training_mean)
    quietly(study.run, "elastic_net", 0, 2, tmp_path)
    folder = next((tmp_path / "08_fox_increment_elastic_net_r000-002").iterdir())
    gain = quietly(study.summarise, [folder], tmp_path)["gains"]["elastic_net"]
    assert gain["gain"] == 0.0
    assert gain["gain_interval"] == [0.0, 0.0]


def test_model_3_every_predictor_and_block_is_measured_and_the_effects_match_aleplot(tmp_path):
    levels = frame.read_the_ordered_levels(list(frame.build_the_model_frame(stand_in()).predictors))
    fit = functools.partial(random_forest.fit_and_predict_random_forest, levels=levels, configuration_count=1)
    stand = stand_in()
    built = frame.build_the_model_frame(stand)
    seed = tomllib.loads((mirror.REPOSITORY_ROOT / "studies" / "06_importance" / "config.toml").read_text())[
        "seed"
    ]
    fold = evaluation.make_the_folds(len(built.outcome), seed)[0]
    predictors, outcome = built.predictors.to_numpy(float), built.outcome.to_numpy(float)
    run = start_the_run("02_families_random_forest", stand.is_synthetic, stand.input_sha256, tmp_path / "in")
    fitted = quietly(evaluation.evaluate_one_fold, predictors, outcome, fit, fold, seed)
    load_the_study("02_families").save_one_fold(run, "random_forest", fold, fitted, len(outcome))
    finish_the_run(run, {"arm": "random_forest", "folds_saved": [[0, 0]]})
    estimates = quietly(load_the_study("06_importance").main, "random_forest", run.folder, tmp_path)
    measured = estimates["folds"][0]
    assert measured["rebuild_difference_points"] <= 1e-6
    assert len(measured["rise_by_switching"]) == len(estimates["predictors"])
    assert sum(measured["group_sizes"]) == estimates["predictor_columns"]
    # ALEPlot 1.1, Apley's own R package, gives these centred effects (tests/oracles/ale_curve.R).
    generator = np.random.default_rng(7)
    answer = generator.integers(0, 5, 300).astype(float)
    rows = np.c_[answer, answer + generator.normal(0, 1, 300), generator.normal(0, 1, 300)]
    grid = importance.place_the_grid(rows[:, 0])
    cells = importance.find_the_neighbouring_answers(rows[:, 0], grid)
    changed = importance.set_the_answers(rows, 0, grid, *cells)
    known = 2 * changed[:, 0] ** 2 - changed[:, 0] * changed[:, 1] + np.sin(changed[:, 2])
    curves = importance.place_the_predictions(known, *cells, len(rows), len(grid))
    effects, _ = importance.accumulate_local_effects(curves, rows[:, 0], grid)
    assert effects == pytest.approx([-7.060233, -5.465854, -1.508866, 5.870940, 15.875393], abs=1e-6)


def test_model_4_the_rank_correlation_finds_identical_orders_identical_and_nogueira_matches_its_code(
    tmp_path,
):
    order = np.arange(15)[::-1]
    folders = [
        write_an_importance_run(tmp_path, "elastic_net", order),
        write_an_importance_run(tmp_path, "random_forest", order),
        write_an_importance_run(tmp_path, "tabm", order[::-1]),
    ]
    measures = quietly(load_the_study("07_stability").main, folders, tmp_path)["measures"]["switching"]
    assert measures["between_families"]["elastic_net | random_forest"]["spearman"] > 0.99
    assert measures["between_families"]["elastic_net | tabm"]["spearman"] < -0.99
    assert measures["between_resamples"]["elastic_net"]["spearman_mean"] > 0.99
    # Nogueira et al.'s own Python (github.com/nogueirs/JMLR2018 at commit e3a0566) gives these values.
    generator = np.random.default_rng(5)
    selected = (generator.random((10, 40)) < np.linspace(0.9, 0.05, 40)).astype(int)
    assert stability.estimate_its_interval(selected) == pytest.approx(
        (0.262873, 0.189233, 0.336513), abs=1e-6
    )


def test_model_5_one_family_of_each_category_is_compared_and_the_linear_one_finds_a_planted_signal():
    assert arms.FAMILIES == ("elastic_net", "random_forest", "gradient_boosting", "tabm", "tabpfn_default")
    predictors, outcome = planted_signal(150, seed=8)
    levels = (None,) * 5 + ((1, 2, 3, 4, 5),)
    fit = functools.partial(elastic_net.fit_and_predict_elastic_net, levels=levels, lasso_path_length=3)
    folds = evaluation.make_the_folds(len(outcome), seed=8, repeat_count=1)
    result = support.evaluate_out_of_fold(predictors, outcome, fit, folds, seed=8)
    assert scoring.score_the_repeats(outcome, result.predictions).mean.r2 > 0.6


def test_model_6_two_families_are_compared_on_the_same_patient_resamples(tmp_path):
    outcome = quietly(lambda: frame.build_the_model_frame(stand_in()).outcome.to_numpy(float))
    generator = np.random.default_rng(41)
    folders = [
        write_a_benchmark_run(
            tmp_path / "in", "elastic_net", outcome + generator.normal(0, 2, (3, len(outcome)))
        ),
        write_a_benchmark_run(
            tmp_path / "in", "random_forest", outcome + generator.normal(0, 9, (3, len(outcome)))
        ),
        write_a_benchmark_run(tmp_path / "in", "training_mean", np.full((3, len(outcome)), outcome.mean())),
    ]
    estimates = quietly(load_the_study("03_scores").main, folders, output_root=tmp_path / "out")
    scores = estimates["scores"]
    difference = estimates["paired_r2_differences"]["elastic_net_minus_random_forest"]
    assert difference["mean"] == scores["elastic_net"]["r2"]["mean"] - scores["random_forest"]["r2"]["mean"]
    assert difference["mean_interval"][0] > 0


def test_model_7_the_baseline_predicts_the_training_fold_mean_on_the_same_folds():
    outcome = np.arange(50.0)
    folds = evaluation.make_the_folds(len(outcome), seed=3, repeat_count=1)
    result = support.evaluate_out_of_fold(
        np.zeros((50, 2)), outcome, evaluation.predict_the_training_mean, folds, seed=3
    )
    for fold in folds:
        assert result.predictions[0, fold.test_positions] == pytest.approx(
            outcome[fold.train_positions].mean()
        )


def test_model_8_the_optimism_bootstrap_corrects_a_memorising_model_far_below_its_apparent_fit():
    generator = np.random.default_rng(21)
    predictors, outcome = generator.normal(size=(80, 3)), generator.normal(35, 13, 80)

    def memorise(rows, seed):
        model = KNeighborsRegressor(n_neighbors=1).fit(rows.train_predictors, rows.train_outcome)
        return evaluation.FoldFit(predictions=model.predict(rows.test_predictors))

    correction = support.correct_for_optimism(predictors, outcome, memorise, seed=21, resample_count=30)
    assert correction.apparent_r2 > 0.99
    assert correction.corrected_r2 < 0.5


def test_eval_1_the_scores_report_mean_and_median_and_the_calibration_error_matches_the_authors_loess():
    target = np.linspace(0, 70, 41)
    summary = scoring.score_the_repeats(target, np.vstack([target - 2, target + 4, target + 30]))
    assert summary.mean.calibration_in_the_large_points == pytest.approx((2 - 4 - 30) / 3)
    assert summary.median.mae_points == pytest.approx(4)
    # Austin and Steyerberg's appendix code (p. 4065), run in R 4.4.3, gives an ICI of 3.172424 and an E90 of
    # 6.479854 points on these data (tests/oracles/calibration_ici.R).
    generator = np.random.default_rng(3)
    predictions = generator.uniform(0, 70, 300)
    outcome = np.clip(5 + 0.85 * predictions + generator.normal(0, 8, 300), 0, 70)
    assert scoring.estimate_the_calibration_errors(outcome, predictions) == pytest.approx(
        (3.172424, 6.479854), abs=1e-6
    )


def test_eval_2_filling_and_scaling_learn_from_the_training_rows_only():
    preparation = pre.Preparation(pre.ENCODING_METRIC, "median", pre.SCALING_STANDARD)
    train = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 1.0]])
    prepared = pre.prepare_the_rows(
        train, np.array([[np.nan, 9.0]]), preparation, ((1, 2, 3, 4), None), seed=0
    )
    assert prepared.train.mean(axis=0) == pytest.approx([0, 0], abs=1e-12)
    assert prepared.other[0, 0] == pytest.approx(
        0.0
    )  # The training median 3, standardised by the training rows.


def test_eval_3_an_interval_needs_at_least_3000_patient_resamples():
    with pytest.raises(ValueError, match="below the minimum"):
        bootstrap.draw_patient_resamples(patient_count=100, resample_count=2999, seed=1)
    assert bootstrap.draw_patient_resamples(patient_count=100, resample_count=3000, seed=1).shape == (
        3000,
        100,
    )
