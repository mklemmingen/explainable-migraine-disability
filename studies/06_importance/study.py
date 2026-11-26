"""How much does each predictor matter to each family and in which direction does it move a prediction?

This applies the thesis requirement MODEL-3.

I am reading the saved folds of one arm of the study 02_families. Each fold is rebuilt with its own patients,
seed and chosen candidate. Its saved model is loaded, except for the elastic net, which is refitted. The
rebuilt model must reproduce the fold's saved predictions within a tolerance fixed before any rebuild. A fold
that does not stops the study with an error unless `--beyond-tolerance` asks to measure and mark it. For every
predictor I am then measuring two things.

- The rise in squared error on the held-out patients when the predictor's answer is swapped between every
  pair of them.
- The prediction of every training row at the answers next to its own, which is all that accumulated local
  effects and their spread read.

For every block of the survey I am measuring the rise when the block is swapped whole and when the model is
refitted without it. Refitting without a single item lets its correlated partners in the block take its
place (Hooker et al. 2021 https://doi.org/10.1007/s11222-021-10057-z p. 11). Verdinelli and Wasserman 2024
https://doi.org/10.1214/24-sts937 leave out the correlated features together as "another way to deal with
correlation" (p. 10 of arXiv:2303.05981v1).

This study estimates and invents no threshold. Its estimands are for each fold and predictor the rise in mean
squared error and the two effect curves, and for each block its two rises. Every per-patient value is saved,
so a ranking, an interval or a figure needs no rerun. The study 07_stability compares the rankings.

Usage:
    python study.py <arm> <run folder of 02_families> [--output folder] [--another-card] [--beyond-tolerance]
"""

import argparse
import dataclasses
import json
import math
import sys
import time
import tomllib
import warnings
from pathlib import Path

import numpy as np

from explainable_migraine_disability.arms import (
    ARMS_THAT_SAVE_A_MODEL,
    load_the_model,
    read_the_chosen_mirror,
)
from explainable_migraine_disability.evaluation import (
    FOLD_COUNT,
    Fold,
    fold_name,
    make_the_folds,
    seed_of_the_fold,
)
from explainable_migraine_disability.frame import build_the_model_frame, read_the_ordered_levels
from explainable_migraine_disability.importance import (
    Predictor,
    RebuiltFold,
    accumulate_code_effects,
    accumulate_local_effects,
    arrange_the_pairs,
    change_over_the_quartiles,
    check_the_rebuild,
    find_the_neighbouring_answers,
    find_the_neighbouring_codes,
    fit_its_preparation,
    group_the_columns,
    group_the_predictors,
    measure_the_effect_size,
    measure_the_spread_of_local_effects,
    order_the_codes,
    place_the_grid,
    place_the_predictions,
    predict_in_points,
    read_the_chosen_candidate,
    read_the_codes,
    refit_the_chosen,
    refit_without,
    set_the_answers,
    set_the_codes,
    summarise_the_switches,
    switch_every_pair,
)
from explainable_migraine_disability.record import (
    RunRecord,
    finish_the_run,
    read_a_finished_run,
    save_an_array,
    start_the_run,
)

STUDY = "06_importance"
CONFIG_PATH = Path(__file__).with_name("config.toml")
# Chosen so a batch of predictors fills about one block of rows in one call. With 54 held-out and 489
# training patients, 12 x (54 x 53 + 2 x 489) is about 46000 rows. A nominal question needs at most three
# rows per training row instead of two.
COLUMNS_PER_BATCH = 12
# The models of these arms are fitted on a graphics card where one is present.
ARMS_FITTED_ON_A_GPU = ("tabm", "tabpfn_default")


def main(
    arm: str,
    benchmark_folder: Path,
    output_root: Path | None = None,
    another_card: bool = False,
    beyond_tolerance: bool = False,
) -> dict:
    """I am measuring the importance and the effects of every predictor in each saved fold of one run.

    Args:
        arm: The arm of the study 02_families whose run is read.
        benchmark_folder: A finished run of 02_families for that arm.
        output_root: A folder that replaces the default output folders and serves tests.
        another_card: The folds are rebuilt on another model of graphics card than they were fitted on.
        beyond_tolerance: A fold whose rebuild misses the tolerance is measured anyway and marked as such.

    Returns:
        The folds measured and the counts of the run.

    Raises:
        ValueError: The run is of another arm or mirror.
    """
    # 1. Reading the configuration and the mirror and the benchmark run.
    config = tomllib.loads(CONFIG_PATH.read_text())
    mirror = read_the_chosen_mirror()
    frame = build_the_model_frame(mirror)
    benchmark = read_a_finished_run(benchmark_folder)
    if benchmark["estimates"]["arm"] != arm or benchmark["input_sha256"] != mirror.input_sha256:
        raise ValueError(f"{benchmark['run_id']} is no run of {arm} on this mirror")
    saved_folds = benchmark["estimates"]["folds_saved"]
    predictors = frame.predictors.to_numpy(float)
    outcome = frame.outcome.to_numpy(float)
    levels = read_the_ordered_levels(list(frame.predictors.columns))
    groups = group_the_columns(list(frame.predictors.columns))
    run = start_the_run(f"{STUDY}_{arm}", mirror.is_synthetic, mirror.input_sha256, output_root)
    (run.folder / "columns.json").write_text(json.dumps(list(frame.predictors.columns)) + "\n")
    predictors_of_the_frame = group_the_predictors(list(frame.predictors.columns))
    (run.folder / "predictors.json").write_text(
        json.dumps(
            [
                {"name": p.name, "columns": p.positions.tolist(), "nominal": p.nominal}
                for p in predictors_of_the_frame
            ]
        )
        + "\n"
    )
    folds = make_the_folds(len(outcome), config["seed"])
    measured = []
    for repeat, number in saved_folds:
        # 2. Rebuilding the fold and checking it against its saved predictions.
        fold = folds[repeat * FOLD_COUNT + number]
        started = time.monotonic()
        tolerance = tolerance_of(arm, config, another_card)
        # A fold beyond the tolerance stops the study, unless it is to be measured and marked.
        rebuilt, difference, reference = rebuild_one_fold(
            arm,
            benchmark_folder,
            (predictors, outcome, levels),
            fold,
            config,
            math.inf if beyond_tolerance else tolerance,
        )
        name = fold_name(repeat, number)
        report(f"{arm} {name} rebuilt, difference {difference:.2e} points")
        if difference > tolerance:
            report(f"{arm} {name} misses the tolerance of {tolerance} points and is measured as marked")
        # 3. Measuring the predictors and the blocks and saving every per-patient value.
        summary = measure_one_fold(rebuilt, run, name, predictors_of_the_frame, reference)
        summary |= measure_the_groups(rebuilt, run, name, groups, reference)
        save_an_array(run, f"test_positions_{name}", fold.test_positions)
        measured.append(
            {
                "repeat": repeat,
                "fold": number,
                "rebuild_difference_points": difference,
                "rebuilt_on_another_card": another_card,
                "rebuild_tolerance_points": tolerance,
                "rebuild_within_tolerance": difference <= tolerance,
                "seconds": round(time.monotonic() - started),
                "switching": "every pair",
                **summary,
            }
        )
        print(f"{arm} {name} measured after {time.monotonic() - started:.0f} s", flush=True)
    estimates = {
        "arm": arm,
        "benchmark_run": benchmark["run_id"],
        "predictor_columns": predictors.shape[1],
        "predictors": [p.name for p in predictors_of_the_frame],
        "folds": measured,
    }
    finish_the_run(run, estimates)
    return estimates


def report(step: str) -> None:
    """I am printing one step of a unit with the clock time, so a slow unit can be judged while it runs."""
    print(f"{time.strftime('%H:%M:%S')} {step}", flush=True)


def tolerance_of(arm: str, config: dict, another_card: bool) -> float:
    """I am choosing the tolerance a rebuilt fold of this arm is held to."""
    if arm not in ARMS_FITTED_ON_A_GPU:
        return config["tolerance_points_cpu"]
    return config["tolerance_points_another_card" if another_card else "tolerance_points_gpu"]


def rebuild_one_fold(  # noqa: PLR0913
    arm: str, benchmark_folder: Path, data: tuple, fold: Fold, config: dict, tolerance: float
) -> tuple[RebuiltFold, float, np.ndarray]:
    """I am rebuilding one saved fold and checking that it reproduces the fold's saved predictions.

    Returns:
        The rebuilt fold with its preparation fitted, the largest difference from its saved predictions in
        points and its predictions of the held-out patients in points.
    """
    predictors, outcome, levels = data
    name = fold_name(fold.repeat, fold.number)
    record = json.loads((benchmark_folder / f"fold_settings_{name}.json").read_text())
    saved = np.load(benchmark_folder / f"fold_predictions_{name}.npy")[fold.test_positions]
    setting, preparation = read_the_chosen_candidate(record)
    train, test = fold.train_positions, fold.test_positions
    rebuilt = RebuiltFold(
        arm=arm,
        setting=setting,
        preparation=preparation,
        levels=levels,
        seed=seed_of_the_fold(config["seed"], fold),
        train_rows=predictors[train],
        train_outcome=outcome[train],
        test_rows=predictors[test],
        test_outcome=outcome[test],
        model=None,
    )
    rebuilt = fit_its_preparation(rebuilt)
    if arm in ARMS_THAT_SAVE_A_MODEL:
        model_path = next((benchmark_folder / "models").glob(f"{name}.*"))
        rebuilt = dataclasses.replace(rebuilt, model=load_the_model(arm, model_path))
        predictions = predict_in_points(rebuilt, rebuilt.test_rows)
    else:
        model, predictions = refit_the_chosen(rebuilt)
        rebuilt = dataclasses.replace(rebuilt, model=model)
    return rebuilt, check_the_rebuild(predictions, saved, tolerance), predictions


def switch_the_answers(fold: RebuiltFold, positions: np.ndarray) -> np.ndarray:
    """I am swapping one predictor's or one block's answers between every pair of held-out patients."""
    return switch_every_pair(fold.test_rows, positions)


def arrange_the_switches(predicted: np.ndarray, fold: RebuiltFold) -> np.ndarray:
    """I am placing the swapped predictions with one row per held-out patient."""
    return arrange_the_pairs(predicted, len(fold.test_rows))


def measure_the_groups(
    fold: RebuiltFold,
    run: RunRecord,
    name: str,
    groups: dict[str, np.ndarray],
    reference: np.ndarray,
) -> dict:
    """I am measuring each block of the survey as one group by swapping it whole and by leaving it out.

    Harrell 2015 https://doi.org/10.1007/978-3-319-19425-7_4 (p. 78) tests highly correlated predictors
    together because collinearity "does not affect the joint influence". Au et al. 2022
    https://doi.org/10.1007/s10618-022-00840-5 give the grouped permutation importance and the
    leave-one-group-out importance. They prefer refitting when groups correlate. Larger groups tend to score
    higher, so each group's size is saved beside it.

    Returns:
        The rise in mean squared error of each group by swapping and by refitting and each group's size.
    """
    reference_error = ((fold.test_outcome - reference) ** 2).mean()
    blocks = list(groups)
    switched_error = np.zeros((len(blocks), len(fold.test_rows)))
    without = np.zeros((len(blocks), len(fold.test_rows)))
    # The swapped rows of every block go to the model in one call and are split again by block.
    pieces = [switch_the_answers(fold, groups[block]) for block in blocks]
    predicted = np.split(
        predict_in_points(fold, np.vstack(pieces)), np.cumsum([len(piece) for piece in pieces])[:-1]
    )
    for position, block in enumerate(blocks):
        switched = arrange_the_switches(predicted[position], fold)
        switched_error[position] = summarise_the_switches(switched, fold.test_outcome)[0]
        without[position] = refit_without(fold, groups[block])
        report(f"block {position + 1} of {len(blocks)} swapped and refitted ({block})")
    save_an_array(run, f"group_switched_squared_error_{name}", switched_error)
    save_an_array(run, f"group_refit_without_predictions_{name}", without)
    rise_by_refitting = ((fold.test_outcome - without) ** 2).mean(axis=1) - reference_error
    return {
        "groups": blocks,
        "group_sizes": [len(groups[block]) for block in blocks],
        "group_rise_by_switching": (switched_error.mean(axis=1) - reference_error).tolist(),
        "group_rise_by_refitting": rise_by_refitting.tolist(),
    }


def measure_one_fold(
    fold: RebuiltFold,
    run: RunRecord,
    name: str,
    predictors: list[Predictor],
    reference: np.ndarray,
) -> dict:
    """I am measuring every predictor of one rebuilt fold and saving the per-patient values.

    A nominal question's columns are switched together. Its effect runs across its codes in the order of
    Apley and Zhu's Appendix E. Because a nominal question has no direction, its accumulated effect per code
    stands in the direction's place.

    Args:
        fold: The rebuilt fold.
        run: The run that keeps the arrays.
        name: The repeat and fold as they appear in the array names.
        predictors: The predictors with their model columns.
        reference: The rebuilt model's predictions of the held-out patients in points.

    Returns:
        The mean squared error of the model and the rise of each measure for each predictor.
    """
    count = len(predictors)
    switched_error = np.zeros((count, len(fold.test_rows)))
    switched_prediction = np.zeros_like(switched_error)
    pairs = np.zeros((count, len(fold.test_rows), len(fold.test_rows)), dtype=np.float32)
    grids_of = [place_the_grid_of(fold.train_rows, predictor, predictors) for predictor in predictors]
    grid_width = max(len(grid) for grid in grids_of)
    grids = np.full((count, grid_width), np.nan)
    local_effects = np.full_like(grids, np.nan)
    bin_counts = np.zeros_like(grids)
    spread = np.full_like(grids, np.nan)
    curves = np.full((count, len(fold.train_rows), grid_width), np.nan, dtype=np.float32)
    answers_of = [answers_of_the_predictor(fold.train_rows, predictor) for predictor in predictors]
    cells_of = [find_the_cells_of(p, a, g) for p, a, g in zip(predictors, answers_of, grids_of, strict=True)]
    with warnings.catch_warnings():
        # The CPU warning of TabPFN repeats for every block. Nothing else is hidden.
        warnings.filterwarnings("ignore", message="Running on CPU")
        for first in range(0, count, COLUMNS_PER_BATCH):
            batch = range(first, min(first + COLUMNS_PER_BATCH, count))
            # 1. Swapping each answer between every pair of held-out patients and setting every training
            #    row to the answers next to its own. The rows of a batch of predictors are predicted together.
            pieces = [switch_the_answers(fold, predictors[k].positions) for k in batch]
            pieces += [
                set_the_cells_of(fold.train_rows, predictors[k], grids_of[k], cells_of[k]) for k in batch
            ]
            predicted = np.split(
                predict_in_points(fold, np.vstack(pieces)), np.cumsum([len(p) for p in pieces])[:-1]
            )
            for offset, k in enumerate(batch):
                switched = arrange_the_switches(predicted[offset], fold)
                summarised = summarise_the_switches(switched, fold.test_outcome)
                switched_error[k], switched_prediction[k] = summarised
                pairs[k] = switched
                grid = grids_of[k]
                answer_curves = place_the_predictions(
                    predicted[len(batch) + offset], *cells_of[k], len(fold.train_rows), len(grid)
                )
                # 2. Accumulating the local effects across the answers or across the ordered codes.
                if predictors[k].nominal:
                    effects, counts, bin_spread = accumulate_code_effects(
                        answer_curves, answers_of[k], grid.astype(int)
                    )
                else:
                    effects, counts = accumulate_local_effects(answer_curves, answers_of[k], grid)
                    bin_spread = measure_the_spread_of_local_effects(answer_curves, answers_of[k], grid)
                grids[k, : len(grid)] = grid
                local_effects[k, : len(grid)] = effects
                bin_counts[k, : len(grid)] = counts
                spread[k, : len(grid)] = bin_spread
                curves[k, :, : len(grid)] = answer_curves
            report(f"predictors {first + 1} to {batch[-1] + 1} of {count} measured")
    reference_error = (fold.test_outcome - reference) ** 2
    arrays = {
        "reference_predictions": reference,
        "test_outcome": fold.test_outcome,
        "switched_squared_error": switched_error,
        "switched_prediction": switched_prediction,
        "grid": grids,
        "accumulated_local_effects": local_effects,
        "local_effect_counts": bin_counts,
        "local_effect_spread": spread,
        "pair_predictions": pairs,
        "neighbour_curves": curves,
    }
    for array_name, values in arrays.items():
        save_an_array(run, f"{array_name}_{name}", values)
    rise_by_switching = switched_error.mean(axis=1) - reference_error.mean()
    change = [
        None
        if predictors[k].nominal
        else change_over_the_quartiles(
            grids[k][~np.isnan(grids[k])], local_effects[k][~np.isnan(grids[k])], answers_of[k]
        )
        for k in range(count)
    ]
    return {
        "mean_squared_error": float(reference_error.mean()),
        "rise_by_switching": rise_by_switching.tolist(),
        "change_over_the_quartiles": change,
        "effect_size": [
            measure_the_effect_size(
                grids[k][~np.isnan(grids[k])], local_effects[k][~np.isnan(grids[k])], answers_of[k]
            )
            for k in range(count)
        ],
        "direction": [None if value is None else float(np.sign(value)) for value in change],
    }


def place_the_grid_of(
    train_rows: np.ndarray, predictor: Predictor, predictors: list[Predictor]
) -> np.ndarray:
    """I am taking a predictor's observed answers or a nominal question's ordered codes as its grid."""
    if predictor.nominal:
        return order_the_codes(train_rows, predictor, predictors).astype(float)
    return place_the_grid(train_rows[:, predictor.positions[0]])


def answers_of_the_predictor(train_rows: np.ndarray, predictor: Predictor) -> np.ndarray:
    """I am reading a predictor's training answers and for a nominal question the index of each row's code."""
    if predictor.nominal:
        return read_the_codes(train_rows, predictor.positions)
    return train_rows[:, predictor.positions[0]]


def find_the_cells_of(
    predictor: Predictor, answers: np.ndarray, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """I am listing the training rows and grid places a predictor's effects need predicted."""
    if predictor.nominal:
        return find_the_neighbouring_codes(answers, grid.astype(int))
    return find_the_neighbouring_answers(answers, grid)


def set_the_cells_of(
    train_rows: np.ndarray, predictor: Predictor, grid: np.ndarray, cells: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """I am setting the listed training rows to the listed answers of a predictor or codes of a question."""
    if predictor.nominal:
        return set_the_codes(train_rows, predictor.positions, grid.astype(int), *cells)
    return set_the_answers(train_rows, predictor.positions[0], grid, *cells)


def read_the_command_line(arguments: list[str]) -> argparse.Namespace:
    """I am reading the arm and the benchmark run from the command line."""
    parser = argparse.ArgumentParser(prog="study.py")
    parser.add_argument("arm")
    parser.add_argument("benchmark_folder", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--another-card", action="store_true", help="the folds were fitted on another model of graphics card"
    )
    parser.add_argument(
        "--beyond-tolerance",
        action="store_true",
        help="measure a fold whose rebuild misses the tolerance and mark it",
    )
    return parser.parse_args(arguments)


if __name__ == "__main__":
    command = read_the_command_line(sys.argv[1:])
    main(
        command.arm, command.benchmark_folder, command.output, command.another_card, command.beyond_tolerance
    )
