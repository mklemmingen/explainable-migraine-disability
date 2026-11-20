"""How accurately does each model family predict the index of patients it never saw?

This applies the thesis requirements MODEL-1, MODEL-5 and MODEL-7.

I am running one arm of the family comparison on a share of the 10 repeats of 10-fold cross-validation. An arm
is one model family or the training-fold mean as the featureless baseline (Pargent et al. 2023
https://doi.org/10.1177/25152459231162559 p. 22). The families are the elastic net, the random forest,
CatBoost, TabM and TabPFN in its default setting. Every arm sees the full predictor set, the same folds and
the outcome standardised with its training rows.

Each finished fold is saved at once with its predictions and the settings of its fitted model. The fitted
model is saved beside them for the random forest, CatBoost, TabM and TabPFN. The elastic net is rebuilt from
its saved settings, the fold and the seed when an explanation needs it. A repeat is
complete once all 10 of its folds are saved. Its predictions are then written as one array.

The scores and their intervals are computed by the study 03_scores once every repeat of every arm is saved.
This study therefore states no score and no threshold. Its estimands are the out-of-fold predictions of each
patient in each repeat.

Usage:
    python study.py run <arm> <first repeat> <repeat after the last> [--output folder] [--folds 0,1,...]
    python study.py assemble <arm> <run folder> [more run folders ...] [--output folder]

With folds a run fits only those folds of each repeat, so a long benchmark can run in smaller pieces. The step
assemble gathers the saved folds of many such runs into complete repeats for the study 03_scores.
"""

import argparse
import json
import shutil
import sys
import time
import tomllib
import warnings
from pathlib import Path

import numpy as np

from explainable_migraine_disability.arms import (
    ARMS_THAT_SAVE_A_MODEL,
    choose_the_fit,
    read_the_chosen_mirror,
    save_the_model,
)
from explainable_migraine_disability.evaluation import (
    FOLD_COUNT,
    Fold,
    FoldFit,
    evaluate_one_fold,
    fold_name,
    make_the_folds,
    save_the_fold,
    write_the_repeat,
)
from explainable_migraine_disability.frame import build_the_model_frame, read_the_ordered_levels
from explainable_migraine_disability.record import (
    RunRecord,
    check_one_mirror,
    finish_the_run,
    read_a_summary,
    start_the_run,
)

STUDY = "02_families"
CONFIG_PATH = Path(__file__).with_name("config.toml")


def main(
    arm: str,
    first_repeat: int,
    end_repeat: int,
    output_root: Path | None = None,
    folds: tuple[int, ...] | None = None,
) -> dict:
    """I am running one arm on the repeats from first_repeat up to end_repeat and saving each fold.

    Args:
        arm: One of ARMS.
        first_repeat: The first repeat of the share.
        end_repeat: The repeat after the last one of the share.
        output_root: A folder that replaces the default output folders and serves tests.
        folds: The fold numbers to fit in each repeat or None for all 10. `assemble` joins the folds of many
            runs into complete repeats.

    Returns:
        The repeats completed and the counts of the run.
    """
    # 1. Reading the configuration and the mirror and building the frame.
    config = tomllib.loads(CONFIG_PATH.read_text())
    mirror = read_the_chosen_mirror()
    frame = build_the_model_frame(mirror)
    study = f"{STUDY}_{arm}_r{first_repeat:03d}-{end_repeat:03d}"
    if folds is not None:
        study += "_f" + "-".join(str(number) for number in sorted(set(folds)))
    run = start_the_run(study, mirror.is_synthetic, mirror.input_sha256, output_root)
    predictors = frame.predictors.to_numpy(float)
    outcome = frame.outcome.to_numpy(float)
    levels = read_the_ordered_levels(list(frame.predictors.columns))
    # 2. Evaluating each repeat of the share and saving every fold the moment it finishes.
    only_folds = None if folds is None else tuple(sorted(set(folds)))
    repeats = list(range(first_repeat, end_repeat))
    complete = [
        repeat
        for repeat in repeats
        if evaluate_one_repeat(repeat, arm, (predictors, outcome, levels), config["seed"], run, only_folds)
    ]
    # 3. Recording which repeats this share holds in full.
    estimates = {
        "arm": arm,
        "patients": len(outcome),
        "predictor_columns": predictors.shape[1],
        "repeats_saved": complete,
        "folds_saved": list_the_saved_folds(run.folder),
        "models_saved": arm in ARMS_THAT_SAVE_A_MODEL,
    }
    finish_the_run(run, estimates)
    print(f"{study} completed {len(complete)} repeats into {run.folder}")
    return estimates


def evaluate_one_repeat(  # noqa: PLR0913 (one repeat and what every repeat shares)
    repeat: int, arm: str, data: tuple, seed: int, run: RunRecord, only_folds: tuple[int, ...] | None
) -> bool:
    """I am evaluating one arm on the folds of one repeat and saving each fold as it finishes.

    Returns:
        Whether all 10 folds ran, so the complete repeat was written.
    """
    predictors, outcome, levels = data
    started = time.monotonic()
    folds = [
        fold
        for fold in make_the_folds(len(outcome), seed)
        if fold.repeat == repeat and (only_folds is None or fold.number in only_folds)
    ]
    predictions = np.full(len(outcome), np.nan)
    settings = []
    with warnings.catch_warnings():
        # The synthetic stand-in warns on every load, and the search silences its own notes. Nothing else is
        # hidden.
        warnings.simplefilter("ignore", DeprecationWarning)
        fit = choose_the_fit(arm, levels)
        for fold in folds:
            fold_started = time.monotonic()
            fitted = evaluate_one_fold(predictors, outcome, fit, fold, seed)
            save_one_fold(run, arm, fold, fitted, len(outcome))
            predictions[fold.test_positions] = fitted.predictions
            settings.append({"repeat": fold.repeat, "fold": fold.number, **fitted.hyperparameters})
            print(
                f"repeat {repeat} fold {fold.number} took {time.monotonic() - fold_started:.0f} s", flush=True
            )
    if len(folds) < FOLD_COUNT:
        print(f"repeat {repeat} of {arm} saved folds {[fold.number for fold in folds]}", flush=True)
        return False
    write_the_repeat(run, f"repeat_{repeat:03d}", predictions, settings)
    print(f"repeat {repeat} of {arm} saved after {time.monotonic() - started:.0f} s", flush=True)
    return True


def save_one_fold(run: RunRecord, arm: str, fold: Fold, fitted: FoldFit, patient_count: int) -> None:
    """I am saving one fold's predictions, settings and search and, where the arm keeps one, its model."""
    name = fold_name(fold.repeat, fold.number)
    save_the_fold(run, name, fold.test_positions, fitted, patient_count)
    if arm not in ARMS_THAT_SAVE_A_MODEL:
        return
    models_folder = run.folder / "models"
    models_folder.mkdir(exist_ok=True)
    save_the_model(arm, fitted.model, models_folder / name)


def list_the_saved_folds(folder: Path) -> list[list[int]]:
    """I am listing the repeat and fold of every fold whose predictions a run folder holds."""
    found = []
    for path in sorted(folder.glob("fold_predictions_repeat_*_fold_*.npy")):
        parts = path.stem.split("_")
        found.append([int(parts[3]), int(parts[5])])
    return found


def assemble(arm: str, run_folders: list[Path], output_root: Path | None = None) -> dict:
    """I am gathering the saved folds of many runs of one arm into complete repeats.

    Every run must rest on the same mirror, the frozen copy of the survey the frame is built from. A fold held
    by two runs is taken from the first. A repeat is written once all 10 of its folds are present. The folds
    and their models are copied into the new run, so it stands on its own.

    Args:
        arm: One of ARMS.
        run_folders: Runs of this arm with saved folds. A run that stopped early may be among them.
        output_root: A folder that replaces the default output folders and serves tests.

    Returns:
        The repeats assembled and the folds still missing.

    Raises:
        ValueError: The runs rest on more than one mirror.
    """
    # 1. Finding every saved fold and checking that the runs belong together.
    sources: dict[tuple[int, int], Path] = {}
    summaries = [read_a_summary(folder) for folder in run_folders]
    for folder in run_folders:
        for repeat, number in list_the_saved_folds(folder):
            sources.setdefault((repeat, number), folder)
    input_sha256, is_synthetic = check_one_mirror(summaries)
    run = start_the_run(f"{STUDY}_{arm}_assembled", is_synthetic, input_sha256, output_root)
    # 2. Writing every repeat whose 10 folds are all present.
    complete, missing = [], []
    for repeat in sorted({repeat for repeat, _ in sources}):
        numbers = [number for number in range(FOLD_COUNT) if (repeat, number) in sources]
        if len(numbers) < FOLD_COUNT:
            missing.append([repeat, [n for n in range(FOLD_COUNT) if n not in numbers]])
            continue
        predictions = None
        settings = []
        for number in numbers:
            fold_predictions, fold_settings = copy_a_saved_fold(
                sources[(repeat, number)], run, arm, repeat, number
            )
            if predictions is None:
                predictions = np.full_like(fold_predictions, np.nan)
            held_out = ~np.isnan(fold_predictions)
            predictions[held_out] = fold_predictions[held_out]
            settings.append({"repeat": repeat, "fold": number, **fold_settings})
        write_the_repeat(run, f"repeat_{repeat:03d}", predictions, settings)
        complete.append(repeat)
    # 3. Recording the repeats assembled and what is still missing.
    estimates = {
        "arm": arm,
        "repeats_saved": complete,
        "repeats_missing_folds": missing,
        "models_saved": arm in ARMS_THAT_SAVE_A_MODEL,
        "source_runs": sorted({summary["run_id"] for summary in summaries}),
    }
    finish_the_run(run, estimates)
    print(f"{arm} assembled {len(complete)} complete repeats into {run.folder}")
    return estimates


def copy_a_saved_fold(
    source: Path, run: RunRecord, arm: str, repeat: int, number: int
) -> tuple[np.ndarray, dict]:
    """I am copying one saved fold and its model into a run and returning its predictions and settings."""
    name = fold_name(repeat, number)
    shutil.copy2(source / f"fold_predictions_{name}.npy", run.folder / f"fold_predictions_{name}.npy")
    shutil.copy2(source / f"fold_settings_{name}.json", run.folder / f"fold_settings_{name}.json")
    for model in sorted((source / "models").glob(f"{name}.*")) if arm in ARMS_THAT_SAVE_A_MODEL else []:
        (run.folder / "models").mkdir(exist_ok=True)
        shutil.copy2(model, run.folder / "models" / model.name)
    return (
        np.load(run.folder / f"fold_predictions_{name}.npy"),
        json.loads((run.folder / f"fold_settings_{name}.json").read_text()),
    )


def read_the_command_line(arguments: list[str]) -> argparse.Namespace:
    """I am reading the two steps of the study from the command line."""
    parser = argparse.ArgumentParser(prog="study.py")
    steps = parser.add_subparsers(dest="step", required=True)
    run = steps.add_parser("run")
    run.add_argument("arm")
    run.add_argument("first_repeat", type=int)
    run.add_argument("end_repeat", type=int)
    run.add_argument("--output", type=Path)
    run.add_argument("--folds", type=lambda text: tuple(int(part) for part in text.split(",")))
    gather = steps.add_parser("assemble")
    gather.add_argument("arm")
    gather.add_argument("folders", type=Path, nargs="+")
    gather.add_argument("--output", type=Path)
    return parser.parse_args(arguments)


if __name__ == "__main__":
    command = read_the_command_line(sys.argv[1:])
    if command.step == "assemble":
        assemble(command.arm, command.folders, command.output)
    else:
        main(
            command.arm,
            command.first_repeat,
            command.end_repeat,
            command.output,
            command.folds,
        )
