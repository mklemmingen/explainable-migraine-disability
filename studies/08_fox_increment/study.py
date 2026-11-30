"""How much do the three constructs of the Fear-Avoidance Model add to each model family out of fold?

This applies the thesis requirement MODEL-2.

Fox et al. 2025 https://doi.org/10.1186/s10194-025-02101-4 (Statistical analysis p. 5) enter demographic and
clinical variables as Model 1 and add pain catastrophizing, fear of attacks and depressiveness as Model 2.
They fit one linear model and report its in-sample fit. I am fitting every model family on both blocks out of
fold, each patient predicted by a model fitted without them, with the same folds and seeds for both blocks.
I then take the gain in R² of Model 2 over Model 1. The gain of a reduced
against a full model scored on held-out data is the algorithm-agnostic variable importance of Williamson et
al. 2023 https://doi.org/10.1080/01621459.2021.2003200 for the group of added predictors.

The survey holds 8 of Fox et al.'s 9 Model 1 predictors. Mean pain intensity is missing. Photophobia covers
light alone. The intensity item names no maximum and no time frame. Fear of attacks is the sum of three items
of the Cluster Headache Scale because the survey holds no Fear of Attacks in Migraine Inventory.
Catastrophizing is the Pain Catastrophizing Scale total and depressiveness the sum of the seven depression
items of the DASS-21 as Fox et al. use them. A respondent's sum over a missing item stays missing, so each
family handles it as any other gap.

This study estimates and invents no threshold. Its estimands are each family's out-of-fold R² on both blocks
and the gain between them. The gain carries its 95 percent interval over patient resamples and its Monte Carlo
error over the repeats. Every fold's predictions, settings and search are saved for both blocks.

Usage:
    python study.py run <arm> <first repeat> <repeat after the last> [--output folder]
    python study.py summarise <run folder> [more run folders ...] [--output folder]
"""

import argparse
import json
import sys
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from explainable_migraine_disability.arms import choose_the_fit, read_the_chosen_mirror
from explainable_migraine_disability.bootstrap import draw_patient_resamples, percentile_interval
from explainable_migraine_disability.evaluation import (
    REPEAT_COUNT,
    evaluate_one_fold,
    fold_name,
    make_the_folds,
    save_the_fold,
    write_the_repeat,
)
from explainable_migraine_disability.frame import build_the_model_frame, find_the_construct_items
from explainable_migraine_disability.record import (
    RunRecord,
    check_one_mirror,
    finish_the_run,
    read_a_finished_run,
    save_an_array,
    start_the_run,
)
from explainable_migraine_disability.scoring import estimate_the_monte_carlo_error, r2_of_each_repeat

STUDY = "08_fox_increment"
CONFIG_PATH = Path(__file__).with_name("config.toml")
MODELS = ("model_1", "model_2")
CHRONIC_DAYS_MINIMUM = (
    15  # Chronic migraine counts at least 15 headache days a month as Fox et al. define it.
)
AURA_ITEMS = (
    "mig_aura_zigzag",
    "mig_aura_visual_loss",
    "mig_aura_tingling",
    "mig_aura_unilateral_weakness",
    "mig_aura_speech",
)


def build_the_blocks(predictors: pd.DataFrame) -> dict[str, np.ndarray]:
    """I am building Fox et al.'s Model 1 and Model 2 predictors from the model frame's columns.

    Returns:
        The rows of each block with one column per predictor and NaN for a missing value.
    """
    # 1. Taking the demographic and clinical predictors of Model 1.
    aura_answers = predictors[list(AURA_ITEMS)]
    model_1 = pd.DataFrame(
        {
            "female": predictors["demo_sex=1"],
            "age": predictors["demo_age_years"],
            "attacks_4wk": predictors["mig_attacks_4wk"],
            "chronic": (predictors["mig_days_per_month"] >= CHRONIC_DAYS_MINIMUM)
            .astype(float)
            .where(predictors["mig_days_per_month"].notna()),
            "aura": (aura_answers == 1).any(axis=1).astype(float).where(aura_answers.notna().any(axis=1)),
            "nausea": predictors["mig_feature_nausea"],
            "photophobia": predictors["mig_feature_photophobia"],
            "pain_intensity": predictors["midas_b_pain_intensity"],
        }
    )
    # 2. Summing the three constructs that Model 2 adds.
    items = find_the_construct_items(list(predictors.columns))
    model_2 = model_1.assign(
        **{name: predictors[columns].sum(axis=1, min_count=len(columns)) for name, columns in items.items()}
    )
    return {"model_1": model_1.to_numpy(float), "model_2": model_2.to_numpy(float)}


def run(arm: str, first_repeat: int, end_repeat: int, output_root: Path | None = None) -> dict:
    """I am fitting one arm on both blocks over a share of the repeats and saving every fold."""
    # 1. Reading the configuration and the mirror and building both blocks.
    config = tomllib.loads(CONFIG_PATH.read_text())
    mirror = read_the_chosen_mirror()
    frame = build_the_model_frame(mirror)
    blocks = build_the_blocks(frame.predictors)
    outcome = frame.outcome.to_numpy(float)
    run_record = start_the_run(
        f"{STUDY}_{arm}_r{first_repeat:03d}-{end_repeat:03d}",
        mirror.is_synthetic,
        mirror.input_sha256,
        output_root,
    )
    # 2. Fitting each repeat in this process on both blocks with the same folds and seeds.
    repeats = list(range(first_repeat, end_repeat))
    for repeat in repeats:
        fit_one_repeat(repeat, arm=arm, blocks=blocks, outcome=outcome, seed=config["seed"], run=run_record)
    # 3. Recording which repeats the run holds.
    estimates = {"arm": arm, "patients": len(outcome), "repeats_saved": repeats, "models": list(MODELS)}
    finish_the_run(run_record, estimates)
    return estimates


def fit_one_repeat(  # noqa: PLR0913 (one repeat and what every repeat shares)
    repeat: int, arm: str, blocks: dict, outcome: np.ndarray, seed: int, run: RunRecord
) -> None:
    """I am fitting the 10 folds of one repeat on each block and saving every fold the moment it finishes."""
    # 1. Choosing the arm's fit with every column treated as a number.
    folds = [fold for fold in make_the_folds(len(outcome), seed) if fold.repeat == repeat]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for model in MODELS:
            predictors = blocks[model]
            fit = choose_the_fit(arm, tuple(None for _ in range(predictors.shape[1])))
            predictions = np.full(len(outcome), np.nan)
            settings = []
            for fold in folds:
                # 2. Fitting one fold and saving its predictions, settings and search at once.
                fitted = evaluate_one_fold(predictors, outcome, fit, fold, seed)
                predictions[fold.test_positions] = fitted.predictions
                settings.append({"repeat": repeat, "fold": fold.number, **fitted.hyperparameters})
                name = f"{model}_{fold_name(fold.repeat, fold.number)}"
                save_the_fold(run, name, fold.test_positions, fitted, len(outcome), candidates=False)
                print(f"{arm} {model} repeat {repeat} fold {fold.number} saved", flush=True)
            # 3. Writing the complete repeat of this block as one array.
            write_the_repeat(run, f"{model}_repeat_{repeat:03d}", predictions, settings)


def summarise(run_folders: list[Path], output_root: Path | None = None) -> dict:
    """I am taking each family's gain in R² of Model 2 over Model 1 with its patient interval.

    Raises:
        ValueError: The runs rest on different mirrors or a family lacks a repeat of a block.
    """
    # 1. Gathering every repeat of both blocks for each arm.
    config = tomllib.loads(CONFIG_PATH.read_text())
    predictions: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    summaries = []
    for folder in run_folders:
        summary = read_a_finished_run(folder)
        summaries.append(summary)
        arm = summary["estimates"]["arm"]
        for model in MODELS:
            for repeat in summary["estimates"]["repeats_saved"]:
                predictions.setdefault(arm, {}).setdefault(model, {})[repeat] = np.load(
                    folder / f"oof_predictions_{model}_repeat_{repeat:03d}.npy"
                )
    mirror = read_the_chosen_mirror()
    input_sha256, is_synthetic = check_one_mirror(summaries, mirror.input_sha256)
    outcome = build_the_model_frame(mirror).outcome.to_numpy(float)
    run = start_the_run(f"{STUDY}_summary", is_synthetic, input_sha256, output_root)
    resamples = draw_patient_resamples(len(outcome), config["resample_count"], config["seed"])
    gains = {}
    for arm, by_model in predictions.items():
        # 2. Scoring each repeat of both blocks and the paired gain on the same patient resamples.
        stacked = {}
        for model in MODELS:
            if sorted(by_model.get(model, {})) != list(range(REPEAT_COUNT)) and not is_synthetic:
                raise ValueError(f"{arm} lacks repeats of {model}")
            stacked[model] = np.vstack([by_model[model][repeat] for repeat in sorted(by_model[model])])
        per_repeat = {model: r2_of_each_repeat(outcome, stacked[model]) for model in MODELS}
        draws = np.array(
            [
                r2_of_each_repeat(outcome[rows], stacked["model_2"][:, rows]).mean()
                - r2_of_each_repeat(outcome[rows], stacked["model_1"][:, rows]).mean()
                for rows in resamples
            ]
        )
        save_an_array(run, f"resampled_gain_{arm}", draws)
        for model in MODELS:
            save_an_array(run, f"per_repeat_r2_{model}_{arm}", per_repeat[model])
        paired = (per_repeat["model_2"] - per_repeat["model_1"])[:, None]
        gains[arm] = {
            "r2_model_1": float(per_repeat["model_1"].mean()),
            "r2_model_2": float(per_repeat["model_2"].mean()),
            "gain": float((per_repeat["model_2"] - per_repeat["model_1"]).mean()),
            "gain_interval": list(percentile_interval(draws)),
            "gain_monte_carlo_error": float(estimate_the_monte_carlo_error(paired)[0]),
            "repeats": len(paired),
        }
    # 3. Recording the gains.
    estimates = {"gains": gains, "patients": len(outcome), "resamples": len(resamples)}
    finish_the_run(run, estimates)
    print(json.dumps(gains, indent=1))
    return estimates


def read_the_command_line(arguments: list[str]) -> argparse.Namespace:
    """I am reading the step and its arguments from the command line."""
    parser = argparse.ArgumentParser(prog="study.py")
    steps = parser.add_subparsers(dest="step", required=True)
    fitting = steps.add_parser("run")
    fitting.add_argument("arm")
    fitting.add_argument("first_repeat", type=int)
    fitting.add_argument("end_repeat", type=int)
    fitting.add_argument("--output", type=Path)
    summary = steps.add_parser("summarise")
    summary.add_argument("folders", type=Path, nargs="+")
    summary.add_argument("--output", type=Path)
    return parser.parse_args(arguments)


if __name__ == "__main__":
    parsed = read_the_command_line(sys.argv[1:])
    if parsed.step == "run":
        run(parsed.arm, parsed.first_repeat, parsed.end_repeat, parsed.output)
    else:
        summarise(parsed.folders, parsed.output)
