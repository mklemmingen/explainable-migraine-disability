"""How far do the rankings of the predictors agree between families and repeats and patient resamples?

This applies the thesis requirement MODEL-4.

I am reading the measurements of the study 06_importance for every arm. A predictor's importance in one repeat
is its rise in mean squared error over all patients of that repeat. Each patient is held out once in each
repeat. A family's ranking orders the predictors by their importance averaged over the repeats. Debeer and
Strobl 2020 https://doi.org/10.1186/s12859-020-03622-2 (p. 20) check stability by refitting and comparing
rankings. As MODEL-4 asks, I am comparing rankings by Spearman's rank correlation, which weighs the whole
ranking. I compare every pair of arms, every pair of repeats within an arm and each patient resample with the
full sample. The 10 highest predictors of each repeat also form one selected set. Nogueira et al. 2018
https://jmlr.org/papers/v18/17-514.html give the stability of such sets, corrected for chance, with its
interval.

The study also averages what 06_importance measured per fold and ranks nothing by it. For every survey block
it averages the rise when the block is switched whole and when the model is refitted without it. Each rise is
averaged first over the patients of a repeat and then over the repeats. The block's size stands beside it.
For every predictor it averages over the folds the change of its accumulated local effect from the lower to
the upper quartile of the answers. The direction is the sign of that mean, reported with the share of folds
that agree. Okoli's ALE deviation is averaged over the folds as well.

This study estimates and invents no threshold. Its estimands are the rank correlations and the stability of
the top 10 sets for the rise by switching, each block's two rises and each predictor's direction with its
agreement and deviation. Every ranking and every resampled importance is saved.

Usage:
    python study.py <run folder of 06_importance> [more run folders ...] [--output folder]
"""

import argparse
import itertools
import sys
import tomllib
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from explainable_migraine_disability.arms import FAMILIES, read_the_chosen_mirror
from explainable_migraine_disability.bootstrap import draw_patient_resamples
from explainable_migraine_disability.evaluation import FOLD_COUNT, REPEAT_COUNT, fold_name
from explainable_migraine_disability.frame import build_the_model_frame
from explainable_migraine_disability.record import (
    finish_the_run,
    read_a_finished_run,
    save_an_array,
    start_the_run,
)
from explainable_migraine_disability.stability import estimate_its_interval, select_the_top

STUDY = "07_stability"
CONFIG_PATH = Path(__file__).with_name("config.toml")
TOP_COUNT = 10  # The size of the selected set whose stability Nogueira et al. measure.


def main(run_folders: list[Path], output_root: Path | None = None) -> dict:
    """I am comparing the rankings of every arm found in the importance runs.

    Args:
        run_folders: Finished runs of 06_importance.
        output_root: A folder that replaces the default output folders and serves tests.

    Returns:
        The rank correlations and the stability of the top 10 sets.

    Raises:
        ValueError: The runs rest on another mirror or an arm on the real mirror lacks a complete repeat.
    """
    config = tomllib.loads(CONFIG_PATH.read_text())
    mirror = read_the_chosen_mirror()
    patient_count = len(build_the_model_frame(mirror).outcome)
    run = start_the_run(STUDY, mirror.is_synthetic, mirror.input_sha256, output_root)
    # 1. Gathering each patient's rise in squared error per repeat and predictor for every arm.
    rises = gather_the_rises(run_folders, mirror.input_sha256, patient_count)
    if not mirror.is_synthetic and any(
        len(by_repeat["switching"]) < REPEAT_COUNT for by_repeat in rises.values()
    ):
        raise ValueError(f"The real mirror needs all {REPEAT_COUNT} repeats of every arm")
    resamples = draw_patient_resamples(patient_count, config["resample_count"], config["seed"])
    estimates = {"arms": sorted(rises), "measures": {}}
    for measure in ("switching",):
        # 2. Averaging each arm's importance over its repeats and ranking the predictors.
        importance = {
            arm: np.array([rows.mean(axis=1) for rows in by_measure[measure].values()])
            for arm, by_measure in rises.items()
            if by_measure[measure]
        }
        for arm, values in importance.items():
            save_an_array(run, f"importance_by_{measure}_{arm}", values)
        # 3. Comparing between families and between repeats and between patient resamples.
        estimates["measures"][measure] = {
            "between_families": compare_the_families(importance),
            "between_repeats": {arm: compare_the_repeats(values) for arm, values in importance.items()},
            "between_resamples": {
                arm: compare_the_resamples(run, f"{measure}_{arm}", by_measure[measure], resamples)
                for arm, by_measure in rises.items()
                if by_measure[measure]
            },
        }
    # 4. Averaging each block's two rises and each predictor's direction over the complete repeats' folds.
    estimates["blocks"], estimates["directions"] = {}, {}
    for arm in sorted(rises):
        kept = set(rises[arm]["switching"])
        blocks, directions = summarise_the_folds(run_folders, arm, kept)
        for measure in ("switching", "refitting"):
            per_repeat = np.array(blocks.pop(f"per_repeat_{measure}"))
            save_an_array(run, f"block_rise_by_{measure}_{arm}", per_repeat)
        estimates["blocks"][arm], estimates["directions"][arm] = blocks, directions
    finish_the_run(run, estimates)
    return estimates


def summarise_the_folds(run_folders: list[Path], arm: str, repeats: set[int]) -> tuple[dict, dict]:
    """I am averaging one arm's block rises and directions over the folds of the given repeats.

    A fold's rise is a mean over its held-out patients, so a repeat's rise weights each fold by its patients.

    Returns:
        The blocks with their sizes and their two rises per repeat and on average, and for each predictor the
        mean change over the quartiles in points, its sign, the share of folds that agree and the mean
        ALE deviation.
    """
    folds = []
    for folder in run_folders:
        summary = read_a_finished_run(folder)
        if summary["estimates"]["arm"] != arm:
            continue
        for fold in summary["estimates"]["folds"]:
            if fold["repeat"] in repeats:
                name = fold_name(fold["repeat"], fold["fold"])
                folds.append((fold, len(np.load(folder / f"test_positions_{name}.npy"))))
    first = folds[0][0]
    blocks = {"groups": first["groups"], "group_sizes": first["group_sizes"]}
    for measure in ("switching", "refitting"):
        per_repeat = []
        for repeat in sorted(repeats):
            chosen = [(fold, count) for fold, count in folds if fold["repeat"] == repeat]
            weights = np.array([count for _, count in chosen], float)
            rises = np.array([fold[f"group_rise_by_{measure}"] for fold, _ in chosen])
            per_repeat.append((weights[:, None] * rises).sum(axis=0) / weights.sum())
        blocks[f"per_repeat_{measure}"] = per_repeat
        blocks[f"rise_by_{measure}"] = np.mean(per_repeat, axis=0).tolist()
    changes = np.array(
        [[np.nan if v is None else v for v in fold["change_over_the_quartiles"]] for fold, _ in folds]
    )
    deviations = np.array(
        [[np.nan if size is None else size[0] for size in fold["effect_size"]] for fold, _ in folds]
    )
    with warnings.catch_warnings():
        # A predictor without two quartiles apart in every fold has no change to average and stays NaN.
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_change = np.nanmean(changes, axis=0)
        signs = np.sign(mean_change)
        agree = np.nanmean(np.where(np.isnan(changes), np.nan, np.sign(changes) == signs), axis=0)
        deviation = np.nanmean(deviations, axis=0)
    directions = {
        "change_over_the_quartiles": [None if np.isnan(v) else float(v) for v in mean_change],
        "direction": [None if np.isnan(v) else float(v) for v in signs],
        "share_of_folds_agreeing": [None if np.isnan(v) else float(v) for v in agree],
        "folds_with_a_change": (~np.isnan(changes)).sum(axis=0).tolist(),
        "ale_deviation": [None if np.isnan(v) else float(v) for v in deviation],
    }
    return blocks, directions


def gather_the_rises(run_folders: list[Path], input_sha256: str, patient_count: int) -> dict:
    """I am collecting for each arm and repeat each patient's rise in squared error for every predictor.

    Returns:
        For each arm and each measure a mapping from repeat to an array with one row per predictor and one
        column per patient. A repeat enters only once all its folds are measured.

    Raises:
        ValueError: A run rests on another mirror.
    """
    pieces: dict[str, dict[str, dict[int, dict[int, tuple]]]] = {}
    for folder in run_folders:
        summary = read_a_finished_run(folder)
        if summary["input_sha256"] != input_sha256:
            raise ValueError(f"{summary['run_id']} rests on another mirror")
        arm = summary["estimates"]["arm"]
        for fold in summary["estimates"]["folds"]:
            positions, measured = read_the_rises_of_one_fold(folder, fold["repeat"], fold["fold"])
            for measure, rise in measured.items():
                by_fold = pieces.setdefault(arm, {}).setdefault(measure, {}).setdefault(fold["repeat"], {})
                by_fold[fold["fold"]] = (positions, rise)
    return {arm: join_the_folds(by_measure, patient_count) for arm, by_measure in pieces.items()}


def read_the_rises_of_one_fold(folder: Path, repeat: int, number: int) -> tuple[np.ndarray, dict]:
    """I am reading one fold's held-out patients and each patient's rise in squared error per predictor."""
    name = fold_name(repeat, number)
    positions = np.load(folder / f"test_positions_{name}.npy")
    outcome = np.load(folder / f"test_outcome_{name}.npy")
    reference = (outcome - np.load(folder / f"reference_predictions_{name}.npy")) ** 2
    measured = {"switching": np.load(folder / f"switched_squared_error_{name}.npy") - reference}
    return positions, measured


def join_the_folds(by_measure: dict, patient_count: int) -> dict:
    """I am joining the folds of each complete repeat into one array over all patients."""
    joined = {"switching": {}}
    for measure, by_repeat in by_measure.items():
        for repeat, by_fold in sorted(by_repeat.items()):
            if len(by_fold) < FOLD_COUNT:
                continue
            full = np.full((next(iter(by_fold.values()))[1].shape[0], patient_count), np.nan)
            for positions, rise in by_fold.values():
                full[:, positions] = rise
            joined[measure][repeat] = full
    return joined


def compare_two_rankings(first: np.ndarray, second: np.ndarray) -> float:
    """I am computing Spearman's rank correlation of two importances."""
    return float(spearmanr(first, second).statistic)


def compare_the_families(importance: dict[str, np.ndarray]) -> dict:
    """I am comparing the mean importance of every pair of families and of the arms reported beside them."""
    compared = {}
    for first, second in itertools.combinations(sorted(importance), 2):
        correlation = compare_two_rankings(importance[first].mean(axis=0), importance[second].mean(axis=0))
        compared[f"{first} | {second}"] = {
            "spearman": correlation,
            "both_families": first in FAMILIES and second in FAMILIES,
        }
    return compared


def compare_the_repeats(importance: np.ndarray) -> dict:
    """I am comparing every pair of repeats of one arm and summarising by the mean and the median."""
    pairs = [
        compare_two_rankings(importance[a], importance[b])
        for a, b in itertools.combinations(range(len(importance)), 2)
    ]
    if not pairs:
        return {"repeats": len(importance)}
    correlations = np.array(pairs)
    stability, low, high = estimate_its_interval(select_the_top(importance, TOP_COUNT))
    return {
        "repeats": len(importance),
        "top_stability": stability,
        "top_stability_interval": [low, high],
        "spearman_mean": float(correlations.mean()),
        "spearman_median": float(np.median(correlations)),
    }


def compare_the_resamples(
    run: object, name: str, by_repeat: dict[int, np.ndarray], resamples: np.ndarray
) -> dict:
    """I am ranking the predictors on each patient resample and comparing with the ranking on all patients.

    A resampled importance averages each repeat's rises over the resampled patients and then over the repeats.
    """
    averaged = np.mean(list(by_repeat.values()), axis=0)
    full = averaged.mean(axis=1)
    resampled = np.stack([averaged[:, rows].mean(axis=1) for rows in resamples]).astype(np.float32)
    save_an_array(run, f"resampled_importance_by_{name}", resampled)
    pairs = np.array([compare_two_rankings(full, row) for row in resampled])
    # Harrell 2015 https://doi.org/10.1007/978-3-319-19425-7_5 (p. 117) gives each predictor's rank an
    # interval over resamples. He notes that such intervals underestimate the true widths. With the models
    # held fixed these would be narrower still and serve as a lower bound.
    ranks = (-resampled).argsort(axis=1).argsort(axis=1) + 1
    save_an_array(run, f"resampled_ranks_by_{name}", ranks.astype(np.int16))
    return {
        "rank_interval": np.percentile(ranks, [2.5, 97.5], axis=0).T.tolist(),
        "resamples": len(resamples),
        "spearman_mean": float(pairs.mean()),
        "spearman_interval": np.percentile(pairs, [2.5, 97.5]).tolist(),
    }


def read_the_command_line(arguments: list[str]) -> argparse.Namespace:
    """I am reading the importance runs from the command line."""
    parser = argparse.ArgumentParser(prog="study.py")
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    return parser.parse_args(arguments)


if __name__ == "__main__":
    command = read_the_command_line(sys.argv[1:])
    main(command.folders, command.output)
