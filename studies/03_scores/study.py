"""How accurate and how well calibrated is each arm and how far apart are the families?

This applies the thesis requirements EVAL-1, MODEL-6, MODEL-7 and EVAL-3.

I am reading the saved out-of-fold predictions of every arm of the study 02_families. Each repeat is scored on
its own. The scores are summarised over the repeats by their mean with their median beside it. Each mean
carries its Monte Carlo standard error, the error a finite number of repeats leaves, and the ratio of that
error to the standard deviation of the mean over the patient resamples. A mean or a difference that the
repeats leave uncertain is therefore visible. Each mean and each median carries a 95 percent interval from
resampling patients with the predictions held fixed. The families are the elastic net, the random forest,
CatBoost, TabM and TabPFN in its default setting. For each pair of families I am computing the difference of
their mean R² and of their median R² on the same patient resamples, so every difference carries an interval
on its own basis. The training-fold mean, the featureless baseline, is scored the same way and reported
beside the families.

This study estimates and invents no threshold. Its estimands are, for every arm, the mean and the median over
the repeats of R², the mean absolute error in points, the calibration slope, calibration-in-the-large, and
the integrated calibration index and E90 of a loess calibration curve. The paired differences of R² between
the families are estimands as well. Each interval is a lower bound on the uncertainty of the procedure
because the fitted models stay fixed.

The study refuses to score when an arm lacks a repeat that another arm holds or when the runs rest on
another mirror. On the real mirror it also refuses any number of repeats
other than 10.

Usage: python study.py <run folder of 02_families> [more run folders ...]
"""

import itertools
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from explainable_migraine_disability.arms import FAMILIES, REPORTED_BESIDE, read_the_chosen_mirror
from explainable_migraine_disability.bootstrap import draw_patient_resamples, percentile_interval
from explainable_migraine_disability.evaluation import REPEAT_COUNT
from explainable_migraine_disability.frame import build_the_model_frame
from explainable_migraine_disability.record import (
    check_one_mirror,
    finish_the_run,
    read_a_finished_run,
    save_an_array,
    start_the_run,
)
from explainable_migraine_disability.scoring import (
    SCORE_NAMES,
    estimate_the_monte_carlo_error,
    resample_the_scores,
    score_each_repeat,
    score_the_repeats,
    summarise_the_scores,
)

STUDY = "03_scores"
CONFIG_PATH = Path(__file__).with_name("config.toml")


def main(run_folders: list[Path], output_root: Path | None = None) -> dict:
    """I am scoring every arm found in the run folders and the paired differences between the families.

    Args:
        run_folders: Finished runs of 02_families.
        output_root: A folder that replaces the default output folders and serves tests.

    Returns:
        The scores of every arm and the paired differences.

    Raises:
        ValueError: The runs cannot be scored together.
    """
    # 1. Reading the saved predictions of every arm and checking they can be scored together.
    config = tomllib.loads(CONFIG_PATH.read_text())
    mirror = read_the_chosen_mirror()
    predictions, input_sha256, is_synthetic = read_the_predictions_of_every_arm(
        run_folders, mirror.input_sha256
    )
    outcome = build_the_model_frame(mirror).outcome.to_numpy(float)
    repeat_count = check_the_repeats(predictions, is_synthetic)
    run = start_the_run(STUDY, is_synthetic, input_sha256, output_root)
    # 2. Scoring every arm on the same patient resamples.
    resamples = draw_patient_resamples(len(outcome), config["resample_count"], config["seed"])
    scores, mean_r2_draws, median_r2_draws, per_repeat = {}, {}, {}, {}
    for arm, arm_predictions in predictions.items():
        point = score_the_repeats(outcome, arm_predictions)
        draws = resample_the_scores(outcome, arm_predictions, resamples)
        scores[arm] = summarise_the_scores(point, draws)
        per_repeat[arm] = score_each_repeat(outcome, arm_predictions)
        save_an_array(run, f"per_repeat_scores_{arm}", per_repeat[arm])
        errors = estimate_the_monte_carlo_error(per_repeat[arm])
        for index, name in enumerate(SCORE_NAMES):
            scores[arm][name]["mean_monte_carlo_error"] = float(errors[index])
            scores[arm][name]["error_to_resample_sd"] = float(errors[index] / draws.mean[name].std(ddof=1))
        mean_r2_draws[arm], median_r2_draws[arm] = draws.mean["r2"], draws.median["r2"]
        save_an_array(run, f"resampled_mean_r2_{arm}", draws.mean["r2"])
        save_an_array(run, f"resampled_median_r2_{arm}", draws.median["r2"])
    # 3. Taking each paired difference of R² between two families on the same resamples.
    differences = {}
    families = [arm for arm in FAMILIES if arm in predictions]
    for first, second in itertools.combinations(families, 2):
        name = f"{first}_minus_{second}"
        differences[name] = pair_the_difference(scores, mean_r2_draws, median_r2_draws, first, second)
        r2 = SCORE_NAMES.index("r2")
        paired = per_repeat[first][:, [r2]] - per_repeat[second][:, [r2]]
        error = float(estimate_the_monte_carlo_error(paired)[0])
        differences[name]["mean_monte_carlo_error"] = error
        differences[name]["error_to_resample_sd"] = error / float(
            (mean_r2_draws[first] - mean_r2_draws[second]).std(ddof=1)
        )
        save_an_array(
            run, f"resampled_mean_r2_difference_{name}", mean_r2_draws[first] - mean_r2_draws[second]
        )
    # 4. Recording the scores and the differences.
    estimates = {
        "patients": len(outcome),
        "repeats": repeat_count,
        "resamples": len(resamples),
        "arms": list(predictions),
        "families": families,
        "reported_beside_the_families": [arm for arm in REPORTED_BESIDE if arm in predictions],
        "scores": scores,
        "paired_r2_differences": differences,
        "source_runs": [read_a_finished_run(folder)["run_id"] for folder in run_folders],
    }
    finish_the_run(run, estimates)
    print(json.dumps({"scores": scores, "paired_r2_differences": differences}, indent=2))
    return estimates


def read_the_predictions_of_every_arm(
    run_folders: list[Path], current: str
) -> tuple[dict[str, np.ndarray], str, bool]:
    """I am gathering the complete repeats of every arm from its runs in repeat order.

    Args:
        run_folders: Finished runs of 02_families.
        current: The input hash of the mirror this study reads.

    Returns:
        For each arm one row of predictions per repeat in repeat order and the checksum of the mirror and
        whether the runs rest on the stand-in.

    Raises:
        ValueError: The runs rest on another mirror or the arms hold different repeats.
    """
    by_arm: dict[str, dict[int, np.ndarray]] = {}
    summaries = [read_a_finished_run(folder) for folder in run_folders]
    for folder, summary in zip(run_folders, summaries, strict=True):
        arm = summary["estimates"]["arm"]
        for repeat in summary["estimates"]["repeats_saved"]:
            by_arm.setdefault(arm, {})[repeat] = np.load(folder / f"oof_predictions_repeat_{repeat:03d}.npy")
    input_sha256, is_synthetic = check_one_mirror(summaries, current)
    predictions = {arm: np.vstack([rows[repeat] for repeat in sorted(rows)]) for arm, rows in by_arm.items()}
    repeats = {arm: sorted(rows) for arm, rows in by_arm.items()}
    if len({tuple(numbers) for numbers in repeats.values()}) != 1:
        raise ValueError(f"The arms hold different repeats: {repeats}")
    return predictions, input_sha256, is_synthetic


def check_the_repeats(predictions: dict[str, np.ndarray], is_synthetic: bool) -> int:
    """I am refusing any number of repeats other than 10 on the real mirror and returning the repeat count.

    Raises:
        ValueError: The real mirror's runs hold a number of repeats other than 10.
    """
    repeat_count = next(iter(predictions.values())).shape[0]
    if not is_synthetic and repeat_count != REPEAT_COUNT:
        raise ValueError(f"The runs hold {repeat_count} repeats and the study needs {REPEAT_COUNT}")
    return repeat_count


def pair_the_difference(
    scores: dict,
    mean_r2_draws: dict[str, np.ndarray],
    median_r2_draws: dict[str, np.ndarray],
    first: str,
    second: str,
) -> dict[str, float | list[float]]:
    """I am taking the difference of two families' mean and median R² with intervals from the same resamples.

    The point is the difference of the two points. Its interval comes from the differences on each
    resample, so the point and its interval share one basis.
    """
    mean_draws = mean_r2_draws[first] - mean_r2_draws[second]
    median_draws = median_r2_draws[first] - median_r2_draws[second]
    return {
        "mean": scores[first]["r2"]["mean"] - scores[second]["r2"]["mean"],
        "mean_interval": list(percentile_interval(mean_draws)),
        "median": scores[first]["r2"]["median"] - scores[second]["r2"]["median"],
        "median_interval": list(percentile_interval(median_draws)),
    }


if __name__ == "__main__":
    main([Path(argument) for argument in sys.argv[1:]])
