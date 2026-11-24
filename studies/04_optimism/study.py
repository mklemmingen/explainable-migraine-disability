"""How optimistic is the elastic net's fit on the patients it was fitted on once the optimism is subtracted?

This applies the thesis requirement MODEL-8.

I am refitting the elastic net's whole procedure, its search included, on 500 bootstrap samples of patients.
Each refitted model is scored on its own sample and on the original patients. The optimism, the mean gap
between the two scores, is subtracted from the apparent fit, which is the family's fit on all patients scored
on those same patients. I am correcting R² and the calibration slope this way to set them beside the
cross-validated estimates of the study 03_scores. Steyerberg et al. 2001
https://doi.org/10.1016/s0895-4356(01)00341-9 (p. 778) found that cross-validation on a tenth of the sample
overestimates exactly these two measures. Collins et al. 2024 https://doi.org/10.1136/bmj-2023-074819 (p. 6
and Box 2) ask for at least 500 bootstrap samples with every modelling step repeated in each. Zhang et al.
2026 https://doi.org/10.1016/j.jclinepi.2025.112101 found that every bootstrap optimism correction
overestimated the performance of nonparametric models whatever the sample size, while it was accurate for
parametric ones. The study therefore runs for the elastic net alone. The predictions of every refitted model
for the original patients give the instability measures of Riley and Collins 2023
https://doi.org/10.1002/bimj.202200302.

This study estimates and invents no threshold. Its estimands are the apparent and the optimism-corrected R²
and calibration slope of the elastic net. At small samples every bootstrap estimator can be biased in either
direction (Iba et al. 2021 https://doi.org/10.1186/s12874-020-01201-w), so neither this estimate nor the
cross-validated one is read alone.

The 500 samples are drawn at once from the study seed so they can run in separate shares. The share that
starts at sample 0 also fits the procedure on all patients. Each sample's optimism is saved the moment it
finishes. The step summarise then needs the apparent fit and every sample for each arm. It also reads a share
that was stopped, by a time limit or a kill, counting each sample whose two arrays were saved, and names such
shares in its record.

Usage:
    python study.py fit <arm> <first sample> <sample after the last> [output folder]
    python study.py summarise <run folder of the fit step> [more run folders ...]
"""

import re
import sys
import time
import tomllib
import warnings
from pathlib import Path

import numpy as np

from explainable_migraine_disability.arms import choose_the_fit, read_the_chosen_mirror
from explainable_migraine_disability.frame import build_the_model_frame, read_the_ordered_levels
from explainable_migraine_disability.optimism import (
    RESAMPLE_COUNT,
    draw_the_bootstrap_samples,
    estimate_the_632_plus,
    fit_on_everyone,
    measure_the_instability,
    measure_the_optimism_of_one_sample,
    subtract_the_mean_optimism,
)
from explainable_migraine_disability.record import (
    check_one_mirror,
    finish_the_run,
    read_a_finished_run,
    read_a_summary,
    save_an_array,
    start_the_run,
)
from explainable_migraine_disability.scoring import Scores, score_one_set

STUDY = "04_optimism"
CONFIG_PATH = Path(__file__).with_name("config.toml")
ARMS = ("elastic_net",)


def fit(
    arm: str,
    first_sample: int,
    end_sample: int,
    output_root: Path | None = None,
    sample_count: int = RESAMPLE_COUNT,
) -> dict:
    """I am refitting one arm on a share of the bootstrap samples and saving each sample's optimism.

    Args:
        arm: One of ARMS.
        first_sample: The first sample of the share.
        end_sample: The sample after the last one of the share.
        output_root: A folder that replaces the default output folders and serves tests.
        sample_count: The number of samples drawn. Tests set it lower to stay quick.

    Returns:
        The samples finished and the apparent fit where this share holds it.
    """
    # 1. Reading the configuration and the mirror and drawing every sample from the study seed.
    config = tomllib.loads(CONFIG_PATH.read_text())
    mirror = read_the_chosen_mirror()
    frame = build_the_model_frame(mirror)
    predictors = frame.predictors.to_numpy(float)
    outcome = frame.outcome.to_numpy(float)
    fit_and_predict = choose_the_fit(arm, read_the_ordered_levels(list(frame.predictors.columns)))
    samples = draw_the_bootstrap_samples(len(outcome), config["seed"], sample_count)
    study = f"{STUDY}_{arm}_s{first_sample:03d}-{end_sample:03d}"
    run = start_the_run(study, mirror.is_synthetic, mirror.input_sha256, output_root)
    estimates: dict = {"arm": arm, "patients": len(outcome), "sample_count": sample_count}
    with warnings.catch_warnings():
        # The stand-in, the synthetic copy of the data, warns on every load. The search silences its own
        # notes, and nothing else is hidden.
        warnings.simplefilter("ignore", DeprecationWarning)
        # 2. Fitting on all patients in the share that starts at sample 0.
        if first_sample == 0:
            original = fit_on_everyone(predictors, outcome, fit_and_predict, config["seed"])
            estimates["apparent"] = score_one_set(outcome, original).__dict__
            save_an_array(run, "apparent_predictions", original)
            save_an_array(run, "outcome", outcome)
        # 3. Refitting on each sample of the share and saving its optimism the moment it finishes.
        finished = []
        for number in range(first_sample, end_sample):
            started = time.monotonic()
            one = measure_the_optimism_of_one_sample(
                predictors, outcome, fit_and_predict, samples, number, config["seed"]
            )
            save_an_array(run, f"optimism_sample_{number:03d}", np.array(one.optimism))
            save_an_array(run, f"on_original_sample_{number:03d}", one.on_original)
            finished.append(number)
            print(f"{arm} sample {number} took {time.monotonic() - started:.0f} s", flush=True)
    # 4. Recording which samples this share holds.
    estimates["samples_finished"] = finished
    finish_the_run(run, estimates)
    return estimates


def read_a_stopped_share(folder: Path) -> dict:
    """I am reading what a stopped share saved into the estimates its summary would have held.

    A share stopped by a time limit or a kill writes no estimates. Each sample's two arrays are saved the
    moment the sample finishes, so a sample counts when both exist and load. The apparent fit is scored again
    from its saved predictions in the same way as the fit step scores it.

    Args:
        folder: The run folder of a share whose summary is not complete.

    Returns:
        The summary with the arm, the samples found and the apparent fit where the share holds it.

    Raises:
        ValueError: The run's name does not give the arm and the share.
    """
    summary = read_a_summary(folder)
    named = re.fullmatch(rf"{STUDY}_(\w+?)_s(\d+)-(\d+)", summary["study"])
    if named is None:
        raise ValueError(f"{summary['study']} names no arm and share")
    arm, first, end = named[1], int(named[2]), int(named[3])
    found: dict = {"arm": arm, "samples_finished": []}
    for number in range(first, end):
        paths = [folder / f"{kind}_sample_{number:03d}.npy" for kind in ("optimism", "on_original")]
        if all(p.is_file() for p in paths):
            for p in paths:
                np.load(p)
            found["samples_finished"].append(number)
    if (folder / "apparent_predictions.npy").is_file():
        found["apparent"] = score_one_set(
            np.load(folder / "outcome.npy"), np.load(folder / "apparent_predictions.npy")
        ).__dict__
    summary["estimates"] = found
    return summary


def read_a_share(folder: Path) -> tuple[dict, bool]:
    """I am reading a finished share, or what a stopped share saved, and saying which of the two it is."""
    try:
        return read_a_finished_run(folder), False
    except ValueError:
        return read_a_stopped_share(folder), True


def summarise(run_folders: list[Path], output_root: Path | None = None) -> dict:
    """I am combining the shares of every arm into its apparent and corrected R² and calibration slope.

    Args:
        run_folders: Runs of the fit step, finished or stopped.
        output_root: A folder that replaces the default output folders and serves tests.

    Returns:
        The apparent and the corrected values of every arm.

    Raises:
        ValueError: The runs rest on different mirrors or an arm lacks its apparent fit or a sample.
    """
    # 1. Gathering the apparent fit and every sample's optimism of each arm, from stopped shares too.
    apparent: dict[str, Scores] = {}
    original: dict[str, np.ndarray] = {}
    outcomes: dict[str, np.ndarray] = {}
    optimism: dict[str, dict[int, np.ndarray]] = {}
    on_original: dict[str, dict[int, np.ndarray]] = {}
    sample_counts, summaries, source_runs, stopped_runs = {}, [], [], []
    for folder in run_folders:
        summary, stopped = read_a_share(folder)
        source_runs.append(summary["run_id"])
        stopped_runs += [summary["run_id"]] * stopped
        summaries.append(summary)
        found = summary["estimates"]
        arm = found["arm"]
        sample_counts.setdefault(arm, set()).add(found.get("sample_count"))
        if "apparent" in found:
            apparent[arm] = Scores(**found["apparent"])
            original[arm] = np.load(folder / "apparent_predictions.npy")
            outcomes[arm] = np.load(folder / "outcome.npy")
        for number in found["samples_finished"]:
            optimism.setdefault(arm, {})[number] = np.load(folder / f"optimism_sample_{number:03d}.npy")
            on_original.setdefault(arm, {})[number] = np.load(folder / f"on_original_sample_{number:03d}.npy")
    input_sha256, is_synthetic = check_one_mirror(summaries)
    # 2. Checking that every arm holds its apparent fit and every sample exactly once.
    corrected = {}
    run = start_the_run(f"{STUDY}_summary", is_synthetic, input_sha256, output_root)
    for arm, by_number in optimism.items():
        (sample_count,) = (sample_counts[arm] - {None}) or {RESAMPLE_COUNT}
        if not is_synthetic and sample_count != RESAMPLE_COUNT:
            raise ValueError(f"{arm} drew {sample_count} samples and the study needs {RESAMPLE_COUNT}")
        if arm not in apparent or sorted(by_number) != list(range(sample_count)):
            raise ValueError(f"The arm {arm} lacks its apparent fit or some of its {sample_count} samples")
        rows = np.vstack([by_number[number] for number in range(sample_count)])
        correction = subtract_the_mean_optimism(apparent[arm], rows)
        save_an_array(run, f"optimism_{arm}", rows)
        bootstrap_predictions = np.vstack([on_original[arm][number] for number in range(sample_count)])
        per_patient, instability = measure_the_instability(original[arm], bootstrap_predictions)
        samples = draw_the_bootstrap_samples(
            len(outcomes[arm]), tomllib.loads(CONFIG_PATH.read_text())["seed"], sample_count
        )
        r2_632_plus = estimate_the_632_plus(outcomes[arm], original[arm], bootstrap_predictions, samples)
        save_an_array(run, f"bootstrap_predictions_{arm}", bootstrap_predictions.astype(np.float32))
        save_an_array(run, f"mean_absolute_prediction_error_by_patient_{arm}", per_patient)
        corrected[arm] = {
            "samples": sample_count,
            "apparent_r2": correction.apparent_r2,
            "corrected_r2": correction.corrected_r2,
            "apparent_slope": correction.apparent_slope,
            "corrected_slope": correction.corrected_slope,
            "mean_absolute_prediction_error_points": instability,
            "r2_632_plus": r2_632_plus,
        }
    # 3. Recording the corrected values.
    estimates = {
        "corrected": corrected,
        "source_runs": source_runs,
        "stopped_runs": stopped_runs,
    }
    finish_the_run(run, estimates)
    print(corrected)
    return estimates


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if arguments[0] == "summarise":
        summarise([Path(argument) for argument in arguments[1:]])
    else:
        fit(
            arguments[1],
            int(arguments[2]),
            int(arguments[3]),
            Path(arguments[4]) if len(arguments) > 4 else None,
        )
