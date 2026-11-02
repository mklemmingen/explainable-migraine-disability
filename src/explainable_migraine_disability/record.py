"""Can every published number be traced to the run and the input that made it?

I am giving every run its own identifier and folder. Its summary starts with `complete` set to false and turns
true only when the study finishes. A run on the synthetic stand-in writes into `results-synthetic/` alone. A
run on the real mirror keeps its arrays in `runs/` and copies only its summary into `results/`. The summary
holds estimates and counts. It never holds a respondent row or a run time.
"""

import json
import platform
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

from explainable_migraine_disability.mirror import REPOSITORY_ROOT

SYNTHETIC_FOLDER = REPOSITORY_ROOT / "results-synthetic"
RUN_FOLDER = REPOSITORY_ROOT / "runs"
RESULTS_FOLDER = REPOSITORY_ROOT / "results"
RECORDED_PACKAGES = ("numpy", "pandas", "scikit-learn", "catboost", "tabpfn", "tabm", "torch")


@dataclass(frozen=True)
class RunRecord:
    """Holds where one run writes and what it rests on."""

    study: str
    run_id: str
    folder: Path
    is_synthetic: bool
    input_sha256: str


def start_the_run(
    study: str, is_synthetic: bool, input_sha256: str, output_root: Path | None = None
) -> RunRecord:
    """I am opening a folder for one run and writing its incomplete summary.

    Args:
        study: The study folder name such as 01_data.
        is_synthetic: True when the run rests on the synthetic stand-in.
        input_sha256: The checksum of the mirror behind the run.
        output_root: A folder that replaces the default output folders, used by the tests.

    Returns:
        The record of the run.
    """
    # The identifier names the study, the UTC start and a random part, so no two runs share a folder.
    started = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{study}-{started}-{uuid.uuid4().hex[:8]}"
    root = output_root or (SYNTHETIC_FOLDER if is_synthetic else RUN_FOLDER)
    folder = root / study / run_id
    folder.mkdir(parents=True)
    record = RunRecord(
        study=study, run_id=run_id, folder=folder, is_synthetic=is_synthetic, input_sha256=input_sha256
    )
    write_the_summary(record, estimates={}, complete=False)
    return record


def save_an_array(record: RunRecord, name: str, values: np.ndarray) -> Path:
    """I am saving one array such as resampled statistics or per-patient predictions beside the summary.

    Args:
        record: The run.
        name: The array name without a suffix.
        values: The array.

    Returns:
        The path of the saved file.
    """
    path = record.folder / f"{name}.npy"
    np.save(path, values)
    return path


def finish_the_run(record: RunRecord, estimates: dict) -> Path:
    """I am writing the complete summary and copying it into results/ for a run on the real mirror.

    Args:
        record: The run.
        estimates: Named estimates and counts as plain numbers, strings and lists.

    Returns:
        The path of the complete summary.
    """
    path = write_the_summary(record, estimates=estimates, complete=True)
    if record.is_synthetic or record.folder.parents[1] != RUN_FOLDER:
        return path
    published = RESULTS_FOLDER / record.study / "summary.json"
    published.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, published)
    return published


def read_a_summary(folder: Path) -> dict:
    """I am reading the summary of a run, finished or stopped.

    Raises:
        ValueError: The folder holds no summary.
    """
    path = folder / "summary.json"
    if not path.is_file():
        raise ValueError(f"{folder} holds no summary.json")
    return json.loads(path.read_text())


def read_a_finished_run(folder: Path) -> dict:
    """I am reading the summary of a run that a later study builds on. I refuse a run that did not finish.

    Args:
        folder: The run folder holding summary.json.

    Returns:
        The summary.

    Raises:
        ValueError: The summary is missing or the run did not finish.
    """
    summary = read_a_summary(folder)
    if summary.get("complete") is not True:
        raise ValueError(f"{summary.get('run_id', folder)} is not complete and cannot be built on")
    return summary


def write_the_summary(record: RunRecord, estimates: dict, complete: bool) -> Path:
    """I am writing the summary of a run with its identity, its input and its environment.

    Args:
        record: The run.
        estimates: Named estimates and counts.
        complete: True only when the study has finished.

    Returns:
        The path of the summary.
    """
    summary = {
        "run_id": record.run_id,
        "study": record.study,
        "complete": complete,
        "synthetic": record.is_synthetic,
        "input_sha256": record.input_sha256,
        "commit": read_the_commit(),
        "python": platform.python_version(),
        "packages": {name: read_a_package_version(name) for name in RECORDED_PACKAGES},
        "estimates": estimates,
    }
    path = record.folder / "summary.json"
    path.write_text(json.dumps(summary, indent=2, default=convert_to_plain) + "\n")
    return path


def read_the_commit() -> str | None:
    """I am reading the commit and marking local changes, so a dirty checkout never passes for a clean one."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{commit}+local-changes" if status.strip() else commit


def read_a_package_version(name: str) -> str | None:
    """I am reading an installed package version and recording a missing package as None."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def convert_to_plain(value: object) -> object:
    """I am turning numpy values into plain JSON values so writing a summary never fails on a type."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def check_one_mirror(summaries: list[dict], current: str | None = None) -> tuple[str, bool]:
    """I am refusing runs that rest on more than one mirror or, given the current one, on another mirror.

    Returns:
        The input hash the runs share and whether it is the synthetic stand-in.

    Raises:
        ValueError: The runs rest on more than one mirror or on another one than the current.
    """
    inputs = {(summary["input_sha256"], summary["synthetic"]) for summary in summaries}
    if len(inputs) != 1:
        raise ValueError(f"The runs rest on {len(inputs)} different mirrors")
    input_sha256, is_synthetic = inputs.pop()
    if current is not None and input_sha256 != current:
        raise ValueError("The runs rest on another mirror than the one read now")
    return input_sha256, is_synthetic
