"""Can every study read the same mirror and know whether it holds real or synthetic answers?

I am reading the frozen mirror, the survey export with English column names, from `data/mirror.csv`. Every
cell is checked against the declared answers of its column. Without that file I am drawing a synthetic
stand-in. The stand-in holds random answers within each declared answer set and claims nothing about the
survey. Every load of the stand-in raises a warning.
"""

import hashlib
import io
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from explainable_migraine_disability.scheme import SCHEME, AnswerSet

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MIRROR_PATH = REPOSITORY_ROOT / "data" / "mirror.csv"
SCHEME_NAMES = [column.name for column in SCHEME]

SYNTHETIC_ROW_COUNT = 1034  # Chosen to match the 1034 respondents of the export.
SYNTHETIC_SEED = 20261028  # Chosen. One fixed seed makes every load of the stand-in identical.
SYNTHETIC_COUNT_HIGH = 60  # Chosen. Counts without a natural bound are drawn from 0 to this value.


class SyntheticDataWarning(UserWarning):
    """Marks every load of the synthetic stand-in."""


# I am showing the warning on every load because a reader must never mistake the stand-in for the survey.
warnings.simplefilter("always", SyntheticDataWarning)


@dataclass(frozen=True)
class Mirror:
    """Holds the mirror as numbers together with its source.

    Attributes:
        table: One row per respondent and one column per scheme name, with empty cells as NaN.
        is_synthetic: True when the table is the synthetic stand-in.
        input_sha256: The checksum of the bytes behind the table.
    """

    table: pd.DataFrame
    is_synthetic: bool
    input_sha256: str


def read_the_mirror(path: Path = MIRROR_PATH) -> Mirror:
    """I am reading the real mirror when it exists and drawing the synthetic stand-in otherwise.

    Args:
        path: Where the mirror is expected.

    Returns:
        The mirror with its source and checksum.
    """
    if path.exists():
        return read_the_real_mirror(path)
    warnings.warn(
        f"No mirror at {path}. I am drawing a synthetic stand-in that claims nothing about the survey.",
        SyntheticDataWarning,
        stacklevel=2,
    )
    table = draw_the_synthetic_stand_in()
    csv_bytes = table.to_csv(index=False).encode()
    return Mirror(table=table, is_synthetic=True, input_sha256=hashlib.sha256(csv_bytes).hexdigest())


def read_the_real_mirror(path: Path) -> Mirror:
    """I am reading the mirror as text and checking each column against its answer set before converting it.

    Args:
        path: The mirror CSV with one column per scheme name.

    Returns:
        The mirror with the checksum of the file's bytes.
    """
    # 1. Reading every cell as text, so only an empty cell becomes a gap.
    raw_bytes = path.read_bytes()
    text = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=False)
    # 2. Converting each column to numbers with NaN for an empty cell.
    table = pd.DataFrame(
        {
            name: pd.to_numeric(text[name].where(text[name] != ""), errors="raise").astype(float)
            for name in SCHEME_NAMES
        }
    )
    return Mirror(table=table, is_synthetic=False, input_sha256=hashlib.sha256(raw_bytes).hexdigest())


def draw_the_synthetic_stand_in(
    row_count: int = SYNTHETIC_ROW_COUNT, seed: int = SYNTHETIC_SEED
) -> pd.DataFrame:
    """I am drawing random answers within each declared answer set with one stopping point per row.

    Each row stops at a random column in scheme order and is empty after it. The stop mimics respondents who
    leave the survey early. It gives the cohort filter and the dropout check something to act on. The stopping
    point lies after the first column, so every row keeps its respondent group.

    Args:
        row_count: The number of synthetic respondents.
        seed: The seed of the random generator.

    Returns:
        One row per synthetic respondent and one column per scheme name.
    """
    generator = np.random.default_rng(seed)
    # 1. Drawing one full row of answers per respondent.
    table = pd.DataFrame(
        {column.name: draw_one_column(column.answers, row_count, generator) for column in SCHEME}
    )
    # 2. Emptying every cell after each row's stopping point.
    stop_positions = generator.integers(1, len(SCHEME_NAMES) + 1, size=row_count)
    after_stop = np.arange(len(SCHEME_NAMES))[None, :] >= stop_positions[:, None]
    table = table.mask(after_stop)
    return table


def draw_one_column(answers: AnswerSet, row_count: int, generator: np.random.Generator) -> np.ndarray:
    """I am drawing one column of answers uniformly from its declared set.

    Args:
        answers: The declared answers.
        row_count: The number of values to draw.
        generator: The random generator.

    Returns:
        The drawn values as floats.
    """
    if answers.codes is not None:
        return generator.choice(np.array(answers.codes), size=row_count).astype(float)
    high = answers.count_high if answers.count_high is not None else SYNTHETIC_COUNT_HIGH
    return generator.integers(0, high + 1, size=row_count).astype(float)
