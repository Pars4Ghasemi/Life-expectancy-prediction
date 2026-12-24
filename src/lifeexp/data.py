"""Loading, cleaning and country-level splitting."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from lifeexp.config import CSV_NAME, DATASET, GROUP, TARGET


def download_csv() -> Path:
    """Return the path of the cached raw CSV (downloads on first use)."""
    import kagglehub

    return Path(kagglehub.dataset_download(DATASET)) / CSV_NAME


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column names and drop rows without a target. No value is altered."""
    out = df.rename(columns=str.strip)
    return out.dropna(subset=[TARGET]).reset_index(drop=True)


def load(path: Path) -> pd.DataFrame:
    return clean(pd.read_csv(path))


def group_split(df: pd.DataFrame, fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into (train, holdout) so that no country appears in both."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    train_idx, hold_idx = next(splitter.split(df, groups=df[GROUP]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[hold_idx].reset_index(drop=True)


def matrix(df: pd.DataFrame, sources: tuple[str, ...]) -> np.ndarray:
    return df[list(sources)].to_numpy(dtype=np.float64)


def quality_report(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Count implausible values. Reporting only: nothing is modified."""
    checks = {
        "BMI < 12 or > 45 (implausible national mean)": ("BMI", lambda s: (s < 12) | (s > 45)),
        "GDP < 100 USD": ("GDP", lambda s: s < 100),
        "percentage expenditure > 100": ("percentage expenditure", lambda s: s > 100),
        "infant deaths >= 1000": ("infant deaths", lambda s: s >= 1000),
        "infant deaths == 0": ("infant deaths", lambda s: s == 0),
        "under-five deaths >= 1000": ("under-five deaths", lambda s: s >= 1000),
        "Adult Mortality < 20": ("Adult Mortality", lambda s: s < 20),
        "Population < 10000": ("Population", lambda s: s < 10_000),
        "Schooling == 0": ("Schooling", lambda s: s == 0),
    }
    report = {}
    for name, (column, rule) in checks.items():
        if column in df:
            mask = rule(df[column])
            report[name] = {"rows": int(mask.sum()), "countries": int(df[GROUP][mask].nunique())}
    return report
