import numpy as np
import pandas as pd

from lifeexp import data
from lifeexp.config import CANDIDATES, FEATURE_SETS, TARGET


def frame(n_countries: int = 20, n_years: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = n_countries * n_years
    df = pd.DataFrame({f.source: rng.uniform(1, 100, n) for f in CANDIDATES})
    df["Country"] = np.repeat([f"c{i}" for i in range(n_countries)], n_years)
    df[TARGET] = 80 - 0.2 * df["Adult Mortality"] + rng.normal(0, 1, n)
    df.loc[::7, "GDP"] = np.nan
    return df


def test_clean_strips_names_and_drops_missing_target() -> None:
    raw = frame().rename(columns={TARGET: f"{TARGET} ", "BMI": " BMI "})
    raw.loc[0, f"{TARGET} "] = np.nan
    out = data.clean(raw)
    assert {TARGET, "BMI"} <= set(out.columns)
    assert len(out) == len(raw) - 1


def test_no_country_in_both_splits() -> None:
    train, holdout = data.group_split(frame(), 0.2, 42)
    assert not set(train["Country"]) & set(holdout["Country"])
    assert holdout["Country"].nunique() == 4
    assert len(train) + len(holdout) == 100


def test_feature_shapes_keep_nan_and_exclude_leaky_column() -> None:
    df = frame()
    for sources in FEATURE_SETS.values():
        assert data.matrix(df, sources).shape == (100, len(sources))
        assert "Income composition of resources" not in sources
        assert "Country" not in sources
    assert len(FEATURE_SETS["original10"]) == 10
    assert np.isnan(data.matrix(df, ("GDP",))).any()
