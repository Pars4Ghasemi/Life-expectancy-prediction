"""Paths, seed, features and hyperparameters."""

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = "kumarajarshi/life-expectancy-who"
CSV_NAME = "Life Expectancy Data.csv"
TARGET = "Life expectancy"
GROUP = "Country"


@dataclass(frozen=True)
class Feature:
    key: str
    source: str
    label: str
    unit: str
    group: str  # health | economy | social


# Every numeric candidate. "Income composition of resources" is deliberately absent:
# it is an HDI component index and HDI is itself built from life expectancy.
CANDIDATES: tuple[Feature, ...] = (
    Feature("adult_mortality", "Adult Mortality", "Adult mortality", "per 1000 adults", "health"),
    Feature("schooling", "Schooling", "Schooling", "years", "social"),
    Feature("bmi", "BMI", "BMI (as recorded)", "kg/m2", "health"),
    Feature("hiv_aids", "HIV/AIDS", "HIV/AIDS deaths, age 0-4", "per 1000 births", "health"),
    Feature("gdp", "GDP", "GDP per capita", "USD", "economy"),
    Feature(
        "thinness_1_19_years", "thinness  1-19 years", "Thinness, age 10-19", "%", "health"
    ),
    Feature("alcohol", "Alcohol", "Alcohol consumption", "litres per capita", "social"),
    Feature("diphtheria", "Diphtheria", "Diphtheria immunisation", "%", "health"),
    Feature("polio", "Polio", "Polio immunisation", "%", "health"),
    Feature(
        "percentage_expenditure",
        "percentage expenditure",
        "Health expenditure (as recorded)",
        "raw",
        "economy",
    ),
    Feature("year", "Year", "Year", "year", "social"),
    Feature("infant_deaths", "infant deaths", "Infant deaths (as recorded)", "count", "health"),
    Feature("hepatitis_b", "Hepatitis B", "Hepatitis B immunisation", "%", "health"),
    Feature("measles", "Measles", "Measles cases (as recorded)", "count", "health"),
    Feature(
        "under_five_deaths", "under-five deaths", "Under-five deaths (as recorded)", "count",
        "health",
    ),
    Feature(
        "total_expenditure", "Total expenditure", "Government health spending",
        "% of total spending", "economy",
    ),
    Feature("population", "Population", "Population (as recorded)", "people", "social"),
    Feature("thinness_5_9_years", "thinness 5-9 years", "Thinness, age 5-9", "%", "health"),
)  # fmt: skip

_ALL = tuple(f.source for f in CANDIDATES)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "original10": _ALL[:10],
    "pruned15": tuple(
        s for s in _ALL if s not in ("Population", "under-five deaths", "thinness 5-9 years")
    ),
    "all18": _ALL,
}


@dataclass(frozen=True)
class Config:
    seed: int = 42
    holdout_fraction: float = 0.2
    n_folds: int = 5
    parsimony_tolerance: float = 0.01
    checkpoint_every: int = 50
    default_params: dict = field(
        default_factory=lambda: {
            "learning_rate": 0.05,
            "max_iter": 300,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
        }
    )
    param_grid: dict = field(
        default_factory=lambda: {
            "learning_rate": [0.03, 0.1],
            "max_iter": [200, 500],
            "max_leaf_nodes": [15, 31],
            "min_samples_leaf": [10, 30],
            "l2_regularization": [0.0, 1.0],
        }
    )
    ridge_alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
    feature_sets: dict = field(default_factory=lambda: dict(FEATURE_SETS))
    models_dir: Path = ROOT / "models"
    logs_dir: Path = ROOT / "logs"
    runs_path: Path = ROOT / "runs" / "runs.jsonl"
    web_model_path: Path = ROOT / "docs" / "model.json"
