"""Train, select and evaluate the model: `uv run python -m lifeexp.train`."""

import argparse
import hashlib
import json
import logging
import os
import platform
import random
import sys
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from lifeexp import data, evaluate, export
from lifeexp.config import CANDIDATES, GROUP, TARGET, Config

log = logging.getLogger("lifeexp")


def make_hgb(params: dict, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **params)


def make_ridge(alpha: float) -> Pipeline:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def fingerprint(X: np.ndarray, y: np.ndarray, params: dict, seed: int, features: tuple) -> str:
    """Identify the config and data a checkpoint belongs to."""
    meta = [params, seed, list(features), list(X.shape), sklearn.__version__]
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    digest.update(np.ascontiguousarray(X).tobytes())
    digest.update(np.ascontiguousarray(y).tobytes())
    return digest.hexdigest()


def save_atomic(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


def fit_with_checkpoints(
    X: np.ndarray,
    y: np.ndarray,
    params: dict,
    seed: int,
    features: tuple,
    path: Path,
    every: int,
    resume: bool = False,
) -> HistGradientBoostingRegressor:
    """Fit in chunks of `every` iterations, saving a checkpoint after each chunk."""
    if every < 1:
        raise ValueError("checkpoint interval must be >= 1")
    key = fingerprint(X, y, params, seed, features)
    total = params["max_iter"]
    model = make_hgb(params, seed).set_params(warm_start=True)
    done = 0
    if resume and path.exists():
        # joblib is pickle: only load checkpoints this project wrote itself.
        state = joblib.load(path)
        if state["fingerprint"] != key:
            raise ValueError(f"checkpoint {path} belongs to a different config or dataset")
        model, done = state["model"], state["model"].n_iter_
        log.info("resumed from %s at iteration %d/%d", path, done, total)
    elif resume:
        log.warning("no checkpoint at %s, starting from scratch", path)
    while done < total:
        done = min(done + every, total)
        model.set_params(max_iter=done).fit(X, y)
        save_atomic({"fingerprint": key, "model": model}, path)
        log.info("checkpoint %d/%d", done, total)
    return model


def feature_metadata(train: pd.DataFrame, sources: tuple[str, ...]) -> list[dict]:
    by_source = {f.source: f for f in CANDIDATES}
    out = []
    for source in sources:
        col = train[source]
        out.append(
            {
                **asdict(by_source[source]),
                "min": float(col.min()),
                "max": float(col.max()),
                "median": float(col.median()),
                "quantiles": [float(q) for q in col.quantile(np.linspace(0, 1, 21))],
                "integer": bool((col.dropna() % 1 == 0).all()),
            }
        )
    return out


def versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def run(df: pd.DataFrame, config: Config, data_hash: str = "", resume: bool = False) -> dict:
    """Run selection on training countries, then score the holdout once."""
    started = time.perf_counter()
    random.seed(config.seed)
    np.random.seed(config.seed)
    log.info("config=%s", config)
    log.info("versions=%s data_sha256=%s", versions(), data_hash)

    quality = data.quality_report(df)
    for name, counts in quality.items():
        log.warning("data quality: %s: %s", name, counts)

    train, holdout = data.group_split(df, config.holdout_fraction, config.seed)
    y, groups = train[TARGET].to_numpy(np.float64), train[GROUP].to_numpy()
    n_train, n_hold = train[GROUP].nunique(), holdout[GROUP].nunique()
    log.info("train: %d rows, %d countries", len(train), n_train)
    log.info("holdout: %d rows, %d countries", len(holdout), n_hold)

    def cv(factory, sources):
        return evaluate.cv_score(factory, data.matrix(train, sources), y, groups, config.n_folds)

    def cv_default(sources):
        return cv(lambda: make_hgb(config.default_params, config.seed), sources)

    # Feature selection and ablation, training countries only, default hyperparameters.
    ablation = {}
    for name, sources in config.feature_sets.items():
        ablation[name] = {"n_features": len(sources), **cv_default(sources)}
        if "Adult Mortality" in sources:
            reduced = tuple(s for s in sources if s != "Adult Mortality")
            ablation[f"{name} - Adult Mortality"] = {
                "n_features": len(reduced),
                **cv_default(reduced),
            }
    for name, result in ablation.items():
        log.info("ablation %s: %s", name, result)

    # Tune every feature set, then keep the smallest one within `parsimony_tolerance`
    # of the best MAE: differences below that are noise at this number of countries.
    tuned = {}
    for name, sources in config.feature_sets.items():
        trials = [
            (cv(lambda p=p: make_hgb(p, config.seed), sources), p)
            for p in ParameterGrid(config.param_grid)
        ]
        tuned[name] = min(trials, key=lambda t: t[0]["mae"])
        log.info("tuned %s (%d settings): %s %s", name, len(trials), *tuned[name])
    limit = min(t[0]["mae"] for t in tuned.values()) * (1 + config.parsimony_tolerance)
    chosen = min(
        (n for n in tuned if tuned[n][0]["mae"] <= limit),
        key=lambda n: len(config.feature_sets[n]),
    )
    sources, (hgb_cv, params) = config.feature_sets[chosen], tuned[chosen]
    log.info("chosen feature set: %s params=%s", chosen, params)

    ridge_cv, alpha = min(
        ((cv(lambda a=a: make_ridge(a), sources), a) for a in config.ridge_alphas),
        key=lambda t: t[0]["mae"],
    )
    log.info("best ridge alpha=%s %s", alpha, ridge_cv)
    cv_metrics = {"mean": cv(DummyRegressor, sources), "ridge": ridge_cv, "hgb": hgb_cv}

    X = data.matrix(train, sources)
    model = fit_with_checkpoints(
        X,
        y,
        params,
        config.seed,
        sources,
        config.models_dir / "checkpoints" / "hgb.joblib",
        config.checkpoint_every,
        resume,
    )

    # The holdout is touched here and nowhere else.
    X_hold, y_hold = data.matrix(holdout, sources), holdout[TARGET].to_numpy(np.float64)
    finals = {
        "mean": DummyRegressor().fit(X, y),
        "ridge": make_ridge(alpha).fit(X, y),
        "hgb": model,
    }
    holdout_metrics = {k: evaluate.score(m, X_hold, y_hold) for k, m in finals.items()}
    metrics = {"cv": cv_metrics, "holdout": holdout_metrics}
    log.info("metrics=%s", metrics)

    features = feature_metadata(train, sources)
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    metadata = {
        "features": features,
        "metrics": metrics,
        "n_train_countries": int(n_train),
        "n_holdout_countries": int(n_hold),
        "trained_at": trained_at,
        "versions": versions(),
    }
    save_atomic(model, config.models_dir / "model.joblib")
    (config.models_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    size = export.write_web_model(config.web_model_path, model, features, metrics)
    log.info("wrote %s (%.0f KiB)", config.web_model_path, size / 1024)

    record = {
        "trained_at": trained_at,
        "config": asdict(config),
        "seed": config.seed,
        "versions": versions(),
        "data_sha256": data_hash,
        "feature_set": chosen,
        "params": params,
        "ridge_alpha": alpha,
        "ablation": ablation,
        "tuned": {name: {"params": p, **m} for name, (m, p) in tuned.items()},
        "data_quality": quality,
        "metrics": metrics,
        "web_model_bytes": size,
        "seconds": round(time.perf_counter() - started, 1),
    }
    config.runs_path.parent.mkdir(parents=True, exist_ok=True)
    with config.runs_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str, allow_nan=False) + "\n")
    log.info("done in %.1f s", record["seconds"])
    return record


def setup_logging(logs_dir: Path) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(logs_dir / f"train-{stamp}.log", encoding="utf-8"),
        ],
        force=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="continue the final fit")
    parser.add_argument("--checkpoint-every", type=int, default=Config.checkpoint_every)
    args = parser.parse_args(argv)
    config = replace(Config(), checkpoint_every=args.checkpoint_every)
    setup_logging(config.logs_dir)
    path = data.download_csv()
    run(data.load(path), config, data.file_hash(path), args.resume)


if __name__ == "__main__":
    main()
