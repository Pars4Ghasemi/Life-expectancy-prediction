import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lifeexp import data, train
from lifeexp.config import FEATURE_SETS, Config
from tests.test_data import frame

PARAMS = {"learning_rate": 0.1, "max_iter": 30, "max_leaf_nodes": 7, "min_samples_leaf": 5}
FEATURES = ("a", "b", "c")


def xy() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] * 2 + X[:, 1] + rng.normal(0, 0.1, 200)
    X[::9, 1] = np.nan
    return X, y


def fit(X, y, path: Path, resume: bool = False, params: dict = PARAMS):
    return train.fit_with_checkpoints(X, y, params, 42, FEATURES, path, 10, resume)


def test_resume_matches_uninterrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = xy()
    full = train.make_hgb(PARAMS, 42).fit(X, y)
    path = tmp_path / "ck.joblib"
    real_save = train.save_atomic

    def save_then_die(obj, target):
        real_save(obj, target)
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "save_atomic", save_then_die)
    with pytest.raises(KeyboardInterrupt):
        fit(X, y, path)
    monkeypatch.setattr(train, "save_atomic", real_save)

    resumed = fit(X, y, path, resume=True)
    assert resumed.n_iter_ == 30
    np.testing.assert_allclose(resumed.predict(X), full.predict(X), rtol=0, atol=1e-12)


def test_checkpoint_from_other_data_or_config_is_rejected(tmp_path: Path) -> None:
    X, y = xy()
    path = tmp_path / "ck.joblib"
    fit(X, y, path)
    with pytest.raises(ValueError, match="different"):
        fit(X, y + 1, path, resume=True)
    with pytest.raises(ValueError, match="different"):
        fit(X, y, path, resume=True, params={**PARAMS, "learning_rate": 0.2})


def test_run_writes_artifacts(tmp_path: Path) -> None:
    config = replace(
        Config(),
        n_folds=3,
        default_params=PARAMS,
        param_grid={k: [v] for k, v in PARAMS.items()},
        ridge_alphas=(1.0,),
        feature_sets={"original10": FEATURE_SETS["original10"]},
        models_dir=tmp_path / "models",
        runs_path=tmp_path / "runs.jsonl",
        web_model_path=tmp_path / "model.json",
    )
    record = train.run(data.clean(frame()), config)
    meta = json.loads((config.models_dir / "metadata.json").read_text())
    web = json.loads(config.web_model_path.read_text())
    assert [f["source"] for f in meta["features"]] == list(FEATURE_SETS["original10"])
    assert web["features"] == meta["features"]
    assert (meta["n_train_countries"], meta["n_holdout_countries"]) == (16, 4)
    assert set(meta["metrics"]["holdout"]) == {"mean", "ridge", "hgb"}
    assert "original10 - Adult Mortality" in record["ablation"]
    assert len(config.runs_path.read_text().splitlines()) == 1
