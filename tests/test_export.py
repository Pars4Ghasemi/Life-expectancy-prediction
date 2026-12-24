import json
from pathlib import Path

import numpy as np

from lifeexp import export, train


def test_json_evaluator_matches_model(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 4))
    X[rng.random(X.shape) < 0.15] = np.nan
    # Column 3 is informative only through missingness, which yields +inf thresholds.
    X[:, 3] = np.where(rng.random(300) < 0.5, np.nan, 1.0)
    y = np.nan_to_num(X[:, 0]) + 5 * np.isnan(X[:, 3]) + rng.normal(0, 0.1, 300)
    model = train.make_hgb({"max_iter": 40, "min_samples_leaf": 5}, 0).fit(X, y)

    path = tmp_path / "model.json"
    assert export.write_web_model(path, model, [], {}) == path.stat().st_size

    def reject(token: str) -> None:
        raise AssertionError(f"non-strict JSON token {token}")

    exported = json.loads(path.read_text(), parse_constant=reject)
    probe = np.vstack([X, rng.normal(size=(50, 4)) * 10, np.full((1, 4), np.nan)])
    ours = [export.predict_json(exported, row) for row in probe.tolist()]
    np.testing.assert_allclose(ours, model.predict(probe), rtol=0, atol=1e-9)
