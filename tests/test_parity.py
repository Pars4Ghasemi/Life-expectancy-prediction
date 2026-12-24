"""docs/predict.js must agree with the Python model. Needs `node`."""

import json
import shutil
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

# argv: predict.mjs, model.json; rows arrive on stdin with null for missing.
RUNNER = """
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const [script, modelPath] = process.argv.slice(2);
const { predict } = await import(pathToFileURL(script).href);
const model = JSON.parse(readFileSync(modelPath, "utf8"));
const rows = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify(rows.map((row) => predict(model, row))));
"""


def run_js(tmp_path: Path, model_path: Path, rows: list[list[float | None]]) -> list[float]:
    script = tmp_path / "predict.mjs"  # .mjs so that any node version treats it as ESM
    shutil.copy(ROOT / "docs" / "predict.js", script)
    (tmp_path / "run.mjs").write_text(RUNNER)
    out = subprocess.run(
        [NODE, str(tmp_path / "run.mjs"), str(script), str(model_path)],
        input=json.dumps(rows),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return json.loads(out.stdout)


def test_hand_written_model(tmp_path: Path) -> None:
    def leaf(value: float) -> list[float]:
        return [0, 0, 0, 0, 0, value, 1]

    model = {
        "features": [{"key": "a"}, {"key": "b"}],
        "baseline": 10.0,
        "trees": [
            [[0, 5.0, 1, 2, 0, 0, 0], leaf(1.0), leaf(2.0)],  # missing goes right
            [[1, 3.0, 1, 2, 1, 0, 0], leaf(100.0), leaf(200.0)],  # missing goes left
            [[0, None, 1, 2, 0, 0, 0], leaf(1000.0), leaf(2000.0)],  # +inf threshold
        ],
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    rows = [[5.0, 3.0], [6.0, 4.0], [None, None]]
    assert run_js(tmp_path, path, rows) == [1111.0, 1212.0, 2112.0]


def test_exported_model_matches_sklearn(tmp_path: Path) -> None:
    exported, trained = ROOT / "docs" / "model.json", ROOT / "models" / "model.joblib"
    if not (exported.is_file() and trained.is_file()):
        pytest.skip("model artifacts not built")
    features = json.loads(exported.read_text(encoding="utf-8"))["features"]
    low = np.array([f["min"] for f in features], dtype=float)
    high = np.array([f["max"] for f in features], dtype=float)
    rng = np.random.default_rng(0)
    x = rng.uniform(low, high, size=(500, len(features)))
    x[rng.random(x.shape) < 0.2] = np.nan
    x[0] = np.nan
    x[1], x[2] = low, high
    rows = [[None if np.isnan(v) else float(v) for v in row] for row in x]
    expected = joblib.load(trained).predict(x)
    np.testing.assert_allclose(run_js(tmp_path, exported, rows), expected, rtol=0, atol=1e-6)
