import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingRegressor

from app.main import create_app

KEYS = ["schooling", "gdp", "adult_mortality"]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("models")
    rng = np.random.default_rng(0)
    x = rng.random((200, len(KEYS)))
    y = 60 + 20 * x[:, 0] - 10 * x[:, 2]
    x[::7, 1] = np.nan
    joblib.dump(HistGradientBoostingRegressor(max_iter=20).fit(x, y), path / "model.joblib")
    meta = {"features": [{"key": k} for k in KEYS], "metrics": {}}
    (path / "metadata.json").write_text(json.dumps(meta))
    return path


@pytest.fixture(scope="module")
def client(model_dir: Path) -> TestClient:
    return TestClient(create_app(model_dir))


def test_health_and_meta(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "model_available": True}
    assert [f["key"] for f in client.get("/api/meta").json()["features"]] == KEYS


def test_predict_uses_metadata_order_and_treats_null_as_missing(
    client: TestClient, model_dir: Path
) -> None:
    body = {"features": {"adult_mortality": 0.2, "schooling": 0.9, "gdp": None}}
    response = client.post("/api/predict", json=body)
    assert response.status_code == 200
    model = joblib.load(model_dir / "model.joblib")
    expected = model.predict(np.array([[0.9, np.nan, 0.2]]))[0]
    assert response.json()["prediction"] == pytest.approx(expected)
    del body["features"]["gdp"]  # omitted is the same as null
    assert client.post("/api/predict", json=body).json() == response.json()


@pytest.mark.parametrize(
    "body",
    [
        '{"features": {"nope": 1}}',
        '{"features": {}, "extra": 1}',
        '{"features": {"gdp": NaN}}',
        '{"features": {"gdp": Infinity}}',
        '{"features": {"gdp": 1e400}}',
        '{"features": {"gdp": "1"}}',
        '{"features": {"gdp": true}}',
        "{}",
        "not json",
        '{"features": {"\\ud800": 1}}',  # lone surrogate cannot be echoed back
    ],
)
def test_predict_rejects_bad_input(client: TestClient, body: str) -> None:
    response = client.post(
        "/api/predict", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


def test_missing_artifacts_give_503(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    assert client.get("/health").json()["model_available"] is False
    for response in (client.get("/api/meta"), client.post("/api/predict", json={"features": {}})):
        assert response.status_code == 503
        assert "artifacts" in response.json()["detail"]


def test_frontend_is_served_with_relative_paths(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "Country Clinic" in page.text
    for name in ("app.js", "predict.js", "style.css"):
        assert client.get(f"/{name}").status_code == 200
    # GitHub Pages serves under /repo-name/, so no root-absolute or external URLs.
    for quoted in ('="/', '="http', 'fetch("/', 'getJson("/', 'from "/'):
        assert quoted not in page.text + client.get("/app.js").text
