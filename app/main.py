"""FastAPI server for Dr. Bones' Country Clinic: static frontend plus a small prediction API."""

import json
import os
from pathlib import Path
from typing import Annotated, Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]

# strict: no "5" or true; allow_inf_nan=False: no NaN/Infinity. None means missing.
Value = Annotated[float, Field(strict=True, allow_inf_nan=False)] | None


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Value]


def create_app(model_dir: Path | None = None, docs_dir: Path | None = None) -> FastAPI:
    """Build the app. `model_dir` falls back to $LIFEEXP_MODEL_DIR, then ./models."""
    model_dir = Path(model_dir or os.environ.get("LIFEEXP_MODEL_DIR") or ROOT / "models")
    app = FastAPI(title="Dr. Bones' Country Clinic")
    cache: dict[str, Any] = {}

    def artifacts() -> tuple[Any, dict[str, Any]]:
        if not cache:
            model_path, meta_path = model_dir / "model.joblib", model_dir / "metadata.json"
            if not (model_path.is_file() and meta_path.is_file()):
                raise HTTPException(
                    503, "Model artifacts not found (model.joblib, metadata.json). Train first."
                )
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            # joblib unpickles arbitrary code: only point this at artifacts you trained.
            cache.update(model=joblib.load(model_path), meta=meta)
        return cache["model"], cache["meta"]

    @app.exception_handler(RequestValidationError)
    def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the input, and NaN/Infinity cannot be serialised (500).
        detail = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/health")
    def health() -> dict[str, Any]:
        ready = all((model_dir / n).is_file() for n in ("model.joblib", "metadata.json"))
        return {"status": "ok", "model_available": ready}

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return artifacts()[1]

    @app.post("/api/predict")
    def predict(body: PredictRequest) -> dict[str, float]:
        model, info = artifacts()
        keys = [f["key"] for f in info["features"]]
        unknown = sorted(set(body.features) - set(keys))
        if unknown:
            raise HTTPException(422, f"Unknown feature keys: {', '.join(map(ascii, unknown))}")
        values = [body.features.get(k) for k in keys]
        row = np.array([[np.nan if v is None else v for v in values]], dtype=float)
        return {"prediction": float(model.predict(row)[0])}

    app.mount("/", StaticFiles(directory=docs_dir or ROOT / "docs", html=True), name="static")
    return app


app = create_app()
