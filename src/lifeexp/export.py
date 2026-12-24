"""Export the boosted trees to JSON for in-browser inference."""

import json
import math
import sys
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor


def model_to_dict(model: HistGradientBoostingRegressor) -> dict:
    """Return {"baseline", "trees"}; see predict_json for the node semantics."""
    trees = []
    for (predictor,) in model._predictors:
        tree = []
        for n in predictor.nodes:
            if n["is_leaf"]:
                tree.append([0, 0, 0, 0, 0, float(n["value"]), 1])
                continue
            if n["is_categorical"]:
                raise ValueError("categorical splits are not supported")
            # A +inf threshold (missing-vs-present split) is not valid JSON. The largest
            # double routes every finite input the same way.
            threshold = min(float(n["num_threshold"]), sys.float_info.max)
            tree.append(
                [
                    int(n["feature_idx"]),
                    threshold,
                    int(n["left"]),
                    int(n["right"]),
                    int(n["missing_go_to_left"]),
                    0,
                    0,
                ]
            )
        trees.append(tree)
    return {"baseline": float(model._baseline_prediction.item()), "trees": trees}


def predict_json(exported: dict, row: list[float]) -> float:
    """Reference evaluator for the exported format."""
    total = exported["baseline"]
    for tree in exported["trees"]:
        node = tree[0]
        while not node[6]:
            feature, threshold, left, right, missing_left = node[:5]
            x = row[feature]
            go_left = bool(missing_left) if math.isnan(x) else x <= threshold
            node = tree[left if go_left else right]
        total += node[5]
    return total


def write_web_model(
    path: Path, model: HistGradientBoostingRegressor, features: list[dict], metrics: dict
) -> int:
    """Write compact strict JSON and return its size in bytes."""
    payload = {"features": features, "metrics": metrics, **model_to_dict(model)}
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path.stat().st_size
