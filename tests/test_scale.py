import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCALE_JS = (Path(__file__).resolve().parents[1] / "docs" / "scale.js").as_uri()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_quantile_slider_mapping() -> None:
    script = f"""
    import {{ fromPosition as f, toPosition as t }} from "{SCALE_JS}";
    const q = [0, 0, 0, 10, 1000];
    console.log(JSON.stringify([
      f(q, 0), f(q, 0.75), f(q, 0.875), f(q, 1), f(q, 2),
      t(q, 0), t(q, 10), t(q, 505), t(q, -5), t(q, 5000),
    ]));
    """
    out = subprocess.run(
        ["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True
    )
    assert json.loads(out.stdout) == [0, 10, 505, 1000, 1000, 0.25, 0.75, 0.875, 0, 1]
