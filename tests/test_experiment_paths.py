import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_tolerance_plan_outside_checkout(tmp_path):
    shared = tmp_path / "shared data"
    subprocess.run(
        [sys.executable, ROOT / "scenario_tolerance.py", "plan"],
        env=dict(os.environ, TIMEDIFF_FINRL_ROOT=str(shared)), cwd=tmp_path, check=True,
    )
    out = shared / "e1_tolerance/generation"
    manifest = json.loads((out / "manifest.json").read_text())
    assert Path(manifest["data"]) == ROOT / "datasets/dow10/prices_2004.csv"
    assert Path(manifest["checkpoint"]).is_file()
    forecasts = pd.read_csv(out / "forecasts.csv")
    assert len(forecasts) == 39
    assert forecasts.forecast_id.is_unique
