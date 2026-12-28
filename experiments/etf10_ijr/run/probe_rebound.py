"""Check whether the original rebound forecast can be supported by a larger draw."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN / "TimeDiff"))

from sample_joint_dow10 import load_conditioned_model
from scenario_generation import SPLITS, background_pool, generate_split, load_features, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    original = RUN / "e1_analysts/generation/f0"
    manifest = json.loads((original / "manifest.json").read_text())
    condition = "rebound_2020_E0_f0"
    forecasts = pd.read_csv(original / "forecasts.csv", float_precision="round_trip")
    forecast = forecasts.loc[forecasts.forecast_id == condition].iloc[0].to_dict()
    model, _, fs, cs = load_conditioned_model(
        manifest["checkpoint"], device=args.device, train_start="2005-01-01",
        train_end="2017-12-31", data_sha256=manifest["data_sha256"],
    )
    prices, features = load_features(manifest["data"])
    pools = {name: background_pool(features, lo, hi) for name, (lo, hi, _) in SPLITS.items()}
    output = RUN / "diagnostics/rebound_x25"
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for split in ("validation", "test"):
        reference = next(row for row in manifest["summaries"]
                         if row["forecast_id"] == condition and row["split"] == split)
        summary = generate_split(
            model, fs, cs, features, prices, pools[split], pools["train"], forecast,
            split, SPLITS[split][2], output / split, reference["generation_seed"],
            batch_size=manifest["batch_size"], multiplier=25,
        )
        with np.load(output / split / "candidates.npz", allow_pickle=False) as candidates:
            with np.load(original / condition / split / "candidates.npz", allow_pickle=False) as baseline:
                batch_size = manifest["batch_size"]
                prefix = (len(baseline["realized"]) // batch_size) * batch_size
                np.testing.assert_array_equal(candidates["background_id"][:prefix], baseline["background_id"][:prefix])
                np.testing.assert_allclose(candidates["raw_features"][:prefix], baseline["raw_features"][:prefix],
                                           rtol=0, atol=1e-6)
                np.testing.assert_allclose(candidates["target"][:prefix], baseline["target"][:prefix],
                                           rtol=0, atol=1e-15)
            max_error = (np.abs(candidates["realized"] - candidates["target"]) /
                         np.abs(candidates["target"])).max(axis=1)
            results[split] = {
                "original_retained": reference["retained"], "retained": summary["retained"],
                "candidates": summary["generated"], "best_joint_relative_error": float(max_error.min()),
            }
    write_json(output / "probe.json", {"forecast_id": condition, "results": results})
    print(json.dumps(results))


if __name__ == "__main__":
    main()
