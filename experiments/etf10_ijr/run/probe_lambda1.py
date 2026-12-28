"""Check the historical lambda=1 setting on the missing ETF validation cases."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN / "TimeDiff"))

from sample_joint_dow10 import load_conditioned_model
from scenario_generation import SPLITS, background_pool, generate_split, load_features, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="Draw 25× candidates for validation splits only")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = RUN / "diagnostics/lambda1"
    data = RUN / "prices_etf10.csv"
    prices, features = load_features(data)
    market = json.loads((RUN / "market_preflight.json").read_text())
    model, meta, fs, cs = load_conditioned_model(
        output / "train/model.pt", device="cuda:0", train_start="2005-01-01",
        train_end="2017-12-31", data_sha256=market["data_sha256"],
    )
    assert meta["args"]["lambda_condition"] == 1.0 and meta["val_end"] == "2018-12-31"
    pools = {name: background_pool(features, lo, hi) for name, (lo, hi, _) in SPLITS.items()}
    cases = [
        ("e1_analysts/generation/f0", "rebound_2020_E0_f0"),
        ("e2_wrong_direction/generation/f0", "crash_2020_E2_f0"),
    ]
    results = []
    probe_name = "probe_x25" if args.extended else "probe"
    for source_name, condition in cases:
        base = RUN / source_name
        forecast_table = pd.read_csv(base / "forecasts.csv", float_precision="round_trip")
        forecast = forecast_table.loc[forecast_table.forecast_id == condition].iloc[0].to_dict()
        original = json.loads((base / "manifest.json").read_text())
        for original_row in original["summaries"]:
            if original_row["forecast_id"] != condition:
                continue
            split = original_row["split"]
            if args.extended and split == "train":
                continue
            summary = generate_split(
                model, fs, cs, features, prices, pools[split], pools["train"], forecast,
                split, SPLITS[split][2], output / probe_name / condition / split,
                original_row["generation_seed"], batch_size=128, multiplier=25 if args.extended else 5,
            )
            results.append({
                "condition": condition, "split": split, "requested": summary["requested"],
                "retained_lambda_0_5": original_row["retained"], "retained_lambda_1": summary["retained"],
                "candidate_count": summary["generated"],
            })
    write_json(output / f"{probe_name}.json", {"lambda_condition": 1.0, "results": results})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
