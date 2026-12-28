"""Generate standalone lambda=1 E0 and historical-control data."""
import argparse
import json
from pathlib import Path
import sys
import time

import pandas as pd
import torch

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN / "TimeDiff"))

from sample_joint_dow10 import load_conditioned_model, sha256
from scenario_generation import EVENTS, SPLITS, background_pool, generate_split, load_features, write_json
from data_provider.dow10_cond import TICKERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = time.monotonic()
    reference = RUN / "e1_analysts/generation/f0"
    original = json.loads((reference / "manifest.json").read_text())
    checkpoint = RUN / "diagnostics/lambda1/train/model.pt"
    data = RUN / "prices_etf10.csv"
    data_hash = sha256(data)
    assert original["data_sha256"] == data_hash
    model, meta, fs, cs = load_conditioned_model(
        checkpoint, device=args.device, train_start="2005-01-01",
        train_end="2017-12-31", data_sha256=data_hash,
    )
    assert meta["args"]["lambda_condition"] == 1.0 and meta["val_end"] == "2018-12-31"
    prices, features = load_features(data)
    pools = {name: background_pool(features, lo, hi) for name, (lo, hi, _) in SPLITS.items()}
    forecasts = pd.read_csv(reference / "forecasts.csv", float_precision="round_trip")
    forecasts = forecasts.loc[forecasts.setting == "E0"]
    conditions = {row["forecast_id"]: row for row in forecasts.to_dict("records")}
    assert {row["event"] for row in conditions.values()} == set(EVENTS)
    conditions["H_historical"] = None
    output = RUN / "e0_lambda1/generation"
    output.mkdir(parents=True, exist_ok=False)
    forecasts.to_csv(output / "forecasts.csv", index=False, float_format="%.17g")
    manifest = {
        "status": "generating", "tickers": TICKERS, "data": str(data), "data_sha256": data_hash,
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "generator_metadata": meta,
        "settings": ["E0"], "historical_control": "joint empirical draw from the 2005–2017 train split",
        "splits": SPLITS, "batch_size": original["batch_size"], "generation_seed": 0,
        "relative_error_gate": .2, "retained_per_background_cap": 20,
        "candidate_rule": "5× original draw, then 25× with identical seed when below quota",
        "source_program_sha256": sha256(Path(__file__)), "summaries": [],
    }
    write_json(output / "manifest.json", manifest)
    seed_index = {(row["forecast_id"], row["split"]): row["generation_seed"]
                  for row in original["summaries"]}
    for split, (_, _, quota) in SPLITS.items():
        for label, forecast in conditions.items():
            folder = output / label / split
            seed = seed_index[label, split]
            sampling = (model, fs, cs, features, prices, pools[split], pools["train"], forecast, split, quota)
            row = generate_split(*sampling, folder, seed, batch_size=manifest["batch_size"])
            expansion = 5
            if row["retained"] < quota:
                folder.rename(folder.with_name(f"{split}_x5_short"))
                row = generate_split(*sampling, folder, seed, batch_size=manifest["batch_size"], multiplier=25)
                expansion = 25
            manifest["summaries"].append(
                {"forecast_id": label, "split": split, "generation_seed": seed, "multiplier": expansion, **row}
            )
            write_json(output / "manifest.json", manifest)
    assert sha256(data) == data_hash and sha256(checkpoint) == manifest["checkpoint_sha256"]
    manifest["status"] = (
        "complete" if all(row["status"] == "complete" for row in manifest["summaries"])
        else "completed_with_generation_failures"
    )
    manifest["elapsed_seconds"] = time.monotonic() - start
    write_json(output / "manifest.json", manifest)
    print(manifest["status"])


if __name__ == "__main__":
    main()
