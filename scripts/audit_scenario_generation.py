"""Independently recompute the saved first-window generation contracts."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_provider.dow10_cond import load_features, wide_prices
from sample_joint_dow10 import sha256
from scenario_generation import write_json


# The original pilot also recorded a timing forecast. Those fields were retired
# when generation was restricted to the first nominal 21-day window.
LEGACY_TIMING = {
    "wait_lower", "wait_upper", "predicted_wait_days", "duration_lower", "duration_upper",
    "predicted_duration_days", "activation_start", "activation_last_inclusive",
    "activation_end_exclusive", "first_update_date", "allowed_buffer_start",
    "allowed_buffer_end", "timing_changes_condition_dates",
}


def verify_paired_inputs(generation, reference):
    """Keep the exact background checks and compare forecast cells without float rounding."""
    for split in ("train", "validation", "test"):
        name = f"{split}_background_pool.csv"
        assert sha256(generation / name) == sha256(reference / name), name

    current, original = generation / "forecasts.csv", reference / "forecasts.csv"
    if sha256(current) == sha256(original):
        return
    with original.open(newline="") as stream:
        header, *rows = csv.reader(stream)
    with current.open(newline="") as stream:
        fields, *actual = csv.reader(stream)
    keep = [i for i, name in enumerate(header) if name not in LEGACY_TIMING]
    assert set(header) - set(fields) == LEGACY_TIMING, "unexpected forecasts.csv schema"
    assert len(header) == len(set(header)) and fields == [header[i] for i in keep]
    assert rows and all(len(row) == len(header) for row in rows)
    timing = header.index("timing_changes_condition_dates")
    assert all(row[timing] == "False" for row in rows), "timing changed forecast dates"
    assert actual == [[row[i] for i in keep] for row in rows], "forecast values changed"


def audit(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["status"] in ("complete", "completed_with_generation_failures")
    prices, features = load_features(manifest["data"])
    assert not prices.duplicated(["date", "tic"]).any()
    assert sha256(manifest["data"]) == manifest["data_sha256"]
    assert sha256(manifest["checkpoint"]) == manifest["checkpoint_sha256"]
    for file, digest in manifest["source_sha256"].items():
        assert sha256(ROOT / file) == digest, file
    meta = manifest["generator_metadata"]
    fit = features.loc["2005-01-01":"2017-12-31"].to_numpy()
    np.testing.assert_allclose(meta["feature_scaler"]["mean"], fit.mean(axis=0), atol=1e-15)
    np.testing.assert_allclose(meta["feature_scaler"]["scale"], fit.std(axis=0), atol=1e-15)
    assert meta["val_end"] == "2018-12-31"
    assert meta["args"]["use_future_mixup"] is False
    assert meta["args"]["lambda_condition"] > 0
    curves = pd.read_csv(directory.parent / "train/training.csv")
    best = curves.loc[curves.validation_condition_mse.idxmin()]
    assert int(best.step) == meta["best_step"]
    np.testing.assert_allclose(best.validation_condition_mse, meta["best_validation_condition_mse"], rtol=1e-14, atol=1e-15)
    forecast_table = pd.read_csv(directory / "forecasts.csv").set_index("forecast_id")
    w = wide_prices(prices)["close"]
    market_simple = w.pct_change(fill_method=None).mean(axis=1)
    market_log = np.log1p(market_simple)
    for row in forecast_table.itertuples():
        realized = market_log.loc[row.condition_start:row.condition_end]
        assert len(realized) == 21
        np.testing.assert_allclose([row.actual_return,row.actual_volatility],
                                  [np.expm1(realized.sum()),realized.std(ddof=1)*np.sqrt(252)], atol=1e-13)
        past = market_simple.loc[:row.release_date].iloc[-21:]
        np.testing.assert_allclose(row.minimum_return_width, abs(past.mean()), atol=1e-14)
        causal_vol = market_log.rolling(21).std(ddof=1)*np.sqrt(252)
        np.testing.assert_allclose(row.minimum_volatility_width, causal_vol.loc[:row.release_date].iloc[-21:].mean(), atol=1e-13)
    rows = []
    covered = {}
    for split,(lo,hi,_) in manifest["splits"].items():
        pool = pd.read_csv(directory / f"{split}_background_pool.csv")
        assert (pool.history_start >= lo).all() and (pool.reference_end <= hi).all()
        covered[split] = set(pool.background_id)
    assert covered["train"].isdisjoint(covered["validation"])
    assert covered["train"].isdisjoint(covered["test"])
    assert covered["validation"].isdisjoint(covered["test"])
    for summary in manifest["summaries"]:
        label,split = summary["forecast_id"],summary["split"]
        folder = directory / label / split
        for file,digest in summary["artifacts_sha256"].items():
            assert sha256(folder/file) == digest, str(folder/file)
        table = pd.read_csv(folder/"candidates.csv")
        with np.load(folder/"candidates.npz", allow_pickle=False) as c, np.load(folder/"paths.npz", allow_pickle=False) as p:
            raw = c["raw_features"]
            actual = np.array([[-np.inf,-np.inf]]*len(raw), dtype=np.float64)
            # Independent direct formula, without the generation statistics helper.
            daily = np.log(np.exp(raw[...,::3].astype(np.float64)).mean(axis=2))
            actual[:,0] = np.expm1(daily.sum(axis=1))
            actual[:,1] = daily.std(axis=1,ddof=1)*np.sqrt(252)
            np.testing.assert_allclose(actual,c["realized"],atol=2e-13,rtol=1e-12)
            target = c["target"]
            difference = np.abs(actual-target)
            hits = (difference <= .2*np.abs(target)).all(axis=1)
            # Equality to zero naturally imposes a zero absolute difference.
            np.testing.assert_array_equal(hits,table.condition_hit.to_numpy())
            retained = c["retained"]
            assert (hits[retained]).all()
            assert len(raw) == summary["requested"]*5
            assert len(p["close"]) == summary["retained"] == retained.sum()
            assert p["raw_features"].shape == (retained.sum(),21,30)
            np.testing.assert_array_equal(np.flatnonzero(retained),p["candidate_id"])
            np.testing.assert_array_equal(raw[retained],p["raw_features"])
            for v in (p["close"],p["high"],p["low"]):
                assert np.isfinite(v).all() and (v>0).all()
            assert ((p["low"] <= p["close"]) & (p["close"] <= p["high"])).all()
            reconstructed = p["anchor_close"][:,None,:]*np.exp(np.cumsum(p["raw_features"][...,::3].astype(np.float64),axis=1))
            # Sampler reconstruction uses float32 cumulative sums/exponentials;
            # compare the independent float64 reconstruction at float32 precision.
            continuity_error = float(np.max(np.abs(p["close"]/reconstructed-1))) if retained.any() else 0.
            np.testing.assert_allclose(p["close"],reconstructed,rtol=8*np.finfo(np.float32).eps,atol=1e-13)
            if retained.any():
                assert max(Counter(p["background_id"]).values()) <= 20
                np.testing.assert_array_equal(p["history_close"][p["history_index"],-1],p["anchor_close"])
            assert set(c["background_id"]).issubset(covered[split])
            if label != "H_historical":
                forecast = forecast_table.loc[label]
                np.testing.assert_allclose(target, np.tile([forecast.predicted_return,forecast.predicted_volatility],(len(raw),1)),atol=1e-15)
            else:
                assert set(c["condition_source_id"]).issubset(covered["train"])
            digests = [hashlib.sha256(x.tobytes()).hexdigest() for x in p["raw_features"][...,::3]]
            assert len(set(digests)) == retained.sum()
            assert (summary["status"] == "complete") == (retained.sum() == summary["requested"])
            rows.append({"forecast_id":label,"split":split,"candidates_checked":len(raw),
                         "retained_checked":int(retained.sum()),
                         "max_close_reconstruction_relative_error":continuity_error,"passed":True})
    report = {"status":"passed", "audited_tasks":len(rows),
              "candidate_count":sum(r["candidates_checked"] for r in rows),
              "retained_count":sum(r["retained_checked"] for r in rows),
              "max_close_reconstruction_relative_error":max(r["max_close_reconstruction_relative_error"] for r in rows),
              "close_reconstruction_relative_tolerance":float(8*np.finfo(np.float32).eps),
              "checks":["data/checkpoint/code/artifact hashes", "train-only scaler recomputation",
                        "2018-only best checkpoint", "forecast labels from equal-weight price returns",
                        "causal forecast floors", "separate background periods", "all candidate R/sigma",
                        "per-forecast 20% relative filter", "5x candidate cap", "retained HLC and continuity",
                        "20 paths per background cap", "exact duplicates", "failure status consistency"],
              "rows":rows,
              "limitations":["No open prices exist in the source/model.",
                             "Contract checks do not establish financial realism or RL benefit."]}
    write_json(directory/"audit.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2))
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    audit(parser.parse_args().directory)
