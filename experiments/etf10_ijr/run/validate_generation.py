"""Validate generated ETF datasets and measure the usable FinRL path counts."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parent
sys.path[:0] = [str(RUN / "TimeDiff"), "/home/cwei1213/FinRL_Exp"]

from data_provider.dow10_cond import TICKERS
from finrl.experiments import timediff_banks as banks
from sample_joint_dow10 import sha256
from scenario_generation import SPLITS, write_json
from scripts.audit_scenario_generation import audit


def read(path):
    return json.loads(path.read_text())


def check_paths(suite, analyst, condition, split, folder, dates, prices):
    summary = read(folder / "summary.json")
    archive = folder / "paths.npz"
    assert sha256(archive) == summary["artifacts_sha256"]["paths.npz"], archive
    retained = summary["retained"]
    usable = 0
    with np.load(archive, allow_pickle=False) as paths:
        assert paths["tickers"].tolist() == TICKERS, archive
        assert paths["close"].shape == (retained, 21, len(TICKERS)), archive
        close, high, low = (paths[key] for key in banks.PRICE_KEYS)
        assert np.isfinite(close).all() and np.isfinite(high).all() and np.isfinite(low).all()
        assert (low > 0).all() and (low <= close).all() and (close <= high).all(), archive
        if retained:
            anchors = dates.get_indexer(pd.to_datetime(paths["anchor_dates"]))
            if split == "train":
                bounds = banks.split_bounds(dates, *banks.TRAIN_DATES)
                enough_history = anchors - (banks.HISTORY - 1) >= bounds[0]
            else:
                bounds = banks.split_bounds(dates, *banks.VALIDATION_DATES)
                enough_history = anchors >= banks.HISTORY - 1
            if enough_history.any():
                joined, *_ = banks.path_bank(
                    archive, dates, prices, bounds, allow_prior_history=split != "train",
                    statuses=banks.OK_STATUS, require_retained=True,
                )
                usable = len(joined)
    return {
        "suite": suite, "forecast_seed": analyst, "condition": condition, "split": split,
        "status": summary["status"], "requested": summary["requested"],
        "generated": summary["generated"], "retained": retained, "usable_by_finrl": usable,
        "joint_hit_rate": summary["condition_hit_rate_before_selection"], "path": str(archive),
    }


def check_generation():
    banks.TICKERS = TICKERS
    data = RUN / "prices_etf10.csv"
    dates, prices = banks.load_prices(data, banks.VALIDATION_DATES[1])
    real_train, _, _ = banks.real_bank(prices, banks.split_bounds(dates, *banks.TRAIN_DATES), 1)
    real_validation, _, _ = banks.real_bank(
        prices, banks.split_bounds(dates, *banks.VALIDATION_DATES), banks.HORIZON, allow_prior_history=True
    )
    rows = []
    for suite in ("e1_analysts", "e2_wrong_direction"):
        for analyst in range(5):
            folder = RUN / suite / "generation" / f"f{analyst}"
            manifest = read(folder / "manifest.json")
            expected_conditions = 7 if suite == "e1_analysts" and analyst == 0 else 3
            assert manifest["forecast_seed"] == analyst and manifest["generation_seed"] == 0
            assert len(manifest["summaries"]) == expected_conditions * len(SPLITS)
            audit(folder)
            for item in manifest["summaries"]:
                condition, split = item["forecast_id"], item["split"]
                rows.append(check_paths(suite, analyst, condition, split, folder / condition / split, dates, prices))
    for analyst in range(5):
        e1 = RUN / "e1_analysts/generation" / f"f{analyst}"
        e2 = RUN / "e2_wrong_direction/generation" / f"f{analyst}"
        f1, f2 = (pd.read_csv(path / "forecasts.csv") for path in (e1, e2))
        f1 = f1[f1.setting == "E1"].set_index("event")
        f2 = f2.set_index("event").loc[f1.index]
        np.testing.assert_allclose(f1.predicted_return, -f2.predicted_return, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(f1.predicted_volatility, f2.predicted_volatility)
        s1, s2 = (read(path / "manifest.json")["summaries"] for path in (e1, e2))
        seeds = {(row["forecast_id"].replace("_E1_", "_E2_"), row["split"]): row["generation_seed"]
                 for row in s1 if "_E1_" in row["forecast_id"]}
        assert seeds == {(row["forecast_id"], row["split"]): row["generation_seed"] for row in s2}

    folder = RUN / "e1_tolerance/generation"
    plan = read(folder / "manifest.json")
    forecasts = pd.read_csv(folder / "forecasts.csv")
    assert len(forecasts) == 39
    assert plan["data_sha256"] == sha256(data)
    assert plan["forecasts_sha256"] == sha256(folder / "forecasts.csv")
    for condition in forecasts.itertuples():
        case_folder = folder / "conditions" / condition.forecast_id
        done = read(case_folder / "done.json")
        if condition.variable == "ctl":
            assert all(done["reproduces_e0"].values())
        for split, item in done["splits"].items():
            split_folder = case_folder / split
            assert sha256(split_folder / "paths.npz") == item["paths_sha256"]
            item_row = check_paths("e1_tolerance", 0, condition.forecast_id, split, split_folder, dates, prices)
            assert item_row["generated"] == item["requested"] * item["multiplier"]
            rows.append(item_row)

    coverage = pd.DataFrame(rows)
    coverage.to_csv(RUN / "generation_coverage.csv", index=False)
    cases = coverage.pivot(index=["suite", "condition"], columns="split", values="usable_by_finrl")
    incomplete = cases[cases.min(axis=1) == 0]
    # The existing worker draws a fixed 64 distinct synthetic training paths for diagnostics.
    worker_ready = (cases.min(axis=1) > 0) & (cases["train"] >= 64)
    too_small_for_worker = cases[(cases.min(axis=1) > 0) & (cases["train"] < 64)]
    tolerance = cases.loc["e1_tolerance"]
    tolerance = tolerance[~tolerance.index.str.endswith("__ctl0")]
    result = {
        "validation": "passed",
        "tickers": TICKERS,
        "real_train_windows": len(real_train),
        "real_validation_windows": len(real_validation),
        "conditions": len(cases),
        "splits_checked": len(coverage),
        "candidate_count_final_splits": int(coverage.generated.sum()),
        "retained_count_final_splits": int(coverage.retained.sum()),
        "quota_shortfall_splits": int((coverage.retained < coverage.requested).sum()),
        "zero_usable_conditions": incomplete.reset_index().to_dict("records"),
        "positive_but_under_64_training_conditions": too_small_for_worker.reset_index().to_dict("records"),
        "finrl_worker_ready_by_suite": worker_ready.groupby(level="suite").sum().astype(int).to_dict(),
        "trainable_tolerance_conditions": int((tolerance.min(axis=1) > 0).sum()),
        "tolerance_conditions_ready_for_existing_worker": int(
            ((tolerance.min(axis=1) > 0) & (tolerance["train"] >= 64)).sum()
        ),
    }
    write_json(RUN / "generation_audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    check_generation()
