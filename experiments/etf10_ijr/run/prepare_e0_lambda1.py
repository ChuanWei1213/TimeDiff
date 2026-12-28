"""Audit the lambda=1 E0 paths and materialize the FinRL input banks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from validate_generation import RUN, TICKERS, banks, check_paths, read, sha256
from scenario_generation import EVENTS, SPLITS, write_json


def verify_split(folder, summary):
    for name, digest in summary["artifacts_sha256"].items():
        assert sha256(folder / name) == digest, (folder, name)
    with np.load(folder / "paths.npz", allow_pickle=False) as path:
        assert len(path["close"]) == summary["retained"]
        if len(path["close"]):
            returns = np.log(np.exp(path["raw_features"][..., ::3].astype(np.float64)).mean(axis=2))
            actual = np.column_stack((np.expm1(returns.sum(axis=1)), returns.std(axis=1, ddof=1) * np.sqrt(252)))
            np.testing.assert_allclose(actual, path["realized"], atol=2e-13, rtol=1e-12)
            assert (np.abs(actual - path["target"]) <= .2 * np.abs(path["target"])).all()
            assert np.unique(path["background_id"], return_counts=True)[1].max() <= 20


def main():
    banks.TICKERS = TICKERS
    destination = RUN / "e0_lambda1"
    generation = destination / "generation"
    manifest = read(generation / "manifest.json")
    assert manifest["status"] in ("complete", "completed_with_generation_failures")
    assert manifest["tickers"] == TICKERS and manifest["generator_metadata"]["args"]["lambda_condition"] == 1.0
    assert sha256(Path(manifest["data"])) == manifest["data_sha256"]
    assert sha256(Path(manifest["checkpoint"])) == manifest["checkpoint_sha256"]
    labels = [f"{event}_E0_f0" for event in EVENTS] + ["H_historical"]
    assert {(r["forecast_id"], r["split"]) for r in manifest["summaries"]} == {
        (label, split) for label in labels for split in SPLITS
    }
    dates, prices = banks.load_prices(manifest["data"], banks.VALIDATION_DATES[1])
    audited = []
    for summary in manifest["summaries"]:
        label, split = summary["forecast_id"], summary["split"]
        folder = generation / label / split
        assert summary["generated"] == summary["requested"] * summary["multiplier"]
        verify_split(folder, summary)
        audited.append(check_paths("e0_lambda1", 0, label, split, folder, dates, prices))
    coverage = pd.DataFrame(audited)
    coverage.to_csv(destination / "coverage.csv", index=False)
    sizes = coverage.pivot(index="condition", columns="split", values="usable_by_finrl")
    ready = bool(((sizes["train"] >= 64) & (sizes[["validation", "test"]].min(axis=1) > 0)).all())
    result = {
        "audit": "passed", "finrl_ready": ready, "tickers": TICKERS, "conditions_checked": len(labels),
        "generation_manifest": str(generation / "manifest.json"), "generator_lambda": 1.0,
        "usable_paths": sizes[["train", "validation", "test"]].reset_index().to_dict("records"),
        "ppo_started": False,
    }
    if ready:
        output = destination / "ppo/banks"
        output.mkdir(parents=True, exist_ok=False)
        train, _, _ = banks.real_bank(prices, banks.split_bounds(dates, *banks.TRAIN_DATES), 1)
        validation, starts, _ = banks.real_bank(
            prices, banks.split_bounds(dates, *banks.VALIDATION_DATES), banks.HORIZON, allow_prior_history=True
        )
        entries = {
            "real_train": {"n": len(train), "sha256": banks.save_bank(output, "real_train", train)},
            "real_validation": {"n": len(validation), "sha256": banks.save_bank(output, "real_validation", validation),
                                "targets": banks.target_dates(dates, starts)},
        }
        for label in labels:
            entries.update(banks.build_case_bank(output, generation / label, label, dates, prices))
        config = {
            "generator_lambda": 1.0, "generator_checkpoint_sha256": manifest["checkpoint_sha256"],
            "price_source": manifest["data"], "price_source_sha256": manifest["data_sha256"],
            "tickers": TICKERS, "cases": labels[:-1], "train": list(banks.TRAIN_DATES),
            "validation_targets": list(banks.VALIDATION_DATES), "banks": entries,
            "generation_root": str(generation), "generation_manifest_sha256": sha256(generation / "manifest.json"),
        }
        write_json(output / "manifest.json", config)
        result.update(bank_manifest=str(output / "manifest.json"), real_train_windows=len(train),
                      real_validation_windows=len(validation))
    write_json(destination / "ready.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
