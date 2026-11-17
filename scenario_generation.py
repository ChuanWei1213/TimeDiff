"""First-21-day TimeDiff scenario pilot. Does not train or evaluate RL.

The event outcomes are oracle labels. Timing errors move only the activation
calendar; the 21-day return/volatility labels always refer to the nominal window.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from data_provider.dow10_cond import (
    CLOSE_INDICES, COLUMNS, PRED_LEN, SEQ_LEN, TICKERS, load_features,
    portfolio_log_returns, portfolio_statistics, wide_prices,
)
from dow10_cond_experiment import decoder, mean_pairwise_corr, reconstruct_prices
from sample_joint_dow10 import load_conditioned_model, sha256

EVENTS = {
    "crash_2020": ("2020-02-13", "2020-03-16", 22),
    "rebound_2020": ("2020-03-17", "2020-06-15", 63),
    "bear_2022": ("2021-12-30", "2022-09-30", 190),
}
SPLITS = {
    "train": ("2005-01-01", "2017-12-31", 800),
    "validation": ("2018-01-01", "2018-12-31", 200),
    "test": ("2019-01-01", "2019-12-31", 200),
}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def error_interval(x, epsilon, minimum, lower=-np.inf):
    """Relative error uses the forecast as denominator; minimum is a half width."""
    if not np.isfinite([x, epsilon, minimum]).all() or not 0 <= epsilon < 1 or minimum < 0:
        raise ValueError("Invalid error interval arguments")
    a, b = sorted((x / (1 + epsilon), x / (1 - epsilon)))
    lo, hi = max(lower, min(a, x - minimum)), max(b, x + minimum)
    if hi < lo:
        raise ValueError("Empty legal forecast interval")
    return float(lo), float(hi)


def integer_interval(x, epsilon=.2, minimum=5, lower=1):
    lo, hi = error_interval(x, epsilon, minimum, lower)
    return math.ceil(lo), math.floor(hi)


def known_floors(features, release):
    rp = pd.Series(portfolio_log_returns(features[CLOSE_COLUMNS].to_numpy()), index=features.index)
    # Rolling calculations are causal and include only the release date's close.
    known = rp.loc[:release]
    if len(known) < 41:
        raise ValueError("Need 41 known returns for 21 trailing 21-day volatility values")
    m_return = abs(float(np.expm1(known.iloc[-21:]).mean()))
    m_vol = float(known.rolling(21).std(ddof=1).mul(np.sqrt(252)).iloc[-21:].mean())
    return m_return, m_vol


CLOSE_COLUMNS = [COLUMNS[i] for i in CLOSE_INDICES]


def make_forecasts(features, forecast_seed=0):
    dates = features.index
    rows = []
    for event_index, (event, (start, end, expected_days)) in enumerate(EVENTS.items()):
        first, last = dates.get_loc(pd.Timestamp(start)), dates.get_loc(pd.Timestamp(end))
        if last - first + 1 != expected_days:
            raise ValueError(f"Unexpected trading calendar for {event}")
        release_i = first - 21
        release = dates[release_i]
        actual = portfolio_statistics(features.iloc[first:first + PRED_LEN, CLOSE_INDICES].to_numpy())
        mr, mv = known_floors(features, release)
        wait_bounds = integer_interval(21)
        duration_bounds = integer_interval(expected_days)
        for setting_index, setting in enumerate(("E0", "E1")):
            # Streams separated by event, forecast RNG, and generation RNG namespaces.
            rng = np.random.default_rng(np.random.SeedSequence([forecast_seed, 10, event_index, setting_index]))
            r_bounds = error_interval(actual[0], .2, mr, np.nextafter(-1., 0.))
            v_bounds = error_interval(actual[1], .2, mv, 0.)
            if setting == "E0":
                predicted = actual.copy()
                wait, duration = 21, expected_days
                rb, vb, wb, db = (actual[0],)*2, (actual[1],)*2, (21,)*2, (expected_days,)*2
            else:
                predicted = np.array([rng.uniform(*r_bounds), rng.uniform(*v_bounds)])
                wait = int(rng.integers(wait_bounds[0], wait_bounds[1] + 1))
                duration = int(rng.integers(duration_bounds[0], duration_bounds[1] + 1))
                rb, vb, wb, db = r_bounds, v_bounds, wait_bounds, duration_bounds
            active_first = release_i + wait
            active_last = active_first + duration - 1
            max_last = release_i + wait_bounds[1] + duration_bounds[1] - 1
            if max_last >= len(dates):
                raise ValueError("Data calendar cannot cover the complete allowed timing envelope")
            rows.append({
                "forecast_id": f"{event}_{setting}_f{forecast_seed}", "event": event,
                "setting": setting, "forecast_seed": forecast_seed, "window_index": 0,
                "nominal_event_start": start, "nominal_event_end": end,
                "nominal_event_days": expected_days, "release_date": str(release.date()),
                "release_information": "after close; latest known prices include release date",
                "condition_start": str(dates[first].date()),
                "condition_end": str(dates[first + PRED_LEN - 1].date()),
                "condition_days": PRED_LEN,
                "actual_return": float(actual[0]), "actual_volatility": float(actual[1]),
                "minimum_return_width": mr, "minimum_volatility_width": mv,
                "return_lower": float(rb[0]), "return_upper": float(rb[1]),
                "volatility_lower": float(vb[0]), "volatility_upper": float(vb[1]),
                "predicted_return": float(predicted[0]), "predicted_volatility": float(predicted[1]),
                "return_absolute_error": float(abs(predicted[0] - actual[0])),
                "volatility_absolute_error": float(abs(predicted[1] - actual[1])),
                "return_relative_error_forecast_denominator": float(abs(predicted[0] - actual[0]) / abs(predicted[0])) if predicted[0] else None,
                "volatility_relative_error_forecast_denominator": float(abs(predicted[1] - actual[1]) / abs(predicted[1])) if predicted[1] else None,
                "return_direction_wrong": bool(actual[0] * predicted[0] < 0),
                "wait_lower": wb[0], "wait_upper": wb[1], "predicted_wait_days": wait,
                "duration_lower": db[0], "duration_upper": db[1], "predicted_duration_days": duration,
                "activation_start": str(dates[active_first].date()),
                "activation_last_inclusive": str(dates[active_last].date()),
                "activation_end_exclusive": str(dates[active_last + 1].date()),
                "first_update_date": str(dates[active_first + 21].date()),
                "allowed_buffer_start": str(dates[release_i + wait_bounds[0]].date()),
                "allowed_buffer_end": str(dates[max_last].date()),
                "timing_changes_condition_dates": False,
                "oracle_experiment": True,
            })
    return pd.DataFrame(rows)


def background_pool(features, start, end):
    """Entire history AND paired reference future lie within a single split."""
    dates = features.index
    return np.array([s for s in range(SEQ_LEN, len(dates) - PRED_LEN + 1)
                     if dates[s - SEQ_LEN] >= pd.Timestamp(start)
                     and dates[s + PRED_LEN - 1] <= pd.Timestamp(end)], dtype=np.int64)


def condition_hits(actual, targets, tolerance=.2):
    errors = np.abs(actual - targets)
    zero = targets == 0
    relative = np.divide(errors, np.abs(targets), out=np.full_like(errors, np.nan), where=~zero)
    # At exactly zero, report absolute error; absent a specified absolute gate,
    # use exact zero rather than silently inventing a relaxed tolerance.
    hits = np.where(zero, errors == 0, relative <= tolerance)
    return hits.all(axis=1), errors, relative


def select_candidates(eligible, background_ids, raw, needed, cap=20):
    """Select in generation order, cap per background, and reject exact clones."""
    selected = np.zeros(len(raw), dtype=bool)
    reasons = np.full(len(raw), "condition_or_price_failure", dtype="U32")
    counts, hashes = Counter(), set()
    for i in range(len(raw)):
        if not eligible[i]:
            continue
        if int(selected.sum()) >= needed:
            reasons[i] = "quota_already_reached"
            continue
        key = int(background_ids[i])
        digest = hashlib.sha256(raw[i, :, CLOSE_INDICES].tobytes()).hexdigest()
        if counts[key] >= cap:
            reasons[i] = "background_cap"
        elif digest in hashes:
            reasons[i] = "exact_duplicate"
        else:
            selected[i] = True
            reasons[i] = "retained"
            counts[key] += 1
            hashes.add(digest)
    return selected, reasons


def diversity_summary(raw, starts, fs, real_raw):
    if not len(raw):
        return {"n_paths": 0, "exact_duplicate_fraction": None, "within_background_rmse_median": None}
    close = raw[..., CLOSE_INDICES]
    counts = Counter(hashlib.sha256(r.tobytes()).hexdigest() for r in close)
    distances = []
    for s in np.unique(starts):
        group = raw[starts == s]
        # Adjacent draws in generation order; bounded, outcome-independent pairs.
        if len(group) > 1:
            distances.extend(np.sqrt(np.mean(np.square(np.diff(group, axis=0) / fs.scale), axis=(1, 2))).tolist())
    return {
        "n_paths": len(raw), "n_unique_backgrounds": len(np.unique(starts)),
        "max_retained_per_background": max(Counter(starts).values()),
        "exact_duplicate_fraction": float(1 - len(counts) / len(raw)),
        "within_background_rmse_median": float(np.median(distances)) if distances else None,
        "within_background_pair_count": len(distances),
        "paired_real_future_copy_count_at_1e_minus_7": int((np.max(np.abs(close - real_raw[..., CLOSE_INDICES]), axis=(1, 2)) <= 1e-7).sum()),
    }


def generate_split(model, fs, cs, features, prices, pool, historical_pool, forecast,
                   split, needed, out, seed, batch_size=128, multiplier=5):
    import torch
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    raw_features = features.to_numpy(dtype=np.float64)
    dates = features.index
    anchor_prices = wide_prices(prices)["close"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    limit = needed * multiplier
    chunks, background_chunks, target_chunks, source_chunks = [], [], [], []
    inferred_seconds = 0.
    historical = forecast is None
    for begin in range(0, limit, batch_size):
        n = min(batch_size, limit - begin)
        starts = rng.choice(pool, n, replace=True)
        source_ids = rng.choice(historical_pool, n, replace=True) if historical else np.full(n, -1)
        if historical:
            targets = np.array([portfolio_statistics(raw_features[s:s+PRED_LEN, CLOSE_INDICES]) for s in source_ids])
        else:
            targets = np.tile([forecast["predicted_return"], forecast["predicted_volatility"]], (n, 1))
        histories = np.stack([raw_features[s-SEQ_LEN:s] for s in starts])
        history = torch.as_tensor(fs.transform(histories), device=model.device)
        target = torch.as_tensor(cs.transform(targets), device=model.device)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        inference_start = time.monotonic()
        with torch.inference_mode():
            generated = model(history, None, decoder(history), None, sample_times=1,
                              market_condition=target)[0][:, 0]
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        inferred_seconds += time.monotonic() - inference_start
        chunks.append(fs.inverse(generated.cpu().numpy()).astype(np.float32))
        background_chunks.append(starts)
        target_chunks.append(targets)
        source_chunks.append(source_ids)
    # Always evaluate the predeclared full 5x candidate population; selection is
    # stable in candidate order. Every failed candidate is retained for audit.
    raw = np.concatenate(chunks)
    starts = np.concatenate(background_chunks)
    targets = np.concatenate(target_chunks)
    source_ids = np.concatenate(source_chunks)
    anchor_dates = dates[starts - 1]
    anchors = anchor_prices.loc[anchor_dates].to_numpy()
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        close, high, low, hclip, lclip = reconstruct_prices(anchors, raw, CLOSE_INDICES,
                                                         [i+1 for i in CLOSE_INDICES],
                                                         [i+2 for i in CLOSE_INDICES])
    finite = np.isfinite(raw).all(axis=(1, 2))
    price_valid = np.ones(len(raw), dtype=bool)
    for values in (close, high, low):
        price_valid &= (np.isfinite(values) & (values > 0)).all(axis=(1, 2))
    price_valid &= ((low <= close) & (close <= high)).all(axis=(1, 2))
    stats = np.full((len(raw), 2), np.nan)
    if finite.any():
        with np.errstate(over="ignore", invalid="ignore"):
            stats[finite] = portfolio_statistics(raw[finite][..., CLOSE_INDICES])
    hit, abs_error, relative_error = condition_hits(stats, targets)
    valid = finite & price_valid & np.isfinite(stats).all(axis=1)
    selected, reasons = select_candidates(hit & valid, starts, raw, needed)
    real_futures = np.stack([raw_features[s:s+PRED_LEN] for s in starts])
    correlation = mean_pairwise_corr(raw[..., CLOSE_INDICES])
    real_correlation = mean_pairwise_corr(real_futures[..., CLOSE_INDICES])
    audit = pd.DataFrame({
        "candidate_id": np.arange(len(raw)), "background_id": starts,
        "history_start": dates[starts-SEQ_LEN], "anchor_date": anchor_dates,
        "reference_future_end": dates[starts+PRED_LEN-1],
        "condition_source_id": source_ids,
        "target_return": targets[:, 0], "target_volatility": targets[:, 1],
        "generated_return": stats[:, 0], "generated_volatility": stats[:, 1],
        "return_absolute_error": abs_error[:, 0], "volatility_absolute_error": abs_error[:, 1],
        "return_relative_error": relative_error[:, 0], "volatility_relative_error": relative_error[:, 1],
        "condition_hit": hit, "prices_valid": valid, "retained": selected,
        "selection_reason": reasons, "high_repair_fraction": hclip.mean(axis=(1,2)),
        "low_repair_fraction": lclip.mean(axis=(1,2)),
        "generated_mean_pairwise_correlation": correlation,
        "paired_real_mean_pairwise_correlation": real_correlation,
    })
    save_start = time.monotonic()
    audit.to_csv(out / "candidates.csv", index=False)
    # Raw failed candidates make the validation reproducible, including all
    # numerical failures. Their histories/prices are recoverable from source IDs.
    np.savez_compressed(out / "candidates.npz", raw_features=raw, background_id=starts,
                        target=targets, realized=stats, retained=selected, condition_source_id=source_ids)
    kept = np.flatnonzero(selected)
    unique_backgrounds, inverse = np.unique(starts[kept], return_inverse=True)
    history_close = np.stack([anchor_prices.loc[dates[s-SEQ_LEN:s]].to_numpy() for s in unique_backgrounds]) if len(kept) else np.empty((0, SEQ_LEN, len(TICKERS)))
    w = wide_prices(prices)
    history_high = np.stack([w["high"].loc[dates[s-SEQ_LEN:s]].to_numpy() for s in unique_backgrounds]) if len(kept) else history_close.copy()
    history_low = np.stack([w["low"].loc[dates[s-SEQ_LEN:s]].to_numpy() for s in unique_backgrounds]) if len(kept) else history_close.copy()
    np.savez_compressed(
        out / "paths.npz", tickers=np.array(TICKERS),
        candidate_id=kept, background_id=starts[kept], history_index=inverse,
        history_background_ids=unique_backgrounds,
        history_close=history_close, history_high=history_high, history_low=history_low,
        # FinRL-compatible fields; conditions and reference labels are audit-only.
        anchor_dates=anchor_dates[kept].to_numpy(dtype=str), anchor_close=anchors[kept],
        scenario=np.zeros(len(kept), dtype=np.int64),
        target=targets[kept], realized=stats[kept],
        close=close[kept], high=high[kept], low=low[kept],
        raw_features=raw[kept], condition_source_id=source_ids[kept],
    )
    saving_seconds = time.monotonic() - save_start
    finite_corr = correlation[np.isfinite(correlation)]
    kept_corr = correlation[selected & np.isfinite(correlation)]
    reference_corr = real_correlation[np.isfinite(real_correlation)]
    summary = {
        "status": "complete" if len(kept) == needed else "generation_failed_insufficient_paths",
        "split": split, "requested": needed, "candidate_limit": limit,
        "generated": len(raw), "condition_hits_before_selection": int(hit.sum()),
        "condition_hit_rate_before_selection": float(hit.mean()),
        "valid_condition_hit_count": int((hit & valid).sum()),
        "retained": len(kept), "retained_fraction_of_candidates": len(kept) / len(raw),
        "quota_fulfillment": len(kept) / needed,
        "invalid_price_or_feature_count": int((~valid).sum()),
        "historical_empirical_conditions": historical,
        "high_repair_fraction_all": float(hclip.mean()),
        "low_repair_fraction_all": float(lclip.mean()),
        "high_repair_fraction_retained": float(hclip[selected].mean()) if len(kept) else None,
        "low_repair_fraction_retained": float(lclip[selected].mean()) if len(kept) else None,
        "mean_pairwise_correlation_all": float(finite_corr.mean()) if len(finite_corr) else None,
        "mean_pairwise_correlation_retained": float(kept_corr.mean()) if len(kept_corr) else None,
        "mean_pairwise_correlation_paired_real": float(reference_corr.mean()) if len(reference_corr) else None,
        "correlation_comparison_scope": "descriptive paired background reference, not an acceptance threshold",
        "diversity": diversity_summary(raw[selected], starts[selected], fs, real_futures[selected]),
        "selection_reason_counts": {k: int(v) for k,v in Counter(reasons).items()},
        "timings_seconds": {"diffusion_inference": inferred_seconds, "saving": saving_seconds,
                            "total": time.monotonic()-started},
        "ohlc_scope": "source and model have close/high/low only; open is not modeled",
        "artifacts_sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    write_json(out / "summary.json", summary)
    print(json.dumps({"out": str(out), "status": summary["status"], "retained": len(kept),
                      "requested": needed, "hit_rate": float(hit.mean()),
                      "seconds": summary["timings_seconds"]["total"]}), flush=True)
    return summary


def build_plan(cli):
    prices, features = load_features(cli.data)
    if prices.duplicated(["date", "tic"]).any():
        raise ValueError("Duplicate date/ticker price rows")
    if not features.index.is_unique or not features.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique and increasing")
    forecasts = make_forecasts(features, cli.forecast_seed)
    pools = {split: background_pool(features, start, end) for split, (start,end,_) in SPLITS.items()}
    if any(len(pools[k]) < math.ceil(SPLITS[k][2]/20) for k in SPLITS):
        raise ValueError("Insufficient backgrounds under the 20 retained paths cap")
    return prices, features, forecasts, pools


def run(cli):
    started = time.monotonic()
    prices, features, forecasts, pools = build_plan(cli)
    out = cli.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    forecasts.to_csv(out / "forecasts.csv", index=False)
    for split, pool in pools.items():
        pd.DataFrame({"background_id": pool,
                      "history_start": features.index[pool-SEQ_LEN],
                      "anchor_date": features.index[pool-1],
                      "reference_start": features.index[pool],
                      "reference_end": features.index[pool+PRED_LEN-1]}).to_csv(out / f"{split}_background_pool.csv", index=False)
    manifest = {
        "format_version": 1, "status": "plan_only", "created_utc": utcnow(),
        "scope": "three events, first nominal 21 trading days only; no RL",
        "data": str(cli.data.resolve()), "data_sha256": sha256(cli.data),
        "generator_seed": 0, "forecast_seed": cli.forecast_seed,
        "generation_seed": cli.generation_seed, "rl_seed": None,
        "splits": SPLITS, "n_backgrounds": {k:len(v) for k,v in pools.items()},
        "history_days": 63, "future_days": 21,
        "generation_relative_tolerance": .2, "candidate_multiplier": 5,
        "max_retained_per_background_per_forecast_split": 20,
        "zero_prediction_policy": "absolute error reported, exact-zero gate; no invented absolute tolerance",
        "forecast_floors_information_cutoff": "release-date close, 21 trading days before nominal start",
        "historical_control": "R/sigma joint empirical draw from 2005-2017; independent history draw from each split",
        "forecast_condition_policy": "one forecast per E0/E1/event; never redraw after generation failure",
        "timing_policy": "activation and update calendar only; no reselection of condition market window",
        "quality_thresholds_locked_utc": utcnow(),
        "batch_size": cli.batch_size, "device": cli.device,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "source_sha256": {f:sha256(Path(__file__).parent/f) for f in [
            "scenario_generation.py", "dow10_cond_experiment.py", "sample_joint_dow10.py",
            "data_provider/dow10_cond.py", "models_diffusion/DDPM.py", "models_diffusion/condition_loss.py",
            "models_diffusion/diffusion_worker.py", "models_diffusion/DDPM_modules/DDPM_CNNNet.py",
            "models_diffusion/samplers/dpm_sampler.py", "models_diffusion/samplers/dpm_solver.py"]},
        "limitations": [
            "Oracle scenario experiment, not evidence of real forecast skill.",
            "seed=0 is development only and is excluded from formal RL comparisons.",
            "Backgrounds are disjoint by split with entire histories/futures within year ranges; overlapping windows within a split remain dependent.",
            "Only HLC is available. Open-price validity cannot be checked.",
            "Correlation and repair rates are diagnostic, with no unspecified rejection thresholds added.",
            "Only the first 21-day condition is generated. Later updates and extended timing coverage do not have generated data yet.",
        ],
    }
    write_json(out / "manifest.json", manifest)
    if cli.command == "plan":
        print(forecasts[["forecast_id", "condition_start", "condition_end", "predicted_return", "predicted_volatility", "activation_start"]].to_string(index=False))
        return
    import torch
    torch.set_num_threads(cli.threads)
    model, meta, fs, cs = load_conditioned_model(cli.checkpoint, device=cli.device,
                                               train_start="2005-01-01", train_end="2017-12-31",
                                               data_sha256=manifest["data_sha256"])
    if meta["val_end"] != "2018-12-31" or meta.get("seed") != 0:
        raise ValueError("Pilot needs a new seed=0 generator selected using 2018 only")
    if meta.get("feature_scaler_fit_start", "1900") < "2005-01-01" or meta.get("feature_scaler_fit_end") > "2017-12-31":
        raise ValueError("Feature scaler must be fitted in 2005-2017 only")
    if model.args.use_future_mixup or not model.args.lambda_condition:
        raise ValueError("Need no future mixup and active condition consistency loss")
    if any(p.requires_grad for p in model.dlinear_model.parameters()):
        raise ValueError("AR must be frozen")
    manifest.update({"status": "generating", "checkpoint": str(cli.checkpoint.resolve()),
                     "checkpoint_sha256": sha256(cli.checkpoint), "generator_metadata": meta})
    manifest["versions"]["torch"] = str(torch.__version__)
    write_json(out / "manifest.json", manifest)
    summaries = []
    try:
        tasks = [(str(r["forecast_id"]), r) for r in forecasts.to_dict("records")]
        if not cli.no_historical_control:
            tasks.append(("H_historical", None))
        # Complete train/validation generation before touching test backgrounds.
        for split_index, (split, (_, _, needed)) in enumerate(SPLITS.items()):
            for task_index, (label, forecast) in enumerate(tasks):
                seed = int(np.random.SeedSequence([cli.generation_seed, 20, task_index, split_index]).generate_state(1)[0])
                summary = generate_split(model, fs, cs, features, prices, pools[split], pools["train"],
                                         forecast, split, needed, out / label / split, seed,
                                         batch_size=cli.batch_size)
                summaries.append({"forecast_id": label, "generation_seed": seed, **summary})
                manifest["finished_tasks"] = len(summaries)
                manifest["summaries"] = summaries
                write_json(out / "manifest.json", manifest)
        manifest["status"] = "complete" if all(s["status"] == "complete" for s in summaries) else "completed_with_generation_failures"
        manifest["elapsed_seconds"] = time.monotonic() - started
        manifest["completed_utc"] = utcnow()
        if sha256(cli.data) != manifest["data_sha256"] or sha256(cli.checkpoint) != manifest["checkpoint_sha256"]:
            raise RuntimeError("Data/checkpoint changed while generating")
        pd.DataFrame([{k:s[k] for k in ("forecast_id", "split", "status", "requested", "generated", "retained", "condition_hit_rate_before_selection", "retained_fraction_of_candidates", "high_repair_fraction_retained", "low_repair_fraction_retained", "mean_pairwise_correlation_retained", "mean_pairwise_correlation_paired_real")} for s in summaries]).to_csv(out / "generation_summary.csv", index=False)
        write_json(out / "manifest.json", manifest)
    except Exception as error:
        manifest.update({"status": "execution_failed", "error": f"{type(error).__name__}: {error}"})
        write_json(out / "manifest.json", manifest)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "generate"])
    parser.add_argument("--data", type=Path, default=Path("datasets/dow10/prices_2004.csv"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--forecast-seed", type=int, default=0)
    parser.add_argument("--generation-seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-historical-control", action="store_true")
    cli = parser.parse_args(argv)
    if cli.command == "generate" and cli.checkpoint is None:
        parser.error("generate requires --checkpoint")
    if cli.batch_size < 1 or cli.threads < 1:
        parser.error("batch-size and threads must be positive")
    run(cli)


if __name__ == "__main__":
    main()
