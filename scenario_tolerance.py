"""Analyst-error tolerance sweep: TimeDiff generation (one forecast variable at a time).

Each condition is the exact E0 event forecast with ONE variable scaled:
    predicted = actual * (1 + e),  e in {-60,-40,-20,+20,+40,+60}%  (true value as denominator,
    no minimum width; the other variable stays at its realized value; direction always right).
Generation is otherwise identical to the E0/E1 runs (scenario_generation.generate_split, same
lambda=.5 checkpoint, same +/-20% retention gate, same splits/backgrounds) and uses the SAME
generator seed as that event's E0 condition (seed index 2*event_index), so conditions differ
only in the target.  `ctl0` conditions (e=0) regenerate E0 and are checked bit-for-bit against
the E1-run E0 paths; they are a reproducibility control and are not trained.

Top-up rule (fixed before generation): a split that retains < quota from the standard 5x
candidates is regenerated with the same seed and 25x candidates (stable generation order); the
25x result is used and the 5x attempt is kept as `<split>_x5_short`.  Whatever is retained after
25x is used and reported.

Commands:
  plan                      write forecasts.csv / manifest.json (no model)
  generate --shard i --of n --device cuda:k   generate this shard's conditions (resumable)
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

import scenario_generation as sg
from experiment_paths import EXPERIMENT_ROOT, ROOT
from data_provider.dow10_cond import CLOSE_INDICES, PRED_LEN, load_features, portfolio_statistics
from sample_joint_dow10 import SHARED_MODEL_SOURCES, load_conditioned_model, sha256

LEVELS = [-60, -40, -20, 20, 40, 60]
VARIABLES = ("ret", "vol")
CHECKPOINT = ROOT / "experiments/scenario_pilot_20261117/runs/lambda_0p5/train/model.pt"
DATA = ROOT / "datasets/dow10/prices_2004.csv"
E0_GENERATION = EXPERIMENT_ROOT / "e1_analysts/generation/f0"


def make_forecasts(features, levels=LEVELS, variables=VARIABLES, controls=True):
    dates = features.index
    rows = []
    for event_index, (event, (start, end, expected_days)) in enumerate(sg.EVENTS.items()):
        first, last = dates.get_loc(pd.Timestamp(start)), dates.get_loc(pd.Timestamp(end))
        assert last - first + 1 == expected_days
        actual = portfolio_statistics(features.iloc[first:first + PRED_LEN, CLOSE_INDICES].to_numpy())
        specs = [("ctl", 0)] if controls else []
        specs += [(v, e) for v in variables for e in levels]
        for variable, error in specs:
            predicted = actual.copy()
            if variable != "ctl":
                predicted[0 if variable == "ret" else 1] *= 1 + error / 100
            rows.append({
                "forecast_id": f"{event}__{variable}{error:+d}" if variable != "ctl" else f"{event}__ctl0",
                "event": event, "event_index": event_index, "setting": "T", "variable": variable,
                "error_pct": error, "generator_seed_index": 2 * event_index,  # = that event's E0 task index
                "release_date": str(dates[first - 21].date()),
                "condition_start": str(dates[first].date()), "condition_end": str(dates[first + PRED_LEN - 1].date()),
                "condition_days": PRED_LEN,
                "actual_return": float(actual[0]), "actual_volatility": float(actual[1]),
                "predicted_return": float(predicted[0]), "predicted_volatility": float(predicted[1]),
                "return_direction_wrong": bool(actual[0] * predicted[0] < 0),
            })
    frame = pd.DataFrame(rows)
    assert not frame.return_direction_wrong.any()
    return frame


# Four-corner check (both variables wrong at once). A = extreme levels where the single-variable sweep
# still produced paths; B = moderate +/-40% everywhere. Fixed before any corner result.
CORNERS = {
    "A": {"crash_2020": ((-80, 80), (-80, 80)), "rebound_2020": ((-80, 60), (-80, 80)), "bear_2022": ((-80, 80), (-60, 80))},
    "B": {event: ((-40, 40), (-40, 40)) for event in sg.EVENTS},
}


def make_corner_forecasts(features):
    rows = []
    for base in make_forecasts(features, levels=[], controls=True).to_dict("records"):
        for name, spec in CORNERS.items():
            returns, vols = spec[base["event"]]
            for er in returns:
                for ev in vols:
                    row = dict(base)
                    row.update({"forecast_id": f"{base['event']}__corner{name}_r{er:+d}_v{ev:+d}", "variable": "corner",
                                "corner_set": name, "ret_error_pct": er, "vol_error_pct": ev, "error_pct": max(abs(er), abs(ev)),
                                "predicted_return": base["actual_return"] * (1 + er / 100),
                                "predicted_volatility": base["actual_volatility"] * (1 + ev / 100)})
                    row["return_direction_wrong"] = bool(row["actual_return"] * row["predicted_return"] < 0)
                    rows.append(row)
    frame = pd.DataFrame(rows)
    assert not frame.return_direction_wrong.any()
    return frame


def plan(out, levels=LEVELS, controls=True, skip=(), corners=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prices, features = load_features(DATA)
    forecasts = make_corner_forecasts(features) if corners else make_forecasts(features, levels=levels, controls=controls)
    forecasts = forecasts[~forecasts.forecast_id.isin(skip)].reset_index(drop=True)
    target = out / "forecasts.csv"
    if target.exists():
        old = pd.read_csv(target)
        pd.testing.assert_frame_equal(old, pd.read_csv(pd.io.common.StringIO(forecasts.to_csv(index=False))))
    else:
        forecasts.to_csv(target, index=False)
    manifest = {
        "created_utc": sg.utcnow(), "data": str(DATA.resolve()), "data_sha256": sha256(DATA),
        "checkpoint": str(CHECKPOINT.resolve()), "checkpoint_sha256": sha256(CHECKPOINT),
        "forecasts_sha256": sha256(target), "levels_pct": list(levels), "variables": list(VARIABLES),
        "error_definition": "predicted = actual*(1+e); true value as denominator; no minimum width",
        "retention_gate": "scenario_generation.condition_hits: |generated-target|/|target| <= 0.2 on both",
        "generator_seed": "SeedSequence([0, 20, 2*event_index, split_index]) = the event's E0 seed",
        "splits": sg.SPLITS, "top_up": "5x candidates; if short, regenerate with 25x (same seed); use 25x",
        "controls": "ctl0 = E0 regenerated, compared bit-for-bit with E1-run E0 paths; not trained",
        "source_sha256": {f: sha256(Path(__file__).parent / f) for f in [
            *SHARED_MODEL_SOURCES, "scenario_tolerance.py", "scenario_generation.py"]},
    }
    sg.write_json(out / "manifest.json", manifest)
    print(forecasts[["forecast_id", "predicted_return", "predicted_volatility"]].to_string(index=False))
    return forecasts


def load_model(device):
    _, features = load_features(DATA)
    model, meta, fs, cs = load_conditioned_model(CHECKPOINT, device=device, train_start="2005-01-01",
                                                 train_end="2017-12-31", data_sha256=sha256(DATA))
    # Same guards as scenario_generation.run.
    assert meta["val_end"] == "2018-12-31" and meta.get("seed") == 0
    assert meta.get("feature_scaler_fit_start", "1900") >= "2005-01-01" and meta.get("feature_scaler_fit_end") <= "2017-12-31"
    assert not model.args.use_future_mixup and model.args.lambda_condition == .5
    assert not any(p.requires_grad for p in model.dlinear_model.parameters())
    return model, meta, fs, cs


def compare_with_e0(folder, event):
    """ctl0 must reproduce the E1-run E0 paths exactly (same seed, same target)."""
    result = {}
    for split in sg.SPLITS:
        a = np.load(folder / split / "paths.npz")
        b = np.load(E0_GENERATION / f"{event}_E0_f0" / split / "paths.npz")
        result[split] = all(np.array_equal(a[k], b[k]) for k in ("candidate_id", "raw_features", "close", "high", "low"))
    return result


def generate(out, shard, of, device, batch_size=128, threads=4):
    import torch
    out = Path(out)
    torch.set_num_threads(threads)
    manifest = json.loads((out / "manifest.json").read_text())
    assert sha256(out / "forecasts.csv") == manifest["forecasts_sha256"]
    prices, features = load_features(DATA)
    pools = {split: sg.background_pool(features, start, end) for split, (start, end, _) in sg.SPLITS.items()}
    forecasts = pd.read_csv(out / "forecasts.csv")
    # Controls first (fail fast on reproducibility), then by |error| so near conditions start training early.
    forecasts["_order"] = np.where(forecasts.variable == "ctl", -1, forecasts.error_pct.abs())
    forecasts = forecasts.sort_values(["_order", "event_index", "variable", "error_pct"], kind="stable")
    mine = forecasts.iloc[shard::of]
    model, meta, fs, cs = load_model(device)
    for forecast in mine.to_dict("records"):
        fid = forecast["forecast_id"]
        folder = out / "conditions" / fid
        if (folder / "done.json").exists():
            continue
        if folder.exists():
            shutil.rmtree(folder)  # partial attempt from an interrupted run; regenerate deterministically
        folder.mkdir(parents=True)
        started = time.monotonic()
        summaries = {}
        for split_index, (split, (_, _, needed)) in enumerate(sg.SPLITS.items()):
            seed = int(np.random.SeedSequence([0, 20, int(forecast["generator_seed_index"]), split_index]).generate_state(1)[0])
            args = (model, fs, cs, features, prices, pools[split], pools["train"], forecast, split, needed)
            summary = sg.generate_split(*args, folder / split, seed, batch_size=batch_size, multiplier=5)
            summary["multiplier"] = 5
            if summary["retained"] < needed and forecast["variable"] != "ctl":
                (folder / split).rename(folder / f"{split}_x5_short")
                summary = sg.generate_split(*args, folder / split, seed, batch_size=batch_size, multiplier=25)
                summary["multiplier"] = 25
            summaries[split] = {k: summary[k] for k in ("status", "requested", "generated", "retained",
                                                        "condition_hit_rate_before_selection", "multiplier")}
            summaries[split]["paths_sha256"] = summary["artifacts_sha256"]["paths.npz"]
        done = {"forecast_id": fid, "device": device, "completed_utc": sg.utcnow(),
                "seconds": time.monotonic() - started, "generator_seed_index": int(forecast["generator_seed_index"]),
                "torch": str(torch.__version__), "splits": summaries}
        if forecast["variable"] == "ctl":
            done["reproduces_e0"] = compare_with_e0(folder, forecast["event"])
            if not all(done["reproduces_e0"].values()):
                sg.write_json(folder / "FAILED_REPRODUCTION.json", done)
                raise RuntimeError(f"{fid} does not reproduce E0: {done['reproduces_e0']}")
        sg.write_json(folder / "done.json", done)
        print(json.dumps({"done": fid, **{s: v["retained"] for s, v in summaries.items()}}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["plan", "generate"])
    p.add_argument("--out", type=Path, default=EXPERIMENT_ROOT / "e1_tolerance/generation")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--of", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    p.add_argument("--no-controls", action="store_true")
    p.add_argument("--skip", nargs="*", default=[], help="forecast ids not needed by the extension rule")
    p.add_argument("--corners", action="store_true", help="four-corner forecasts (sets A and B)")
    a = p.parse_args()
    if a.command == "plan":
        plan(a.out, a.levels, not a.no_controls, a.skip, a.corners)
    else:
        generate(a.out, a.shard, a.of, a.device)


if __name__ == "__main__":
    main()
