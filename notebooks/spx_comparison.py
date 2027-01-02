"""Read and cross-check SPX comparison runs against their saved path metrics."""
import json
import numpy as np
import pandas as pd


def load_runs(runs):
    """Read each named training and sampling pair, checking all required files."""
    loaded = {}
    for label, locations in runs.items():
        required = [locations["train"] / name for name in ["metadata.json", "training.csv"]]
        required += [
            locations["samples"] / name
            for name in [
                "sampling.json",
                "paths.csv",
                "path_metrics.csv",
                "summary.csv",
                "history_features.csv",
            ]
        ]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError("先完成該組 train/sample：" + ", ".join(missing))
        loaded[label] = {
            "meta": json.loads((locations["train"] / "metadata.json").read_text()),
            "sampling": json.loads((locations["samples"] / "sampling.json").read_text()),
            "training": pd.read_csv(locations["train"] / "training.csv"),
            "paths": pd.read_csv(locations["samples"] / "paths.csv"),
            "saved_metrics": pd.read_csv(locations["samples"] / "path_metrics.csv"),
            "saved_summary": pd.read_csv(locations["samples"] / "summary.csv"),
            "history": pd.read_csv(locations["samples"] / "history_features.csv"),
        }

    return loaded


def validate_pair(base, other):
    """Check the common data, sampling configuration, history and training schedule."""
    for key in [
        "data_sha256",
        "train_end",
        "val_end",
        "seed",
        "ar_steps",
        "feature_scaler",
        "condition_scaler",
        "split_windows",
    ]:
        assert base["meta"][key] == other["meta"][key], f"訓練設定不一致：{key}"
    for key in [
        "history_end",
        "seed",
        "n_paths",
        "conditions",
        "return_tolerance",
        "volatility_tolerance",
    ]:
        assert base["sampling"][key] == other["sampling"][key], f"取樣設定不一致：{key}"
    pd.testing.assert_frame_equal(base["history"], other["history"])
    np.testing.assert_array_equal(base["training"]["step"], other["training"]["step"])
    assert base["training"]["step"].max() == other["training"]["step"].max() == 2000


def summarize(loaded, targets, return_tolerance, volatility_tolerance):
    """Recompute 21-day path metrics, validate saved results, and summarize by scenario."""
    metric_frames, rows = [], []
    for label, data in loaded.items():
        paths = data["paths"].sort_values(["scenario", "path", "step"])
        assert len(paths) == len(targets) * data["sampling"]["n_paths"] * 21
        np.testing.assert_array_equal(paths.scenario.unique(), np.arange(len(targets)))
        assert not paths.duplicated(["scenario", "path", "step"]).any()
        assert np.isfinite(paths.select_dtypes("number")).all().all()
        assert (paths.low <= paths.close).all() and (paths.close <= paths.high).all()
        groups = paths.groupby(["scenario", "path"], sort=True)
        assert groups.size().eq(21).all()
        assert groups["step"].apply(lambda x: np.array_equal(x, np.arange(1, 22))).all()
        stats = (
            groups["rclose"]
            .agg(
                actual_return=lambda r: np.expm1(r.sum()),
                actual_volatility=lambda r: r.std(ddof=1) * np.sqrt(252),
            )
            .reset_index()
        )
        saved = data["saved_metrics"].sort_values(["scenario", "path"]).reset_index(drop=True)
        np.testing.assert_array_equal(stats[["scenario", "path"]], saved[["scenario", "path"]])
        np.testing.assert_allclose(
            stats[["actual_return", "actual_volatility"]],
            saved[["return", "volatility"]],
            rtol=1e-5,
            atol=1e-7,
        )
        stats["method"] = label
        stats["target_return"] = targets[stats.scenario.to_numpy(), 0]
        stats["target_volatility"] = targets[stats.scenario.to_numpy(), 1]
        stats["return_error"] = stats.actual_return - stats.target_return
        stats["volatility_error"] = stats.actual_volatility - stats.target_volatility
        stats["hit"] = (stats.return_error.abs() <= return_tolerance) & (
            stats.volatility_error.abs() <= volatility_tolerance
        )
        np.testing.assert_array_equal(stats["hit"], saved["hit"])
        metric_frames.append(stats)
        for scenario, g in stats.groupby("scenario"):
            p = paths[paths.scenario == scenario]
            assert len(g) == data["sampling"]["n_paths"]
            np.testing.assert_allclose(
                p[["target_return", "target_volatility"]], np.tile(targets[scenario], (len(p), 1))
            )
            row = dict(
                method=label,
                scenario=scenario,
                n=len(g),
                target_return=targets[scenario, 0],
                target_volatility=targets[scenario, 1],
                return_mean=g.actual_return.mean(),
                volatility_mean=g.actual_volatility.mean(),
                return_mae=g.return_error.abs().mean(),
                volatility_mae=g.volatility_error.abs().mean(),
                return_p05=g.actual_return.quantile(0.05),
                return_p95=g.actual_return.quantile(0.95),
                volatility_p05=g.actual_volatility.quantile(0.05),
                volatility_p95=g.actual_volatility.quantile(0.95),
                joint_hit_rate=g.hit.mean(),
                rhigh_clip_rate=(p.rhigh_raw < 0).mean(),
                rlow_clip_rate=(p.rlow_raw > 0).mean(),
            )
            saved_row = data["saved_summary"].set_index("scenario").loc[scenario]
            for key in row.keys() - {"method", "scenario", "n"}:
                np.testing.assert_allclose(row[key], saved_row[key], rtol=1e-5, atol=1e-7)
            rows.append(row)
    metrics = pd.concat(metric_frames, ignore_index=True)
    summary = pd.DataFrame(rows).sort_values(["scenario", "method"])
    return metrics, summary


def deltas(summary, before_label, after_label):
    """Return changes in percentage points indexed by scenario."""
    before = summary[summary.method == before_label].set_index("scenario")
    after = summary[summary.method == after_label].set_index("scenario")
    comparison = after[["target_return", "target_volatility"]].copy()
    for metric in ["return_mae", "volatility_mae", "joint_hit_rate"]:
        comparison[metric + "_delta_pp"] = 100 * (after[metric] - before[metric])
    return comparison


def training_support(support, scaler, targets, return_tolerance, volatility_tolerance):
    """Count nearby training windows and find each closest standardized condition."""
    scale = np.asarray(scaler["scale"])
    raw = support[["return", "volatility"]].to_numpy()
    checks = []
    for scenario, target in enumerate(targets):
        distance = np.linalg.norm((raw - target) / scale, axis=1)
        nearest = raw[distance.argmin()]
        inside = (np.abs(raw[:, 0] - target[0]) <= return_tolerance) & (
            np.abs(raw[:, 1] - target[1]) <= volatility_tolerance
        )
        checks.append(
            dict(
                scenario=scenario,
                target_return=target[0],
                target_volatility=target[1],
                nearby_train_windows=int(inside.sum()),
                nearest_distance_z=distance.min(),
                nearest_return=nearest[0],
                nearest_volatility=nearest[1],
            )
        )
    return pd.DataFrame(checks)
