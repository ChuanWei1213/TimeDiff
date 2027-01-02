import json
from pathlib import Path

import pytest

from scripts import run_condition_loss_ablation as launcher


@pytest.mark.parametrize("args,expected", [
    ([], [.2, .5]),
    (["--deterministic", "--weights", ".1", ".2", ".5", "1.0"], [.2, .5, 1.]),
    (["--weights", "1.0"], [1.]),
])
def test_ablation_plan_and_worker_assignment(tmp_path, monkeypatch, args, expected):
    baseline, out = tmp_path / "baseline", tmp_path / "out"
    (baseline / "generation").mkdir(parents=True)
    config = {"lambda_condition": .1, "seed": 0}
    (baseline / "generation/manifest.json").write_text(json.dumps({
        "generator_metadata": {"training_config": config}, "forecast_seed": 3, "generation_seed": 4
    }))
    active, calls = set(), []

    class Process:
        pid = 1

        def __init__(self, command, *, env, cwd, stdout, stderr):
            self.gpu = env["CUDA_VISIBLE_DEVICES"]
            assert self.gpu not in active
            active.add(self.gpu)
            weight = float(command[command.index("--weight") + 1])
            assert "--worker" in command
            assert ("--deterministic" in command) == ("--deterministic" in args)
            assert Path(command[command.index("--baseline") + 1]) == baseline
            assert Path(command[command.index("--out") + 1]) == out / ("lambda_" + str(weight).replace(".", "p"))
            calls.append((self.gpu, weight))

        def wait(self):
            active.remove(self.gpu)
            return 0

    monkeypatch.setattr(launcher.subprocess, "Popen", Process)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    launcher.main(["--out", str(out), "--baseline", str(baseline), *args])
    assert not active
    assert calls == [("35"[i % 2], weight) for i, weight in enumerate(expected)]
    plan = json.loads((out / "plan.json").read_text())
    assert plan["weights"] == [.1, *expected]
    assert plan["new_weights"] == expected
    assert plan["training_config"] == config
    assert (plan["forecast_seed"], plan["generation_seed"]) == (3, 4)
    assert plan.get("deterministic", False) == ("--deterministic" in args)
    assert plan["status"] == "training_and_generation_complete"


@pytest.mark.parametrize("weights", [[.1], [.2, .2], [0], [-1], [float("nan")], [float("inf")]])
def test_invalid_ablation_weights(weights):
    with pytest.raises(ValueError):
        launcher.comparison_weights(.1, weights)


def test_legacy_forecast_allows_only_retired_timing_columns(tmp_path):
    import csv
    from scripts.audit_scenario_generation import LEGACY_TIMING, verify_paired_inputs

    original = tmp_path / "original"
    current = tmp_path / "current"
    for directory in (original, current):
        directory.mkdir()
        for split in ("train", "validation", "test"):
            (directory / f"{split}_background_pool.csv").write_text("id\n1\n")

    def write_legacy(timing="False"):
        with (original / "forecasts.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["forecast_id", *sorted(LEGACY_TIMING), "predicted_return"])
            writer.writerow(["case", *(timing if k == "timing_changes_condition_dates" else "0"
                                       for k in sorted(LEGACY_TIMING)), "0.12345678901234567"])

    write_legacy()
    forecast = current / "forecasts.csv"
    data = "forecast_id,predicted_return\ncase,0.12345678901234567\n"
    forecast.write_text(data)
    verify_paired_inputs(current, original)
    for changed in (data.replace("67", "68"), "forecast_id\ncase\n", data + "case,0\n"):
        forecast.write_text(changed)
        with pytest.raises(AssertionError):
            verify_paired_inputs(current, original)
    forecast.write_text(data)
    write_legacy("True")
    with pytest.raises(AssertionError, match="timing"):
        verify_paired_inputs(current, original)
    write_legacy()
    (current / "train_background_pool.csv").write_text("id\n2\n")
    with pytest.raises(AssertionError, match="train_background_pool"):
        verify_paired_inputs(current, original)


def test_deterministic_worker_is_opt_in(monkeypatch, tmp_path):
    import os
    import torch

    calls = []
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", calls.append)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setattr(launcher, "worker", lambda cli: calls.append(cli.weight))
    args = ["--out", str(tmp_path), "--baseline", str(tmp_path), "--worker", "--weight", "1.0"]
    launcher.main(args)
    assert calls == [1.0] and not torch.backends.cudnn.deterministic
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "")
    launcher.main([*args, "--deterministic"])
    assert calls == [1.0, True, 1.0] and torch.backends.cudnn.deterministic
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
