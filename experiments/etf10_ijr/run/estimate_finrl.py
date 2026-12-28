"""Estimate ETF PPO wall time from completed stock PPO jobs, without training."""
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent
BASELINE = RUN.parent / "e0_10seeds_val2018_2019_20261116"
plan = json.loads((BASELINE / "plan.json").read_text())
WORKERS = plan["workers"] // 2


def stage_seconds(groups, updates, timings):
    worker_loads = [0.0] * WORKERS
    for group in groups:
        next_worker = min(range(WORKERS), key=worker_loads.__getitem__)
        worker_loads[next_worker] += timings[group] * updates / 32
    return max(worker_loads)


def estimate():
    historical = {group: [] for group in "RHCD"}
    for path in sorted((BASELINE / "jobs").glob("*/status.json")):
        record = json.loads(path.read_text())
        config = record["config"]
        if record["status"] == "complete" and config["phase"] == "main" and config["updates"] == 32:
            historical[config["group"]].append(record["wall_seconds_this_process"])
    assert all(len(samples) == 30 for samples in historical.values())
    low = {group: float(np.quantile(values, .10)) * .85 for group, values in historical.items()}
    mid = {group: float(np.median(values)) for group, values in historical.items()}
    high = {group: float(np.quantile(values, .90)) * 1.15 for group, values in historical.items()}

    coverage_path = RUN / "generation_audit.json"
    tolerance_cases = 36
    coverage = json.loads(coverage_path.read_text()) if coverage_path.is_file() else None

    schedules = {
        "E0/E1": ("RH" * 3 + "CD" * 18, 32),
        "E2": ("CD" * 15, 32),
        "E0 long": ("RH" * 3 + "CD" * 3, 124),
        "E1 tolerance": ("C" * tolerance_cases, 74),
    }
    result = {
        "source": str(BASELINE),
        "source_jobs": sum(map(len, historical.values())),
        "historical_workers": plan["workers"],
        "planned_workers": WORKERS,
        "threads_per_worker": plan["threads_per_worker"],
        "basis": (
            "Historical 32-update wall time by group. Extrapolates linearly by updates "
            "and schedules four worker slots. Planning bounds multiply historical p10 "
            "and p90 times by 0.85 and 1.15 for the changed dataset and concurrency. "
            "No new PPO jobs were run. E0 short jobs are already included in E0/E1."
        ),
        "seconds_per_historical_job": {
            key: dict(zip(("p10", "median", "p90"), map(float, np.quantile(values, [.10, .5, .90]))))
            for key, values in historical.items()
        },
        "tolerance_conditions_per_seed": tolerance_cases,
        "tolerance_conditions_with_paths_in_all_splits": (
            coverage["trainable_tolerance_conditions"] if coverage else None
        ),
        "tolerance_conditions_ready_for_existing_worker": (
            coverage["tolerance_conditions_ready_for_existing_worker"] if coverage else None
        ),
        "generation_conditions_with_empty_finrl_split": (
            len(coverage["zero_usable_conditions"]) if coverage else None
        ),
        "time_by_seed_count": {},
    }
    pilot = tuple(
        sum(stage_seconds(group, 8, times) for group in stages) / 3600
        for times, stages in ((low, ("CCC", "D" * 12)),
                             (mid, ("CCC", "D" * 12, "D" * 6)),
                             (high, ("CCC", "D" * 12, "D" * 6)))
    )
    result["one_time_calibration_hours_low_mid_high"] = [round(value, 3) for value in pilot]
    for seeds in (1, 3, 5, 10):
        cohort = {}
        for name, (groups, updates) in schedules.items():
            cohort[name] = {
                "jobs": seeds * len(groups),
                "training_hours_low_mid_high": [
                    round(stage_seconds(groups * seeds, updates, times) / 3600, 3)
                    for times in (low, mid, high)
                ],
            }
        result["time_by_seed_count"][str(seeds)] = {
            "stages": cohort,
            "total_with_calibration_hours_low_mid_high": [
                round(sum(stage["training_hours_low_mid_high"][i] for stage in cohort.values()) + pilot[i], 2)
                for i in range(3)
            ],
        }
    (RUN / "finrl_time_estimate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    estimate()
