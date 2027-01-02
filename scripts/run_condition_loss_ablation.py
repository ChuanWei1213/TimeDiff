"""Reproduce the seed=0 pilot with only lambda_condition changed.

By default compare the existing 0.1 baseline with new 0.2 and 0.5 runs.
Use --weights 0.1 0.2 0.5 1.0 to add a fourth variant. The baseline is always
included once. Run one worker per visible GPU, in batches of at most two.
Generation seeds, backgrounds, targets, budgets and acceptance gates are frozen.
For same-host comparisons, pass --deterministic to both runs. The original
GPU defaults can diverge even with identical seeds. The historical reporting
script only describes the original 0.1, 0.2, 0.5 comparison.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sample_joint_dow10 import sha256
from scenario_generation import write_json


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def worker(cli):
    import torch
    import dow10_cond_experiment as experiment
    from models_diffusion.DDPM import Model
    from scenario_generation import main as generate

    torch.set_num_threads(4)
    out = cli.out.resolve()
    baseline = cli.baseline.resolve()
    before = json.loads((baseline/"generation/manifest.json").read_text())
    config = dict(before["generator_metadata"]["training_config"])
    config.update(data=Path(before["data"]), out=out/"train", lambda_condition=cli.weight, device="cuda:0")
    assert sha256(config["data"]) == before["data_sha256"]
    assert config["seed"] == 0 and config["val_end"] == "2018-12-31"
    assert not out.exists()
    out.mkdir(parents=True)
    validation_seconds, validation_calls, save_seconds = 0., 0, 0.
    initial = {}
    real_validation = experiment.validation_score
    real_save = torch.save
    real_init = Model.__init__

    def measured_validation(*args, **kwargs):
        nonlocal validation_seconds, validation_calls
        torch.cuda.synchronize()
        start = time.monotonic()
        result = real_validation(*args, **kwargs)
        torch.cuda.synchronize()
        validation_seconds += time.monotonic()-start
        validation_calls += 1
        return result

    def measured_save(*args, **kwargs):
        nonlocal save_seconds
        start = time.monotonic()
        result = real_save(*args, **kwargs)
        save_seconds += time.monotonic()-start
        return result

    def captured_init(self, args):
        real_init(self, args)
        # No RNG calls or parameter mutations: capture the actual training init.
        initial["all_parameters_sha256"] = fingerprint(dict(self.named_parameters()))
        initial["ar_parameters_sha256"] = fingerprint(self.dlinear_model.state_dict())
        initial["parameter_count"] = sum(p.numel() for p in self.parameters())

    experiment.validation_score = measured_validation
    torch.save = measured_save
    Model.__init__ = captured_init
    started = time.monotonic()
    state = {"status":"training", "lambda_condition":cli.weight, "started_utc":utcnow(),
             "physical_gpu":os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu":torch.cuda.get_device_name(0),
             "baseline":str(baseline), "data_sha256":before["data_sha256"]}
    if getattr(cli, "deterministic", False):
        state["deterministic"] = True
    write_json(out/"execution.json", state)
    try:
        experiment.train(SimpleNamespace(**config))
    finally:
        experiment.validation_score = real_validation
        torch.save = real_save
        Model.__init__ = real_init
    torch.cuda.synchronize()
    training_seconds = time.monotonic()-started
    write_json(out/"initialization.json", initial)
    write_json(out/"training_timing.json", {"wall_seconds":training_seconds,
               "validation_seconds":validation_seconds, "validation_calls":validation_calls,
               "torch_save_seconds":save_seconds,
               "training_setup_and_io_residual_seconds":training_seconds-validation_seconds-save_seconds,
               "clock":"monotonic wall clock; CUDA synchronized around validation"})
    trained = torch.load(out/"train/model.pt", map_location="cpu", weights_only=True)
    reference = torch.load(baseline/"train/model.pt", map_location="cpu", weights_only=True)
    ar_keys = [k for k in trained["state_dict"] if k.startswith("dlinear_model.")]
    ar_equal = all(torch.equal(trained["state_dict"][k],reference["state_dict"][k]) for k in ar_keys)
    if not ar_equal:
        raise RuntimeError("Frozen AR differs from the baseline despite identical seed/config")
    for name in ("feature_scaler", "condition_scaler", "split_windows"):
        assert trained["metadata"][name] == reference["metadata"][name], name
    state.update(status="generating", training_seconds=training_seconds, frozen_ar_identical_to_baseline=ar_equal)
    write_json(out/"execution.json", state)
    generate(["generate", "--data",before["data"], "--checkpoint",str(out/"train/model.pt"),
              "--out",str(out/"generation"), "--forecast-seed",str(before["forecast_seed"]),
              "--generation-seed",str(before["generation_seed"]), "--device","cuda:0",
              "--threads","4", "--batch-size",str(before["batch_size"])])
    current = verify_generation(out, baseline)
    # Preserve the actual code used for this new run; never rewrite old snapshots.
    sources=out/"source_snapshot"
    for name in [*current["source_sha256"],"scripts/run_condition_loss_ablation.py","scripts/audit_scenario_generation.py"]:
        target=sources/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
    state.update(status="complete", completed_utc=utcnow(), wall_seconds=time.monotonic()-started,
                 generation_status=current["status"], generation_seconds=current["elapsed_seconds"],
                 paired_backgrounds_targets_and_seeds_verified=True)
    write_json(out/"execution.json", state)
    print(json.dumps(state,indent=2),flush=True)


def verify_generation(out, baseline):
    """Validate a completed variant against the pilot without retraining it."""
    import numpy as np
    from scripts.audit_scenario_generation import audit, verify_paired_inputs

    current = json.loads((out/"generation/manifest.json").read_text())
    verify_paired_inputs(out / "generation", baseline / "generation")
    for task in current["summaries"]:
        fid,split=task["forecast_id"],task["split"]
        with np.load(out/"generation"/fid/split/"candidates.npz") as actual, np.load(baseline/"generation"/fid/split/"candidates.npz") as expected:
            for name in ("background_id", "target", "condition_source_id"):
                np.testing.assert_array_equal(actual[name],expected[name])
    audit(out/"generation")
    return current


def positive_weight(value):
    weight = float(value)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("condition weight must be finite and positive")
    return weight


def comparison_weights(baseline_weight, weights):
    """Keep the baseline first and schedule only distinct new experiments."""
    baseline_weight = positive_weight(baseline_weight)
    requested = [positive_weight(w) for w in weights]
    if len(set(requested)) != len(requested):
        raise ValueError("duplicate weights")
    variants = [w for w in requested if w != baseline_weight]
    if not variants:
        raise ValueError("at least one weight must differ from the baseline")
    return [baseline_weight, *variants]


def launch_variants(out, baseline, weights, devices, *, deterministic):
    results = {}
    for start in range(0, len(weights), len(devices)):
        running = []
        try:
            for gpu, weight in zip(devices, weights[start:start + len(devices)]):
                name = f"lambda_{str(weight).replace('.', 'p')}"
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
                           "--weight", str(weight), "--out", str(out/name), "--baseline", str(baseline)]
                if deterministic:
                    command.append("--deterministic")
                with (out/f"{name}.log").open("x") as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                running.append((name, process))
                print(f"Started {name} on GPU {gpu}, PID {process.pid}", flush=True)
        finally:
            for name, process in running:
                results[name] = process.wait()
                print(f"Finished {name}: exit {results[name]}", flush=True)
    return results


def run(cli):
    deterministic = getattr(cli, "deterministic", False)
    if cli.worker:
        if deterministic:
            # This CLI worker owns its process. Configure CUDA before the first tensor allocation.
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            import torch
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
        worker(cli)
        return
    out = cli.out.resolve()
    baseline = cli.baseline.resolve()
    manifest = json.loads((baseline/"generation/manifest.json").read_text())
    config = manifest["generator_metadata"]["training_config"]
    weights = comparison_weights(config["lambda_condition"], getattr(cli, "weights", (.2, .5)))
    devices = [gpu.strip() for gpu in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")[:2]]
    if len(set(devices)) != len(devices) or any(gpu in ("", "-1") for gpu in devices):
        raise ValueError("Ablation workers require distinct visible CUDA devices")
    out.mkdir(parents=True, exist_ok=False)
    plan={"status":"running", "created_utc":utcnow(),"weights":weights,
          "baseline":str(baseline),"new_weights":weights[1:],"generator_seed":config["seed"],
          "forecast_seed":manifest["forecast_seed"],"generation_seed":manifest["generation_seed"],
          "training_config":config,
          "checkpoint_selection":"lowest condition MSE on all 231 windows in 2018; no 2019 or event-based selection",
          "comparison_status":"exploratory adaptive ablation; 2019 and event-conditioned baseline diagnostics were already inspected",
          "quality_gates":"unchanged: each R and sigma within 20% of its single target; fivefold candidate cap; max20 per background",
          "scope":"first nominal 21-day windows of three events, E0/E1 plus historical H; no RL"}
    if deterministic:
        plan["deterministic"] = True
    write_json(out/"plan.json",plan)
    results = launch_variants(out, baseline, weights[1:], devices, deterministic=deterministic)
    plan.update(status="training_and_generation_complete" if all(v==0 for v in results.values()) else "failed",
                completed_utc=utcnow(), exit_codes=results)
    write_json(out/"plan.json",plan)
    if any(results.values()):
        raise RuntimeError(f"A variant failed: {results}; see individual logs")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--deterministic", action="store_true",
                        help="require deterministic PyTorch algorithms inside each worker")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weight", type=positive_weight, help="single worker weight")
    group.add_argument("--weights", nargs="+", type=positive_weight, default=[.2, .5],
                       help="weights to compare, including or omitting the existing baseline")
    args = parser.parse_args(argv)
    if args.worker != (args.weight is not None):
        parser.error("--worker and --weight must be used together")
    run(args)


if __name__ == "__main__":
    main()
