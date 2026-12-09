"""Fit the matched local models and evaluate their frozen N24 proposal streams."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from cathode_cvae.runtime import require_compute_allocation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--lane", type=int, choices=(0, 1), required=True)
    parser.add_argument("--follow-up", action="store_true")
    args = parser.parse_args()
    require_compute_allocation()
    import torch

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each lane needs exactly one visible GPU")
    from cathode_cvae.learning.generate_mask import load_model

    scripts = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "prior_comparison", scripts / "energy_aware_20261116/learning/run_comparison.py"
    )
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    previous = args.previous
    run = args.run
    prefix = "free_nats" if args.follow_up else "primary"
    fit_receipts = []
    launch = dict(job=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
                  gpu=torch.cuda.get_device_name(0), lane=args.lane, started=time.time(),
                  source_sha256=compare.digest(__file__))
    compare.write(run / f"{prefix}_lane{args.lane}_launch.json", launch)
    new_methods = {"Local_AR": ("ar_baseline", "dense"), "Local_CVAE": ("ar_cvae", "graph")}
    if args.follow_up:
        new_methods = {"Local_Free_Nats": ("ar_cvae", "graph")}
    seeds = list(range(2026111601, 2026111606))
    tasks = [(method, seed) for seed in seeds for method in new_methods]
    if len(new_methods) == 2:
        # Alternate assignment of the slower CVAE to balance the lanes.
        tasks = [(method, seed) for index, seed in enumerate(seeds)
                 for method in list(new_methods)[::1 if index % 2 == 0 else -1]]
    for method, seed in tasks[args.lane::2]:
        kind, encoder = new_methods[method]
        out = run / "fits" / method / str(seed)
        if out.exists():
            raise FileExistsError(f"Preserve the existing attempt at {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "cathode_cvae.learning.train_mask",
               "--data", str(run / "learning.npz"), "--parent", str(compare.PARENT),
               "--output-dir", str(out), "--kind", kind, "--condition-mode", "continuous_percentile",
               "--latent-dim", "2", "--encoder", encoder, "--graph-context",
               "--context-kernel-mode", "radial_shells", "--remaining-count-features", "--local-decoder",
               "--max-updates", "4000", "--epochs", "10000", "--minimum-epochs", "10000",
               "--patience", "10000", "--batch-size", "512", "--validation-samples", "2",
               "--hidden-dim", "64", "--seed", str(seed), "--beta-final", "0.1",
               "--beta-schedule", "reference_updates", "--device", "cuda", "--threads", "4",
               "--max-seconds", "600", "--teacher", "uma", "--teacher-head", "omat",
               "--energy-target", "endpoint",
               "--label-energy-protocol", "frozen MACE fixed-cell endpoints; frozen UMA-S-1.2.1 omat canonical energies",
               "--proposal-geometry-protocol", "pristine-derived deletion masks; no generated coordinates"]
        if args.follow_up:
            cmd.extend(["--free-nats", "0.1"])
        compare.write(out.parent / f"{seed}_command.json", cmd)
        before = time.perf_counter()
        print(method, seed, "training", flush=True)
        with (out.parent / f"{seed}.log").open("x") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        receipt = compare.read(out / "summary.json")
        if receipt["status"] != "FIT_COMPLETE" or receipt["optimizer_updates"] != 4000:
            raise RuntimeError(f"A short fit is ineligible: {out}")
        model, cfg = load_model(out / "last_update.pt", "cuda")
        old_method = "CVAE_D2_continuous_percentile" if model.has_latent else "AR_continuous_percentile"
        old_cfg = compare.read(previous / "fits" / old_method / str(seed) / "configuration.json")
        for key in ("continuous_energy_reference", "condition_schema", "decoder_context_spec"):
            if cfg[key] != old_cfg[key]:
                raise ValueError(f"Mismatched frozen input convention: {key}")
        compare.generate(run, model, cfg, method, seed)
        fit_receipts.append(dict(method=method, seed=seed, elapsed_seconds=time.perf_counter() - before,
                                 summary=receipt))
        del model
        torch.cuda.empty_cache()
    compare.write(run / f"{prefix}_lane{args.lane}_complete.json",
                  dict(status="COMPLETE", launch=launch, wall_seconds=time.time()-launch["started"],
                       fits=fit_receipts))


if __name__ == "__main__":
    main()
