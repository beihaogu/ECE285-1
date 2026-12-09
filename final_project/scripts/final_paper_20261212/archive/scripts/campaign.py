#!/usr/bin/env python3
"""Plan and execute the paired native-label reruns on assigned Slurm workers."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


RUN = Path(__file__).resolve().parents[1]
SCRIPTS = RUN / "scripts"
SOURCE = RUN / "source_project"
MANIFEST = RUN / "campaign.json"
STATE = RUN / "receipts" / "tasks"
SEEDS = tuple(range(2026111601, 2026111606))
CORE = (
    "AR_multibin", "AR_continuous_energy", "AR_continuous_percentile",
    "CVAE_D2_multibin", "CVAE_D2_continuous_energy", "CVAE_D2_continuous_percentile",
)
LOCAL = ("Local_AR", "Local_CVAE", "Local_Free_Nats")
SOAP_BASE = ("SOAP_CVAE", "Hierarchical_AR", "Hierarchical_CVAE")
SOAP_EXTRA = ("soap_length", "soap_beta02", "soap_moredata", "soap_joint_prior", "explicit_ar")


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def roster() -> list[dict]:
    tasks = []
    for teacher in ("uma", "mace"):
        folder = RUN / teacher
        core, soap = folder / "core", folder / "soap"
        local, denoiser = folder / "local", folder / "denoiser"

        def task(name, device, argv, after=(), updates=0):
            tasks.append({
                "id": f"{teacher}.{name}",
                "teacher": teacher,
                "device": device,
                "argv": [sys.executable, *map(str, argv)],
                "after": [f"{teacher}.{parent}" for parent in after],
                "updates": updates,
            })
            return name

        def core_command(action, *args):
            return [SCRIPTS / "native_core.py", action, "--root", core, *args]

        def soap_command(action, *args):
            return [
                SCRIPTS / "soap_native.py", "--core", core, "--out", soap,
                "--source", SOURCE, "--teacher", teacher, action, *args,
            ]

        task("prepare", "cpu", core_command("prepare", "--teacher", teacher))
        task("soap_prepare", "cpu", soap_command("prepare"), ["prepare"])
        core_fits = []
        for seed in SEEDS:
            for family in CORE:
                core_fits.append(task(
                    f"{family}.{seed}", "gpu", core_command("fit", "--family", family, "--seed", seed),
                    ["prepare"], 4000,
                ))
        controls = [
            task(f"controls.{seed}", "gpu", core_command("controls", "--seed", seed), ["prepare"])
            for seed in SEEDS
        ]
        task("core_score", "cpu", core_command("score"), [*core_fits, *controls])
        task("frozen_replay", "cpu", core_command("replay"), ["prepare"])

        task("soap_expanded", "cpu", soap_command("expanded"), [
            "soap_prepare", f"AR_continuous_percentile.{SEEDS[0]}",
        ])
        soap_fits = []
        generation_fits = []
        for seed in SEEDS:
            for family in SOAP_BASE:
                soap_fits.append(task(
                    f"{family}.{seed}", "gpu", soap_command("fit", "--arm", family, "--seed", seed),
                    ["soap_prepare", f"AR_continuous_percentile.{seed}"], 4000,
                ))
            for family in SOAP_EXTRA:
                dependencies = [f"SOAP_CVAE.{seed}"]
                if family == "soap_moredata":
                    dependencies.append("soap_expanded")
                soap_fits.append(task(
                    f"{family}.{seed}", "gpu", soap_command("fit", "--arm", family, "--seed", seed),
                    dependencies, 6000 if family == "soap_length" else 4000,
                ))
            for family, radial in (
                ("radial_ar_val", "AR_continuous_percentile"),
                ("radial_cvae_val", "CVAE_D2_continuous_percentile"),
            ):
                soap_fits.append(task(
                    f"{family}.{seed}", "gpu", soap_command("fit", "--arm", family, "--seed", seed),
                    [f"{radial}.{seed}", f"SOAP_CVAE.{seed}"],
                ))
            for family in LOCAL:
                baseline = "AR_continuous_percentile" if family == "Local_AR" else "CVAE_D2_continuous_percentile"
                generation_fits.append(task(
                    f"{family}.{seed}", "gpu", [
                        SCRIPTS / "native_local.py", "--inputs", core, "--run", local,
                        "--method", family, "--seed", seed,
                    ], [f"{baseline}.{seed}"], 4000,
                ))
            if seed in SEEDS[:3]:
                generation_fits.append(task(
                    f"Denoiser.{seed}", "gpu", [
                        SCRIPTS / "native_denoiser.py", "--inputs", core, "--run", denoiser,
                        "--seed", seed,
                    ], [f"AR_continuous_percentile.{seed}"], 4000,
                ))
        task("soap_readout", "gpu", soap_command("readout", "--phase", "all"), ["core_score", *soap_fits])
        task("generation_readout", "cpu", [
            SCRIPTS / "native_generation_analysis.py", "--inputs", core, "--local", local,
            "--denoiser", denoiser, "--output", folder / "generation_analysis",
        ], ["core_score", *generation_fits])
        for name, option in (("latent_interventions", "--require-ar"), ("latent_free_nats", "--free-nats")):
            task(name, "gpu", [
                SOURCE / "scripts/local_latent_20261124/latent_intervention.py",
                "--previous", core, "--fits", local, "--parent", core / "parent.npz",
                option, "--output", local / name,
            ], ["core_score", *generation_fits])
        for name in ("latent_intervention", "latent_energy_skill"):
            source = SOURCE / "scripts/energy_aware_20261116/learning" / f"{name}.py"
            preparation = task(f"{name}_prepare", "cpu", [
                source, "--learning-root", core, "--stage", "prepare",
            ], ["core_score"])
            task(f"{name}_run", "gpu", [
                source, "--learning-root", core, "--stage", "run",
            ], [preparation])
    midpoint = len(tasks) // 2
    return [task for pair in zip(tasks[:midpoint], tasks[midpoint:], strict=True) for task in pair]


def freeze() -> None:
    if MANIFEST.exists():
        raise SystemExit(f"Already frozen: {MANIFEST}")
    tasks = roster()
    identities = {task["id"] for task in tasks}
    if len(identities) != len(tasks):
        raise ValueError("Duplicate task identities")
    for task in tasks:
        if not set(task["after"]) <= identities or not Path(task["argv"][1]).is_file():
            raise ValueError(f"Missing script or dependency for {task['id']}")
    fits = [task for task in tasks if task["updates"]]
    if len(fits) != 176 or sum(task["updates"] for task in fits) != 724000:
        raise ValueError("Unexpected training budget")
    source_files = [
        path for root in (SCRIPTS, SOURCE) for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in {".py", ".sh"}
    ]
    hashes = {str(path.relative_to(RUN)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
    write_json(MANIFEST, {
        "status": "FROZEN_BEFORE_NATIVE_TRAINING",
        "account": "m4600_g",
        "fits": len(fits),
        "optimizer_updates": sum(task["updates"] for task in fits),
        "source_sha256": hashes,
        "tasks": tasks,
    })


def status_for(identity: str) -> str:
    directory = STATE / identity
    outcome = directory / "outcome.json"
    if outcome.exists():
        return json.loads(outcome.read_text())["status"]
    if directory.is_dir():
        return "running"
    return "pending"


def claim(tasks: list[dict], device: str, lane: str) -> tuple[dict | None, bool]:
    STATE.mkdir(exist_ok=True)
    status = {task["id"]: status_for(task["id"]) for task in tasks}
    for task in tasks:
        if task["device"] != device or status[task["id"]] != "pending":
            continue
        blocked = any(status[parent] in {"failed", "blocked"} for parent in task["after"])
        ready = all(status[parent] == "complete" for parent in task["after"])
        if not (blocked or ready):
            continue
        directory = STATE / task["id"]
        # CFS supports exclusive directory creation, but rejects flock.
        # A completed dependency can never be rewritten by a running worker.
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        if blocked:
            write_json(directory / "outcome.json", {"status": "blocked", "after": task["after"]})
            continue
        write_json(directory / "started.json", {
            "utc_epoch": time.time(), "lane": lane, "hostname": socket.gethostname(),
            "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "argv": task["argv"],
        })
        return task, True
    any_remaining = any(
        task["device"] == device and status[task["id"]] in {"pending", "running"}
        for task in tasks
    )
    return None, any_remaining


def worker(device: str, lane: str) -> int:
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
        raise SystemExit("Run campaign workers inside an allocated Slurm step")
    tasks = json.loads(MANIFEST.read_text())["tasks"]
    while True:
        if (RUN / "stop_claiming").exists():
            return 0
        task, remaining = claim(tasks, device, lane)
        if task is None:
            if not remaining:
                return int(any(
                    task["device"] == device and status_for(task["id"]) in {"failed", "blocked"}
                    for task in tasks
                ))
            time.sleep(4)
            continue
        identity = task["id"]
        print(f"START {identity}", flush=True)
        directory = STATE / identity
        start = time.monotonic()
        env = {
            **os.environ, "PYTHONPATH": str(SOURCE / "src"),
            "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
            "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg",
        }
        with (directory / "run.log").open("x") as log:
            try:
                result = subprocess.run(task["argv"], cwd=RUN, env=env, stdout=log, stderr=subprocess.STDOUT)
                code = result.returncode
            except OSError as exc:
                print(str(exc), file=log)
                code = 125
        write_json(directory / "outcome.json", {
            "status": "complete" if code == 0 else "failed",
            "exit_code": code, "elapsed_seconds": time.monotonic() - start,
            "job_id": os.environ.get("SLURM_JOB_ID"), "device": device,
        })
        print(f"END {identity} {code}", flush=True)


def summary() -> None:
    from collections import Counter

    tasks = json.loads(MANIFEST.read_text())["tasks"]
    for teacher in ("uma", "mace"):
        group = [task for task in tasks if task["teacher"] == teacher]
        print(teacher, "fits", dict(Counter(status_for(task["id"]) for task in group if task["updates"])))
        print(teacher, "other", dict(Counter(status_for(task["id"]) for task in group if not task["updates"])))
    for task in tasks:
        if status_for(task["id"]) in {"failed", "running"}:
            print(task["id"], status_for(task["id"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("freeze")
    commands.add_parser("status")
    run = commands.add_parser("worker")
    run.add_argument("--device", choices=("cpu", "gpu"), required=True)
    run.add_argument("--lane", required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "status":
        summary()
    else:
        sys.exit(worker(args.device, args.lane))


if __name__ == "__main__":
    main()
