"""Replay the N24 hierarchical/SOAP studies with one native endpoint teacher."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

SEEDS = tuple(range(2026111601, 2026111606))
BASE = ("Hierarchical_AR", "Hierarchical_CVAE", "SOAP_CVAE")
FOLLOW = ("soap_length", "soap_beta02", "soap_joint_prior", "soap_moredata", "explicit_ar")
VAL_ARMS = ("radial_ar_val", "radial_cvae_val")
ARMS = BASE + FOLLOW + VAL_ARMS
CORE_AR = "AR_continuous_percentile"
CORE_CVAE = "CVAE_D2_continuous_percentile"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def path_source(a, category, name):
    folders = {
        "base": a.source / "scripts" / "local_latent_20261124",
        "follow": a.source / "scripts" / "soap_training_20261125",
        "dec1": Path(__file__).resolve().parent,
    }
    return folders[category] / name


def model_inputs(a):
    protocol = read(a.core / "protocol.json")
    head = "omat" if a.teacher == "uma" else "omat_pbe"
    if protocol.get("teacher_key", a.teacher) != a.teacher or protocol.get("teacher_head", head) != head:
        raise ValueError("Expected the per-teacher core dataset and native MLIP head")
    parent = Path(protocol["parent"])
    if sha(parent) != protocol["inputs_sha256"][protocol["parent"]]:
        raise ValueError("Bound parent changed")
    a.parent = parent
    a.head = head
    a.label = protocol["label_energy_protocol"]
    if not isinstance(a.label, str) or not a.label:
        raise ValueError("The core protocol must record native endpoint label lineage")
    return protocol


def run_script(a, category, name, *parts, log, soap_cpu=False):
    path = path_source(a, category, name)
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(path), *(str(x) for x in parts)]
    source_env = os.environ.copy()
    source_env["PYTHONPATH"] = os.pathsep.join(
        [str(a.source / "src"), source_env.get("PYTHONPATH", "")])
    if soap_cpu:
        # Exact package overlay used for the original SOAP descriptors.
        dep = a.project / "final_project/runs/hierarchical_soap_20261124/soap_dependencies"
        if not dep.is_dir():
            raise FileNotFoundError(f"Missing original SOAP package overlay: {dep}")
        source_env["PYTHONPATH"] = f"{dep}{os.pathsep}{source_env['PYTHONPATH']}"
        source_env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                          MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    write(log.with_suffix(".command.json"), dict(
        command=command, pythonpath=source_env["PYTHONPATH"], script_sha256=sha(path),
        job=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
    ))
    with log.open("x") as f:
        subprocess.run(command, env=source_env, stdout=f, stderr=subprocess.STDOUT, check=True)


def build_cache(a, root):
    run_script(a, "base", "build_soap_cache.py", "--data", root / "learning.npz", "--parent", a.parent,
               "--output", root / "soap_cache.npz", "--workers", a.workers,
               log=root / "soap_cache.log", soap_cpu=True)


def prepare(a):
    protocol = model_inputs(a)
    prep = read(a.core / "preparation_receipt.json")
    for name, key in (("learning.npz", "data_sha256"), ("requests.json", "requests_sha256"),
                      ("continuous_reference.json", "reference_sha256"), ("protocol.json", "protocol_sha256")):
        if sha(a.core / name) != prep[key]:
            raise ValueError(f"Prepared core input changed: {name}")
    a.out.mkdir(parents=True, exist_ok=False)
    a.base.mkdir()
    a.follow.mkdir()
    for root, arms in ((a.base, BASE), (a.follow, FOLLOW)):
        for filename in ("learning.npz", "requests.json", "continuous_reference.json"):
            shutil.copyfile(a.core / filename, root / filename)
        write(root / "protocol.json", dict(
            status="FROZEN_BEFORE_FITS", teacher=a.teacher, teacher_head=a.head, label_energy_protocol=a.label,
            core_protocol_sha256=prep["protocol_sha256"], dataset_sha256=prep["data_sha256"],
            requests_sha256=prep["requests_sha256"], arms=arms, seeds=SEEDS,
            label_cache=protocol["SEARCH_reference"],
            label_boundary="TRAIN/VAL only for model fitting; prior-window fits are TRAIN only; SEARCH only for scored development readouts.",
            soap_features="Immutable pristine parent, canonical vacancy masks, 390 identical configured SOAP channels; endpoint coordinates supply energy labels only.",
        ))
    run_script(a, "follow", "joint_order.py", "prepare", "--previous", a.core, "--parent", a.parent,
               "--output", a.follow / "layer_order_reference.json", log=a.follow / "layer_order_prepare.log")
    build_cache(a, a.base)
    write(a.out / "prepared.json", dict(
        status="NATIVE_SOAP_BASE_READY", teacher=a.teacher,
        base_cache_sha256=sha(a.base / "soap_cache.npz"),
        order_reference_sha256=sha(a.follow / "layer_order_reference.json"), new_provider_calls=0,
    ))


def expanded(a):
    protocol = model_inputs(a)
    if not (a.out / "prepared.json").is_file():
        raise RuntimeError("Base SOAP data and order reference are not ready")
    core_fit = a.core / "fits" / CORE_AR / str(SEEDS[0])
    if read(core_fit / "summary.json")["optimizer_updates"] != 4000:
        raise ValueError("Expanded SOAP control requires the completed native core seed")
    fitted_ref = core_fit / "continuous_energy_reference.json"
    out = a.follow / "expanded"
    run_script(a, "follow", "expand_training.py", "--data", a.base / "learning.npz",
               "--search", protocol["SEARCH_reference"], "--parent", a.parent,
               "--reference", fitted_ref, "--outer-reference", a.base / "continuous_reference.json",
               "--search-protocol", a.core / "protocol.json", "--output-dir", out,
               "--seed", 2026112501, log=a.follow / "expanded_survey.log")
    build_cache(a, out)
    write(a.out / "expanded_ready.json", dict(status="NATIVE_SOAP_EXPANDED_READY", teacher=a.teacher,
          expanded_cache_sha256=sha(out / "soap_cache.npz"), new_provider_calls=0))


def exact_checkpoint_conditions(a, cfg, seed):
    frozen = read(a.core / "fits" / CORE_AR / str(seed) / "configuration.json")
    for key in ("continuous_energy_reference", "condition_schema", "decoder_context_spec"):
        if cfg[key] != frozen[key]:
            raise ValueError(f"Matched core condition or graph context changed: {key}")
    if (cfg["teacher"], cfg["teacher_head"], cfg["label_energy_protocol"]) != (a.teacher, a.head, a.label):
        raise ValueError("The fit declared a mismatched native endpoint teacher")


def configure_gpu():
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Choose one visible GPU in each training/readout process")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def fit(a):
    model_inputs(a)
    configure_gpu()
    from cathode_cvae.learning.generate_mask import load_model
    import remaining_study
    import study

    seed, arm = a.seed, a.arm
    soap_args = SimpleNamespace(run=a.follow, previous=a.core, soap_study=a.base, parent=a.parent)
    if arm in VAL_ARMS:
        method = CORE_AR if arm == "radial_ar_val" else CORE_CVAE
        out = a.core / "fits" / method / str(seed)
        study.generate(soap_args, arm, seed, out / "best_validation_beta_0p1.pt")
        return
    if not (a.out / "prepared.json").is_file():
        raise RuntimeError("Prepare native SOAP suite before training")
    root = a.base if arm in BASE else a.follow
    inputs = (a.follow / "expanded" if arm == "soap_moredata" else a.base)
    core_fit = a.core / "fits" / CORE_AR / str(seed)
    if read(core_fit / "summary.json")["optimizer_updates"] != 4000:
        raise ValueError("Require complete native matched AR baseline before SOAP/hierarchy")
    if arm in FOLLOW:
        checkpoint = a.base / "fits/SOAP_CVAE" / str(seed)
        if read(checkpoint / "summary.json")["optimizer_updates"] != 4000:
            raise ValueError("Require a complete native base SOAP for this recipe comparison")
        ref_or_schema = checkpoint
    else:
        ref_or_schema = core_fit
    if arm == "soap_moredata" and not (a.out / "expanded_ready.json").is_file():
        raise RuntimeError("Prepare native expanded SOAP cache before expanded fitting")
    ar = arm in ("Hierarchical_AR", "explicit_ar")
    expected = 6000 if arm == "soap_length" else 4000
    out = root / "fits" / arm / str(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "cathode_cvae.learning.train_mask",
               "--data", str(inputs / "learning.npz"), "--parent", str(a.parent),
               "--output-dir", str(out), "--kind", "ar_baseline" if ar else "ar_cvae",
               "--condition-mode", "continuous_percentile",
               "--continuous-energy-reference-in", str(ref_or_schema / "continuous_energy_reference.json"),
               "--condition-schema-in", str(ref_or_schema / "condition_schema.json"),
               "--latent-dim", "2", "--encoder", "dense" if ar else "graph",
               "--graph-context", "--context-kernel-mode", "radial_shells", "--remaining-count-features",
               "--max-updates", str(expected), "--epochs", "10000", "--minimum-epochs", "10000",
               "--patience", "10000", "--batch-size", "512", "--validation-samples", "2", "--hidden-dim", "64",
               "--seed", str(seed), "--beta-final", "0.2" if arm == "soap_beta02" else "0.1",
               "--beta-schedule", "reference_updates", "--device", "cuda", "--threads", "4",
               "--max-seconds", "900", "--teacher", a.teacher, "--teacher-head", a.head,
               "--energy-target", "endpoint", "--label-energy-protocol", a.label,
               "--proposal-geometry-protocol", "pristine-derived deletion masks; no generated coordinates"]
    if arm in ("Hierarchical_AR", "Hierarchical_CVAE"):
        command.append("--coarse-layer-decoder")
    elif arm == "explicit_ar":
        command.extend(("--layer-order-reference-in", str(a.follow / "layer_order_reference.json")))
    else:
        command.extend(("--soap-cache", str(inputs / "soap_cache.npz")))
    if arm == "soap_length":
        command.extend(("--snapshot-update", "4000"))
    if arm == "soap_joint_prior":
        command.append("--conditional-prior")

    started = time.monotonic()
    write(out.parent / f"{seed}_command.json", command)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(a.source / "src"), env.get("PYTHONPATH", "")))
    with (out.parent / f"{seed}.log").open("x") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = read(out / "summary.json")
    if summary["status"] != "FIT_COMPLETE" or summary["optimizer_updates"] != expected:
        raise RuntimeError(f"Incomplete native fit: {out}")
    exact_checkpoint_conditions(a, read(out / "configuration.json"), seed)
    write(out.parent / f"{seed}_fit_receipt.json", dict(
        arm=arm, seed=seed, summary=summary, wall_seconds=time.monotonic() - started,
        allocation=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
    ))
    if arm in BASE:
        model, cfg = load_model(out / "last_update.pt", "cuda")
        remaining_study.generate(a.base, a.core, model, cfg, arm, seed, a.parent)
    elif arm == "soap_length":
        study.generate(soap_args, "soap_4000", seed, out / "update_4000.pt")
        study.generate(soap_args, "soap_6000", seed, out / "last_update.pt")
    elif arm != "explicit_ar":
        study.generate(soap_args, arm, seed, out / "last_update.pt")


def readout(a):
    model_inputs(a)
    configure_gpu()
    common = ("--previous", a.core)
    base, follow = a.base, a.follow
    if a.phase in ("base", "all"):
        run_script(a, "base", "analyse_comparison.py", *common, "--run", base,
                   "--remaining-study", log=base / "analysis.log")
        run_script(a, "base", "latent_intervention.py", *common, "--fits", base, "--parent", a.parent,
                   "--remaining-study", "--output", base / "interventions", log=base / "interventions.log")
        run_script(a, "base", "layer_plan_readout.py", *common, "--run", base, "--parent", a.parent,
                   "--output", base / "layer_plans", log=base / "layer_plans.log")
        run_script(a, "base", "posterior_swap_readout.py", *common, "--run", base,
                   "--output", base / "posterior_swap", log=base / "posterior_swap.log")
        run_script(a, "base", "plot_intervention.py", "--primary", base / "interventions",
                   "--output", base / "latent_interventions.pdf", log=base / "plot_interventions.log")
        write(base / "readout_receipt.json", dict(status="BASE_READOUT_COMPLETE", teacher=a.teacher,
              outputs=[str(base / x) for x in ("analysis", "interventions", "layer_plans", "posterior_swap")]))
    if a.phase in ("followup", "all"):
        if not (base / "readout_receipt.json").is_file():
            raise RuntimeError("Frozen prior readout needs the completed basic TRAIN interventions")
        conventions = (*common, "--run", follow, "--soap-study", base)
        run_script(a, "follow", "frozen_prior.py", *conventions, "--output", follow / "frozen_prior",
                   log=follow / "frozen_prior.log")
        run_script(a, "follow", "scoring.py", *conventions, "--output", follow / "scoring",
                   log=follow / "scoring.log")
        run_script(a, "follow", "latent_retention.py", *conventions, "--output", follow / "latent_retention",
                   log=follow / "latent_retention.log")
        run_script(a, "follow", "joint_order.py", "run", *common, "--parent", a.parent,
                   "--run", follow, "--soap-fits", base / "fits" / "SOAP_CVAE",
                   "--soap-cache", base / "soap_cache.npz", "--output", follow / "joint_order",
                   log=follow / "joint_order.log")
        run_script(a, "dec1", "calibrated_joint.py", *common, "--source", a.source, "--prior-run", follow,
                   "--output", follow / "calibrated_joint", log=follow / "calibrated_joint.log")
        write(follow / "readout_receipt.json", dict(status="FOLLOWUP_READOUT_COMPLETE", teacher=a.teacher,
              outputs=[str(follow / x) for x in ("frozen_prior", "scoring", "latent_retention", "joint_order",
                                                 "calibrated_joint")]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("core", "out", "source"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--teacher", required=True, choices=("uma", "mace"))
    mode = parser.add_subparsers(dest="stage", required=True)
    for name in ("prepare", "expanded"):
        mode.add_parser(name).add_argument("--workers", type=int, default=8)
    fit_cli = mode.add_parser("fit")
    fit_cli.add_argument("--arm", choices=ARMS, required=True)
    fit_cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    mode.add_parser("readout").add_argument("--phase", choices=("base", "followup", "all"), default="all")
    a = parser.parse_args()
    for name in ("core", "out", "source"):
        setattr(a, name, getattr(a, name).resolve())
    a.project = Path(__file__).resolve().parents[3]
    a.base, a.follow = a.out / "hierarchical", a.out / "followup"
    sys.path[:0] = [str(a.source / "src"), str(a.source / "scripts/soap_training_20261125"),
                    str(a.source / "scripts/local_latent_20261124")]
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    if a.stage in ("prepare", "expanded") and (a.workers < 1 or
            (hasattr(os, "sched_getaffinity") and a.workers > len(os.sched_getaffinity(0)))):
        raise ValueError("SOAP workers must fit the step's assigned CPUs")
    {"prepare": prepare, "expanded": expanded, "fit": fit, "readout": readout}[a.stage](a)


if __name__ == "__main__":
    main()
