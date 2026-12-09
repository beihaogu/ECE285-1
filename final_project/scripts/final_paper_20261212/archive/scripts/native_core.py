"""Train native-endpoint N24 generators on inherited orbits in new run roots."""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import time
import subprocess
import os
from pathlib import Path

import numpy as np

from cathode_cvae.conditions import classify, fit_schema
from cathode_cvae.continuous_energy import fit_reference, quantiles
from cathode_cvae.runtime import require_compute_allocation


SCRATCH = Path(__file__).resolve().parents[1]
PROJECT = SCRATCH.parents[1]
RUNS = PROJECT / "final_project/runs"
BASE = RUNS / "energy_aware_20261116/learning"
ENUM = RUNS / "enumerable_20261114"
SOURCE = SCRATCH / "source_project/scripts/energy_aware_20261116/learning"
LABELS = {
    "uma": ("UMA_final_eV", "omat", "UMA-S-1.2.1/omat"),
    "mace": ("MACE_final_eV", "omat_pbe", "MACE-MH-1/omat_pbe"),
}
MODES = ("multibin", "continuous_energy", "continuous_percentile")
FAMILIES = tuple(f"{model}_{mode}" for model in ("AR", "CVAE_D2") for mode in MODES)
CONTROLS = ("uniform_fixed_count", "training_interval_one_swap")
SEEDS = tuple(range(2026111601, 2026111606))
SHAPE = (10496, 24)
ATOMS = 84


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return Path(path).read_text()


def load_json(path):
    return json.loads(read(path))


def write(path, content):
    with Path(path).open("x") as handle:
        json.dump(content, handle, indent=2, allow_nan=False)
        handle.write("\n")


def load_archive(path):
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def stage_source():
    previous = load_json(BASE / "protocol.json")
    paths = {name: Path(previous[name]) for name in ("parent", "catalogue", "roles", "SEARCH_reference", "VAL_reference")}
    for p in paths.values():
        if digest(p) != previous["inputs_sha256"][str(p)]:
            raise ValueError(f"Inherited input hash differs: {p}")
    receipt = load_json(BASE / "preparation_receipt.json")
    for path, key in [(BASE / "protocol.json", "protocol_sha256"), (BASE / "learning.npz", "data_sha256")]:
        if digest(path) != receipt[key]:
            raise ValueError(f"Inherited learning lineage differs: {path}")
    return previous, paths


def native_energies(ids, roles, column):
    """Stream the CSV and discard every protected row before parsing energy."""
    source = ENUM / "reference/half_reference_analysis_v3/reference_rows.csv"
    allowed = {sid for sid, role in zip(ids, roles) if role in ("search", "val")}
    known = set(ids.tolist())
    values = {}
    encountered = set()
    with source.open(newline="") as handle:
        header = next(csv.reader([handle.readline()]))
        field = header.index(column)
        if header[0] != "structure_id":
            raise ValueError("Endpoint table no longer has structure ID as its first field")
        for raw in handle:
            sid = raw.partition(",")[0]
            if sid not in known or sid in encountered:
                raise ValueError(f"Duplicate or foreign endpoint row: {sid}")
            encountered.add(sid)
            if sid in allowed:
                values[sid] = float(next(csv.reader([raw]))[field])
    if encountered != known or values.keys() != allowed or not np.isfinite([*values.values()]).all():
        raise ValueError("Endpoint table does not cover the frozen SEARCH/VAL identities")
    return source, values


def prepare(root, teacher):
    previous, paths = stage_source()
    catalogue = load_archive(paths["catalogue"])
    role_data = load_archive(paths["roles"])
    ids = catalogue["structure_ids"].astype(str)
    roles = role_data["role"].astype(str)
    if (not np.array_equal(ids, role_data["structure_ids"].astype(str))
            or catalogue["occupancy"].shape != SHAPE
            or not np.all(catalogue["occupancy"].sum(axis=1) == 12)
            or tuple(np.count_nonzero(roles == x) for x in ("search", "val", "test")) != (9856, 128, 512)):
        raise ValueError("Unexpected frozen half-lithiation catalogue identities or roles")

    original = load_archive(BASE / "learning.npz")
    order = original["structure_ids"].astype(str)
    mask = original["split"].astype(str)
    if (order[mask == "train"].tolist() != previous["train_ids"]
            or order[mask == "val"].tolist() != previous["val_ids"]
            or len(order) != 2176 or len(set(order)) != len(order)
            or set(mask.tolist()) != {"train", "val"}):
        raise ValueError("Original learning cohort differs from its frozen protocol")
    idx_by_id = {sid: k for k, sid in enumerate(ids)}
    idx = np.array([idx_by_id[sid] for sid in order])
    if (not np.array_equal(roles[idx], np.where(mask == "train", "search", "val"))
            or not np.array_equal(catalogue["occupancy"][idx], original["occupancy"])
            or not np.array_equal(catalogue["multiplicity"][idx], original["multiplicity"])):
        raise ValueError("Learning masks crossed frozen roles or changed parent identity")

    column, head, model = LABELS[teacher]
    source, energies = native_energies(ids, roles, column)
    geometry = f"Frozen {model} fixed-cell endpoints, evaluated by the same frozen {model} checkpoint"
    e_rows = np.array([energies[sid] for sid in order], dtype=np.float64) / ATOMS
    root.mkdir(parents=True, exist_ok=False)
    (root / "parent.npz").symlink_to(paths["parent"])
    np.savez_compressed(root / "learning.npz", **(original | {"energy_eV_atom": e_rows}))

    def save_role(role, dest):
        sel = roles == role
        selected = ids[sel]
        np.savez_compressed(dest, structure_ids=selected, role=roles[sel],
                            occupancy=catalogue["occupancy"][sel],
                            canonical_vacancy_codes=catalogue["canonical_vacancy_codes"][sel],
                            multiplicity=catalogue["multiplicity"][sel],
                            energy_eV=np.array([energies[sid] for sid in selected]),
                            n_atoms=np.full(len(selected), ATOMS, dtype=np.int16),
                            parent_sha256=original["parent_sha256"])

    search = root / "SEARCH_reference.npz"
    val = root / "VAL_reference.npz"
    save_role("search", search)
    save_role("val", val)
    protocol = previous | dict(
        status="FROZEN_NATIVE_ENDPOINT_PROTOCOL", teacher=model,
        native_teacher_key=teacher, native_teacher_head=head, teacher_key=teacher, teacher_head=head,
        energy_label_column=column,
        label_energy_protocol=geometry,
        geometry_scope=geometry + "; generated masks are initial deletion geometries",
        SEARCH_reference=str(search), VAL_reference=str(val), all_fit_seeds=list(SEEDS),
        source_sha256=digest(__file__),
        inputs_sha256={str(p): digest(p) for p in [paths["parent"], paths["catalogue"], paths["roles"], search, val]},
        archived_protocol_sha256=digest(BASE / "protocol.json"),
        full_source_identity=dict(path=str(source), sha256=digest(source), energy_column=column),
        assessment_policy="SEARCH-only development readout after native proposals freeze",
        evaluation="Previously evaluated SEARCH-only energy catalogue, no TEST numeric labels parsed or staged",
    )
    write(root / "protocol.json", protocol)
    extension = load_json(BASE / "extension_protocol.json") | {
        "primary_protocol_sha256": digest(root / "protocol.json"),
        "reason": "Preserve both additional seeds from the original five-fit benchmark in this preregistered native replication",
    }
    write(root / "extension_protocol.json", extension)
    reference = fit_reference(original["n_target"], e_rows, mask, n_sites=24, provenance=dict(
        parent_sha256=digest(paths["parent"]), survey_measure="uniform orbits",
        training_ids_sha256=hashlib.sha256("\n".join(previous["train_ids"]).encode()).hexdigest()))
    schema = fit_schema(original["n_target"], e_rows, mask, n_sites=24)
    requests = []
    for index in range(9):
        low, high = index / 9, (index + 1) / 9
        mid = (low + high) / 2
        target = float(quantiles(reference, 12, mid))
        requests.append(dict(index=index, q_low=low, q_high=high, q_mid=mid,
                             lower_eV_atom=None if index == 0 else float(quantiles(reference, 12, low)),
                             upper_eV_atom=None if index == 8 else float(quantiles(reference, 12, high)),
                             target_eV_atom=target, coarse_bin=str(classify(schema, 12, target).item())))
    write(root / "continuous_reference.json", reference)
    write(root / "requests.json", requests)
    write(root / "analysis_specification.json", load_json(BASE / "analysis_specification.json"))
    write(root / "preparation_receipt.json", dict(
        status="PREPARED", created_unix=time.time(), protocol_sha256=digest(root / "protocol.json"),
        data_sha256=digest(root / "learning.npz"), reference_sha256=digest(root / "continuous_reference.json"),
        requests_sha256=digest(root / "requests.json"), train_rows=2048, val_rows=128,
        search_rows=9856, sealed_TEST_labels_read=0, sealed_TEST_rows_skipped_before_numeric_parse=512,
        search_sha256=digest(search), val_sha256=digest(val)))
    print(f"Prepared {teacher} native endpoint TRAIN=2048 VAL=128 SEARCH=9856 at {root}", flush=True)


def stage_check(root):
    protocol, receipt = load_json(root / "protocol.json"), load_json(root / "preparation_receipt.json")
    for name, field in [("protocol.json", "protocol_sha256"), ("learning.npz", "data_sha256"),
                        ("continuous_reference.json", "reference_sha256"), ("requests.json", "requests_sha256")]:
        if digest(root / name) != receipt[field]:
            raise ValueError(f"Frozen native input changed: {name}")
    return protocol


def setup_sampler(root):
    require_compute_allocation()
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Core benchmark requires one visible GPU per worker")
    spec = importlib.util.spec_from_file_location("archived_core_generator", SOURCE / "run_comparison.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PARENT = (root / "parent.npz").resolve()
    return module


def generate(root, module, family, seed, model=None, config=None):
    p = root / "proposals" / family / f"{seed}.npz"
    if p.exists():
        if load_json(p.with_suffix(".json"))["proposal_sha256"] != digest(p):
            raise ValueError("Pre-existing proposal lacks a matching receipt")
    else:
        module.generate(root, model, config, family, seed)
    record = load_json(p.with_suffix(".json"))
    corresponding = load_json(BASE / "proposals" / family / f"{seed}.json")
    if record["uniform_stream_sha256"] != corresponding["uniform_stream_sha256"]:
        raise ValueError("Native arm does not share the archived per-site random streams")
    if family == "uniform_fixed_count":
        historical = BASE / "proposals" / family / f"{seed}.npz"
        with np.load(p, allow_pickle=False) as actual, np.load(historical, allow_pickle=False) as archived:
            if set(actual.files) != set(archived.files) or not all(
                np.array_equal(actual[key], archived[key]) for key in archived.files
            ):
                raise ValueError("Uniform masks differ even though their sample law is label-independent")


def fit(root, family, seed):
    protocol = stage_check(root)
    module = setup_sampler(root)
    from cathode_cvae.learning.generate_mask import load_model
    is_ar = family.startswith("AR_")
    mode = family.removeprefix("AR_" if is_ar else "CVAE_D2_")
    kind = "ar_baseline" if is_ar else "ar_cvae"
    out = root / "fits" / family / str(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "cathode_cvae.learning.train_mask", "--data", str(root / "learning.npz"),
               "--parent", protocol["parent"], "--output-dir", str(out), "--kind", kind, "--condition-mode", mode,
               "--latent-dim", "2", "--encoder", "dense" if is_ar else "graph", "--graph-context",
               "--context-kernel-mode", "radial_shells", "--remaining-count-features", "--max-updates", "4000",
               "--epochs", "10000", "--minimum-epochs", "10000", "--patience", "10000", "--batch-size", "512",
               "--validation-samples", "2", "--hidden-dim", "64", "--seed", str(seed), "--beta-final", ".1",
               "--beta-schedule", "reference_updates", "--device", "cuda", "--threads", "4",
               "--max-seconds", "900", "--teacher", protocol["native_teacher_key"],
               "--teacher-head", protocol["native_teacher_head"], "--energy-target", "endpoint",
               "--label-energy-protocol", protocol["label_energy_protocol"],
               "--proposal-geometry-protocol", "pristine-derived deletion masks; no generated coordinates"]
    if not (out / "summary.json").is_file():
        if out.exists():
            raise FileExistsError(f"Incomplete fit preserved at {out}")
        started = time.monotonic()
        with (out.parent / f"{seed}.log").open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        write(out.parent / f"{seed}.command.json", dict(
            command=command, returncode=result.returncode, elapsed_seconds=time.monotonic() - started,
            job=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID")))
        result.check_returncode()
    summary = load_json(out / "summary.json")
    if summary["optimizer_updates"] != 4000:
        raise ValueError(f"Incomplete core fit: {out}")
    model, config = load_model(out / "last_update.pt", "cuda")
    generate(root, module, family, seed, model, config)
    print(f"Native {protocol['native_teacher_key']} {family} {seed} complete", flush=True)


def controls(root, seed):
    stage_check(root)
    module = setup_sampler(root)
    for family in CONTROLS:
        generate(root, module, family, seed)


def score(root):
    protocol = stage_check(root)
    require_compute_allocation()
    complete = root / "generation_complete.json"
    if not complete.exists():
        fit_rows = []
        for family in FAMILIES + CONTROLS:
            for seed in SEEDS:
                proposal = root / "proposals" / family / f"{seed}.npz"
                sidecar = load_json(proposal.with_suffix(".json"))
                if sidecar["proposal_sha256"] != digest(proposal) or sidecar["condition_requests_sha256"] != digest(root / "requests.json"):
                    raise ValueError(f"Proposal provenance differs: {proposal}")
                if family in FAMILIES:
                    fit_rows.append(dict(method=family, seed=seed, checkpoint_sha256=sidecar["checkpoint_sha256"]))
        write(complete, dict(status="COMPLETE_FROZEN_BEFORE_EVALUATION", created_unix=time.time(), fits=fit_rows,
                             sealed_TEST_labels_read=0, protocol_sha256=digest(root / "protocol.json")))
        write(root / "extension_generation_complete.json", dict(
            status="COMPLETE_FROZEN_BEFORE_EVALUATION", fit_seeds=list(SEEDS[3:]),
            sealed_TEST_labels_read=0, protocol_sha256=digest(root / "protocol.json")))
    subprocess.run([sys.executable, str(SOURCE / "analyse_comparison.py"), "--root", str(root)], check=True)
    print(f"Scored {protocol['native_teacher_key']} native core", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "fit", "controls", "score", "replay"):
        command = sub.add_parser(action)
        command.add_argument("--root", type=Path, required=True)
        if action == "prepare":
            command.add_argument("--teacher", choices=LABELS, required=True)
        if action == "fit":
            command.add_argument("--family", choices=FAMILIES, required=True)
        if action in ("fit", "controls"):
            command.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(SCRATCH) or root == SCRATCH:
        parser.error("Write only under the native-endpoint scratch directory")
    if args.action == "prepare":
        prepare(root, args.teacher)
    elif args.action == "fit":
        fit(root, args.family, args.seed)
    elif args.action == "controls":
        controls(root, args.seed)
    elif args.action == "score":
        score(root)
    else:
        subprocess.run([sys.executable, str(Path(__file__).with_name("native_replay.py")),
                        "--root", str(root)], check=True)


if __name__ == "__main__":
    main()
