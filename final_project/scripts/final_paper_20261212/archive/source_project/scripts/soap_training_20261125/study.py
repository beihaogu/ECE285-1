"""Train paired SOAP variants and sample exact-count checkpoint controls."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local_latent_20261124"))
from remaining_study import SEEDS, digest, read, write
from latent_intervention import streams

from cathode_cvae.runtime import require_compute_allocation

ARMS = ("soap_length", "soap_beta02", "soap_joint_prior", "soap_moredata", "explicit_ar")
OLD = {
    "radial_ar_val": "AR_continuous_percentile",
    "radial_cvae_val": "CVAE_D2_continuous_percentile",
}


def fit(args, arm, seed):
    out = args.run / "fits" / arm / str(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    explicit = arm == "explicit_ar"
    expanded = arm == "soap_moredata"
    inputs = args.run / "expanded" if expanded else args.soap_study
    soap_fit = args.soap_study / "fits" / "SOAP_CVAE" / str(seed)
    budget = 6000 if arm == "soap_length" else 4000
    command = [
        sys.executable, "-m", "cathode_cvae.learning.train_mask",
        "--data", str(inputs / "learning.npz"), "--parent", str(args.parent),
        "--output-dir", str(out), "--kind", "ar_baseline" if explicit else "ar_cvae",
        "--condition-mode", "continuous_percentile",
        "--continuous-energy-reference-in", str(soap_fit / "continuous_energy_reference.json"),
        "--condition-schema-in", str(soap_fit / "condition_schema.json"),
        "--latent-dim", "2", "--encoder", "dense" if explicit else "graph",
        "--graph-context", "--context-kernel-mode", "radial_shells", "--remaining-count-features",
        "--max-updates", str(budget), "--epochs", "10000", "--minimum-epochs", "10000",
        "--patience", "10000", "--batch-size", "512", "--validation-samples", "2", "--hidden-dim", "64",
        "--seed", str(seed), "--beta-final", "0.2" if arm == "soap_beta02" else "0.1",
        "--beta-schedule", "reference_updates", "--device", "cuda", "--threads", "4",
        "--max-seconds", "900", "--teacher", "uma", "--teacher-head", "omat",
        "--energy-target", "endpoint", "--label-energy-protocol",
        "frozen MACE fixed-cell endpoints; frozen UMA-S-1.2.1 omat canonical energies",
        "--proposal-geometry-protocol", "pristine-derived deletion masks; no generated coordinates",
    ]
    if explicit:
        command.extend(("--layer-order-reference-in", str(args.run / "layer_order_reference.json")))
    else:
        command.extend(("--soap-cache", str(inputs / "soap_cache.npz")))
    if arm == "soap_length":
        command.extend(("--snapshot-update", "4000"))
    if arm == "soap_joint_prior":
        command.append("--conditional-prior")

    started = time.monotonic()
    write(out.parent / f"{seed}_command.json", command)
    with (out.parent / f"{seed}.log").open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = read(out / "summary.json")
    if summary["status"] != "FIT_COMPLETE" or summary["optimizer_updates"] != budget:
        raise RuntimeError(f"Incomplete fit: {out}")
    write(out.parent / f"{seed}_fit_receipt.json", dict(
        arm=arm, seed=seed, summary=summary, wall_seconds=time.monotonic() - started,
        allocation=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
    ))
    return out


def generate(args, arm, seed, checkpoint):
    import torch

    from cathode_cvae.learning.generate_mask import load_model, resolve_request, trusted_checkpoint
    from cathode_cvae.learning.train_mask import canonicalize

    started = time.monotonic()
    one_fit = trusted_checkpoint(checkpoint, "cpu")
    update = one_fit["optimizer_updates"]
    del one_fit
    model, cfg = load_model(checkpoint, "cuda")
    if cfg["seed"] != seed or cfg["parent_sha256"] != digest(args.parent):
        raise ValueError(f"Checkpoint identity mismatch: {checkpoint}")
    frozen = read(args.soap_study / "fits" / "SOAP_CVAE" / str(seed) / "configuration.json")
    for key in ("continuous_energy_reference", "condition_schema", "decoder_context_spec"):
        if cfg[key] != frozen[key]:
            raise ValueError(f"Matched request or decoder convention changed: {key}")
    with np.load(args.parent, allow_pickle=False) as parent:
        inverse = torch.as_tensor(np.argsort(parent["permutations"], axis=1), device="cuda")
    old = read(args.previous / "proposals" / OLD["radial_ar_val"] / f"{seed}.json")
    raw, canonical, codes, indices, hashes = [], [], [], [], []
    for request in read(args.run / "requests.json"):
        index = request["index"]
        u, eps = streams(seed, index)
        h = hashlib.sha256(u.tobytes()).hexdigest()
        if h != old["uniform_stream_sha256"][index]:
            raise ValueError("Changed common sampling stream")
        vector = resolve_request(cfg, 12, energy_target_eV_atom=request["target_eV_atom"])[0]
        c = torch.as_tensor(vector, device="cuda").expand(len(u), -1)
        with torch.no_grad():
            z = model.prior_from_base(c, torch.as_tensor(eps[:, :model.latent_dim].copy(), device="cuda"))
            x = model.sample(c, 12, z=z, uniforms=torch.as_tensor(u, device="cuda"))
            can, code = canonicalize(x, inverse)
        if not bool(torch.all(x.sum(dim=1) == 12)):
            raise ValueError("Count constraint violated")
        raw.append(x.cpu().numpy().astype(np.uint8))
        canonical.append(can.cpu().numpy().astype(np.uint8))
        codes.append(code)
        indices.extend([index] * len(u))
        hashes.append(h)
    out = args.run / "proposals" / arm / f"{seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez_compressed(stream, occupancy=np.concatenate(raw), canonical_occupancy=np.concatenate(canonical),
                            canonical_vacancy_codes=np.concatenate(codes), request_index=indices)
    write(out.with_suffix(".json"), dict(
        status="ALL_RAW_ATTEMPTS_FROZEN", method=arm, fit_seed=seed, attempts=len(indices),
        proposal_sha256=digest(out), uniform_stream_sha256=hashes,
        layer_uniform_stream_sha256=None, condition_requests_sha256=digest(args.run / "requests.json"),
        checkpoint_sha256=digest(checkpoint), checkpoint=str(checkpoint), optimizer_updates=update,
        fit_data_sha256=cfg["data_sha256"], elapsed_seconds=time.monotonic() - started,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "previous", "soap-study", "parent"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=ARMS + tuple(OLD))
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    args = parser.parse_args()
    require_compute_allocation()
    import torch

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("One GPU is required per fit worker")
    if args.arm in OLD:
        fit_path = args.previous / "fits" / OLD[args.arm] / str(args.seed)
        generate(args, args.arm, args.seed, fit_path / "best_validation_beta_0p1.pt")
        return
    fit_path = fit(args, args.arm, args.seed)
    if args.arm == "soap_length":
        generate(args, "soap_4000", args.seed, fit_path / "update_4000.pt")
        generate(args, "soap_6000", args.seed, fit_path / "last_update.pt")
    elif args.arm != "explicit_ar":
        generate(args, args.arm, args.seed, fit_path / "last_update.pt")


if __name__ == "__main__":
    main()
