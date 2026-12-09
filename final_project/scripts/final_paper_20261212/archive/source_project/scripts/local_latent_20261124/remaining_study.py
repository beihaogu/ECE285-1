"""Train and sample the hierarchical and encoder-only SOAP arms on frozen data."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from cathode_cvae.runtime import require_compute_allocation

SEEDS = tuple(range(2026111601, 2026111606))
NAMES = ("Hierarchical_AR", "Hierarchical_CVAE", "SOAP_CVAE")


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layer_uniforms(seed, request, draws=512):
    """Match layer draws across hierarchical AR, CVAE and interventions."""
    key = np.random.SeedSequence([20261116, seed, request, 9])
    return np.random.default_rng(key).random((draws, 6), dtype=np.float32)


def generate(run, source, model, cfg, method, seed, parent):
    import torch
    from cathode_cvae.learning.generate_mask import resolve_request
    from cathode_cvae.learning.train_mask import canonicalize

    with np.load(parent, allow_pickle=False) as p:
        inverse = torch.as_tensor(np.argsort(p["permutations"], axis=1), device="cuda")
    requests = read(run / "requests.json")
    raw, canonical, codes, request_rows = [], [], [], []
    site_hashes, layer_hashes, plans = [], [], []
    for req in requests:
        index = req["index"]
        rng = lambda purpose: np.random.default_rng(np.random.SeedSequence([20261116, seed, index, purpose]))
        u = rng(0).random((512, 24), dtype=np.float32)
        z = rng(1).standard_normal((512, 2)).astype(np.float32) if model.has_latent else np.empty((512, 0), np.float32)
        ref = source / "proposals" / "AR_continuous_percentile" / f"{seed}.json"
        h = hashlib.sha256(u.tobytes()).hexdigest()
        if h != read(ref)["uniform_stream_sha256"][index]:
            raise ValueError("Site uniforms do not match the frozen prior comparison")
        site_hashes.append(h)
        c = resolve_request(cfg, 12, energy_target_eV_atom=req["target_eV_atom"])[0]
        cc = torch.as_tensor(c, device="cuda").expand(512, -1)
        kwargs = dict(z=torch.as_tensor(z, device="cuda"), uniforms=torch.as_tensor(u, device="cuda"))
        if cfg.get("coarse_layer_decoder"):
            u_coarse = layer_uniforms(seed, index)
            layer_hashes.append(hashlib.sha256(u_coarse.tobytes()).hexdigest())
            x, plan = model.sample(cc, 12, coarse_uniforms=torch.as_tensor(u_coarse, device="cuda"),
                                   return_plan=True, **kwargs)
            if not torch.equal(model.layer_counts(x).long(), plan):
                raise ValueError("A generated mask failed its own sampled layer-count plan")
            plans.append(plan.cpu().numpy().astype(np.uint8))
        else:
            x = model.sample(cc, 12, **kwargs)
        if not bool(torch.all(x.sum(1) == 12)):
            raise ValueError("A generated mask violated hard Li count")
        can, code = canonicalize(x, inverse)
        raw.append(x.cpu().numpy().astype(np.uint8))
        canonical.append(can.cpu().numpy().astype(np.uint8))
        codes.append(code)
        request_rows.extend([index] * len(x))

    out = run / "proposals" / method / f"{seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    optional = {"layer_counts": np.concatenate(plans)} if plans else {}
    with out.open("xb") as stream:
        np.savez_compressed(stream, occupancy=np.concatenate(raw), canonical_occupancy=np.concatenate(canonical),
                            canonical_vacancy_codes=np.concatenate(codes), request_index=request_rows, **optional)
    write(out.with_suffix(".json"), dict(status="ALL_RAW_ATTEMPTS_FROZEN", method=method,
          fit_seed=seed, attempts=4608, proposal_sha256=digest(out), uniform_stream_sha256=site_hashes,
          layer_uniform_stream_sha256=layer_hashes or None, condition_requests_sha256=digest(run/"requests.json"),
          checkpoint_sha256=digest(run/"fits"/method/str(seed)/"last_update.pt")))


def fit_one(run, previous, parent, method, seed, max_seconds):
    from cathode_cvae.learning.generate_mask import load_model
    import torch

    out = run / "fits" / method / str(seed)
    if out.exists():
        raise FileExistsError(f"Preserve the existing attempt at {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    kind, encoder = ("ar_baseline", "dense") if method == "Hierarchical_AR" else ("ar_cvae", "graph")
    cmd = [sys.executable, "-m", "cathode_cvae.learning.train_mask",
           "--data", str(run/"learning.npz"), "--parent", str(parent),
           "--output-dir", str(out), "--kind", kind, "--condition-mode", "continuous_percentile",
           "--latent-dim", "2", "--encoder", encoder, "--graph-context", "--context-kernel-mode",
           "radial_shells", "--remaining-count-features", "--max-updates", "4000",
           "--epochs", "10000", "--minimum-epochs", "10000", "--patience", "10000",
           "--batch-size", "512", "--validation-samples", "2", "--hidden-dim", "64",
           "--seed", str(seed), "--beta-final", "0.1", "--beta-schedule", "reference_updates",
           "--device", "cuda", "--threads", "4", "--max-seconds", str(max_seconds),
           "--teacher", "uma", "--teacher-head", "omat", "--energy-target", "endpoint",
           "--label-energy-protocol", "frozen MACE fixed-cell endpoints; frozen UMA-S-1.2.1 omat canonical energies",
           "--proposal-geometry-protocol", "pristine-derived deletion masks; no generated coordinates"]
    if method == "SOAP_CVAE":
        cache = run/"soap_cache.npz"
        cache_receipt = read(cache.with_suffix(".json"))
        if not cache.is_file():
            raise FileNotFoundError("SOAP waits for a complete CPU cache")
        cmd.extend(["--soap-cache", str(cache)])
    else:
        cmd.append("--coarse-layer-decoder")
    write(out.parent/f"{seed}_command.json", cmd)
    start = time.monotonic()
    print(method, seed, "training", flush=True)
    with (out.parent/f"{seed}.log").open("x") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = read(out/"summary.json")
    if summary["status"] != "FIT_COMPLETE" or summary["optimizer_updates"] != 4000:
        raise RuntimeError(f"An incomplete fit is ineligible: {out}")
    model, cfg = load_model(out/"last_update.pt", "cuda")
    old_method = "AR_continuous_percentile" if kind == "ar_baseline" else "CVAE_D2_continuous_percentile"
    old_cfg = read(previous/"fits"/old_method/str(seed)/"configuration.json")
    for key in ("continuous_energy_reference", "condition_schema", "decoder_context_spec"):
        if cfg[key] != old_cfg[key]:
            raise ValueError(f"Frozen control convention changed: {key}")
    generate(run, previous, model, cfg, method, seed, parent)
    del model
    torch.cuda.empty_cache()
    return dict(method=method, seed=seed, wall_seconds=time.monotonic()-start, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run","previous","parent"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--phase", choices=("hierarchy","soap"), required=True)
    parser.add_argument("--lane", type=int, choices=(0,1), required=True)
    args = parser.parse_args()
    require_compute_allocation()
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("One GPU is required per fit worker")
    tasks = ([("SOAP_CVAE", seed) for seed in SEEDS] if args.phase == "soap" else
             [(method, seed) for i, seed in enumerate(SEEDS) for method in NAMES[:2][::1 if i%2==0 else -1]])
    prefix = args.run/f"{args.phase}_lane{args.lane}"
    launch = dict(job=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
                  gpu=torch.cuda.get_device_name(), source_sha256=digest(Path(__file__)),
                  tasks=tasks[args.lane::2])
    write(prefix.with_name(prefix.name+"_launch.json"), launch)
    results=[]
    for method, seed in tasks[args.lane::2]:
        results.append(fit_one(args.run,args.previous,args.parent,method,seed,720))
    write(prefix.with_name(prefix.name+"_complete.json"), dict(status="COMPLETE",launch=launch,fits=results))


if __name__ == "__main__":
    main()
