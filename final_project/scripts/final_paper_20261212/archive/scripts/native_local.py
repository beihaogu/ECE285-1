"""One scheduled local-decoder fit on a frozen native-teacher N24 survey."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

METHODS = ("Local_AR", "Local_CVAE", "Local_Free_Nats")
SEEDS = tuple(range(2026111601, 2026111606))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def streams(seed, request):
    rng = lambda purpose: np.random.default_rng(np.random.SeedSequence([20261116, seed, request, purpose]))
    return rng(0).random((512, 24), dtype=np.float32), rng(1).standard_normal((512, 2)).astype(np.float32)


def validated_inputs(root):
    prep = read(root / "preparation_receipt.json")
    for name, key in (("learning.npz", "data_sha256"), ("protocol.json", "protocol_sha256"),
                      ("requests.json", "requests_sha256"), ("continuous_reference.json", "reference_sha256")):
        if sha(root / name) != prep[key]:
            raise ValueError(f"Changed frozen input: {name}")
    protocol = read(root / "protocol.json")
    parent = Path(protocol["parent"])
    if sha(parent) != protocol["inputs_sha256"][str(parent)]:
        raise ValueError("Frozen parent changed")
    with np.load(root / "learning.npz", allow_pickle=False) as data:
        roles = data["split"].astype(str)
        if (set(roles) != {"train", "val"} or np.sum(roles == "train") != 2048
                or np.sum(roles == "val") != 128 or not np.all(data["weight"] == 1)
                or str(data["parent_sha256"].item()) != sha(parent)
                or data["occupancy"].shape != (2176, 24)
                or not np.isin(data["occupancy"], (0, 1)).all()
                or not np.all(data["occupancy"].sum(1) == 12)
                or set(data["structure_ids"][roles == "train"].astype(str)) != set(protocol["train_ids"])):
            raise ValueError("Expected the frozen equal-weight 2048/128 N24 survey")
    return protocol, parent, prep


def generate(root, inputs, model, cfg, method, seed, checkpoint, parent):
    import torch
    from cathode_cvae.learning.generate_mask import resolve_request
    from cathode_cvae.learning.train_mask import canonicalize
    baseline = read(inputs / "proposals/AR_continuous_percentile" / f"{seed}.json")
    requests = read(inputs / "requests.json")
    with np.load(parent, allow_pickle=False) as p:
        inverse = torch.as_tensor(np.argsort(p["permutations"], axis=1), device="cuda")
    raw, canonical, codes, indices, hashes = [], [], [], [], []
    sample_seconds = 0.
    model.eval()
    for request in requests:
        u, z = streams(seed, request["index"])
        hashes.append(hashlib.sha256(u.tobytes()).hexdigest())
        if hashes[-1] != baseline["uniform_stream_sha256"][request["index"]]:
            raise ValueError("Native baseline and local decoder do not share site uniforms")
        c = resolve_request(cfg, 12, energy_target_eV_atom=request["target_eV_atom"])[0]
        cc = torch.as_tensor(c, device="cuda").expand(512, -1)
        zz = torch.as_tensor(z if model.has_latent else z[:, :0].copy(), device="cuda")
        uu = torch.as_tensor(u, device="cuda")
        with torch.no_grad():
            if request["index"] == 0:
                model.sample(cc, 12, z=zz, uniforms=uu)
            torch.cuda.synchronize()
            start = time.perf_counter()
            x = model.sample(cc, 12, z=zz, uniforms=uu)
            torch.cuda.synchronize()
            sample_seconds += time.perf_counter() - start
            if not bool(torch.all(x.sum(1) == 12)):
                raise ValueError("Local decoder violated exact Li count")
            can, code = canonicalize(x, inverse)
        raw.append(x.cpu().numpy().astype(np.uint8))
        canonical.append(can.cpu().numpy().astype(np.uint8))
        codes.append(code)
        indices.extend([request["index"]] * 512)
    output = root / "proposals" / method / f"{seed}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        np.savez_compressed(handle, occupancy=np.concatenate(raw), canonical_occupancy=np.concatenate(canonical),
                            canonical_vacancy_codes=np.concatenate(codes), request_index=indices)
    write(output.with_suffix(".json"), dict(
        status="ALL_RAW_ATTEMPTS_FROZEN", method=method, fit_seed=seed, attempts=4608,
        proposal_sha256=sha(output), uniform_stream_sha256=hashes,
        condition_requests_sha256=sha(inputs / "requests.json"), checkpoint_sha256=sha(checkpoint),
        checkpoint=str(checkpoint.resolve()), optimizer_updates=4000,
        fit_data_sha256=sha(inputs / "learning.npz"), sampling_seconds=sample_seconds,
        sampling_scope="CUDA-synchronized sampling after first-request warmup; excludes canonicalization/load/serialization",
        source_sha256=sha(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "run"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--max-seconds", type=float, default=900.)
    args = parser.parse_args()
    from cathode_cvae.runtime import require_compute_allocation
    from cathode_cvae.learning.generate_mask import load_model
    require_compute_allocation()
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("A per-fit worker requires exactly one visible GPU")
    args.inputs, args.run = args.inputs.resolve(), args.run.resolve()
    protocol, parent, prep = validated_inputs(args.inputs)
    old_name = "AR_continuous_percentile" if args.method == "Local_AR" else "CVAE_D2_continuous_percentile"
    baseline_fit = args.inputs / "fits" / old_name / str(args.seed)
    baseline = read(baseline_fit / "configuration.json")
    out = args.run / "fits" / args.method / str(args.seed)
    if out.exists():
        raise FileExistsError("Preserve existing local fit attempts")
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "cathode_cvae.learning.train_mask", "--data", str(args.inputs / "learning.npz"),
        "--parent", str(parent), "--output-dir", str(out), "--kind", "ar_baseline" if args.method == "Local_AR" else "ar_cvae",
        "--condition-mode", "continuous_percentile", "--latent-dim", "2", "--encoder", "dense" if args.method == "Local_AR" else "graph",
        "--graph-context", "--context-kernel-mode", "radial_shells", "--remaining-count-features", "--local-decoder",
        "--max-updates", "4000", "--epochs", "10000", "--minimum-epochs", "10000", "--patience", "10000",
        "--batch-size", "512", "--validation-samples", "2", "--hidden-dim", "64", "--seed", str(args.seed),
        "--beta-final", "0.1", "--beta-schedule", "reference_updates", "--device", "cuda", "--threads", "4",
        "--max-seconds", str(args.max_seconds), "--teacher", baseline["teacher"], "--teacher-head", baseline["teacher_head"],
        "--energy-target", baseline["energy_target"], "--label-energy-protocol", baseline["label_energy_protocol"],
        "--proposal-geometry-protocol", baseline["proposal_geometry_protocol"],
        "--continuous-energy-reference-in", str(baseline_fit / "continuous_energy_reference.json"),
        "--condition-schema-in", str(baseline_fit / "condition_schema.json")]
    if args.method == "Local_Free_Nats":
        command += ["--free-nats", "0.1"]
    write(out.parent / f"{args.seed}_command.json", command)
    started = time.perf_counter()
    with (out.parent / f"{args.seed}.log").open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = read(out / "summary.json")
    if summary["status"] != "FIT_COMPLETE" or summary["optimizer_updates"] != 4000:
        raise RuntimeError("A short/incomplete fit cannot enter the matched comparison")
    model, cfg = load_model(out / "last_update.pt", "cuda")
    for key in ("continuous_energy_reference", "condition_schema", "decoder_context_spec", "data_sha256"):
        if cfg[key] != baseline[key]:
            raise ValueError(f"Local baseline conventions changed: {key}")
    generate(args.run, args.inputs, model, cfg, args.method, args.seed, out / "last_update.pt", parent)
    write(out.parent / f"{args.seed}_receipt.json", dict(status="COMPLETE_NATIVE_LOCAL_FIT_AND_PROPOSALS",
          method=args.method, seed=args.seed, teacher=protocol.get("native_teacher_key", protocol["teacher"]),
          wall_seconds=time.perf_counter() - started, summary=summary,
          input_protocol_sha256=prep["protocol_sha256"], source_sha256=sha(__file__),
          job=os.getenv("SLURM_JOB_ID"), step=os.getenv("SLURM_STEP_ID"), new_MLIP_calls=0, new_DFT_calls=0))


if __name__ == "__main__":
    main()
