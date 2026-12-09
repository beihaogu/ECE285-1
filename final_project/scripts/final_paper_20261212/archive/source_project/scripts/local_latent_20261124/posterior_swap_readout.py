"""Test mask-specific posterior use at a fixed energy request within each VAL window."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np


MODELS = ("Full_CVAE", "Hierarchical_CVAE", "SOAP_CVAE")
SEEDS = tuple(range(2026111601, 2026111606))
REPLICATES = 16
N_LI = 12


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def csv_rows(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gaussian_diagnostics(mu, logvar):
    """Analytic KL to the prior and average ordered pairwise KL within a cell."""
    mu, logvar = np.asarray(mu, dtype=np.float64), np.asarray(logvar, dtype=np.float64)
    kl = .5 * np.sum(mu**2 + np.expm1(logvar) - logvar, axis=-1)
    delta = logvar[:, None, :] - logvar[None, :, :]
    displacement = mu[:, None, :] - mu[None, :, :]
    pair_kl = .5 * np.sum(np.expm1(delta) - delta + displacement**2 * np.exp(-logvar[None, :, :]), axis=-1)
    return kl, float(pair_kl.mean())


def checkpoint_for(method, seed, run, previous):
    root, name = (previous, "CVAE_D2_continuous_percentile") if method == "Full_CVAE" else (run, method)
    checkpoint = root / "fits" / name / str(seed) / "last_update.pt"
    summary = read(checkpoint.with_name("summary.json"))
    if summary["status"] != "FIT_COMPLETE" or summary["optimizer_updates"] != 4000:
        raise ValueError(f"Terminal 4,000-update checkpoint required: {checkpoint}")
    sha = digest(checkpoint)
    if summary["terminal_checkpoint"]["sha256"] != sha:
        raise ValueError(f"Terminal checkpoint identity changed: {checkpoint}")
    return checkpoint, sha


def compare_cell(model, x, c, noise):
    import torch

    size = len(x)
    with torch.no_grad():
        mu, logvar = model.encode(x, c)
        sampled = mu[None] + torch.exp(.5 * logvar)[None] * noise
        shuffled = sampled.roll(1, dims=1)
        xx = x.repeat(REPLICATES, 1)
        cc = c.repeat(REPLICATES, 1)
        matched = model.reconstruction(xx, cc, sampled.reshape(-1, 2), exact_count=True)
        swapped = model.reconstruction(xx, cc, shuffled.reshape(-1, 2), exact_count=True)
    kl, bound = gaussian_diagnostics(mu.cpu().numpy(), logvar.cpu().numpy())
    return (matched.reshape(REPLICATES, size).cpu().numpy(),
            swapped.reshape(REPLICATES, size).cpu().numpy(), kl, bound,
            mu.cpu().numpy(), logvar.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "previous", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    import torch
    from cathode_cvae.learning.generate_mask import load_model, resolve_request

    if torch.cuda.device_count() != 1:
        raise RuntimeError("The posterior swap readout needs exactly one visible GPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    previous, run = args.previous, args.run
    prep = read(previous / "preparation_receipt.json")
    protocol = read(previous / "protocol.json")
    data = previous / "learning.npz"
    requests_path = previous / "requests.json"
    for path, key in ((data, "data_sha256"), (requests_path, "requests_sha256"),
                      (previous / "protocol.json", "protocol_sha256")):
        if digest(path) != prep[key]:
            raise ValueError(f"Frozen input changed: {path}")
    requests = read(requests_path)
    if [r["index"] for r in requests] != list(range(9)):
        raise ValueError("Expected the nine frozen request windows")
    upper = np.array([r["upper_eV_atom"] for r in requests[:-1]])
    with np.load(data, allow_pickle=False) as archive:
        split = archive["split"].astype(str)
        if set(split) != {"train", "val"}:
            raise ValueError("Expected only TRAIN and VAL survey rows")
        val = split == "val"
        masks = archive["occupancy"][val]
        energy = archive["energy_eV_atom"][val]
        ids = archive["structure_ids"][val].astype(str)
    if ids.tolist() != protocol["val_ids"] or not np.all(masks.sum(1) == N_LI):
        raise ValueError("Unexpected validation rows or count in the frozen survey")
    bins = np.searchsorted(upper, energy, side="left")
    groups = {i: np.flatnonzero(bins == i) for i in range(9)}
    eligible = {i: j for i, j in groups.items() if len(j) >= 2}
    if not eligible:
        raise ValueError("No validation window contains two distinct posterior rows")
    args.output.mkdir(parents=True, exist_ok=False)

    # The same Gaussian replicate is used for every mask in a window. Rolling
    # sampled z then swaps only the posterior's parameters, keeping noise paired.
    common_noise = {i: np.random.default_rng(np.random.SeedSequence([20261124, 8261, i]))
                    .standard_normal((REPLICATES, 1, 2)).astype(np.float32) for i in eligible}
    c_first = {}
    checkpoints, per_cell, per_fit, outputs = [], [], [], []
    for method in MODELS:
        for seed in SEEDS:
            path, sha = checkpoint_for(method, seed, run, previous)
            checkpoints.append(dict(method=method, fit_seed=seed, path=str(path), sha256=sha))
            cache = run / "soap_cache.npz" if method == "SOAP_CVAE" else None
            model, cfg = load_model(path, "cuda", soap_cache=cache)
            if model.latent_dim != 2 or cfg["condition_mode"] != "continuous_percentile":
                raise ValueError(f"Unexpected latent size or condition: {path}")
            matched_all, swapped_all, kl_all = [], [], []
            raw = {}
            for i, which in eligible.items():
                req = requests[i]
                c0 = resolve_request(cfg, N_LI, energy_percentile=req["q_mid"])[0]
                if not np.array_equal(c_first.setdefault(i, c0), c0):
                    raise ValueError(f"Effective midpoint condition changed in {path}")
                x = torch.as_tensor(masks[which], dtype=torch.float32, device="cuda")
                c = torch.as_tensor(c0, dtype=torch.float32, device="cuda").reshape(1, -1).expand(len(x), -1)
                noise = torch.as_tensor(common_noise[i], device="cuda")
                matched, swapped, kl, bound, mu, logvar = compare_cell(model, x, c, noise)
                if not all(np.isfinite(a).all() for a in (matched, swapped, kl, bound)):
                    raise ValueError(f"Nonfinite posterior diagnostic in {path}, interval {i}")
                matched_all.append(matched)
                swapped_all.append(swapped)
                kl_all.append(kl)
                per_cell.append(dict(method=method, fit_seed=seed, request=i, count=len(which),
                    q_mid=req["q_mid"], matched_nll_nats_per_mask=float(matched.mean(dtype=np.float64)),
                    swapped_nll_nats_per_mask=float(swapped.mean(dtype=np.float64)),
                    swap_delta_nats_per_mask=float((swapped-matched).mean(dtype=np.float64)),
                    KL_prior_nats_per_mask=float(kl.mean()), pairwise_information_bound_nats=bound))
                raw.update({f"r{i}_{key}": value for key, value in dict(
                    ids=ids[which], shuffled_ids=np.roll(ids[which], 1), condition=c0, matched_NLL=matched,
                    shuffled_NLL=swapped, KL_prior=kl, mu=mu, logvar=logvar, common_normal_draws=common_noise[i]).items()})
            nll = np.concatenate(matched_all, axis=1).astype(np.float64)
            swapped = np.concatenate(swapped_all, axis=1).astype(np.float64)
            cell_records = per_cell[-len(eligible):]
            per_fit.append(dict(method=method, fit_seed=seed, val_masks=nll.shape[1],
                matched_nll_nats_per_mask=float(nll.mean()), swapped_nll_nats_per_mask=float(swapped.mean()),
                swap_delta_nats_per_mask=float((swapped-nll).mean()), KL_prior_nats_per_mask=float(np.concatenate(kl_all).mean()),
                pairwise_information_bound_nats=sum(d["count"]*d["pairwise_information_bound_nats"] for d in cell_records)/nll.shape[1]))
            raw_path = args.output / f"{method}_{seed}.npz"
            np.savez_compressed(raw_path, **raw)
            outputs.append(dict(path=raw_path.name, sha256=digest(raw_path)))
            del model

    summary = []
    outcomes = ("swap_delta_nats_per_mask", "KL_prior_nats_per_mask", "pairwise_information_bound_nats")
    for method in MODELS:
        record = dict(method=method, fits=len(SEEDS))
        for metric in outcomes:
            values = [r[metric] for r in per_fit if r["method"] == method]
            record[metric+"_mean"] = statistics.mean(values)
            record[metric+"_sample_SD"] = statistics.stdev(values)
        summary.append(record)
    for name, rows in (("per_cell.csv", per_cell), ("per_fit.csv", per_fit), ("summary.csv", summary)):
        path = args.output / name
        csv_rows(path, rows)
        outputs.append(dict(path=path.name, sha256=digest(path)))
    receipt = dict(status="COMPLETE_VAL_POSTERIOR_SWAP", source_sha256=digest(Path(__file__)),
        val_source=dict(path=str(data), sha256=prep["data_sha256"]), requests_sha256=prep["requests_sha256"],
        n_val_masks=len(masks), window_counts={str(i): len(j) for i, j in groups.items()},
        skipped_windows=[i for i in groups if i not in eligible], checkpoints=checkpoints, outputs=outputs,
        replicates=REPLICATES, statistical_unit="Five fitted seeds. Draws and VAL examples are averaged within fit.",
        contrast="Shuffle minus matched posterior reconstruction NLL, nats/mask. Positive means posterior assignment helps.",
        shape="Hierarchical reconstruction uses the joint likelihood of layer counts and occupancy. Compare matched and shuffled within each model.",
        conditions="Frozen request midpoint for all masks in each VAL energy interval (lower, upper].",
        shuffle="One-position circular roll in frozen VAL row order within each interval and draw. One common Gaussian innovation per interval and replicate is shared by every mask, fit, and model.",
        information="At fixed condition the empirical mask-posterior mutual information is bounded above by the mean ordered pairwise Gaussian KL by convexity of -log. Interval bounds are weighted by mask count.",
        evaluation="Posterior inference diagnostic conditional on VAL observations. Prior-sampled generation is measured separately.",
        new_DFT_calls=0, new_MLIP_calls=0, sealed_TEST_labels_read=0,
        slurm_job=os.environ.get("SLURM_JOB_ID"), slurm_step=os.environ.get("SLURM_STEP_ID"),
        gpu=torch.cuda.get_device_name(), max_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
        max_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated(), elapsed_seconds=time.perf_counter()-started)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
