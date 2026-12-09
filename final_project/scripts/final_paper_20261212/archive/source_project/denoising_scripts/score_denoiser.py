#!/usr/bin/env python3
"""Compare fixed-budget denoising proposals with frozen N24 baselines."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from cathode_cvae.runtime import require_compute_allocation


DENOISER = "Denoiser"
AR = "AR_continuous_percentile"
CVAE = "CVAE_D2_continuous_percentile"
METHODS = ("uniform_fixed_count", "training_interval_one_swap", AR, CVAE, DENOISER)
LABELS = ("Uniform", "Mutation", "Radial AR", "Radial CVAE", "Masked denoiser")


def bind(path, legacy):
    return {"path": str(path), "sha256": legacy.sha(path)}


def verify_checkpoint(method, seed, root, sidecar, learning_sha, sha):
    checkpoint = root / "fits" / method / str(seed) / "last_update.pt"
    if method not in (DENOISER, AR, CVAE):
        if sidecar["checkpoint_sha256"] is not None:
            raise ValueError("A non-learned control must not claim a model checkpoint")
        return None
    if sha(checkpoint) != sidecar["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint differs from its frozen proposal binding: {checkpoint}")
    if method == DENOISER and (
        Path(sidecar["checkpoint"]).resolve() != checkpoint.resolve()
        or sidecar["fit_data_sha256"] != learning_sha
        or sidecar["optimizer_updates"] != 4000
    ):
        raise ValueError(f"Denoiser fit does not match the frozen 4000-update experiment: {checkpoint}")
    return checkpoint


def verify_denoising_streams(seed, requests, sidecar, draws, n_sites):
    """Bind separate reveal and post-initial completion RNG streams."""
    reveal_hashes, later_hashes = [], []
    sites = np.broadcast_to(np.arange(n_sites, dtype=np.int64), (draws, n_sites))
    for request in requests:
        prefix = [20261116, seed, request["index"]]
        reveal = np.random.default_rng(np.random.SeedSequence([*prefix, 2])).permuted(sites, axis=1)
        reveal_hashes.append(hashlib.sha256(reveal.tobytes()).hexdigest())
        step_hashes = []
        for step in range(1, n_sites // 4):
            rng = np.random.default_rng(np.random.SeedSequence([*prefix, 3, step]))
            uniforms = rng.random((draws, n_sites - 4 * step), dtype=np.float32)
            step_hashes.append(hashlib.sha256(uniforms.tobytes()).hexdigest())
        later_hashes.append(step_hashes)
    if (sidecar["reveal_stream_sha256"] != reveal_hashes
            or sidecar["later_uniform_stream_sha256"] != later_hashes):
        raise ValueError("Denoiser reveal or later completion streams differ from their frozen recipe")


def replay_timing(checkpoint, proposal_path, seed, requests, n, streams):
    """CUDA-synchronized sample-only timing, with exact replay verification."""
    import torch
    from cathode_cvae.learning.generate_mask import load_model, resolve_request

    model, cfg = load_model(checkpoint, "cuda")
    elapsed = 0.0
    replay = []
    with torch.no_grad():
        for r in requests:
            u, eps = streams(seed, r["index"])
            cond = resolve_request(cfg, n, energy_target_eV_atom=r["target_eV_atom"])[0]
            c = torch.as_tensor(cond, device="cuda", dtype=torch.float32).expand(len(u), -1)
            z = torch.as_tensor(eps if model.has_latent else eps[:, :0].copy(), device="cuda")
            uniforms = torch.as_tensor(u, device="cuda")
            if r["index"] == 0:
                model.sample(c, n, z=z, uniforms=uniforms)
            torch.cuda.synchronize()
            start = time.perf_counter()
            mask = model.sample(c, n, z=z, uniforms=uniforms)
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            replay.append(mask.cpu().numpy().astype(np.uint8))
    with np.load(proposal_path, allow_pickle=False) as archive:
        equal = np.array_equal(np.concatenate(replay), archive["occupancy"])
    return elapsed, equal


def summarize(rows, metrics):
    by_key = {(row["method"], row["fit_seed"]): row for row in rows}
    seeds = sorted({row["fit_seed"] for row in rows})
    summary = []
    for method in METHODS:
        subset = [by_key[method, seed] for seed in seeds]
        row = {"method": method, "fits": len(seeds)}
        for metric in (*metrics, "count_validity", "sampling_seconds"):
            values = [r[metric] for r in subset if r[metric] is not None]
            row[f"{metric}_mean"] = float(np.mean(values)) if values else None
            row[f"{metric}_SD"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary.append(row)

    contrasts = []
    for baseline in METHODS[:-1]:
        for metric in metrics:
            d = {seed: by_key[DENOISER, seed][metric] - by_key[baseline, seed][metric]
                 for seed in seeds}
            contrasts.append(dict(
                treatment=DENOISER, baseline=baseline, metric=metric, fits=len(seeds),
                paired_mean=float(np.mean(list(d.values()))),
                paired_SD=float(np.std(list(d.values()), ddof=1)), seed_differences=json.dumps(d),
            ))
    return summary, contrasts


def plot(out, summary, rows, n_seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained")
    axes[0].set_title("Novel and in the requested energy window")
    axes[1].set_title("Novel regardless of energy")
    for ax, metric in zip(axes, ("novel_correct_interval_yield", "novel_unique_yield")):
        x = np.arange(len(METHODS))
        val = [100 * row[f"{metric}_mean"] for row in summary]
        err = [100 * row[f"{metric}_SD"] for row in summary]
        ax.bar(x, val, yerr=err, capsize=4, color=["#8d989f", "#bc7422", "#4976a1", "#679cbc", "#7052a3"])
        for pos, method in enumerate(METHODS):
            points = [100 * row[metric] for row in rows if row["method"] == method]
            ax.scatter(pos + np.linspace(-.13, .13, len(points)), points,
                       s=13, color="black", zorder=3)
        ax.set(xticks=x, xticklabels=LABELS, ylabel="Distinct eligible orbits per 100 attempts",
               ylim=(0, max(np.asarray(val) + err) * 1.16))
        ax.tick_params(axis="x", rotation=24, labelsize=8)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle(f"24 Li sites, 12 Li retained · 9 energy windows · mean ± SD across {n_seeds} seeds")
    fig.savefig(out / "comparison.pdf")
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "previous", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--timing-replay", action="store_true", help="Time and verify saved AR/CVAE on the same GPU")
    args = parser.parse_args()
    require_compute_allocation()
    start = time.perf_counter()
    run, previous, source, out = (p.resolve() for p in (args.run, args.previous, args.source, args.output))
    if out.exists():
        raise FileExistsError(f"Preserve existing scoring directory: {out}")
    sys.path.insert(0, str(source / "scripts" / "local_latent_20261124"))
    import analyse_comparison as legacy
    from latent_intervention import streams

    if args.timing_replay:
        import torch
        if torch.cuda.device_count() != 1:
            raise ValueError("Baseline timing replay requires exactly one visible GPU")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    protocol_path = previous / "protocol.json"
    protocol = legacy.read(protocol_path)
    seeds = (2026111601, 2026111602, 2026111603)
    if (tuple(protocol["fit_seeds"]) != seeds or protocol["n_sites"] != 24
            or protocol["n_target"] != 12 or protocol["interval_count"] != 9
            or protocol["draws_per_interval"] != 512):
        raise ValueError("Expected the frozen three-seed, half-lithiated N24 benchmark")
    requests_path = previous / "requests.json"
    requests = legacy.read(requests_path)
    if [req["index"] for req in requests] != list(range(9)):
        raise ValueError("Expected the nine original request indices")
    request_sha = legacy.sha(requests_path)
    reference_path = previous / "continuous_reference.json"
    reference = legacy.read(reference_path)
    learning_sha = legacy.sha(previous / "learning.npz")

    # The only energy lookup loaded by this API is the existing SEARCH reference.
    population, role, train, energy, inverse, inputs = legacy.protected_source(previous, protocol)
    rows, per_request, bindings = [], [], []
    for seed in seeds:
        expected = [hashlib.sha256(streams(seed, req["index"])[0].tobytes()).hexdigest() for req in requests]
        for method in METHODS:
            root = run if method == DENOISER else previous
            path = root / "proposals" / method / f"{seed}.npz"
            sidecar = legacy.read(path.with_suffix(".json"))
            codes, q, archive = legacy.frozen_attempts(
                path, seed, method, request_sha, expected, protocol, inverse,
            )
            checkpoint = verify_checkpoint(method, seed, root, sidecar, learning_sha, legacy.sha)
            if method == DENOISER:
                verify_denoising_streams(seed, requests, sidecar, protocol["draws_per_interval"], protocol["n_sites"])
            row, by_request = legacy.measure(
                method, seed, codes, q, role, train, energy, population, requests, reference, protocol,
            )

            # The archive's exact-count test rejects invalid or nonbinary samples before scoring.
            row.update(count_validity=1.0, sampling_seconds=None, sampling_timing_source=None,
                       generation_wall_seconds=sidecar.get("elapsed_seconds"))
            if method == DENOISER:
                sampling_seconds = sidecar.get("sampling_seconds")
                if sampling_seconds is not None and (not np.isfinite(sampling_seconds) or sampling_seconds <= 0):
                    raise ValueError("Expected finite positive sample-only denoiser wall time")
                row.update(sampling_seconds=sampling_seconds,
                           sampling_timing_source="denoiser sampling receipt" if sampling_seconds else None)
            elif checkpoint is not None and args.timing_replay:
                elapsed, exact = replay_timing(checkpoint, path, seed, requests, protocol["n_target"], streams)
                row.update(sampling_seconds=elapsed, sampling_timing_source="same-GPU archived checkpoint replay",
                           baseline_exact_raw_replay=exact)
            row.setdefault("baseline_exact_raw_replay", None)
            bindings.append(dict(method=method, fit_seed=seed, proposals=archive,
                                 checkpoint=bind(checkpoint, legacy) if checkpoint else None))
            rows.append(row)
            per_request.extend(by_request)

    out.mkdir()
    summary, contrasts = summarize(rows, legacy.METRICS)
    for name, values in (("per_fit.csv", rows), ("per_request.csv", per_request),
                         ("summary.csv", summary), ("paired_contrasts.csv", contrasts)):
        legacy.write_csv(out / name, values)
    plot(out, summary, rows, len(seeds))
    receipt = {
        "status": "COMPLETE_FROZEN_SEARCH_DENOISER_PILOT",
        "seeds": seeds,
        "elapsed_seconds": time.perf_counter() - start,
        "outcome": "Unique untrained symmetry orbits in frozen requested energy interval per raw attempt",
        "sampling_timing": "Synchronized decoder/sampler wall summed across nine requests after untimed first-request warmup, excluding model load, canonicalization and serialization. Baselines are replayed only for timing; energies and yields use original archived proposals.",
        "pairing": "Shared N24 TRAIN/VAL, fixed requests, fit seed IDs and episode initial uniform tables. Multi-step denoiser additionally uses independent streams for later completion and reveal ordering.",
        "protocol": bind(protocol_path, legacy), "requests": bind(requests_path, legacy),
        "reference": bind(reference_path, legacy), "source": bind(Path(__file__), legacy),
        "inputs": {name: bind(path, legacy) for name, path in inputs.items()},
        "archives": bindings, "protected_energies_read": 0, "new_MLIP_calls": 0, "new_DFT_calls": 0,
        "outputs": {name: bind(out / name, legacy) for name in
                    ("per_fit.csv", "per_request.csv", "summary.csv", "paired_contrasts.csv", "comparison.pdf")},
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    for row in summary:
        print(row["method"], f'{100 * row["novel_correct_interval_yield_mean"]:.2f}% novel target yield',
              f'{100 * row["novel_unique_yield_mean"]:.2f}% novelty', row["sampling_seconds_mean"], flush=True)


if __name__ == "__main__":
    main()
