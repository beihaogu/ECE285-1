"""Test an energy-window Gaussian on frozen joint energy/layer-order requests."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


SEEDS = tuple(range(2026111601, 2026111606))
CALIBRATED = "SOAP_CVAE_calibrated"
ORIGINAL = "SOAP_CVAE"
EXPLICIT = "Explicit_AR"


def conditioned_draws(epsilon, mean, cholesky, direction, projection):
    """Sample N(mean, LL^T) conditional on d^T z = projection.

    The same white noise is used with both priors. Removing its component
    along L^T d leaves the independent residual in the conditioned Gaussian.
    """
    epsilon = np.asarray(epsilon, dtype=np.float64)
    if projection is not None:
        white_axis = cholesky.T @ direction
        variance = float(white_axis @ white_axis)
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError("Calibrated prior must have variance along the target direction")
        delta = projection - mean @ direction - epsilon @ white_axis
        epsilon = epsilon + delta[:, None] * (white_axis / variance)
    draws = (mean + epsilon @ cholesky.T).astype(np.float32)
    if projection is not None and not np.allclose(draws @ direction, projection, rtol=0, atol=5e-7):
        raise ArithmeticError("Conditioning changed the original absolute latent projection")
    return draws


def check_hash(jo, path, expected):
    if jo.sha(path) != expected:
        raise ValueError(f"Frozen artifact hash mismatch: {path}")


def bound_inputs(jo, args):
    joint = args.prior_run / "joint_order"
    fitted = args.prior_run / "frozen_prior"
    joint_receipt = jo.read(joint / "receipt.json")
    fit_receipt = jo.read(fitted / "receipt.json")
    for directory, receipt, name, key in (
        (joint, joint_receipt, "protocol.json", "protocol_sha256"),
        (joint, joint_receipt, "generation.json", "generation_sha256"),
        (fitted, fit_receipt, "protocol.json", "protocol_sha256"),
        (fitted, fit_receipt, "generation_receipt.json", "generation_sha256"),
    ):
        check_hash(jo, directory / name, receipt[key])

    previous = jo.read(args.previous / "protocol.json")
    parent = Path(previous["parent"])
    _, train_x, train_energy, ids, requests = jo.frozen_training(args.previous, parent)
    ref_path = args.prior_run / "layer_order_reference.json"
    ref = jo.validate_reference(jo.read(ref_path))
    if jo.fit_reference(parent, train_x, train_energy, requests, train_ids=ids) != ref:
        raise ValueError("Layer-order target reference differs from the original TRAIN archive")

    joint_protocol = jo.read(joint / "protocol.json")
    fit_protocol = jo.read(fitted / "protocol.json")
    check_hash(jo, ref_path, joint_protocol["reference_sha256"])
    check_hash(jo, args.previous / "protocol.json", joint_protocol["prior_protocol_sha256"])
    check_hash(jo, args.previous / "learning.npz", fit_protocol["source_data_sha256"])
    check_hash(jo, args.previous / "requests.json", fit_protocol["requests_sha256"])
    check_hash(jo, parent, joint_protocol["parent_sha256"])
    if (tuple(joint_protocol["fit_seeds"]) != SEEDS or tuple(fit_protocol["fit_seeds"]) != SEEDS
            or joint_protocol["target_quantiles"] != ["q25", "q75"]
            or jo.DRAWS != joint_protocol["attempts_per_request_and_quantile"]
            or jo.ORDER_TIE != joint_protocol["order_power_tie_tolerance"]
            or len(requests) != 9 or jo.N_TARGET != 12):
        raise ValueError("Original evaluation seeds, windows, or thresholds changed")

    archive = jo.read(joint / "generation.json")
    priors = jo.read(fitted / "generation_receipt.json")
    return (
        joint, joint_receipt, previous, parent, ids, jo.energy_index(train_energy, requests), requests, ref,
        joint_protocol, {(r["method"], r["seed"]): r for r in archive["archive"]},
        {r["fit_seed"]: r for r in archive["SOAP_TRAIN_calibration"]},
        {r["seed"]: r for r in priors["checkpoints"]},
    )


def frozen_moments(jo, fp, record, ids, groups):
    file = Path(record["posterior_path"])
    check_hash(jo, file, record["posterior_sha256"])
    with np.load(file, allow_pickle=False) as archive:
        if not np.array_equal(archive["structure_ids"].astype(str), ids) or not np.array_equal(archive["window"], groups):
            raise ValueError("Posterior moment fit contains different TRAIN rows or groups")
        mu, logvar = archive["mu"], archive["logvar"]
        fitted = [fp.moment_fit(mu[groups == i], logvar[groups == i]) for i in range(9)]
        mean, covariance, cholesky = tuple(np.stack(x) for x in zip(*fitted))
        for key, expected in (("window_mean", mean), ("window_covariance", covariance), ("window_cholesky", cholesky)):
            if not np.allclose(archive[key], expected, rtol=1e-10, atol=1e-12):
                raise ValueError(f"Saved window moments do not replay: {key}")
    return mean, cholesky


def generate(args, jo, fp, parent, ids, groups, requests, ref, protocol, controls, calibrations, priors):
    import torch
    from cathode_cvae.learning.generate_mask import load_model, resolve_request
    from cathode_cvae.learning.train_mask import canonicalize

    with np.load(parent, allow_pickle=False) as z:
        inverse = torch.as_tensor(np.argsort(z["permutations"], axis=1), device="cuda")
    kernel = jo.order_kernel(parent)
    archive, projected = [], []
    for seed in SEEDS:
        record = priors[seed]
        checkpoint = Path(record["path"])
        check_hash(jo, checkpoint, record["sha256"])
        if record["sha256"] != protocol["models"][ORIGINAL][str(seed)]:
            raise ValueError("Joint and prior studies used different SOAP checkpoints")
        old = controls[(ORIGINAL, seed)]
        for method in (ORIGINAL, EXPLICIT):
            binding = controls[(method, seed)]
            path = Path(binding["path"])
            check_hash(jo, path, binding["sha256"])
            if (protocol["models"][method][str(seed)] != binding["checkpoint_sha256"]
                    or binding["site_uniform_sha256"] != old["site_uniform_sha256"]):
                raise ValueError("Frozen control archives differ in model identity or site streams")
            archive.append(dict(**binding, archived_control=True))

        means, cholesky = frozen_moments(jo, fp, record, ids, groups)
        model, cfg = load_model(checkpoint, "cuda")
        if not cfg.get("soap_spec") or cfg["condition_mode"] != "continuous_percentile" or model.latent_dim != 2:
            raise ValueError("Expected frozen two-dimensional continuous-percentile SOAP model")
        diag = calibrations[seed]
        direction = np.asarray(diag["direction"], dtype=np.float64)
        if direction.shape != (2,) or not np.isclose(np.linalg.norm(direction), 1., atol=1e-10):
            raise ValueError("Invalid frozen steering direction")
        original_direction = direction.astype(np.float32)
        targets = {(p["index"], p["quantile"]): p for p in diag["targets"]}
        packs = {k: [] for k in ("occupancy", "canonical_vacancy_codes", "request_index", "quantile", "ordering", "z")}
        stream_hashes = []
        with np.load(old["path"], allow_pickle=False) as original, torch.no_grad():
            for req in requests:
                i = req["index"]
                uniforms, normal = jo.proposed_streams(seed, i)
                stream_hash = hashlib.sha256(uniforms.tobytes()).hexdigest()
                if stream_hash != old["site_uniform_sha256"][i]:
                    raise ValueError("Replicated uniform stream differs from the original test")
                stream_hashes.append(stream_hash)
                ut = torch.as_tensor(uniforms, device="cuda")
                cond = resolve_request(cfg, jo.N_TARGET, energy_target_eV_atom=req["target_eV_atom"])[0]
                cc = torch.as_tensor(cond, device="cuda").expand(jo.DRAWS, -1)
                for q in ("q25", "q75"):
                    target = targets[(i, q)]
                    if target["target_power"] != jo.request_power(ref, i, q):
                        raise ValueError("Archived projection and physical request disagree")
                    t = target["projected_latent"]
                    use = (original["request_index"] == i) & (original["quantile"] == q)
                    if use.sum() != jo.DRAWS:
                        raise ValueError("Original raw draw count changed")
                    original_z = (normal if t is None else normal + (
                        np.float32(t) - normal @ original_direction)[:, None] * original_direction)
                    if not np.array_equal(original["z"][use], original_z):
                        raise ValueError("Archived original arm failed exact float32 latent replay")
                    z = conditioned_draws(normal, means[i], cholesky[i], direction, t)
                    x = model.sample(cc, jo.N_TARGET, z=torch.as_tensor(z, device="cuda"), uniforms=ut)
                    _, codes = canonicalize(x, inverse)
                    masks = x.cpu().numpy().astype(np.uint8)
                    if not np.isin(masks, [0, 1]).all() or not np.all(masks.sum(1) == jo.N_TARGET):
                        raise ValueError("Proposals violate the exact Li count")
                    packs["occupancy"].append(masks)
                    packs["canonical_vacancy_codes"].append(np.asarray(codes))
                    packs["request_index"].append(np.full(jo.DRAWS, i))
                    packs["quantile"].append(np.full(jo.DRAWS, q))
                    packs["ordering"].append(jo.ordering(masks, kernel))
                    packs["z"].append(z)
                    sd = np.linalg.norm(cholesky[i].T @ direction)
                    projected.append(dict(fit_seed=seed, index=i, quantile=q, absolute_projection=t,
                                          target_prior_sd=None if t is None else float((t-means[i] @ direction)/sd)))
        out = args.output / f"{CALIBRATED}_{seed}.npz"
        with out.open("xb") as stream:
            np.savez_compressed(stream, **{k: np.concatenate(parts) for k, parts in packs.items()})
        archive.append(dict(method=CALIBRATED, seed=seed, path=str(out), sha256=jo.sha(out),
                            checkpoint_sha256=record["sha256"], posterior_sha256=record["posterior_sha256"],
                            site_uniform_sha256=stream_hashes, archived_control=False))
        print(f"Frozen calibrated seed {seed} ({len(requests) * 2 * jo.DRAWS} draws)", flush=True)
    return archive, projected


def score(args, jo, comparison, previous, requests, ref, archive, joint, joint_receipt):
    import csv

    codes, role, train, energy, _, paths = comparison.protected_source(args.previous, previous)
    cache_sha = jo.sha(paths["SEARCH_reference"])
    if cache_sha != joint_receipt["cache_sha256"]:
        raise ValueError("The frozen scoring cache changed")
    lookup = {int(k): i for i, k in enumerate(codes)}
    eligible = (role == "search") & ~train
    rows, paired = [], []
    for record in archive:
        path = Path(record["path"])
        check_hash(jo, path, record["sha256"])
        by_request, by_order = jo.measure(path, record["method"], record["seed"], requests, ref,
                                          lookup, eligible, energy, role)
        rows.extend(by_request)
        paired.extend(by_order)
    fit = jo.summary(rows, ("method", "fit_seed"))
    order = jo.summary(paired, ("method", "fit_seed"))
    original_summary = joint / "fit_summary.csv"
    check_hash(jo, original_summary, joint_receipt["tabular_outputs_sha256"][original_summary.name])
    with original_summary.open() as stream:
        original = {(r["method"], int(r["fit_seed"])): r for r in csv.DictReader(stream)}
    for r in fit:
        if r["method"] == CALIBRATED:
            continue
        old = original[(r["method"], r["fit_seed"])]
        for name in ("targeted_novel_energy_yield_mean", "joint_targeted_novel_yield_mean"):
            if float(old[name]) != r[name]:
                raise ValueError(f"Old control scores failed exact replay: {r['method']} {r['fit_seed']}")

    output = args.output
    for filename, records in (("per_request.csv", rows), ("paired_order_per_request.csv", paired),
                              ("fit_summary.csv", fit), ("paired_order_by_fit.csv", order),
                              ("summary.csv", jo.summary(fit, ("method",), across_fits=True)),
                              ("paired_order_summary.csv", jo.summary(order, ("method",), across_fits=True))):
        jo.write_csv(output / filename, records)
    contrasts = []
    for name, records in (
        ("joint_targeted_novel_yield", fit), ("targeted_novel_energy_yield", fit),
        ("order_power_high_minus_low", order), ("order_power_high_minus_low_when_both_energy_hit", order),
    ):
        by_fit = {(r["method"], r["fit_seed"]): r[name + "_mean"] for r in records}
        for better, baseline in ((CALIBRATED, ORIGINAL), (CALIBRATED, EXPLICIT), (EXPLICIT, ORIGINAL)):
            values = {seed: (by_fit[(better, seed)] - by_fit[(baseline, seed)]
                             if by_fit[(better, seed)] is not None and by_fit[(baseline, seed)] is not None else None)
                      for seed in SEEDS}
            complete = [x for x in values.values() if x is not None]
            contrasts.append(dict(method=better, reference=baseline, metric=name,
                                  mean_difference=float(np.mean(complete)) if complete else None,
                                  paired_seed_SD=float(np.std(complete, ddof=1)) if len(complete) > 1 else None,
                                  n_pairs=len(complete), seed_differences_json=json.dumps(values)))
    jo.write_csv(output / "paired_model_comparison.csv", contrasts)
    return cache_sha, next(r for r in contrasts if r["metric"] == "joint_targeted_novel_yield"
                           and r["method"] == CALIBRATED and r["reference"] == ORIGINAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("previous", "source", "prior-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()

    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    import torch

    sys.path.insert(0, str(args.source / "scripts" / "soap_training_20261125"))
    import joint_order as jo
    import frozen_prior as fp

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    (joint, receipt, previous, parent, ids, groups, requests, ref,
     protocol, controls, calibrations, priors) = bound_inputs(jo, args)
    args.output.mkdir(parents=True, exist_ok=False)
    jo.write(args.output / "protocol.json", dict(
        status="FROZEN_BEFORE_PROPOSALS", seeds=SEEDS, draws_per_joint_request=jo.DRAWS,
        calibrated_prior="TRAIN per-window moment-matched Gaussian conditional on original joint study's absolute d dot z.",
        pairing="Same 18 physical/energy requests, ordering direction and projections, site uniforms and base Gaussian streams.",
        assessment="Archived original and explicit-order AR raw draws re-scored with new calibrated arm in frozen SEARCH.",
        parent_sha256=jo.sha(parent), source_sha256=jo.sha(Path(__file__)),
        frozen_joint_protocol_sha256=receipt["protocol_sha256"], frozen_joint_generation_sha256=receipt["generation_sha256"],
        frozen_prior_generation_sha256=jo.sha(args.prior_run / "frozen_prior" / "generation_receipt.json"),
        scoring_source_sha256=jo.sha(Path(jo.__file__)), moment_source_sha256=jo.sha(Path(fp.__file__)),
    ))
    archive, projected = generate(args, jo, fp, parent, ids, groups, requests, ref, protocol, controls, calibrations, priors)
    generation = args.output / "generation.json"
    jo.write(generation, dict(status="FROZEN_BEFORE_SEARCH_READOUT", archive=archive, projections=projected))
    cache_sha, primary = score(args, jo, fp.comparison, previous, requests, ref, archive, joint, receipt)
    jo.write(args.output / "receipt.json", dict(
        status="COMPLETE_THREE_WAY_JOINT_COMPARISON", wall_seconds=time.monotonic()-start,
        job=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
        protocol_sha256=jo.sha(args.output / "protocol.json"), generation_sha256=jo.sha(generation),
        attempts_scored=len(archive) * 18 * jo.DRAWS, new_attempts=len(SEEDS) * 18 * jo.DRAWS,
        max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
        max_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
        primary_paired_calibration_contrast=primary, original_control_scores_replayed=2 * len(SEEDS),
        cache_sha256=cache_sha, protected_energies_read=0, new_DFT_calls=0, new_MLIP_calls=0, new_training_updates=0,
        tabular_outputs_sha256={p.name: jo.sha(p) for p in sorted(args.output.glob("*.csv"))},
    ))
    print(json.dumps(primary), flush=True)


if __name__ == "__main__":
    main()
