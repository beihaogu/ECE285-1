"""Paired energy and physical layer-order targeting with fixed TRAIN requests."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from cathode_cvae.continuous_energy import encode
from cathode_cvae.learning.explicit_layer_condition import (
    energy_index, fit_reference, order_kernel, ordering, request_power, validate_reference,
)
from cathode_cvae.runtime import require_compute_allocation


N_TARGET = 12
DRAWS = 512
LATENT_CAP = 1.281551565545  # 90th percentile of the standard normal.
ORDER_TIE = 1e-12  # Treat symmetry and FP64 algebraic ties as inclusive.
LOCAL_SCRIPTS = Path(__file__).resolve().parent.parent / "local_latent_20261124"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, records):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def frozen_training(previous, parent):
    protocol_path = previous / "protocol.json"
    protocol = read(protocol_path)
    prep = read(previous / "preparation_receipt.json")
    data, requests = previous / "learning.npz", previous / "requests.json"
    if (sha(protocol_path) != prep["protocol_sha256"] or sha(data) != prep["data_sha256"]
            or sha(requests) != prep["requests_sha256"]
            or sha(parent) != protocol["inputs_sha256"][protocol["parent"]]):
        raise ValueError("Frozen TRAIN input or physical parent differs from the original run")
    with np.load(data, allow_pickle=False) as z:
        split = z["split"].astype(str)
        if set(split) != {"train", "val"}:
            raise ValueError("Training input must have TRAIN and VAL rows only")
        use = split == "train"
        occupancy, energy = z["occupancy"][use], z["energy_eV_atom"][use]
        ids = z["structure_ids"][use].astype(str)
    if ids.tolist() != protocol["train_ids"]:
        raise ValueError("TRAIN order or identities changed")
    return protocol, occupancy, energy, ids, read(requests)


def prepare(args):
    _, x, energy, ids, requests = frozen_training(args.previous, args.parent)
    reference = fit_reference(args.parent, x, energy, requests, train_ids=ids)
    write(args.output, reference)
    print(f"TRAIN reference {reference['identity']} covers {reference['train_count']} masks")


def proposed_streams(seed, request_index, n=DRAWS):
    def rng(purpose):
        return np.random.default_rng(np.random.SeedSequence([20261116, seed, request_index, purpose]))

    return (rng(0).random((n, 24), dtype=np.float32),
            rng(1).standard_normal((n, 2)).astype(np.float32))


def calibration(model, cfg, train_x, train_energy, train_order, requests, ref):
    """Linear inverse calibrated from expected noisy TRAIN posterior pairs.

    Center the covariance within energy windows. The denominator includes
    posterior noise, so a numerical difference of posterior means alone
    cannot masquerade as a strong regression on sampled latents.
    """
    import torch

    c = encode(cfg["continuous_energy_reference"], N_TARGET, train_energy,
               mode="continuous_percentile")
    means, variance = [], []
    with torch.no_grad():
        for start in range(0, len(train_x), DRAWS):
            rows = slice(start, start+DRAWS)
            x = torch.as_tensor(train_x[rows], dtype=torch.float32, device="cuda")
            cc = torch.as_tensor(c[rows], device="cuda")
            m, logv = model.encode(x, cc)
            means.append(m.cpu().numpy().astype(np.float64))
            variance.append(np.exp(logv.cpu().numpy().astype(np.float64)))
    mu, variance = np.concatenate(means), np.concatenate(variance)
    groups = energy_index(train_energy, requests)
    group_mu = np.stack([mu[groups == i].mean(0) for i in range(len(requests))])
    group_power = np.array([train_order[groups == i].mean() for i in range(len(requests))])
    centered_mu = mu - group_mu[groups]
    centered_power = train_order - group_power[groups]
    covariance = centered_mu.T @ centered_power / len(train_order)
    norm = float(np.linalg.norm(covariance))
    direction = covariance/norm if norm > 0. else np.array([1., 0.])
    projected_variance = float(np.mean((centered_mu @ direction)**2 + variance @ direction**2))
    slope = norm/projected_variance
    targets = []
    for i in range(len(requests)):
        for q in ("q25", "q75"):
            power = request_power(ref, i, q)
            raw = float(group_mu[i] @ direction + (power-group_power[i])/slope) if slope > 1e-12 else None
            projection = float(np.clip(raw, -LATENT_CAP, LATENT_CAP)) if raw is not None else None
            targets.append(dict(index=i, quantile=q, target_power=power, projected_latent=projection,
                                unconstrained_projected_latent=raw,
                                clamp_active=projection != raw if raw is not None else False))
    return direction.astype(np.float32), dict(
        direction=direction.tolist(), covariance=covariance.tolist(),
        group_mean_power=group_power.tolist(), group_mean_mu=group_mu.tolist(),
        posterior_predictor_variance=projected_variance, slope=slope,
        standardized_slope=slope*np.sqrt(projected_variance)/ref["scale"], targets=targets,
    )


def summary(rows, by, *, across_fits=False):
    keys = [k for k in rows[0] if k not in {"method", "fit_seed", "quantile", "index"}]
    if across_fits:
        keys = [k for k in keys if k.endswith("_mean")]
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in by), []).append(row)
    output = []
    for key, entries in groups.items():
        result = dict(zip(by, key))
        result["fits" if across_fits else "rows"] = len(entries)
        for metric in keys:
            values = [e[metric] for e in entries if e[metric] is not None]
            name = metric.removesuffix("_mean") if across_fits else metric
            result[f"{name}_mean"] = float(np.mean(values)) if values else None
            result[f"{name}_SD"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        output.append(result)
    return output


def measure(path, method, seed, requests, ref, lookup, eligible, energy, role):
    """Score frozen masks from the already-open SEARCH cache only."""
    rows, paired = [], []
    with np.load(path, allow_pickle=False) as data:
        order = data["ordering"]
        codes = data["canonical_vacancy_codes"]
        req = data["request_index"]
        quantile = data["quantile"].astype(str)
        idx = np.array([lookup[int(k)] for k in codes])
        actual_energy = np.full(len(idx), np.nan)
        search_draw = role[idx] == "search"
        actual_energy[search_draw] = energy[idx[search_draw]]
        hit = np.zeros(len(codes), dtype=bool)
        joint = np.zeros(len(codes), dtype=bool)
        target = np.empty(len(codes))
        for r in requests:
            i = r["index"]
            lo = -np.inf if r["lower_eV_atom"] is None else r["lower_eV_atom"]
            hi = np.inf if r["upper_eV_atom"] is None else r["upper_eV_atom"]
            for q in ("q25", "q75"):
                selected = (req == i) & (quantile == q)
                if selected.sum() != DRAWS:
                    raise ValueError("Budget changed within a paired request")
                power = request_power(ref, i, q)
                target[selected] = power
                energy_hit = selected & eligible[idx] & (actual_energy > lo) & (actual_energy <= hi)
                power_hit = order <= power + ORDER_TIE if q == "q25" else order >= power - ORDER_TIE
                both = energy_hit & power_hit
                hit |= energy_hit
                joint |= both
                unique_energy = np.unique(codes[energy_hit])
                unique_joint = np.unique(codes[both])
                rows.append(dict(method=method, fit_seed=seed, index=i, quantile=q,
                                 attempts=DRAWS, target_power=power,
                                 all_draws_order_power=float(order[selected].mean()),
                                 eligible_energy_hits=int(energy_hit.sum()),
                                 targeted_novel_energy_yield=len(unique_energy)/DRAWS,
                                 joint_targeted_novel_yield=len(unique_joint)/DRAWS,
                                 correct_energy_order_MAE=float(np.abs(order[energy_hit]-power).mean())
                                 if energy_hit.any() else None))
            low, high = (np.flatnonzero((req == i) & (quantile == q)) for q in ("q25", "q75"))
            differences = order[high]-order[low]
            both_energy = hit[low] & hit[high]
            paired.append(dict(method=method, fit_seed=seed, index=i,
                               order_power_high_minus_low=float(differences.mean()),
                               order_power_high_minus_low_when_both_energy_hit=(
                                   float(differences[both_energy].mean()) if both_energy.any() else None),
                               both_energy_hit_pairs=int(both_energy.sum()),
                               changed_orbit_fraction=float(np.mean(codes[high] != codes[low]))))
    return rows, paired


def run(args):
    require_compute_allocation()
    import torch
    from cathode_cvae.learning.generate_mask import load_model, resolve_request
    from cathode_cvae.learning.train_mask import canonicalize

    sys.path.insert(0, str(LOCAL_SCRIPTS))
    from analyse_comparison import protected_source

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Joint order evaluation expects one CUDA device")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    clock = time.monotonic()

    previous, study, parent = args.previous, args.run, args.parent
    protocol, train_x, train_energy, train_ids, requests = frozen_training(previous, parent)
    ref_path = args.reference or study / "layer_order_reference.json"
    ref = validate_reference(read(ref_path))
    if fit_reference(parent, train_x, train_energy, requests, train_ids=train_ids) != ref:
        raise ValueError("Explicit TRAIN reference does not match the frozen evaluation inputs")
    ext = read(previous / "extension_protocol.json")
    if ext["primary_protocol_sha256"] != sha(previous / "protocol.json"):
        raise ValueError("Frozen paired seed extension changed")
    seeds = protocol["fit_seeds"] + ext["additional_fit_seeds"]
    with np.load(parent, allow_pickle=False) as z:
        inverse = torch.as_tensor(np.argsort(z["permutations"], axis=1), device="cuda")
    kernel = order_kernel(parent)
    train_order = ordering(train_x, kernel)

    original_soap = study.parent / "hierarchical_soap_20261124"
    soap_cache = args.soap_cache or original_soap / "soap_cache.npz"
    soap_fits = args.soap_fits or original_soap / "fits" / "SOAP_CVAE"
    methods = {"Explicit_AR": (study / "fits" / "explicit_ar", None),
               "SOAP_CVAE": (soap_fits, soap_cache)}
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", dict(
        status="FROZEN_BEFORE_GENERATION", fit_seeds=seeds,
        reference_sha256=sha(ref_path), source_sha256=sha(Path(__file__)), parent_sha256=sha(parent),
        prior_protocol_sha256=sha(previous / "protocol.json"),
        models={method: {str(seed): sha(path / str(seed) / "last_update.pt") for seed in seeds}
                for method, (path, _) in methods.items()},
        soap_cache_sha256=sha(soap_cache), target_quantiles=["q25", "q75"],
        order_power_tie_tolerance=ORDER_TIE, attempts_per_request_and_quantile=DRAWS,
        latent_prior="Independent standard normal base. Match on a TRAIN-fitted linear physical direction and preserve the orthogonal component.",
        calibration="Within-window-centered TRAIN covariance with posterior Gaussian variance included; inverse regression capped at +/-1.281551565545 in prior SD units",
        streams="Original percentile study common site uniforms and standard-normal Gaussian draws, shared by both targets",
        interpretation="Novel configuration orbit in requested energy interval and at/beyond its raw TRAIN q25 or q75.",
    ))
    frozen = read(output / "protocol.json")
    bindings, calibration_rows = [], []
    for method, (root, cache) in methods.items():
        for seed in seeds:
            checkpoint = root / str(seed) / "last_update.pt"
            digest = sha(checkpoint)
            if digest != frozen["models"][method][str(seed)]:
                raise ValueError("Frozen checkpoint changed while generating")
            model, cfg = load_model(checkpoint, "cuda", soap_cache=cache)
            explicit = method == "Explicit_AR"
            if explicit:
                if model.latent_dim != 0 or cfg["condition_dim"] != 3:
                    raise ValueError("Expected a no-latent explicit-ordering AR checkpoint")
                declared = cfg.get("layer_order_condition")
                if validate_reference(declared)["identity"] != ref["identity"]:
                    raise ValueError("Explicit AR checkpoint has a different physical condition scale")
            else:
                if model.latent_dim != 2 or cfg["condition_dim"] != 2:
                    raise ValueError("Expected the frozen two-dimensional SOAP CVAE")
                direction, diag = calibration(model, cfg, train_x, train_energy, train_order, requests, ref)
                calibration_rows.append(dict(method=method, fit_seed=seed, **diag))
                projections = {(p["index"], p["quantile"]): p["projected_latent"] for p in diag["targets"]}

            packs = dict(occupancy=[], canonical_vacancy_codes=[], request_index=[],
                         quantile=[], ordering=[], z=[])
            site_hashes = []
            historical = read(previous / "proposals" / "AR_continuous_percentile" / f"{seed}.json")
            for req in requests:
                i = req["index"]
                u, normal = proposed_streams(seed, i)
                site_hash = hashlib.sha256(u.tobytes()).hexdigest()
                site_hashes.append(site_hash)
                if site_hash != historical["uniform_stream_sha256"][i]:
                    raise ValueError("Common site uniforms differ from the first experiment")
                ut = torch.as_tensor(u, device="cuda")
                for q in ("q25", "q75"):
                    order_target = request_power(ref, i, q)
                    if explicit:
                        c = resolve_request(cfg, N_TARGET, energy_target_eV_atom=req["target_eV_atom"],
                                            physical_target=order_target)[0]
                        z = np.empty((len(u), 0), np.float32)
                    else:
                        c = resolve_request(cfg, N_TARGET, energy_target_eV_atom=req["target_eV_atom"])[0]
                        level = projections[i, q]
                        z = normal if level is None else normal + (np.float32(level)-(normal@direction))[:, None]*direction
                    cc = torch.as_tensor(c, device="cuda").expand(len(u), -1)
                    x = model.sample(cc, N_TARGET, z=torch.as_tensor(z, device="cuda"), uniforms=ut)
                    _, codes = canonicalize(x, inverse)
                    masks = x.cpu().numpy().astype(np.uint8)
                    packs["occupancy"].append(masks)
                    packs["canonical_vacancy_codes"].append(np.asarray(codes))
                    packs["request_index"].append(np.full(len(u), i))
                    packs["quantile"].append(np.full(len(u), q))
                    packs["ordering"].append(ordering(masks, kernel))
                    packs["z"].append(z)
            out = output / f"{method}_{seed}.npz"
            with out.open("xb") as stream:
                np.savez_compressed(stream, **{k: np.concatenate(values) for k, values in packs.items()})
            bindings.append(dict(method=method, seed=seed, path=str(out), sha256=sha(out),
                                 checkpoint_sha256=digest, site_uniform_sha256=site_hashes))
    write(output / "generation.json", dict(status="FROZEN_BEFORE_SEARCH_READOUT",
                                          archive=bindings, SOAP_TRAIN_calibration=calibration_rows))

    codes, role, train, energy, _, paths = protected_source(previous, protocol)
    eligible = (role == "search") & ~train
    lookup = {int(k): i for i, k in enumerate(codes)}
    rows, intermediates = [], []
    for archive in bindings:
        path = Path(archive["path"])
        if sha(path) != archive["sha256"]:
            raise ValueError("Frozen proposal archive changed before scoring")
        cell, paired = measure(path, archive["method"], archive["seed"], requests, ref,
                               lookup, eligible, energy, role)
        rows.extend(cell)
        intermediates.extend(paired)

    write_csv(output / "per_request.csv", rows)
    write_csv(output / "paired_order_per_request.csv", intermediates)
    fit = summary(rows, ("method", "fit_seed"))
    fit_paired = summary(intermediates, ("method", "fit_seed"))
    write_csv(output / "fit_summary.csv", fit)
    write_csv(output / "paired_order_by_fit.csv", fit_paired)
    write_csv(output / "summary.csv", summary(fit, ("method",), across_fits=True))
    write_csv(output / "paired_order_summary.csv", summary(fit_paired, ("method",), across_fits=True))
    paired_effects = []
    for label, source, key in (
        ("joint_targeted_novel_yield", fit, "joint_targeted_novel_yield_mean"),
        ("targeted_novel_energy_yield", fit, "targeted_novel_energy_yield_mean"),
        ("order_power_high_minus_low", fit_paired, "order_power_high_minus_low_mean"),
        ("order_power_high_minus_low_when_both_energy_hit", fit_paired,
         "order_power_high_minus_low_when_both_energy_hit_mean"),
    ):
        index = {(r["method"], r["fit_seed"]): r[key] for r in source}
        values = [(index["Explicit_AR", s] - index["SOAP_CVAE", s])
                  if index["Explicit_AR", s] is not None and index["SOAP_CVAE", s] is not None
                  else None for s in seeds]
        observed = [v for v in values if v is not None]
        paired_effects.append(dict(metric=label, explicit_AR_minus_SOAP_mean=(
                                      float(np.mean(observed)) if observed else None),
                                  paired_seed_SD=float(np.std(observed, ddof=1)) if len(observed) > 1 else None,
                                  complete_pairs=len(observed), seed_differences_json=json.dumps(dict(zip(seeds, values)))))
    write_csv(output / "paired_model_comparison.csv", paired_effects)
    write(output / "receipt.json", dict(
        status="COMPLETE_FROZEN_PAIRED_JOINT_ORDER_STUDY", wall_seconds=time.monotonic()-clock,
        job=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
        protocol_sha256=sha(output / "protocol.json"), generation_sha256=sha(output / "generation.json"),
        cache_sha256=sha(paths["SEARCH_reference"]),
        attempts=len(methods)*len(seeds)*len(requests)*2*DRAWS,
        max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
        max_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
        new_MLIP_calls=0, new_DFT_calls=0, protected_energies_read=0,
        caveat="This compares practical request policies. Explicit conditioning and inferred inverse projection are different interventions, and a weak TRAIN posterior predictor can saturate the latent cap.",
        tabular_outputs_sha256={p.name: sha(p) for p in output.glob("*.csv")}))
    print(json.dumps(paired_effects))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare", help="Freeze TRAIN-only scale and physical targets")
    evaluate = modes.add_parser("run", help="Generate paired SOAP and explicit-AR proposals on one GPU")
    for mode in (prep, evaluate):
        for key in ("previous", "parent", "output"):
            mode.add_argument(f"--{key}", type=Path, required=True)
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--reference", type=Path)
    evaluate.add_argument("--soap-fits", type=Path)
    evaluate.add_argument("--soap-cache", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
