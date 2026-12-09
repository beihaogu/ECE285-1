"""Paired N24 vacancy-order interventions using the frozen SEARCH energy cache."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


SEEDS = tuple(range(2026111601, 2026111606))
DRAWS_PER_REQUEST = 512
LI_COUNT = 12
N_SITES = 24
N_ATOMS = 84
CLAMP = 1.281551565545  # Standard-normal 90th percentile.
SWEEPS = ("prior", "zero", "axis0_low", "axis0_high", "train_low", "train_high")
CONTRASTS = (("zero", "prior"), ("axis0_high", "axis0_low"),
             ("train_high", "train_low"))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def streams(seed, request):
    """Reuse the original percentile study's site uniforms and Gaussian draws."""
    def rng(purpose):
        state = np.random.SeedSequence([20261116, seed, request, purpose])
        return np.random.default_rng(state)
    return (rng(0).random((DRAWS_PER_REQUEST, N_SITES), dtype=np.float32),
            rng(1).standard_normal((DRAWS_PER_REQUEST, 2)).astype(np.float32))


def order_kernel(parent, permutations):
    """Weight matrix for layer-normal long-wavelength occupancy power."""
    with np.load(parent) as archive:
        cell = archive["cell_A"]
        positions = archive["positions_A"][archive["target_indices"]]
    if (len(positions) != N_SITES or
            not np.allclose(cell[:2] @ cell[2], 0., atol=1e-8)):
        raise ValueError("Expected the declared N24 layered parent")
    fraction_z = np.linalg.solve(cell.T, positions.T).T[:, 2]
    phase = 2 * np.pi * (fraction_z[:, None] - fraction_z[None, :])
    kernel = np.cos(phase) / LI_COUNT**2
    for p in permutations:
        if not np.allclose(kernel[np.ix_(p, p)], kernel, atol=1e-10, rtol=0):
            raise ValueError("Layer-normal order observable breaks parent symmetry")
    return kernel


def ordering(occupancy, kernel):
    centered = np.asarray(occupancy, dtype=np.float64) - LI_COUNT / N_SITES
    return np.maximum(0.0, np.einsum("ni,ij,nj->n", centered, kernel, centered,
                                    optimize=True))


def energy_index(energies, requests):
    # Requested intervals are (left, right]. The left search resolves exact ties.
    bounds = [req["upper_eV_atom"] for req in requests[:-1]]
    return np.searchsorted(bounds, energies, side="left")


def train_direction(model, cfg, train_x, train_energy, train_order, requests):
    """Presign one latent direction using only within-interval TRAIN covariance."""
    import torch
    from cathode_cvae.continuous_energy import encode

    condition = encode(cfg["continuous_energy_reference"], LI_COUNT, train_energy,
                       mode="continuous_percentile")
    posterior = []
    with torch.no_grad():
        for start in range(0, len(train_x), DRAWS_PER_REQUEST):
            end = start + DRAWS_PER_REQUEST
            x = torch.as_tensor(train_x[start:end], device="cuda", dtype=torch.float32)
            c = torch.as_tensor(condition[start:end], device="cuda")
            mean, logvar = model.encode(x, c)
            posterior.append(np.column_stack((mean.cpu().numpy(), logvar.cpu().numpy())))
    posterior = np.concatenate(posterior).astype(np.float64)
    mean, logvar = np.split(posterior, 2, axis=1)
    group = energy_index(train_energy, requests)
    centered_order = train_order.copy()
    centered_mean = mean.copy()
    for i in np.unique(group):
        take = group == i
        centered_order[take] -= train_order[take].mean()
        centered_mean[take] -= mean[take].mean(axis=0)
    covariance = centered_mean.T @ centered_order / len(centered_order)
    norm = float(np.linalg.norm(covariance))
    direction = covariance / norm if norm > 0. else np.array([1., 0.])
    return direction.astype(np.float32), dict(
        direction=direction.tolist(), covariance=covariance.tolist(), norm=norm,
        train_within_interval_order_sd=float(np.std(centered_order)),
        train_within_interval_posterior_mean_sd=np.std(centered_mean, axis=0).tolist(),
        train_posterior_sample_sd=np.sqrt(np.exp(logvar).mean(axis=0)).tolist(),
        fallback_no_covariance=(norm == 0.))


def sweep_latents(z, direction):
    """Fix one projection and preserve the orthogonal component for each draw."""
    axis = np.array([1., 0.], dtype=np.float32)
    alternatives = {"prior": z, "zero": np.zeros_like(z)}
    for name, vector in (("axis0", axis), ("train", direction)):
        projection = (z @ vector)[:, None]
        for label, scalar in (("low", -CLAMP), ("high", CLAMP)):
            alternatives[f"{name}_{label}"] = z + (np.float32(scalar) - projection) * vector
    return alternatives


def method_paths(previous, fits, use_ar, extra_cv):
    models = {"Full_CVAE": previous / "fits" / "CVAE_D2_continuous_percentile",
              "Local_CVAE": fits / "Local_CVAE"}
    if use_ar:
        models.update(Full_AR=previous / "fits" / "AR_continuous_percentile",
                      Local_AR=fits / "Local_AR")
    for specification in extra_cv:
        name, path = specification.split("=", 1)
        if name in models or not name.isidentifier():
            raise ValueError(f"Invalid or duplicate CVAE label {name}")
        models[name] = Path(path)
    return models


def means(rows, keys, by):
    """Summarize variability over fit seeds, not the number of generated masks."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in by), []).append(row)
    result = []
    for group, selected in groups.items():
        record = dict(zip(by, group))
        record["fits"] = len(selected)
        for key in keys:
            values = [float(row[key]) for row in selected if row[key] is not None]
            record[f"{key}_mean"] = float(np.mean(values)) if values else None
            record[f"{key}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        result.append(record)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--search", type=Path)
    parser.add_argument("--remaining-study", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-ar", action="store_true")
    parser.add_argument("--free-nats", action="store_true",
                        help="Evaluate only Local_Free_Nats with the same controls")
    parser.add_argument("--extra-cvae", action="append", default=[], metavar="NAME=FIT_DIRECTORY")
    args = parser.parse_args()

    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    import torch
    from cathode_cvae.learning.generate_mask import load_model, resolve_request
    from cathode_cvae.learning.train_mask import canonicalize

    if torch.cuda.device_count() != 1:
        raise ValueError("Each diagnostic worker expects one reserved GPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    previous = args.previous
    fits = args.fits / "fits" if (args.fits / "fits" / "Local_CVAE").is_dir() else args.fits
    use_ar = args.require_ar or (fits / "Local_AR").is_dir()
    models = ({"Local_Free_Nats": fits / "Local_Free_Nats"} if args.free_nats else
              method_paths(previous, fits, use_ar, args.extra_cvae))
    prior_methods = {"Full_CVAE": "CVAE_D2_continuous_percentile",
                     "Full_AR": "AR_continuous_percentile"}
    if args.remaining_study:
        if args.free_nats or args.extra_cvae:
            raise ValueError("The remaining study has a fixed intervention method list")
        fits = args.fits/"fits"
        models = {"Full_CVAE": previous/"fits"/prior_methods["Full_CVAE"],
                  "Full_AR": previous/"fits"/prior_methods["Full_AR"],
                  **{m: fits/m for m in ("Hierarchical_AR", "Hierarchical_CVAE", "SOAP_CVAE")}}
    args.output.mkdir(exist_ok=False, parents=True)
    protocol = read(previous / "protocol.json")
    parent, search = args.parent, args.search or Path(protocol["SEARCH_reference"])
    for path, original in ((parent, protocol["parent"]), (search, protocol["SEARCH_reference"])):
        if sha(path) != protocol["inputs_sha256"][original]:
            raise ValueError(f"Parent or SEARCH cache differs from the frozen input: {path}")
    data_path = previous / "learning.npz"
    requests_path = previous / "requests.json"
    prep = read(previous / "preparation_receipt.json")
    for path, key in ((data_path, "data_sha256"), (requests_path, "requests_sha256")):
        if sha(path) != prep[key]:
            raise ValueError(f"Frozen input changed: {path}")
    requests = read(requests_path)
    if [r["index"] for r in requests] != list(range(9)):
        raise ValueError("Expected nine original percentile requests")
    with np.load(data_path) as data:
        split = data["split"].astype(str)
        if set(split) != {"train", "val"}:
            raise ValueError("This worker accepts only the TRAIN/VAL survey")
        train = split == "train"
        train_x = data["occupancy"][train]
        train_ids = data["structure_ids"][train].astype(str)
        train_energy = data["energy_eV_atom"][train]
    if train_ids.tolist() != protocol["train_ids"] or not np.all(train_x.sum(1) == LI_COUNT):
        raise ValueError("TRAIN survey changed")
    with np.load(parent) as archive:
        permutations = archive["permutations"]
    inv = torch.as_tensor(np.argsort(permutations, axis=1), device="cuda")
    kernel = order_kernel(parent, permutations)
    train_order = ordering(train_x, kernel)
    _, train_codes = canonicalize(torch.as_tensor(train_x, device="cuda"), inv)
    # Bind the directions' construction and original model inputs before decoding.
    checkpoints = {method: {str(seed): sha(path / str(seed) / "last_update.pt")
                            for seed in SEEDS} for method, path in models.items()}
    write(args.output / "protocol.json", dict(
        status="FROZEN_BEFORE_GENERATION", checkpoints=checkpoints, models={k: str(v) for k, v in models.items()},
        fixed_fit_seeds=SEEDS, raw_draws_per_request=DRAWS_PER_REQUEST,
        request_sha256=sha(requests_path), source_sha256=sha(Path(__file__)),
        parent_sha256=sha(parent), train_sha256=sha(data_path), SEARCH_sha256=sha(search),
        order_observable="Squared first layer-normal Fourier component of occupancy centered at 0.5, divided by 12^2",
        intervention="Prior vs zero, first-axis q10 vs q90, and TRAIN-oriented projection q10 vs q90; same decoder site uniforms",
        direction="Unit vector of covariance between posterior mean and order power after centering both within each TRAIN interval. Fixed by TRAIN, before generated readout.",
        attempts="All attempts include duplicates, training orbits, and excluded roles. Only SEARCH labels are used.",
        replay="Historical full-context prior samples replay before any generated SEARCH energy readout.",
        statistical_unit="Five paired fits. Snapshots within a fit and outputs sharing site uniforms are not independent fits.",
        job=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
        gpu=torch.cuda.get_device_name()))

    files = []
    directions = []
    for method, directory in models.items():
        for seed in SEEDS:
            checkpoint = directory / str(seed) / "last_update.pt"
            if sha(checkpoint) != checkpoints[method][str(seed)]:
                raise ValueError(f"Checkpoint changed: {checkpoint}")
            model, cfg = load_model(checkpoint, "cuda", soap_cache=(
                args.fits/"soap_cache.npz" if method == "SOAP_CVAE" else None))
            if model.has_latent:
                direction, diag = train_direction(model, cfg, train_x, train_energy,
                                                  train_order, requests)
                directions.append(dict(method=method, fit_seed=seed, **diag))
            groups = {}
            uniform_hashes, layer_hashes = [], []
            for req in requests:
                site_u, prior_z = streams(seed, req["index"])
                uniform_hashes.append(hashlib.sha256(site_u.tobytes()).hexdigest())
                c = resolve_request(cfg, LI_COUNT, energy_target_eV_atom=req["target_eV_atom"])[0]
                c_dev = torch.as_tensor(c, device="cuda").expand(DRAWS_PER_REQUEST, -1)
                u_dev = torch.as_tensor(site_u, device="cuda")
                latents = (sweep_latents(prior_z, direction) if model.has_latent else
                           {"prior": np.empty((DRAWS_PER_REQUEST, 0), np.float32)})
                kwargs = {}
                if cfg.get("coarse_layer_decoder"):
                    from remaining_study import layer_uniforms
                    layer_u = layer_uniforms(seed, req["index"], DRAWS_PER_REQUEST)
                    layer_hashes.append(hashlib.sha256(layer_u.tobytes()).hexdigest())
                    kwargs["coarse_uniforms"] = torch.as_tensor(layer_u, device="cuda")
                for name, latent in latents.items():
                    z_dev = torch.as_tensor(latent, device="cuda")
                    with torch.no_grad():
                        x = model.sample(c_dev, LI_COUNT, z=z_dev, uniforms=u_dev, **kwargs)
                    raw = x.cpu().numpy().astype(np.uint8)
                    if not np.all(raw.sum(1) == LI_COUNT) or not np.isin(raw, [0, 1]).all():
                        raise ValueError("A draw violated the fixed-composition constraint")
                    _, codes = canonicalize(x, inv)
                    groups.setdefault(name, []).append((raw, codes, latent))
            generated = {}
            indices = np.repeat(np.arange(len(requests)), DRAWS_PER_REQUEST)
            for name, batches in groups.items():
                raw, codes, zs = (np.concatenate(values) for values in zip(*batches))
                generated.update({f"{name}_occupancy": raw, f"{name}_codes": codes,
                                  f"{name}_z": zs, f"{name}_order": ordering(raw, kernel)})
            if method in prior_methods or args.remaining_study:
                origin = previous if method in prior_methods else args.fits
                original = origin / "proposals" / prior_methods.get(method, method) / f"{seed}.npz"
                old = read(original.with_suffix(".json"))
                if (sha(original) != old["proposal_sha256"] or
                        uniform_hashes != old["uniform_stream_sha256"] or
                        old["checkpoint_sha256"] != checkpoints[method][str(seed)] or
                        (layer_hashes and old.get("layer_uniform_stream_sha256") != layer_hashes)):
                    raise ValueError(f"Historical proposal metadata changed: {original}")
                with np.load(original) as archive:
                    if (not np.array_equal(archive["request_index"], indices) or
                            not np.array_equal(archive["occupancy"], generated["prior_occupancy"]) or
                            not np.array_equal(archive["canonical_vacancy_codes"], generated["prior_codes"])):
                        raise ValueError(f"Historical samples did not replay: {method} seed {seed}")
            path = args.output / f"{method}_{seed}.npz"
            np.savez_compressed(path, request_index=indices, **generated)
            files.append(dict(method=method, fit_seed=seed, path=str(path),
                              sha256=sha(path), arms=list(groups),
                              uniform_sha256=uniform_hashes, layer_uniform_sha256=layer_hashes or None,
                              exact_replay=method in prior_methods,
                              primary_prior_replay=(method in prior_methods or args.remaining_study)))
            del model
            print(f"{method} seed {seed} frozen", flush=True)
    write(args.output / "generation_receipt.json", dict(
        status="FROZEN_BEFORE_SEARCH_READOUT", files=files, direction_diagnostics=directions))

    if sha(search) != protocol["inputs_sha256"][protocol["SEARCH_reference"]]:
        raise ValueError("SEARCH cache changed while generation was running")
    with np.load(search) as cache:
        if not np.all(cache["role"].astype(str) == "search"):
            raise ValueError("Only SEARCH cache entries are accepted")
        codes = cache["canonical_vacancy_codes"].astype(np.int64)
        if len(np.unique(codes)) != len(codes) or not np.all(cache["n_atoms"] == N_ATOMS):
            raise ValueError("Expected unique SEARCH orbits at the frozen composition")
        if not set(train_ids) <= set(cache["structure_ids"].astype(str)):
            raise ValueError("TRAIN references fall outside SEARCH")
        energy = cache["energy_eV"].astype(float) / N_ATOMS
    lookup = dict(zip(codes, energy))
    score_all(args.output, files, lookup, train_codes, requests, float(train_order.std()))
    write(args.output / "receipt.json", dict(status="COMPLETE", elapsed_seconds=time.monotonic()-start,
          max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
          max_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
          sealed_TEST_labels_read=0, new_MLIP_calls=0, new_DFT_calls=0,
          raw_attempts=sum(len(f["arms"]) for f in files)*len(requests)*DRAWS_PER_REQUEST,
          historical_prior_replays=sum(f["exact_replay"] for f in files),
          primary_prior_replays=sum(f["primary_prior_replay"] for f in files),
          generation_sha256=sha(args.output / "generation_receipt.json"),
          protocol_sha256=sha(args.output / "protocol.json")))


def arm_row(arm, block):
    codes, role, correct, power, energy = (arm[key][block] for key in
                                          ("codes", "role", "correct", "power", "energy"))
    novel = role == 2
    unique_correct, first = np.unique(codes[novel & correct], return_index=True)
    accepted_power = power[novel & correct][first]
    return dict(attempts=len(codes), SEARCH_draws=int(np.count_nonzero(role)),
                excluded_draws=int(np.count_nonzero(role == 0)),
                TRAIN_draws=int(np.count_nonzero(role == 1)),
                unique_novel_orbits=len(np.unique(codes[novel])),
                unique_novel_correct_orbits=len(unique_correct),
                novel_correct_interval_yield=len(unique_correct)/len(codes),
                SEARCH_mean_energy_eV_atom=float(np.nanmean(energy)) if np.any(role) else None,
                order_power_mean=float(power.mean()),
                novel_correct_order_power_mean=float(accepted_power.mean()) if len(first) else None,
                novel_correct_order_power_q90_minus_q10=(
                    float(np.diff(np.quantile(accepted_power, [.1, .9]))[0]) if len(first) else None))


def score_all(output, files, energy, train_codes, requests, order_scale):
    per_fit, per_request, paired_fit, paired_request = [], [], [], []
    for entry in files:
        path = Path(entry["path"])
        if sha(path) != entry["sha256"]:
            raise ValueError(f"Generated attempts changed: {path}")
        with np.load(path) as data:
            request = data["request_index"]
            common = [("all", np.ones(len(request), dtype=bool))]
            common += [(str(req["index"]), request == req["index"]) for req in requests]
            arms = {}
            for name in entry["arms"]:
                pc = data[f"{name}_codes"]
                e = np.array([energy.get(int(c), np.nan) for c in pc])
                role = np.where(np.isfinite(e), np.where(np.isin(pc, train_codes), 1, 2), 0)
                correct = (energy_index(e, requests) == request) & (role != 0)
                arms[name] = dict(codes=pc, power=data[f"{name}_order"], energy=e,
                                  role=role, correct=correct)
            identity = dict(method=entry["method"], fit_seed=entry["fit_seed"])
            readout = {"request_index": request}
            for name, arm in arms.items():
                for req_index, block in common:
                    persist = per_fit if req_index == "all" else per_request
                    persist.append(dict(**identity, arm=name, request=req_index, **arm_row(arm, block)))
                readout.update({f"{name}_{key}": arm[key] for key in ("role", "correct", "energy")})
            np.savez_compressed(path.with_suffix(".scores.npz"), **readout)
            for high, low in CONTRASTS:
                if high not in arms:
                    continue
                a, b = arms[high], arms[low]
                raw_diff = np.any(data[f"{high}_occupancy"] != data[f"{low}_occupancy"], axis=1)
                for req_index, block in common:
                    persist = paired_fit if req_index == "all" else paired_request
                    pair = block & (a["role"] > 0) & (b["role"] > 0)
                    correct_pair = pair & a["correct"] & b["correct"]
                    d_energy = (a["energy"][pair] - b["energy"][pair]) * N_ATOMS * 1e3
                    delta_order = a["power"] - b["power"]
                    n = int(block.sum())
                    d_mean = float(delta_order[block].mean())
                    y_a, y_b = (arm_row(m, block)["novel_correct_interval_yield"] for m in (a, b))
                    persist.append(dict(**identity, high=high, low=low, request=req_index,
                        attempts=n, raw_mask_changed=float(np.mean(raw_diff[block])),
                        orbit_changed=float(np.mean(a["codes"][block] != b["codes"][block])),
                        order_power_shift=d_mean, order_power_shift_in_TRAIN_SD=d_mean/order_scale,
                        both_correct_pairs=int(correct_pair.sum()),
                        both_correct_order_power_shift=float(delta_order[correct_pair].mean())
                        if correct_pair.any() else None,
                        both_SEARCH_pairs=int(pair.sum()),
                        SEARCH_energy_shift_meV_cell=float(d_energy.mean()) if len(d_energy) else None,
                        SEARCH_energy_RM_shift_meV_cell=float(np.sqrt(np.mean(d_energy**2)))
                        if len(d_energy) else None,
                        novel_correct_interval_yield_shift=y_a-y_b))
    write_csv(output / "per_fit.csv", per_fit)
    write_csv(output / "per_request.csv", per_request)
    write_csv(output / "paired_per_fit.csv", paired_fit)
    write_csv(output / "paired_per_request.csv", paired_request)
    metrics = [key for key in per_fit[0] if key not in {"method", "fit_seed", "arm", "request"}]
    write_csv(output / "summary.csv", means(per_fit, metrics, ("method", "arm")))
    metrics = [key for key in paired_fit[0] if key not in {"method", "fit_seed", "request", "high", "low"}]
    write_csv(output / "paired_summary.csv", means(paired_fit, metrics, ("method", "high", "low")))
    write_csv(output / "paired_request_summary.csv",
              means(paired_request, metrics, ("method", "request", "high", "low")))
    write(output / "score_schema.json", dict(
        role={"0": "excluded from SEARCH", "1": "TRAIN orbit", "2": "novel SEARCH orbit"},
        energy="eV/atom; NaN for excluded roles", ordering_training_sd=order_scale,
        both_correct_order_shift="Descriptive conditional comparison of pairs whose two energies hit the requested interval."))


if __name__ == "__main__":
    main()
