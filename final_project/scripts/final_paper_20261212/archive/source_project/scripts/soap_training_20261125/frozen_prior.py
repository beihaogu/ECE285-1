"""Paired prior calibration and ordering interventions on frozen SOAP checkpoints."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local_latent_20261124"))
import analyse_comparison as comparison
import latent_intervention as intervention


PRIORS = ("standard", "pooled", "conditional")
CONTRASTS = (("pooled", "standard"), ("conditional", "standard"), ("conditional", "pooled"))


def moment_fit(mu, logvar):
    """Match a Gaussian to the empirical mixture of diagonal posteriors."""
    mu = np.asarray(mu, dtype=np.float64)
    logvar = np.asarray(logvar, dtype=np.float64)
    if (mu.ndim != 2 or mu.shape[1] != 2 or len(mu) < 2 or mu.shape != logvar.shape
            or not np.isfinite(mu).all() or not np.isfinite(logvar).all()):
        raise ValueError("Expected at least two finite two-dimensional posterior rows")
    mean = mu.mean(axis=0)
    residual = mu - mean
    covariance = residual.T @ residual / len(mu) + np.diag(np.exp(logvar).mean(axis=0))
    return mean, covariance, np.linalg.cholesky(covariance)


def prior_and_sweeps(eps, mean, cholesky, direction):
    """Move the physical projection from its q10 to q90, holding paired whitened residuals."""
    axis = cholesky.T @ direction
    width = np.linalg.norm(axis)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Prior has no variance along the ordering direction")
    axis /= width
    offset = eps @ axis
    project = lambda e: (mean + e @ cholesky.T).astype(np.float32)
    return {"prior": project(eps),
            "order_low": project(eps + (-intervention.CLAMP-offset)[:, None] * axis),
            "order_high": project(eps + (intervention.CLAMP-offset)[:, None] * axis)}


def encode_train(model, cfg, masks, groups, requests, resolve_request):
    import torch

    mu = np.empty((len(masks), 2), np.float64)
    logvar = np.empty_like(mu)
    for req in requests:
        indices = np.flatnonzero(groups == req["index"])
        c = resolve_request(cfg, intervention.LI_COUNT, energy_target_eV_atom=req["target_eV_atom"])[0]
        for chunk in np.array_split(indices, max(1, (len(indices)+511)//512)):
            x = torch.as_tensor(masks[chunk], dtype=torch.float32, device="cuda")
            condition = torch.as_tensor(c, dtype=torch.float32, device="cuda").expand(len(chunk), -1)
            with torch.no_grad():
                m, lv = model.encode(x, condition)
            mu[chunk] = m.cpu().numpy()
            logvar[chunk] = lv.cpu().numpy()
    return mu, logvar


def binding(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_once(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def generate(args, protocol, output, requests, data, prep):
    import torch
    from cathode_cvae.learning.generate_mask import load_model, resolve_request
    from cathode_cvae.learning.train_mask import canonicalize

    previous, study = args.previous, args.soap_study
    with np.load(data, allow_pickle=False) as archive:
        split = archive["split"].astype(str)
        if set(split) != {"train", "val"}:
            raise ValueError("Only the bound TRAIN/VAL survey is supported")
        train = split == "train"
        x = archive["occupancy"][train]
        ids = archive["structure_ids"][train].astype(str)
        train_e = archive["energy_eV_atom"][train]
    if ids.tolist() != protocol["train_ids"] or not np.all(x.sum(1) == intervention.LI_COUNT):
        raise ValueError("Original TRAIN role, mask order, or composition changed")
    groups = intervention.energy_index(train_e, requests)
    if np.min(np.bincount(groups, minlength=9)) < 2:
        raise ValueError("Conditional prior requires posterior support in every TRAIN window")
    parent = Path(protocol["parent"])
    if binding(parent) != protocol["inputs_sha256"][str(parent)]:
        raise ValueError("Physical parent changed")
    with np.load(parent, allow_pickle=False) as archive:
        perms = archive["permutations"]
    inverse = torch.as_tensor(np.argsort(perms, axis=1), device="cuda")
    kernel = intervention.order_kernel(parent, perms)
    order_scale = float(intervention.ordering(x, kernel).std())
    if not order_scale > 0:
        raise ValueError("TRAIN ordering has no variation")
    orient_path = study / "interventions" / "generation_receipt.json"
    orientations = {(r["method"], r["fit_seed"]): r for r in json.loads(orient_path.read_text())["direction_diagnostics"]}
    checkpoints, proposals = [], []
    arms = [f"{p}_{arm}" for p in PRIORS for arm in ("prior", "order_low", "order_high")]
    request_idx = np.repeat(np.arange(9), intervention.DRAWS_PER_REQUEST)
    for seed in intervention.SEEDS:
        checkpoint = study / "fits" / "SOAP_CVAE" / str(seed) / "last_update.pt"
        original = study / "proposals" / "SOAP_CVAE" / f"{seed}.npz"
        meta = json.loads(original.with_suffix(".json").read_text())
        checkpoint_sha = binding(checkpoint)
        if (binding(original) != meta["proposal_sha256"] or meta["checkpoint_sha256"] != checkpoint_sha
                or prep["requests_sha256"] != meta["condition_requests_sha256"] or meta["fit_seed"] != seed):
            raise ValueError(f"Bound SOAP checkpoint/proposal identity mismatch: {seed}")
        model, cfg = load_model(checkpoint, "cuda", soap_cache=study / "soap_cache.npz")
        if not cfg.get("soap_spec") or model.latent_dim != 2 or cfg["condition_mode"] != "continuous_percentile":
            raise ValueError("Expected the frozen two-dimensional SOAP model with continuous percentile conditioning")
        orient = orientations[("SOAP_CVAE", seed)]
        direction = np.asarray(orient["direction"], dtype=np.float64)
        if direction.shape != (2,) or not np.isclose(np.linalg.norm(direction), 1., atol=1e-6):
            raise ValueError("Invalid archived TRAIN-defined ordering direction")
        direction /= np.linalg.norm(direction)
        mu, lv = encode_train(model, cfg, x, groups, requests, resolve_request)
        pooled = moment_fit(mu, lv)
        conditional = [moment_fit(mu[groups == i], lv[groups == i]) for i in range(9)]
        fit_path = output / f"train_posterior_{seed}.npz"
        np.savez_compressed(fit_path, structure_ids=ids, window=groups, mu=mu, logvar=lv, ordering_direction=direction,
            pooled_mean=pooled[0], pooled_covariance=pooled[1], pooled_cholesky=pooled[2],
            window_mean=np.stack([f[0] for f in conditional]), window_covariance=np.stack([f[1] for f in conditional]),
            window_cholesky=np.stack([f[2] for f in conditional]))
        checkpoints.append(dict(seed=seed, path=str(checkpoint), sha256=checkpoint_sha,
            role="frozen SOAP model", posterior_path=str(fit_path), posterior_sha256=binding(fit_path)))
        all_draws = {arm: [] for arm in arms}
        stream_hashes = []
        for req in requests:
            i = req["index"]
            uniforms, eps = intervention.streams(seed, i)
            stream_hashes.append(hashlib.sha256(uniforms.tobytes()).hexdigest())
            if stream_hashes[-1] != meta["uniform_stream_sha256"][i]:
                raise ValueError(f"Changed frozen site stream: {seed}, {i}")
            u = torch.as_tensor(uniforms, device="cuda")
            c0 = resolve_request(cfg, intervention.LI_COUNT, energy_target_eV_atom=req["target_eV_atom"])[0]
            c = torch.as_tensor(c0, device="cuda").expand(intervention.DRAWS_PER_REQUEST, -1)
            for name, fit in zip(PRIORS, ((np.zeros(2), np.eye(2), np.eye(2)), pooled, conditional[i])):
                for sweep, z in prior_and_sweeps(eps, fit[0], fit[2], direction).items():
                    with torch.no_grad():
                        samples = model.sample(c, intervention.LI_COUNT, z=torch.as_tensor(z, device="cuda"), uniforms=u)
                    _, code = canonicalize(samples, inverse)
                    raw = samples.cpu().numpy()
                    if not np.all(raw.sum(axis=1) == intervention.LI_COUNT) or not np.isin(raw, [0, 1]).all():
                        raise ValueError("Decoder violated its hard composition constraint")
                    all_draws[f"{name}_{sweep}"].append((raw.astype(np.uint8), code, z))
        result = {"request_index": request_idx}
        for arm, chunks in all_draws.items():
            raw, code, z = (np.concatenate(values) for values in zip(*chunks))
            result.update({f"{arm}_occupancy": raw, f"{arm}_codes": code, f"{arm}_z": z,
                           f"{arm}_order_power": intervention.ordering(raw, kernel)})
        with np.load(original, allow_pickle=False) as archived:
            if (not np.array_equal(request_idx, archived["request_index"])
                    or not np.array_equal(result["standard_prior_occupancy"], archived["occupancy"])
                    or not np.array_equal(result["standard_prior_codes"], archived["canonical_vacancy_codes"])):
                raise ValueError(f"Standard-normal SOAP proposals fail exact archived replay: {seed}")
        path = output / f"proposals_{seed}.npz"
        np.savez_compressed(path, **result)
        proposals.append(dict(seed=seed, path=str(path), sha256=binding(path), raw_arms=arms,
            original_proposals=str(original), original_proposals_sha256=meta["proposal_sha256"],
            uniform_stream_sha256=stream_hashes, exact_standard_replay=True))
        print(f"Frozen SOAP priors and sweeps for {seed}", flush=True)
        del model
    return dict(checkpoints=checkpoints, proposal_archives=proposals, ordering_training_sd=order_scale,
                ordering_source_sha256=binding(orient_path), TRAIN_window_counts=np.bincount(groups, minlength=9).tolist())


def score(output, raw, args, protocol, requests):
    population, role, seen, energy, _, paths = comparison.protected_source(args.previous, protocol)
    lookup = {int(c): i for i, c in enumerate(population)}
    reference = json.loads((args.previous/"continuous_reference.json").read_text())
    fits, per_req, sweeps, per_seed = [], [], [], []
    for entry in raw["proposal_archives"]:
        path = Path(entry["path"])
        if binding(path) != entry["sha256"]:
            raise ValueError("Frozen sampling archive changed before scoring")
        seed, rows, scores = entry["seed"], {}, {}
        with np.load(path, allow_pickle=False) as masks:
            q = masks["request_index"]
            for arm in entry["raw_arms"]:
                codes = masks[arm+"_codes"]
                rows[arm], req = comparison.measure(arm, seed, codes, q, role, seen, energy, population,
                                                      requests, reference, protocol)
                fits.append(rows[arm]); per_req.extend(req)
                positions = np.asarray([lookup[int(c)] for c in codes])
                labeled = role[positions] == "search"
                good = labeled & (intervention.energy_index(energy[positions], requests) == q)
                scores.update({arm+"_search": labeled, arm+"_interval_hit": good,
                               arm+"_novel_interval_hit": good & ~seen[positions], arm+"_eV_atom": energy[positions]})
            for name in PRIORS:
                low, high = name+"_order_low", name+"_order_high"
                delta = masks[high+"_order_power"] - masks[low+"_order_power"]
                de = (scores[high+"_eV_atom"] - scores[low+"_eV_atom"]) * protocol["atoms"] * 1000.
                for request in [-1, *range(9)]:
                    block = np.ones(len(q), bool) if request == -1 else q == request
                    paired = block & scores[high+"_interval_hit"] & scores[low+"_interval_hit"]
                    both_novel = block & scores[high+"_novel_interval_hit"] & scores[low+"_novel_interval_hit"]
                    coverage = lambda selector: float(delta[selector].mean()) if selector.any() else None
                    sweeps.append(dict(prior=name, fit_seed=seed, request_index=request,
                        attempts=int(block.sum()), both_correct_pairs=int(paired.sum()), both_novel_correct_pairs=int(both_novel.sum()),
                        all_draw_order_power_shift=float(delta[block].mean()),
                        all_draw_order_shift_TRAIN_SD=float(delta[block].mean()/raw["ordering_training_sd"]),
                        both_correct_order_power_shift=coverage(paired), both_novel_correct_order_power_shift=coverage(both_novel),
                        both_correct_mean_energy_shift_meV_cell=float(de[paired].mean()) if paired.any() else None,
                        orbit_changed_fraction=float((masks[high+"_codes"][block] != masks[low+"_codes"][block]).mean())))
        np.savez_compressed(path.with_suffix(".scores.npz"), request_index=q, **scores)
        for high, low in CONTRASTS:
            for measured in comparison.METRICS:
                value = rows[high+"_prior"][measured] - rows[low+"_prior"][measured]
                per_seed.append(dict(contrast=f"{high}_vs_{low}", fit_seed=seed, metric=measured, difference=value))
    contrast_rows = []
    for high, low in CONTRASTS:
        tag = f"{high}_vs_{low}"
        for metric in comparison.METRICS:
            differences = [r["difference"] for r in per_seed if r["contrast"] == tag and r["metric"] == metric]
            contrast_rows.append(dict(contrast=tag, metric=metric, fits=len(differences),
                paired_mean=statistics.mean(differences), paired_SD=statistics.stdev(differences),
                seed_differences_json=json.dumps(differences)))
    detail_fields = [k for k in sweeps[0] if k not in {"prior", "fit_seed", "request_index"}]
    for name, rows in (("per_fit.csv", fits), ("per_request.csv", per_req),
                ("summary.csv", intervention.means(fits, comparison.METRICS, ("method",))),
                ("paired_per_fit.csv", per_seed), ("paired_contrasts.csv", contrast_rows),
                ("ordering_per_fit.csv", sweeps), ("ordering_summary.csv", intervention.means(sweeps, detail_fields, ("prior", "request_index")))):
        comparison.write_csv(output/name, rows)
    return dict(SEARCH_reference=dict(path=str(paths["SEARCH_reference"]), sha256=binding(paths["SEARCH_reference"])),
                primary_contrast=next(r for r in contrast_rows if r["contrast"] == "conditional_vs_standard"
                    and r["metric"] == "novel_correct_interval_yield"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "previous", "soap-study", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Frozen prior calibration requires exactly one visible GPU")
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    protocol = json.loads((args.previous/"protocol.json").read_text())
    prep = json.loads((args.previous/"preparation_receipt.json").read_text())
    source = args.previous/"learning.npz"
    request_path = args.previous/"requests.json"
    if (binding(source) != prep["data_sha256"] or binding(request_path) != prep["requests_sha256"]
            or binding(args.previous/"protocol.json") != prep["protocol_sha256"]):
        raise ValueError("Frozen request/survey/protocol identity changed")
    requests = json.loads(request_path.read_text())
    if [req["index"] for req in requests] != list(range(9)):
        raise ValueError("Expected all nine frozen intervals")
    args.output.mkdir(parents=True, exist_ok=False)
    write_once(args.output/"protocol.json", dict(status="FROZEN_BEFORE_PROPOSALS", fit_seeds=intervention.SEEDS,
        source_sha256=binding(Path(__file__)), source_protocol_sha256=prep["protocol_sha256"],
        source_data_sha256=prep["data_sha256"], requests_sha256=prep["requests_sha256"],
        current_run_protocol_sha256=binding(args.run/"protocol.json"), priors=PRIORS,
        comparison_source_sha256=binding(Path(comparison.__file__)), raw_draws_per_window=intervention.DRAWS_PER_REQUEST,
        arms="One prior draw stream and one low/high ordering pair per Gaussian condition. Same site uniforms and base normals in all.",
        prior_fit="Moment match empirical TRAIN posterior mixture, each mask encoded at its assigned frozen window midpoint. Pooled weights uniform over all TRAIN masks. Conditional weights uniform over TRAIN masks in the same window.",
        ordering="Archived TRAIN-only oriented layer-order direction. Reset projection to q10/q90 of each prior Gaussian along that direction, preserving remaining whitened noise.",
        evaluation="Unchanged original TRAIN novelty exclusion. Cached SEARCH energies read only when all proposal archives have frozen. Standard prior generation exactly replays archived SOAP generation.",
        job=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID")))
    raw = generate(args, protocol, args.output, requests, source, prep)
    write_once(args.output/"generation_receipt.json", dict(status="FROZEN_BEFORE_SEARCH_READOUT", **raw))
    measured = score(args.output, raw, args, protocol, requests)
    write_once(args.output/"receipt.json", dict(status="COMPLETE_FROZEN_PRIOR_STUDY", elapsed_seconds=time.perf_counter()-start,
        max_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved(), max_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
        generation_sha256=binding(args.output/"generation_receipt.json"), protocol_sha256=binding(args.output/"protocol.json"),
        proposals=len(intervention.SEEDS)*9*len(PRIORS)*3*intervention.DRAWS_PER_REQUEST,
        exact_standard_replays=len(intervention.SEEDS), new_DFT_calls=0, new_MLIP_calls=0, sealed_TEST_labels_read=0,
        optimizer_updates=0, **measured))
    print(json.dumps(measured["primary_contrast"], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
