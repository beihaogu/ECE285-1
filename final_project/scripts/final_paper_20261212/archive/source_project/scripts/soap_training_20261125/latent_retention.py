"""Measure whether prior-sampled SOAP variants retain paired layer-order steering."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from frozen_prior import binding, comparison, intervention, prior_and_sweeps, write_once


# Method, directory, checkpoint name, optimizer updates in that checkpoint.
ARMS = (
    ("soap_reference", "SOAP_CVAE", "last_update.pt", 4000),
    ("soap_4000", "soap_length", "update_4000.pt", 4000),
    ("soap_6000", "soap_length", "last_update.pt", 6000),
    ("soap_beta02", "soap_beta02", "last_update.pt", 4000),
    ("soap_joint_prior", "soap_joint_prior", "last_update.pt", 4000),
    ("soap_moredata", "soap_moredata", "last_update.pt", 4000),
)


def read(path):
    return json.loads(path.read_text())


def validate_inputs(args):
    p = args.previous
    protocol = read(p/"protocol.json")
    prep = read(p/"preparation_receipt.json")
    for path, key in ((p/"protocol.json", "protocol_sha256"), (p/"learning.npz", "data_sha256"),
                      (p/"requests.json", "requests_sha256"), (args.run/"requests.json", "requests_sha256")):
        if binding(path) != prep[key]:
            raise ValueError(f"Frozen input changed: {path}")
    with np.load(p/"learning.npz", allow_pickle=False) as d:
        split = d["split"].astype(str)
        ids = d["structure_ids"].astype(str)
        original = d["occupancy"]
        train = split == "train"
        energies = d["energy_eV_atom"][train]
    if (set(split) != {"train", "val"} or ids[train].tolist() != protocol["train_ids"]
            or ids[~train].tolist() != protocol["val_ids"]):
        raise ValueError("Unexpected original calibration survey roles or masks")
    with np.load(args.run/"expanded/learning.npz", allow_pickle=False) as d:
        expanded_ids = d["structure_ids"].astype(str)
        row_for_id = {identity: row for row, identity in enumerate(expanded_ids)}
        if len(row_for_id) != len(expanded_ids) or not set(ids) <= row_for_id.keys():
            raise ValueError("Expanded data lacks uniquely indexed original calibration identities")
        matched = [row_for_id[identity] for identity in ids]
        expanded = d["occupancy"]
        if (not np.array_equal(expanded[matched], original)
                or not np.array_equal(d["split"][matched].astype(str), split)):
            raise ValueError("Expanded data altered original calibration rows or roles")
    parent = Path(protocol["parent"])
    if binding(parent) != protocol["inputs_sha256"][str(parent)]:
        raise ValueError("Frozen layer parent changed")
    return protocol, parent, original, expanded, train, energies


def checkpoint_binding(args, arm, directory, name, updates, seed):
    study = args.soap_study if arm == "soap_reference" else args.run
    checkpoint = study/"fits"/directory/str(seed)/name
    proposal_method = "SOAP_CVAE" if arm == "soap_reference" else arm
    archive = study/"proposals"/proposal_method/f"{seed}.npz"
    meta = read(archive.with_suffix(".json"))
    checksum = binding(checkpoint)
    if (checksum != meta["checkpoint_sha256"] or binding(archive) != meta["proposal_sha256"]
            or meta.get("optimizer_updates", updates) != updates or meta["fit_seed"] != seed):
        raise ValueError(f"SOAP checkpoint or matched archived predictions changed: {checkpoint}")
    history = checkpoint.with_name("history.csv")
    with history.open() as handle:
        rows = [r for r in csv.DictReader(handle) if int(r["optimizer_updates"]) == updates]
    if len(rows) != 1:
        raise ValueError(f"Missing validation history for the selected checkpoint: {checkpoint}")
    r = rows[0]
    return checkpoint, archive, meta, dict(optimizer_updates=updates,
        val_reconstruction_nats_per_mask=float(r["val_reconstruction"]),
        val_KL_to_actual_prior_nats_per_mask=float(r["val_KL"]),
        beta=float(r["beta"]), prior_family="conditional_diagonal" if arm == "soap_joint_prior" else "standard_normal",
        checkpoint_sha256=checksum, validation_history_sha256=binding(history))


def paired_latents(model, c, eps, direction):
    import torch

    mean, cholesky = np.zeros(2), np.eye(2)
    with torch.no_grad():
        if model.prior_head is not None:
            center, logvar = model.prior_parameters(c[:1])
            mean = center.cpu().numpy()[0].astype(np.float64)
            cholesky = np.diag(torch.exp(.5*logvar).cpu().numpy()[0].astype(np.float64))
        baseline = model.prior_from_base(c, torch.as_tensor(eps, device="cuda")).cpu().numpy()
    result = prior_and_sweeps(eps, mean, cholesky, direction)
    result["prior"] = baseline
    return result, mean, cholesky


def score(args, protocol, generation, requests):
    population, role, original_train, energy, _, _ = comparison.protected_source(args.previous, protocol)
    search = role == "search"
    lookup = {int(code): index for index, code in enumerate(population)}
    file = args.run/"expanded/common_assessment.npz"
    expansion = read(args.run/"expanded/expansion_receipt.json")
    if binding(file) != expansion["outputs"][file.name]["sha256"]:
        raise ValueError("Data-size exclusion changed")
    union_train = np.zeros(len(population), dtype=bool)
    with np.load(file, allow_pickle=False) as d:
        if (not np.array_equal(population[search], d["canonical_vacancy_codes"])
                or not np.all(d["scientific_role"] == "search") or d["excluded_union_train"].dtype != np.bool_):
            raise ValueError("Expected original SEARCH catalogue order for the common TRAIN union")
        union_train[search] = d["excluded_union_train"]
    if union_train.sum() != 4096 or not np.all(union_train[original_train]):
        raise ValueError("Common TRAIN union must be the 4,096-row expansion of original TRAIN")
    rows = []
    for item in generation:
        path = Path(item["path"])
        if binding(path) != item["sha256"]:
            raise ValueError(f"Raw steering attempts changed: {path}")
        method = item["method"]
        with np.load(path, allow_pickle=False) as d:
            q = d["request_index"]
            low, high = (np.asarray([lookup[int(code)] for code in d[arm+"_codes"]])
                         for arm in ("order_low", "order_high"))
            delta = d["order_high_power"] - d["order_low_power"]
            hit_low = search[low] & (intervention.energy_index(energy[low], requests) == q)
            hit_high = search[high] & (intervention.energy_index(energy[high], requests) == q)
            changed = low != high
            energy_shift = (energy[high] - energy[low])*protocol["atoms"]*1000.
        scopes = ([] if method == "soap_moredata" else [("original_TRAIN", original_train)])
        if method in ("soap_reference", "soap_moredata"):
            scopes.append(("size_common_union", union_train))
        for scope, excluded in scopes:
            for request in [-1, *range(9)]:
                block = np.ones(len(q), bool) if request == -1 else q == request
                both = block & hit_low & hit_high
                both_novel = both & ~excluded[low] & ~excluded[high]
                mean = lambda a, m: float(a[m].mean()) if m.any() else None
                rows.append(dict(method=method, scope=scope, fit_seed=item["fit_seed"], request_index=request,
                    attempts=int(block.sum()), both_correct_pairs=int(both.sum()), both_novel_correct_pairs=int(both_novel.sum()),
                    order_shift=mean(delta, block), order_shift_TRAIN_SD=mean(delta/item["ordering_training_sd"], block),
                    both_correct_order_shift=mean(delta, both), both_novel_correct_order_shift=mean(delta, both_novel),
                    both_correct_mean_energy_shift_meV_cell=mean(energy_shift, both), orbit_changed_fraction=mean(changed, block),
                    val_reconstruction_nats_per_mask=item["val_reconstruction_nats_per_mask"],
                    val_KL_to_actual_prior_nats_per_mask=item["val_KL_to_actual_prior_nats_per_mask"]))
    keys = ("method", "scope", "request_index")
    measures = [key for key in rows[0] if key not in {*keys, "fit_seed"}]
    comparison.write_csv(args.output/"per_fit_and_request.csv", rows)
    comparison.write_csv(args.output/"summary.csv", intervention.means(rows, measures, keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "previous", "soap-study", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    import torch
    from cathode_cvae.learning.generate_mask import load_model, resolve_request
    from cathode_cvae.learning.train_mask import canonicalize

    if torch.cuda.device_count() != 1:
        raise ValueError("Select exactly one GPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    protocol, parent, original, expanded, train, train_e = validate_inputs(args)
    requests = read(args.previous/"requests.json")
    if [r["index"] for r in requests] != list(range(9)):
        raise ValueError("Expected the nine frozen requests")
    with np.load(parent, allow_pickle=False) as d:
        perms = d["permutations"]
    inverse = torch.as_tensor(np.argsort(perms, axis=1), device="cuda")
    kernel = intervention.order_kernel(parent, perms)
    train_order = intervention.ordering(original[train], kernel)
    scale = float(train_order.std())
    if not scale > 0:
        raise ValueError("No original TRAIN support for order steering")
    args.output.mkdir(parents=True, exist_ok=False)
    write_once(args.output/"protocol.json", dict(status="FROZEN_BEFORE_GENERATION",
        source_sha256=binding(Path(__file__)), run_protocol_sha256=binding(args.run/"protocol.json"),
        original_data_sha256=binding(args.previous/"learning.npz"), parent_sha256=binding(parent),
        requests_sha256=binding(args.previous/"requests.json"), fits=intervention.SEEDS, method_bindings=ARMS,
        direction="Same original 2,048 TRAIN masks, condition encodings and physical order target; fit a separate within-window covariance direction in each checkpoint's own latent coordinates.",
        intervention="Each model's own prior q10/q90 along its oriented direction, with the same whitened orthogonal residual and paired site draws. All 4,608 original requests and noise streams per fit.",
        novelty="Original TRAIN, plus a separate common 4,096-TRAIN exclusion for the reference vs expanded-data contrast. Protected masks are never scored.",
        resource=dict(job=os.environ.get("SLURM_JOB_ID"),step=os.environ.get("SLURM_STEP_ID"))))
    results = []
    for method, directory, name, updates in ARMS:
        for seed in intervention.SEEDS:
            ck, original_proposal, metadata, fit = checkpoint_binding(args, method, directory, name, updates, seed)
            use_expanded = method == "soap_moredata"
            cache = (args.run/"expanded" if use_expanded else args.soap_study)/"soap_cache.npz"
            model, cfg = load_model(ck, "cuda")
            if (cfg["parent_sha256"] != binding(parent) or model.latent_dim != 2
                    or (model.prior_head is not None) != (method == "soap_joint_prior")):
                raise ValueError(f"Unexpected layer or prior convention: {ck}")
            baseline = read(args.soap_study/"fits"/"SOAP_CVAE"/str(seed)/"configuration.json")
            if any(cfg[k] != baseline[k] for k in ("continuous_energy_reference", "condition_schema", "decoder_context_spec")):
                raise ValueError(f"Frozen comparison conditions differ: {ck}")
            model.encoder.bind_soap_cache(cache, expected_occupancy=expanded if use_expanded else original)
            direction, calibration = intervention.train_direction(model, cfg, original[train], train_e, train_order, requests)
            direction = direction.astype(np.float64)
            direction /= np.linalg.norm(direction)
            raw = {arm: [] for arm in ("prior", "order_low", "order_high")}
            prior_means, prior_cholesky = [], []
            q = np.repeat(np.arange(9), intervention.DRAWS_PER_REQUEST)
            for req in requests:
                i = req["index"]
                u, eps = intervention.streams(seed, i)
                if hashlib.sha256(u.tobytes()).hexdigest() != metadata["uniform_stream_sha256"][i]:
                    raise ValueError("Matched uniform seed stream changed")
                c0 = resolve_request(cfg, intervention.LI_COUNT, energy_target_eV_atom=req["target_eV_atom"])[0]
                c = torch.as_tensor(c0, device="cuda").expand(len(u), -1)
                latents, mean, cholesky = paired_latents(model, c, eps, direction)
                prior_means.append(mean); prior_cholesky.append(cholesky)
                u = torch.as_tensor(u, device="cuda")
                for arm, z in latents.items():
                    with torch.no_grad():
                        draws = model.sample(c, intervention.LI_COUNT, z=torch.as_tensor(z, device="cuda"), uniforms=u)
                    _, codes = canonicalize(draws, inverse)
                    occupancy = draws.cpu().numpy()
                    if not np.isin(occupancy, [0, 1]).all() or not np.all(occupancy.sum(axis=1) == intervention.LI_COUNT):
                        raise ValueError("Invalid sampled binary composition")
                    raw[arm].append((occupancy.astype(np.uint8), codes, z))
            output = {"request_index": q, "prior_means": np.stack(prior_means), "prior_cholesky": np.stack(prior_cholesky)}
            for arm, chunks in raw.items():
                occupancy, code, z = (np.concatenate(values) for values in zip(*chunks))
                output.update({arm+"_occupancy": occupancy, arm+"_codes": code, arm+"_z": z,
                               arm+"_power": intervention.ordering(occupancy, kernel)})
            with np.load(original_proposal, allow_pickle=False) as d:
                if (not np.array_equal(output["prior_occupancy"], d["occupancy"])
                        or not np.array_equal(output["prior_codes"], d["canonical_vacancy_codes"])
                        or not np.array_equal(q, d["request_index"])):
                    raise ValueError(f"Model's deployment prior failed exact archived replay: {method}, {seed}")
            path = args.output/f"{method}_{seed}.npz"
            np.savez_compressed(path, **output)
            results.append(dict(method=method, fit_seed=seed, path=str(path), sha256=binding(path),
                checkpoint=str(ck), exact_prior_replay=True, ordering_training_sd=scale,
                prior_means=np.stack(prior_means).tolist(), prior_cholesky=np.stack(prior_cholesky).tolist(),
                calibration=calibration, **fit))
            del model
            print(f"Frozen steering {method} {seed}", flush=True)
    write_once(args.output/"generation_receipt.json", dict(status="FROZEN_BEFORE_SEARCH_READOUT", samples=results))
    score(args, protocol, results, requests)
    write_once(args.output/"receipt.json", dict(status="COMPLETE_PAIRED_LATENT_RETENTION", arms=len(ARMS), fits=len(results),
        attempts=len(results)*9*3*intervention.DRAWS_PER_REQUEST, exact_deployment_prior_replays=len(results),
        elapsed_seconds=time.perf_counter()-started, generation_sha256=binding(args.output/"generation_receipt.json"),
        summary_sha256=binding(args.output/"summary.csv"), max_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
        new_DFT_calls=0, new_MLIP_calls=0, sealed_TEST_labels_read=0, optimizer_updates=0))


if __name__ == "__main__":
    main()
