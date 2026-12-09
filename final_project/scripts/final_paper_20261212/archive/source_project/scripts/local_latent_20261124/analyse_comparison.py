"""Compare matched local and full autoregressive vacancy generators.

The primary endpoint is unique untrained SEARCH orbits in their requested
energy interval divided by all raw draws. Only the frozen SEARCH table
contains evaluation energies. Catalogue and role files expose identities.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from cathode_cvae.continuous_energy import percentiles
from cathode_cvae.runtime import require_compute_allocation


FULL = ("AR_continuous_percentile", "CVAE_D2_continuous_percentile")
LOCAL = ("Local_AR", "Local_CVAE")
LABELS = dict(zip(FULL + LOCAL, ("Full AR", "Full CVAE", "Local AR", "Local CVAE")))
LABELS.update(Local_Free_Nats="Local CVAE\n+ free nats", Hierarchical_AR="Layer AR",
              Hierarchical_CVAE="Layer CVAE", SOAP_CVAE="SOAP CVAE")
METRICS = (
    "novel_correct_interval_yield",
    "novel_unique_yield",
    "eligible_orbit_coverage",
    "SEARCH_mean_interval_miss_meV_cell",
    "SEARCH_mean_target_percentile_error",
)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def protected_source(previous, protocol):
    paths = {key: Path(protocol[key]) for key in ("catalogue", "roles", "SEARCH_reference", "parent")}
    for path in paths.values():
        if sha(path) != protocol["inputs_sha256"][str(path)]:
            raise ValueError(f"Frozen input changed: {path}")
    prep = read(previous / "preparation_receipt.json")
    for name, key in (("protocol.json", "protocol_sha256"), ("learning.npz", "data_sha256"),
                      ("requests.json", "requests_sha256"), ("continuous_reference.json", "reference_sha256")):
        if sha(previous / name) != prep[key]:
            raise ValueError(f"Frozen learning input changed: {name}")

    with np.load(paths["catalogue"]) as z:
        ids = z["structure_ids"].astype(str)
        codes = z["canonical_vacancy_codes"].astype(np.int64)
    with np.load(paths["roles"]) as z:
        role = z["role"].astype(str)
        if not np.array_equal(ids, z["structure_ids"].astype(str)):
            raise ValueError("Catalogue and role order differ")
    with np.load(previous / "learning.npz") as z:
        train_ids = z["structure_ids"][z["split"].astype(str) == "train"].astype(str)
    train = np.isin(ids, train_ids)
    if (len(set(ids)) != len(ids) or len(set(codes)) != len(codes) or train.sum() != len(train_ids)
            or not np.all(role[train] == "search")):
        raise ValueError("Invalid catalogue or TRAIN membership")
    if set(train_ids) != set(protocol["train_ids"]):
        raise ValueError("TRAIN identities differ from the frozen protocol")
    with np.load(paths["SEARCH_reference"]) as z:
        search_ids = z["structure_ids"].astype(str)
        search_codes = z["canonical_vacancy_codes"].astype(np.int64)
        if (not np.all(z["role"].astype(str) == "search") or
                not np.array_equal(search_ids, ids[role == "search"]) or
                not np.array_equal(search_codes, codes[role == "search"])):
            raise ValueError("Reference must contain exactly the frozen SEARCH identities in catalogue order")
        n_atoms = z["n_atoms"]
        if not np.all(n_atoms == protocol["atoms"]):
            raise ValueError("Reference cell atom counts differ")
        energy = z["energy_eV"].astype(float) / protocol["atoms"]
    if not np.isfinite(energy).all():
        raise ValueError("SEARCH energies must be finite")
    energies = np.full(len(ids), np.nan)
    energies[role == "search"] = energy
    with np.load(paths["parent"]) as z:
        inverse = np.argsort(z["permutations"], axis=1)
    return codes, role, train, energies, inverse, paths


def canonical_codes(masks, inverse):
    """Recalculate minimum symmetry-related integer vacancy code."""
    powers = 1 << np.arange(masks.shape[1] - 1, -1, -1, dtype=np.int32)
    return np.concatenate([
        (((1 - masks[start:start + 128])[:, inverse]) @ powers).min(axis=1)
        for start in range(0, len(masks), 128)
    ])


def frozen_attempts(path, seed, method, request_sha, expected_streams, protocol, inverse):
    meta = read(path.with_suffix(".json"))
    sha256 = sha(path)
    if (meta["proposal_sha256"] != sha256
            or meta["condition_requests_sha256"] != request_sha
            or meta["uniform_stream_sha256"] != expected_streams
            or meta["fit_seed"] != seed or meta["method"] != method):
        raise ValueError(f"Paired stream or archive binding changed: {path}")
    with np.load(path) as z:
        masks = z["occupancy"]
        codes = z["canonical_vacancy_codes"]
        request = z["request_index"]
    n = protocol["total_attempts_per_method_fit"]
    expected = np.repeat(np.arange(protocol["interval_count"]), protocol["draws_per_interval"])
    if (masks.shape != (n, protocol["n_sites"]) or not np.isin(masks, [0, 1]).all()
            or not (masks.sum(axis=1) == protocol["n_target"]).all()
            or meta["attempts"] != n or not np.array_equal(request, expected)
            or codes.shape != (n,) or not np.issubdtype(codes.dtype, np.integer)):
        raise ValueError(f"Invalid repeat count, occupancy or request order: {path}")
    if not np.array_equal(canonical_codes(masks, inverse), codes):
        raise ValueError(f"Canonical orbit code does not match the raw mask: {path}")
    return codes, request, dict(path=str(path), sha256=sha256, receipt_sha256=sha(path.with_suffix(".json")))


def measure(method, seed, codes, q, role, train, energy, population, requests, reference, protocol):
    eligible = (role == "search") & ~train
    lookup = {int(code): i for i, code in enumerate(population)}
    try:
        idx = np.asarray([lookup[int(c)] for c in codes])
    except KeyError as exc:
        raise ValueError("Generated orbit absent from exhaustive catalogue") from exc
    search = role[idx] == "search"
    novel = eligible[idx]
    matched = np.zeros(len(codes), dtype=bool)
    quantile = np.full(len(codes), np.nan)
    quantile[search] = percentiles(reference, protocol["n_target"], energy[idx[search]])
    miss = np.full(len(codes), np.nan)
    target_error = np.full(len(codes), np.nan)
    per_request = []
    for req in requests:
        request = q == req["index"]
        score = request & search
        lower = -np.inf if req["lower_eV_atom"] is None else req["lower_eV_atom"]
        upper = np.inf if req["upper_eV_atom"] is None else req["upper_eV_atom"]
        selected = energy[idx[score]]
        within = score & (energy[idx] > lower) & (energy[idx] <= upper)
        matched |= within
        miss[score] = np.maximum(0, np.maximum(lower - selected, selected - upper)) * protocol["atoms"] * 1000
        target_error[score] = np.abs(quantile[score] - req["q_mid"])
        accepted = len(np.unique(codes[within & novel]))
        per_request.append(dict(
            method=method, fit_seed=seed, request_index=req["index"], q_mid=req["q_mid"],
            attempts=int(request.sum()), SEARCH_draws=int(score.sum()),
            protected_draws=int((request & ~search).sum()),
            unique_correct_interval_orbits=accepted, novel_correct_interval_yield=accepted / request.sum(),
            SEARCH_mean_observed_percentile=float(np.mean(quantile[score])) if score.any() else None,
        ))
    n_new = len(np.unique(codes[novel]))
    n_correct = len(np.unique(codes[matched & novel]))
    row = dict(
        method=method, fit_seed=seed, attempts=len(codes), SEARCH_draws=int(search.sum()),
        protected_VAL_draws=int((role[idx] == "val").sum()), protected_TEST_draws=int((role[idx] == "test").sum()),
        TRAIN_draws=int(train[idx].sum()), eligible_SEARCH_orbits=int(eligible.sum()),
        unique_novel_orbits=n_new, unique_correct_interval_orbits=n_correct,
        novel_correct_interval_yield=n_correct / len(codes), novel_unique_yield=n_new / len(codes),
        eligible_orbit_coverage=n_new / eligible.sum(),
        SEARCH_mean_interval_miss_meV_cell=float(np.mean(miss[search])),
        SEARCH_mean_target_percentile_error=float(np.mean(target_error[search])),
    )
    return row, per_request


def describe(rows, contrasts, methods, seeds):
    index = {(row["method"], row["fit_seed"]): row for row in rows}
    summaries, paired = [], []
    for method in methods:
        result = dict(method=method, fits=len(seeds))
        for metric in METRICS + ("training_seconds", "parameter_count"):
            values = [index[method, seed][metric] for seed in seeds]
            result[f"{metric}_mean"] = float(np.mean(values))
            result[f"{metric}_SD"] = float(np.std(values, ddof=1))
        summaries.append(result)
    for name, coefficients in contrasts.items():
        for metric in METRICS:
            differences = [sum(c * index[m, seed][metric] for m, c in coefficients.items()) for seed in seeds]
            paired.append(dict(contrast=name, metric=metric, fits=len(seeds),
                               paired_mean=float(np.mean(differences)),
                               paired_SD=float(np.std(differences, ddof=1)),
                               seed_differences_json=json.dumps(differences)))
    return summaries, paired


def plot(out, rows, requests, summaries, methods, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), constrained_layout=True)
    colors_by_method = {FULL[0]: "#4976a1", FULL[1]: "#bc7422", LOCAL[0]: "#4976a1", LOCAL[1]: "#bc7422",
                        "Hierarchical_AR": "#3a8a93", "Hierarchical_CVAE": "#8d574b", "SOAP_CVAE": "#604985"}
    colors = [colors_by_method.get(m, "#604985") for m in methods]
    for ax, (metric, scale, ylabel) in zip(axes.flat, [
        (METRICS[0], 100, "Targeted novel yield (%)"),
        (METRICS[2], 100, "Eligible SEARCH orbits found (%)"),
        (METRICS[3], 1, "Mean interval miss (meV/cell)"),
    ]):
        xx = np.arange(len(methods))
        ax.bar(xx, [scale * a[f"{metric}_mean"] for a in summaries],
               yerr=[scale * a[f"{metric}_SD"] for a in summaries],
               color=colors, alpha=.8, capsize=3)
        for i, method in enumerate(methods):
            v = [scale * row[metric] for row in rows if row["method"] == method]
            ax.scatter(i + np.linspace(-.12, .12, len(v)), v, color="black", s=12, zorder=3)
        ax.set(xticks=xx, xticklabels=[LABELS.get(m, m) for m in methods], ylabel=ylabel)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=.2)
    ax = axes[1, 1]
    ax.plot([0, 1], [0, 1], color=".65", linestyle="--")
    for method, color in zip(methods, colors):
        values = sorted({row["q_mid"] for row in requests if row["method"] == method})
        result = [np.mean([row["SEARCH_mean_observed_percentile"] for row in requests
                           if row["method"] == method and row["q_mid"] == q]) for q in values]
        ax.plot(values, result, marker="o", color=color, linestyle="--" if method in FULL else "-",
                label=LABELS.get(method, method))
    ax.set(xlabel="Requested TRAIN energy percentile", ylabel="Mean generated SEARCH percentile",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7)
    title = "Hierarchical decoding and a SOAP encoder" if "SOAP_CVAE" in methods else "Local and full decoders"
    fig.suptitle(f"{title} on the same Li vacancy task\nMean and SD across {len(seeds)} paired fits")
    fig.savefig(out / "local_decoder_comparison.pdf")
    fig.savefig(out / "local_decoder_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extra-method", action="append", default=[], metavar="METHOD")
    parser.add_argument("--remaining-study", action="store_true")
    args = parser.parse_args()
    require_compute_allocation()
    started = time.time()
    previous, run = args.previous.resolve(), args.run.resolve()
    out = args.output.resolve() if args.output else run / "analysis"
    if out.exists():
        raise FileExistsError(f"Preserve existing assessment output: {out}")
    protocol = read(previous / "protocol.json")
    extension = read(previous / "extension_protocol.json")
    if extension["primary_protocol_sha256"] != sha(previous / "protocol.json"):
        raise ValueError("Confirmation extension used a different protocol")
    seeds = protocol["fit_seeds"] + extension["additional_fit_seeds"]
    request_path = previous / "requests.json"
    request_sha = sha(request_path)
    requests = read(request_path)
    reference = read(previous / "continuous_reference.json")
    codes, role, train, energies, inverse, paths = protected_source(previous, protocol)
    new_arms = ("Hierarchical_AR", "Hierarchical_CVAE", "SOAP_CVAE")
    if args.remaining_study and args.extra_method:
        raise ValueError("The remaining study has a fixed method list")
    methods = FULL + (new_arms if args.remaining_study else LOCAL + tuple(args.extra_method))
    if len(set(methods)) != len(methods) or any(Path(m).name != m for m in methods):
        raise ValueError("Method names must be distinct directory basenames")
    files = {}
    receipts = {}
    for method in methods:
        fit_root = (previous if method in FULL else run) / "fits" / method
        if method in FULL:
            proposal_root = previous / "proposals"
        else:
            generated = run / "generated" / method
            proposal_root = run / "generated" if generated.exists() else run / "proposals"
        for seed in seeds:
            proposal = proposal_root / method / f"{seed}.npz"
            checkpoint = fit_root / str(seed) / "last_update.pt"
            sidecar = read(proposal.with_suffix(".json"))
            summary = read(fit_root / str(seed) / "summary.json")
            if sidecar["checkpoint_sha256"] != sha(checkpoint) or summary["optimizer_updates"] != protocol["updates"]:
                raise ValueError(f"Checkpoint binding or optimizer-step budget changed: {checkpoint}")
            files[method, seed] = (proposal, summary)
            receipts[method, seed] = sidecar
    # Read all pre-frozen attempts before emitting any assessment output.
    rows, per_request, bindings = [], [], []
    for method in methods:
        for seed in seeds:
            path, summary = files[method, seed]
            expected_streams = receipts[FULL[0], seed]["uniform_stream_sha256"]
            proposal_codes, q, binding = frozen_attempts(
                path, seed, method, request_sha, expected_streams, protocol, inverse)
            row, req = measure(method, seed, proposal_codes, q, role, train, energies, codes, requests, reference, protocol)
            row.update(training_seconds=summary["training_seconds"], parameter_count=summary["parameter_count"])
            rows.append(row)
            per_request.extend(req)
            bindings.append(binding)
    if args.remaining_study:
        contrasts = {
            "layer_latent": {new_arms[1]: 1, new_arms[0]: -1},
            "layer_CVAE_vs_full_AR": {new_arms[1]: 1, FULL[0]: -1},
            "layer_CVAE_vs_full_CVAE": {new_arms[1]: 1, FULL[1]: -1},
            "layer_AR_vs_full_AR": {new_arms[0]: 1, FULL[0]: -1},
            "SOAP_vs_radial_CVAE": {new_arms[2]: 1, FULL[1]: -1},
            "SOAP_vs_full_AR": {new_arms[2]: 1, FULL[0]: -1},
        }
        primary = ("layer_latent", "SOAP_vs_radial_CVAE")
        for seed in seeds:
            layers = [receipts[m, seed]["layer_uniform_stream_sha256"] for m in new_arms[:2]]
            if layers[0] != layers[1] or len(layers[0]) != protocol["interval_count"]:
                raise ValueError("Hierarchy layer streams must be paired")
    else:
        contrasts = {
            "local_latent_primary": {LOCAL[1]: 1, LOCAL[0]: -1},
            "local_CVAE_vs_full_AR": {LOCAL[1]: 1, FULL[0]: -1},
            "full_latent": {FULL[1]: 1, FULL[0]: -1},
            "context_by_latent_interaction": {LOCAL[1]: 1, LOCAL[0]: -1, FULL[1]: -1, FULL[0]: 1},
        }
        primary = ("local_latent_primary",)
        for extra in args.extra_method:
            contrasts[f"{extra}_vs_local_CVAE"] = {extra: 1, LOCAL[1]: -1}
    summaries, paired = describe(rows, contrasts, methods, seeds)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "per_fit_metrics.csv", rows)
    write_csv(out / "per_request_metrics.csv", per_request)
    write_csv(out / "method_summary.csv", summaries)
    write_csv(out / "paired_contrasts.csv", paired)
    plot(out, rows, per_request, summaries, methods, seeds)
    result = dict(
        status="COMPLETE_MATCHED_DEVELOPMENT_ASSESSMENT",
        elapsed_seconds=time.time() - started,
        source_sha256=sha(Path(__file__)),
        protocol_sha256=sha(previous / "protocol.json"),
        run_protocol_sha256=sha(run / "protocol.json") if (run / "protocol.json").exists() else None,
        request_sha256=request_sha, fit_seeds=seeds, proposal_bindings=bindings,
        source_bindings={name: dict(path=str(path), sha256=sha(path)) for name, path in paths.items()},
        all_raw_draws=sum(row["attempts"] for row in rows),
        primary_contrast=primary[0],
        primary_metric=METRICS[0],
        novelty="Unique SEARCH parent-symmetry orbit absent from the shared TRAIN survey",
        coverage="Fraction of non-TRAIN SEARCH orbits proposed at least once",
        dose="All raw draws contribute to proposal-level yield denominators",
        uncertainty="Differences paired by fit seed with shared per-site uniforms. SD is descriptive.",
        assessment_scope="Previously opened MLIP SEARCH reference. Zero TEST/VAL labels read by this analysis.",
        primary_effect=next(row for row in paired if row["contrast"] == primary[0] and row["metric"] == METRICS[0]),
        prespecified_effects=[row for row in paired if row["contrast"] in primary and row["metric"] == METRICS[0]],
    )
    (out / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["primary_effect"]))


if __name__ == "__main__":
    main()
