"""Read layer-plan diversity against the frozen eligible SEARCH energy cache."""

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from analyse_comparison import protected_source, read, sha
from cathode_cvae.runtime import require_compute_allocation
from remaining_study import layer_uniforms


METHODS = {
    "Full_AR": "AR_continuous_percentile",
    "Full_CVAE": "CVAE_D2_continuous_percentile",
    "Hierarchical_AR": "Hierarchical_AR",
    "Hierarchical_CVAE": "Hierarchical_CVAE",
    "SOAP_CVAE": "SOAP_CVAE",
}
PAIRS = (
    ("Hierarchical_CVAE", "Hierarchical_AR"),
    ("Hierarchical_AR", "Full_AR"),
    ("Hierarchical_CVAE", "Full_CVAE"),
    ("SOAP_CVAE", "Full_CVAE"),
)
POWERS = 5 ** np.arange(5, -1, -1)


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def induced_layers(labels, site_permutations):
    """The same parent group that acts on masks must permute intact layers."""
    induced = []
    for operation in site_permutations:
        images = []
        for layer in range(6):
            image = np.unique(labels[operation[labels == layer]])
            if len(image) != 1:
                raise ValueError("A parent symmetry operation splits a Li layer")
            images.append(int(image[0]))
        if sorted(images) != list(range(6)):
            raise ValueError("A parent symmetry does not give a Li layer permutation")
        induced.append(images)
    return np.unique(induced, axis=0)


def canonical_plan_codes(counts, permutations):
    return ((counts[:, permutations]) @ POWERS).min(axis=1)


def decode_plan(code):
    return ((code // POWERS) % 5).tolist()


def fraction(part, whole):
    return float(part / whole) if whole else None


def histogram(codes, support_size=5 ** 6):
    return np.bincount(codes, minlength=support_size).astype(float)


def tv(sample_hist, reference_hist):
    if sample_hist.sum() == 0 or reference_hist.sum() == 0:
        return None
    return float(0.5 * np.abs(sample_hist/sample_hist.sum() - reference_hist/reference_hist.sum()).sum())


def effective_plans(codes):
    """Inverse Simpson concentration, 1/sum(p^2), under attempted draw weights."""
    n = len(codes)
    return float(n*n / np.square(histogram(codes)).sum()) if n else None


def mean_defined(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "previous", "parent", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    require_compute_allocation()
    from cathode_cvae.learning.coarse_layer_model import six_layers
    start = time.monotonic()
    previous, run, output = args.previous, args.run, args.output
    if output.exists():
        raise FileExistsError(f"Preserve existing layer readout: {output}")
    protocol_path = previous / "protocol.json"
    protocol = read(protocol_path)
    extension = read(previous / "extension_protocol.json")
    if extension["primary_protocol_sha256"] != sha(protocol_path):
        raise ValueError("Seed extension and learning protocol disagree")
    seeds = protocol["fit_seeds"] + extension["additional_fit_seeds"]
    if protocol["n_sites"] != 24 or protocol["n_target"] != 12:
        raise ValueError("This layer readout targets the stored 24-site half-lithiated parent")
    codes, role, train, energy, _, paths = protected_source(previous, protocol)
    if sha(args.parent) != sha(paths["parent"]):
        raise ValueError("Layer coordinates differ from the original parent")
    with np.load(args.parent, allow_pickle=False) as p:
        labels = six_layers(SimpleNamespace(cell_A=p["cell_A"], positions_A=p["positions_A"],
                                           mobile_indices=p["target_indices"]))
        site_permutations = p["permutations"]
    layer_permutations = induced_layers(labels, site_permutations)
    layer_matrix = np.eye(6, dtype=np.int16)[labels]
    with np.load(paths["catalogue"], allow_pickle=False) as archive:
        catalogue_counts = archive["occupancy"] @ layer_matrix
    if not np.all(catalogue_counts.sum(1) == 12):
        raise ValueError("Catalogue layer counts do not sum to twelve")
    catalogue_plans = canonical_plan_codes(catalogue_counts, layer_permutations)
    possible = np.array([p for p in itertools.product(range(5), repeat=6) if sum(p) == 12])
    possible_plans = np.unique(canonical_plan_codes(possible, layer_permutations))
    if not np.isin(catalogue_plans, possible_plans).all():
        raise ValueError("The catalogue includes an infeasible layer plan")
    train_plans = np.unique(catalogue_plans[train])
    eligible = (role == "search") & ~train
    all_reference_plans = np.unique(catalogue_plans[eligible])
    code_index = {int(code): i for i, code in enumerate(codes)}
    request_path = previous / "requests.json"
    request_sha = sha(request_path)
    if sha(run / "requests.json") != request_sha:
        raise ValueError("Requests differ from the historical proposal streams")
    requests = read(request_path)
    n_draws = protocol["draws_per_interval"]
    expected_requests = np.repeat(np.arange(len(requests)), n_draws)

    intervals = {}
    ref_rows = []
    for req in requests:
        i = req["index"]
        lo = -np.inf if req["lower_eV_atom"] is None else req["lower_eV_atom"]
        hi = np.inf if req["upper_eV_atom"] is None else req["upper_eV_atom"]
        in_interval = (energy > lo) & (energy <= hi)
        reference = catalogue_plans[eligible & in_interval]
        counts = histogram(reference)
        intervals[i] = (in_interval, counts)
        for code in np.flatnonzero(counts):
            ref_rows.append(dict(request_index=i, plan_code=int(code),
                                 canonical_layer_plan=decode_plan(code),
                                 eligible_SEARCH_orbits=int(counts[code]),
                                 weight=float(counts[code]/len(reference))))

    rows, fit_rows, paired, bindings = [], [], [], []
    for label, method in METHODS.items():
        source = previous if label.startswith("Full_") else run
        for seed in seeds:
            path = source / "proposals" / method / f"{seed}.npz"
            sidecar = path.with_suffix(".json")
            meta = read(sidecar)
            expected_sidecar = previous / "proposals" / METHODS["Full_AR"] / f"{seed}.json"
            expected_uniform = read(expected_sidecar)["uniform_stream_sha256"]
            if (meta["proposal_sha256"] != sha(path) or meta["condition_requests_sha256"] != request_sha
                    or meta["uniform_stream_sha256"] != expected_uniform or meta["method"] != method
                    or meta["fit_seed"] != seed or meta["attempts"] != len(expected_requests)):
                raise ValueError(f"Archive identity or paired stream mismatch: {path}")
            hierarchical = label.startswith("Hierarchical_")
            if hierarchical:
                import hashlib
                expected_layer_uniform = [
                    hashlib.sha256(layer_uniforms(seed, i, n_draws).tobytes()).hexdigest()
                    for i in range(len(requests))]
                if meta["layer_uniform_stream_sha256"] != expected_layer_uniform:
                    raise ValueError(f"Independent layer uniform stream mismatch: {path}")
            with np.load(path, allow_pickle=False) as z:
                x = z["occupancy"]
                request = z["request_index"]
                candidate_codes = z["canonical_vacancy_codes"]
                stored = z["layer_counts"] if hierarchical else None
            if (x.shape != (len(expected_requests), 24) or not np.isin(x, (0, 1)).all()
                    or not np.all(x.sum(1) == 12) or not np.array_equal(request, expected_requests)):
                raise ValueError(f"Invalid occupancy or requests: {path}")
            raw_plan = x @ layer_matrix
            if hierarchical and not np.array_equal(raw_plan, stored):
                raise ValueError(f"Stored layer allocations disagree with the sampled masks: {path}")
            plan = canonical_plan_codes(raw_plan, layer_permutations)
            idx = np.array([code_index[int(code)] for code in candidate_codes])
            if not np.array_equal(plan, catalogue_plans[idx]):
                raise ValueError(f"Catalogue orbit and raw mask do not give the same symmetry orbit of plans: {path}")
            bindings.append(dict(method=label, fit_seed=seed, path=str(path), sha256=meta["proposal_sha256"],
                                 receipt_sha256=sha(sidecar), stored_plan_validated=hierarchical))
            by_fit = []
            hit = np.zeros(len(x), dtype=bool)
            for req in requests:
                i = req["index"]
                in_interval, ref_hist = intervals[i]
                selected = request == i
                survived = selected & eligible[idx] & in_interval[idx]
                hit |= survived
                correct_plans = plan[survived]
                unique_orbits = np.unique(idx[survived])
                orbit_plans = catalogue_plans[unique_orbits]
                distinct_plans = np.unique(correct_plans)
                attempted_plans = np.unique(plan[selected])
                reference_support = int(np.count_nonzero(ref_hist))
                row = dict(method=label, fit_seed=seed, request_index=i, q_mid=req["q_mid"],
                           attempts=int(selected.sum()), correct_eligible_draws=int(survived.sum()),
                           correct_eligible_distinct_orbits=len(unique_orbits),
                           all_attempted_distinct_plans=len(attempted_plans),
                           all_attempted_effective_plans=effective_plans(plan[selected]),
                           all_attempted_distinct_plans_absent_from_TRAIN=len(np.setdiff1d(attempted_plans, train_plans)),
                           correct_eligible_distinct_plans=len(distinct_plans),
                           correct_eligible_distinct_plans_absent_from_TRAIN=len(np.setdiff1d(distinct_plans, train_plans)),
                           eligible_SEARCH_reference_orbits=int(ref_hist.sum()),
                           eligible_SEARCH_reference_plans=reference_support,
                           matched_reference_plan_coverage=fraction(len(distinct_plans), reference_support),
                           plan_TV_distinct_orbit_weighted=tv(histogram(orbit_plans), ref_hist),
                           plan_TV_draw_weighted=tv(histogram(correct_plans), ref_hist))
                rows.append(row)
                by_fit.append(row)
            pooled = np.unique(plan[hit])
            observed = np.unique(plan)
            fit = dict(method=label, fit_seed=seed, all_distinct_plans=len(observed),
                       all_effective_plans=effective_plans(plan),
                       all_distinct_plans_absent_from_TRAIN=len(np.setdiff1d(observed, train_plans)),
                       correct_eligible_distinct_plans=len(pooled),
                       correct_eligible_distinct_plans_absent_from_TRAIN=len(np.setdiff1d(pooled, train_plans)),
                       pooled_eligible_SEARCH_plan_coverage=fraction(len(pooled), len(all_reference_plans)))
            for key in ("matched_reference_plan_coverage", "plan_TV_distinct_orbit_weighted", "plan_TV_draw_weighted"):
                fit[f"macro_{key}"] = mean_defined([row[key] for row in by_fit])
            fit["requests_with_TV"] = sum(row["plan_TV_distinct_orbit_weighted"] is not None for row in by_fit)
            fit_rows.append(fit)

    fields = [key for key in fit_rows[0] if key not in {"method", "fit_seed"}]
    fit_index = {(r["method"], r["fit_seed"]): r for r in fit_rows}
    summary = []
    for method in METHODS:
        result = dict(method=method, fits=len(seeds))
        for metric in fields:
            values = [fit_index[(method, seed)][metric] for seed in seeds]
            observed = [d for d in values if d is not None]
            result[f"{metric}_mean"] = mean_defined(values)
            result[f"{metric}_SD"] = float(np.std(observed, ddof=1)) if len(observed) > 1 else None
        summary.append(result)
    for high, low in PAIRS:
        for metric in fields:
            a = [fit_index[(high, seed)][metric] for seed in seeds]
            b = [fit_index[(low, seed)][metric] for seed in seeds]
            diff = [None if x is None or y is None else x-y for x, y in zip(a, b)]
            observed = [d for d in diff if d is not None]
            paired.append(dict(high=high, low=low, metric=metric, complete_pairs=len(observed),
                               mean=mean_defined(diff),
                               SD=float(np.std(observed, ddof=1)) if len(observed) > 1 else None,
                               by_seed=json.dumps(dict(zip(seeds, diff)))))

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "per_request.csv", rows)
    write_csv(output / "per_fit.csv", fit_rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_contrasts.csv", paired)
    write_csv(output / "eligible_reference_plan_histogram.csv", ref_rows)
    receipt = dict(status="COMPLETE", wall_seconds=time.monotonic()-start,
                   job=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
                   source_sha256=sha(Path(__file__)), protocol_sha256=sha(protocol_path),
                   outputs={f.name: sha(f) for f in output.iterdir()},
                   parent_sha256=sha(args.parent), sites_to_layer=labels.tolist(),
                   n_site_symmetries=len(site_permutations), induced_layer_permutations=layer_permutations.tolist(),
                   raw_feasible_layer_plans=len(possible), canonical_feasible_layer_plans=len(possible_plans),
                   distinct_TRAIN_layer_plans=len(train_plans),
                   distinct_eligible_SEARCH_layer_plans=len(all_reference_plans),
                   input_archives=bindings, fit_seeds=seeds,
                   reference="Equal weight per distinct eligible (untrained) SEARCH configuration orbit inside the requested energy interval",
                   novelty="A novel plan is absent from all TRAIN masks after layer symmetry canonicalization. A new mask can realize an already seen plan.",
                   histogram="TV = half the L1 distance between plan distributions. Compare the reference against correctly targeted eligible draws, both with duplicate draws and with configurations deduplicated.",
                   macro="Equal average over energy requests with defined metrics. TV is conditional on eligible correct draws; report their number alongside TV.",
                   scope="Known-open SEARCH cached MLIP energies; no new calculations or protected energy reads; plan identity is coarser than configuration identity.",
                   new_DFT_calls=0, new_MLIP_calls=0, protected_energies_read=0)
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(f"Frozen comparison: {len(fit_rows)} fits, {len(layer_permutations)} distinct induced layer permutations")


if __name__ == "__main__":
    main()
