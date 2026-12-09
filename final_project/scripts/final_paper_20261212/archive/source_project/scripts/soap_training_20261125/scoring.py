"""Assess frozen SOAP training interventions using the known-open SEARCH cache.

All methods retain every raw attempt in their yield denominators. Primary
novelty excludes each model's own TRAIN set; the separate data-size comparison
excludes the union 4,096-TRAIN set for both generators. No protected energy
table is opened, and this script never fits or generates a model.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np


NEW_ARMS = ("soap_4000", "soap_6000", "soap_beta02", "soap_moredata",
            "soap_joint_prior", "radial_ar_val", "radial_cvae_val")
OLD_ARMS = ("radial_ar_terminal", "radial_cvae_terminal", "soap_terminal_old")
METRICS = ("novel_correct_interval_yield", "low_requests_novel_bottom20_yield",
           "novel_unique_yield")
LABELS = {
    "radial_ar_terminal": "Radial AR: terminal",
    "radial_cvae_terminal": "Radial CVAE: terminal",
    "soap_terminal_old": "SOAP: previous terminal",
    "soap_4000": "SOAP: 4,000 updates",
    "soap_6000": "SOAP: 6,000 updates",
    "soap_beta02": "SOAP: beta 0.2",
    "soap_moredata": "SOAP: 4,096 TRAIN",
    "soap_joint_prior": "SOAP: joint prior",
    "radial_ar_val": "Radial AR: VAL selected",
    "radial_cvae_val": "Radial CVAE: VAL selected",
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def old_scoring_module():
    source = Path(__file__).resolve().parents[1] / "local_latent_20261124/analyse_comparison.py"
    spec = importlib.util.spec_from_file_location("frozen_local_scoring", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, source


def assess(method, seed, draw_codes, request_indices, population, role, train,
           energy, requests, bottom20, *, scope):
    """Return unique-orbit yields; protected attempts have zero credit, no lookup."""
    lookup = {int(code): i for i, code in enumerate(population)}
    try:
        index = np.asarray([lookup[int(code)] for code in draw_codes])
    except KeyError as exc:
        raise ValueError("Generated orbit absent from the exhaustive identity catalogue") from exc
    search = role[index] == "search"
    novel = search & ~train[index]
    # The full identity catalogue has NaNs outside SEARCH. Only open SEARCH
    # values are copied into draw labels, even for failed/protected proposals.
    labels = np.full(len(index), np.nan)
    labels[search] = energy[index[search]]
    correct = np.zeros(len(index), dtype=bool)
    per_request = []
    for request in requests:
        selected = request_indices == request["index"]
        lower = -np.inf if request["lower_eV_atom"] is None else request["lower_eV_atom"]
        upper = np.inf if request["upper_eV_atom"] is None else request["upper_eV_atom"]
        within = selected & novel & (labels > lower) & (labels <= upper)
        correct |= within
        per_request.append(dict(
            method=method, fit_seed=seed, scope=scope,
            request_index=request["index"], target_percentile=request["q_mid"],
            attempts=int(selected.sum()), SEARCH_draws=int((selected & search).sum()),
            excluded_TRAIN_draws=int((selected & train[index]).sum()),
            protected_draws=int((selected & ~search).sum()),
            unique_novel_orbits=len(np.unique(draw_codes[selected & novel])),
            unique_novel_correct_interval_orbits=len(np.unique(draw_codes[within])),
            novel_correct_interval_yield=len(np.unique(draw_codes[within])) / selected.sum(),
        ))
    low_requests = np.isin(request_indices, (0, 1))
    low_tail = low_requests & novel & (labels <= bottom20)
    unique_novel = len(np.unique(draw_codes[novel]))
    row = dict(
        method=method, fit_seed=seed, scope=scope, attempts=len(index),
        SEARCH_draws=int(search.sum()), excluded_TRAIN_draws=int(train[index].sum()),
        protected_VAL_draws=int((role[index] == "val").sum()),
        protected_TEST_draws=int((role[index] == "test").sum()),
        unique_novel_orbits=unique_novel,
        unique_novel_correct_interval_orbits=len(np.unique(draw_codes[correct])),
        novel_correct_interval_yield=len(np.unique(draw_codes[correct])) / len(index),
        novel_unique_yield=unique_novel / len(index),
        low_request_attempts=int(low_requests.sum()),
        unique_low_request_bottom20_orbits=len(np.unique(draw_codes[low_tail])),
        low_requests_novel_bottom20_yield=len(np.unique(draw_codes[low_tail])) / low_requests.sum(),
        eligible_SEARCH_orbits=int(((role == "search") & ~train).sum()),
    )
    return row, per_request


def summarize(rows, contrasts):
    methods = list(dict.fromkeys(row["method"] for row in rows))
    index = {(row["method"], row["fit_seed"]): row for row in rows}
    seeds = sorted(set(row["fit_seed"] for row in rows))
    summaries, paired = [], []
    for method in methods:
        row = dict(method=method, scope=rows[0]["scope"], fits=len(seeds))
        for metric in METRICS:
            values = np.asarray([index[method, seed][metric] for seed in seeds])
            row[metric + "_mean"] = float(values.mean())
            row[metric + "_SD"] = float(values.std(ddof=1))
        summaries.append(row)
    for name, treatment, control in contrasts:
        for metric in METRICS:
            values = [100 * (index[treatment, seed][metric] - index[control, seed][metric])
                      for seed in seeds]
            paired.append(dict(
                contrast=name, treatment=treatment, control=control, scope=rows[0]["scope"],
                metric=metric, fits=len(seeds), mean_difference_pp=float(np.mean(values)),
                SD_difference_pp=float(np.std(values, ddof=1)),
                seed_differences_pp=json.dumps(dict(zip(map(str, seeds), values))),
            ))
    return summaries, paired


def plot(output, summaries, paired, size_paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ("Novel correct energy window", "Novel bottom-20% energy\n(first two requests)",
              "Novel SEARCH configurations")
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.4), sharey=True, constrained_layout=True)
    y = np.arange(len(summaries))
    for ax, metric, title in zip(axes, METRICS, titles):
        mean = [100 * row[metric + "_mean"] for row in summaries]
        std = [100 * row[metric + "_SD"] for row in summaries]
        ax.errorbar(mean, y, xerr=std, fmt="o", capsize=3, color="#386b9e")
        ax.set(title=title, xlabel="Unique successes / attempted draws (%)")
        ax.grid(axis="x", alpha=.25)
    axes[0].set_yticks(y, [LABELS[row["method"]] for row in summaries])
    axes[0].invert_yaxis()
    fig.suptitle("Frozen SEARCH assessment: each model excludes its own TRAIN set\n"
                 "Mean ± sample SD over five paired fits; data-size contrast is separate", fontsize=12)
    fig.savefig(output / "training_comparisons.pdf", bbox_inches="tight")
    fig.savefig(output / "training_comparisons.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    chosen = {"longer_training", "higher_beta", "joint_prior", "AR_validation_selection",
              "radial_CVAE_validation_selection"}
    contrasts = [r for r in paired if r["contrast"] in chosen]
    contrasts += size_paired
    names = list(dict.fromkeys(r["contrast"] for r in contrasts))
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), sharey=True, constrained_layout=True)
    for ax, metric, title in zip(axes, METRICS, titles):
        entries = {r["contrast"]: r for r in contrasts if r["metric"] == metric}
        ax.errorbar([entries[n]["mean_difference_pp"] for n in names], np.arange(len(names)),
                    xerr=[entries[n]["SD_difference_pp"] for n in names], fmt="o", capsize=3)
        ax.axvline(0, color="gray", lw=1)
        ax.set(title=title, xlabel="Paired yield difference (percentage points)")
        ax.grid(axis="x", alpha=.25)
    axes[0].set_yticks(np.arange(len(names)), [n.replace("_", " ") for n in names])
    axes[0].invert_yaxis()
    fig.suptitle("Training changes: paired mean ± sample SD\n"
                 "Data-size contrast alone uses the common union-TRAIN exclusion", fontsize=12)
    fig.savefig(output / "paired_training_changes.pdf", bbox_inches="tight")
    fig.savefig(output / "paired_training_changes.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "previous", "soap-study", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    from cathode_cvae.continuous_energy import quantiles, validate_reference
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    started = time.perf_counter()
    if args.output.exists():
        raise FileExistsError("Preserve the previous assessment output")
    old, old_source = old_scoring_module()
    previous, run, soap = args.previous.resolve(), args.run.resolve(), args.soap_study.resolve()
    protocol = read(previous / "protocol.json")
    extension = read(previous / "extension_protocol.json")
    if extension["primary_protocol_sha256"] != sha(previous / "protocol.json"):
        raise ValueError("Old confirmation extension differs from the original protocol")
    seeds = protocol["fit_seeds"] + extension["additional_fit_seeds"]
    if seeds != list(range(2026111601, 2026111606)):
        raise ValueError("Expected the five frozen paired fit seeds")
    requests_path = previous / "requests.json"
    requests = read(requests_path)
    request_sha = sha(requests_path)
    if sha(run / "requests.json") != request_sha or sha(soap / "requests.json") != request_sha:
        raise ValueError("New/old proposals do not share exact frozen requests")
    reference_path = soap / "fits/SOAP_CVAE/2026111601/continuous_energy_reference.json"
    reference = validate_reference(read(reference_path))
    old_reference = validate_reference(read(previous / "continuous_reference.json"))
    if reference["compositions"] != old_reference["compositions"]:
        raise ValueError("Fitted SOAP and old assessment energy scales differ")
    bottom20 = float(quantiles(reference, 12, .2))
    population, role, original_train, energy, inverse, source_paths = old.protected_source(previous, protocol)

    common_path = run / "expanded/common_assessment.npz"
    expansion_path = run / "expanded/expansion_receipt.json"
    expansion = read(expansion_path)
    if expansion["outputs"]["common_assessment.npz"]["sha256"] != sha(common_path):
        raise ValueError("Common assessment identity archive changed after freezing")
    with np.load(common_path, allow_pickle=False) as archive:
        search_ids = archive["structure_ids"].astype(str)
        search_codes = archive["canonical_vacancy_codes"].astype(np.int64)
        union_mask = archive["excluded_union_train"]
        eligible = archive["eligible_for_assessment"]
        if (not np.all(archive["scientific_role"] == "search")
                or not np.array_equal(search_codes, population[role == "search"])
                or union_mask.dtype != np.bool_ or eligible.dtype != np.bool_
                or not np.array_equal(eligible, ~union_mask)
                or union_mask.sum() != 4096 or eligible.sum() != 5760):
            raise ValueError("Invalid shared data-size assessment exclusion")
        union_train = np.zeros(len(population), dtype=bool)
        union_train[role == "search"] = union_mask
        if not np.all(union_train[original_train]):
            raise ValueError("Expanded TRAIN is not a superset of original TRAIN")
    with np.load(source_paths["catalogue"], allow_pickle=False) as archive:
        if not np.array_equal(search_ids, archive["structure_ids"][role == "search"].astype(str)):
            raise ValueError("Common SEARCH identities do not match the frozen catalogue")
    base_data_sha = sha(previous / "learning.npz")
    expanded_data_sha = sha(run / "expanded/learning.npz")
    if expansion["outputs"]["learning.npz"]["sha256"] != expanded_data_sha:
        raise ValueError("Expanded training survey changed")

    methods = OLD_ARMS + NEW_ARMS
    frozen, bindings = {}, []
    replay = []
    for method in methods:
        source_name = {"radial_ar_terminal": "AR_continuous_percentile",
                       "radial_cvae_terminal": "CVAE_D2_continuous_percentile",
                       "soap_terminal_old": "SOAP_CVAE"}.get(method, method)
        root = soap if method == "soap_terminal_old" else previous if method in OLD_ARMS else run
        for seed in seeds:
            path = root / "proposals" / source_name / f"{seed}.npz"
            sidecar = read(path.with_suffix(".json"))
            expected_streams = read(previous / "proposals/AR_continuous_percentile" /
                                    f"{seed}.json")["uniform_stream_sha256"]
            codes, request_indices, proposal_binding = old.frozen_attempts(
                path, seed, source_name, request_sha, expected_streams, protocol, inverse)
            if method in OLD_ARMS:
                checkpoint = root / "fits" / source_name / str(seed) / "last_update.pt"
            else:
                checkpoint = Path(sidecar["checkpoint"])
                if not checkpoint.is_absolute():
                    raise ValueError("New proposal checkpoint must have an absolute path")
                expected_data = expanded_data_sha if method == "soap_moredata" else base_data_sha
                if sidecar["fit_data_sha256"] != expected_data:
                    raise ValueError(f"Unexpected fit data for {method}")
            if sha(checkpoint) != sidecar["checkpoint_sha256"]:
                raise ValueError(f"Proposal checkpoint changed: {checkpoint}")
            frozen[method, seed] = (codes, request_indices, path)
            bindings.append(dict(method=method, fit_seed=seed, proposal=proposal_binding,
                                 checkpoint=bind(checkpoint),
                                 optimizer_updates=sidecar.get("optimizer_updates", 4000)))
    for seed in seeds:
        old_path = frozen["soap_terminal_old", seed][2]
        new_path = frozen["soap_4000", seed][2]
        with np.load(old_path, allow_pickle=False) as a, np.load(new_path, allow_pickle=False) as b:
            keys = ("occupancy", "canonical_vacancy_codes", "request_index")
            equal = {key: bool(np.array_equal(a[key], b[key])) for key in keys}
        replay.append(dict(seed=seed, exact_attempt_replay=all(equal.values()), fields=equal,
                           old_proposal=bind(old_path), new_proposal=bind(new_path)))

    rows, by_request, size_rows = [], [], []
    for method in methods:
        for seed in seeds:
            codes, request_indices, _ = frozen[method, seed]
            train = union_train if method == "soap_moredata" else original_train
            row, request_rows = assess(method, seed, codes, request_indices, population,
                                      role, train, energy, requests, bottom20, scope="own_TRAIN")
            rows.append(row)
            by_request.extend(request_rows)
            if method in {"soap_4000", "soap_moredata"}:
                size_row, _ = assess(method, seed, codes, request_indices, population,
                                     role, union_train, energy, requests, bottom20,
                                     scope="common_union_TRAIN4096")
                size_rows.append(size_row)
    contrasts = [
        ("longer_training", "soap_6000", "soap_4000"),
        ("higher_beta", "soap_beta02", "soap_4000"),
        ("joint_prior", "soap_joint_prior", "soap_4000"),
        ("AR_validation_selection", "radial_ar_val", "radial_ar_terminal"),
        ("radial_CVAE_validation_selection", "radial_cvae_val", "radial_cvae_terminal"),
        ("SOAP_vs_radial_terminal", "soap_4000", "radial_cvae_terminal"),
        ("SOAP_vs_AR_terminal", "soap_4000", "radial_ar_terminal"),
        ("SOAP6000_vs_AR_terminal", "soap_6000", "radial_ar_terminal"),
        ("SOAP_vs_radial_VAL_selected", "soap_4000", "radial_cvae_val"),
    ]
    summaries, paired = summarize(rows, contrasts)
    size_summaries, size_paired = summarize(
        size_rows, [("more_data_common_exclusion", "soap_moredata", "soap_4000")])
    # Apply the exact same low-tail and deduplication rules to the separately
    # frozen prior experiment without re-sampling any structures.
    prior_root = run / "frozen_prior"
    prior_generation = prior_root / "generation_receipt.json"
    prior_final = read(prior_root / "receipt.json")
    if prior_final["generation_sha256"] != sha(prior_generation):
        raise ValueError("The frozen post-hoc prior proposal receipt changed")
    prior_rows = []
    for item in read(prior_generation)["proposal_archives"]:
        path = Path(item["path"])
        if sha(path) != item["sha256"]:
            raise ValueError("The frozen post-hoc prior archive changed")
        with np.load(path, allow_pickle=False) as masks:
            for method in ("standard_prior", "pooled_prior", "conditional_prior"):
                prior_row, _ = assess(method, item["seed"], masks[method + "_codes"],
                                      masks["request_index"], population, role, original_train,
                                      energy, requests, bottom20, scope="original_TRAIN")
                prior_rows.append(prior_row)
    prior_summaries, prior_paired = summarize(prior_rows, [
        ("pooled_vs_standard", "pooled_prior", "standard_prior"),
        ("conditional_vs_standard", "conditional_prior", "standard_prior"),
    ])
    args.output.mkdir(parents=True, exist_ok=False)
    for name, values in (("per_fit_metrics.csv", rows), ("per_request_metrics.csv", by_request),
                         ("method_summary.csv", summaries), ("paired_contrasts.csv", paired),
                         ("common_size_per_fit.csv", size_rows),
                         ("common_size_summary.csv", size_summaries),
                         ("common_size_paired.csv", size_paired),
                         ("prior_per_fit_metrics.csv", prior_rows),
                         ("prior_summary.csv", prior_summaries),
                         ("prior_paired.csv", prior_paired)):
        write_csv(args.output / name, values)
    plot(args.output, summaries, paired, size_paired)
    result = dict(
        status="COMPLETE_FROZEN_SEARCH_TRAINING_COMPARISON",
        elapsed_seconds=time.perf_counter() - started, source=bind(__file__),
        reused_scoring_source=bind(old_source), protocol=bind(previous / "protocol.json"),
        run_protocol=bind(run / "protocol.json") if (run / "protocol.json").exists() else None,
        energy_reference=bind(reference_path), requests=bind(requests_path),
        expansion_receipt=bind(expansion_path), common_assessment=bind(common_path),
        posthoc_prior_proposal_receipt=bind(prior_generation),
        source_inputs={key: bind(path) for key, path in source_paths.items()},
        proposal_bindings=bindings, fit_seeds=seeds,
        old_SOAP_4000_exact_replay=replay, all_raw_attempts=sum(row["attempts"] for row in rows),
        low_tail_threshold_eV_atom=bottom20,
        window_rule="Frozen original TRAIN energy intervals (lower, upper]; unique novel correct orbits / all4608attempts",
        low_tail_rule="Original 2048-TRAIN reference quantile(.2); unique novel SEARCH orbits at/below threshold among requests0+1 / all1024attempts",
        primary_novelty="OwnTRAIN2048 except moredata4096; original SEARCH category retained",
        size_comparison="Separate matched unionTRAIN4096 exclusion for soap_4000 and soap_moredata; same5760eligibleSEARCHorbits",
        uncertainty="Mean and sample SD of five fit-level paired differences; no model selection from assessment",
        replay_caveat="Any failed exact replay is reported, never concealed or repaired using energy outcomes",
        checkpoint_caveat="VAL-selected radial comparisons are explicitly named; terminal-vs-selected contrasts do not isolate architecture",
        energy_scope="Previously opened cached MLIP labels of frozen relaxed endpoints indexed by generated occupancy; generator does not output relaxed coordinates",
        protected_TEST_energy_members_read=0, new_MLIP_calls=0, new_DFT_calls=0,
    )
    with (args.output / "receipt.json").open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(dict(status=result["status"], output=str(args.output),
                          exact_replay_all_seeds=all(r["exact_attempt_replay"] for r in replay),
                          paired_primary=[row for row in paired if row["contrast"] == "longer_training"]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
