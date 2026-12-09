"""Compare native-label fits and frozen proposals to the archived mixed-label experiment."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics


RUN = Path(__file__).resolve().parents[1]
ARCHIVE = RUN.parents[1] / "final_project/runs"
LABELS = ("mixed", "uma", "mace")
DISPLAY = {
    "mixed": "UMA / MACE endpoints",
    "uma": "UMA / UMA endpoints",
    "mace": "MACE / MACE endpoints",
}
PERCENTILE_AR = "AR_continuous_percentile"
PERCENTILE_CVAE = "CVAE_D2_continuous_percentile"
YIELD = "novel_correct_interval_yield"
NOVELTY = "novel_unique_yield"
SOURCES = {
    "core": ("energy_aware_20261116/learning/analysis/per_fit_metrics.csv",
             "core/analysis/per_fit_metrics.csv", None),
    "local": ("local_latent_20261124/analysis_free_nats/per_fit_metrics.csv",
              "generation_analysis/per_fit.csv", "local"),
    "hierarchy": ("hierarchical_soap_20261124/analysis/per_fit_metrics.csv",
                  "soap/hierarchical/analysis/per_fit_metrics.csv", None),
    "denoiser": ("denoising_joint_20261201/denoiser_analysis/per_fit.csv",
                 "generation_analysis/per_fit.csv", "denoiser"),
    "soap_recipes": ("soap_training_20261125/scoring/per_fit_metrics.csv",
                     "soap/followup/scoring/per_fit_metrics.csv", None),
    "soap_common_size": ("soap_training_20261125/scoring/common_size_per_fit.csv",
                         "soap/followup/scoring/common_size_per_fit.csv", None),
    "soap_priors": ("soap_training_20261125/scoring/prior_per_fit_metrics.csv",
                    "soap/followup/scoring/prior_per_fit_metrics.csv", None),
    "soap_posterior": ("hierarchical_soap_20261124/posterior_swap/per_fit.csv",
                      "soap/hierarchical/posterior_swap/per_fit.csv", None),
    "soap_order": ("soap_training_20261125/frozen_prior/ordering_per_fit.csv",
                   "soap/followup/frozen_prior/ordering_per_fit.csv", None),
    "latent_ablation": ("hierarchical_soap_20261124/interventions/paired_per_fit.csv",
                        "soap/hierarchical/interventions/paired_per_fit.csv", None),
    "joint": ("denoising_joint_20261201/joint/fit_summary.csv",
              "soap/followup/calibrated_joint/fit_summary.csv", None),
}
JOINT = "joint_targeted_novel_yield_mean"
JOINT_ENERGY = "targeted_novel_energy_yield_mean"
METRICS = {
    "core": (YIELD, NOVELTY, "SEARCH_mean_interval_miss_meV_cell"),
    "local": (YIELD, NOVELTY),
    "hierarchy": (YIELD, NOVELTY),
    "denoiser": (YIELD, NOVELTY),
    "soap_recipes": (YIELD, NOVELTY, "low_requests_novel_bottom20_yield"),
    "soap_common_size": (YIELD, NOVELTY),
    "soap_priors": (YIELD, NOVELTY, "low_requests_novel_bottom20_yield"),
    "soap_posterior": ("swap_delta_nats_per_mask", "KL_prior_nats_per_mask"),
    "soap_order": ("all_draw_order_shift_TRAIN_SD", "both_correct_pairs"),
    "latent_ablation": ("order_power_shift_in_TRAIN_SD", "novel_correct_interval_yield_shift",
                        "orbit_changed"),
    "joint": (JOINT, JOINT_ENERGY),
}
CONTRASTS = {
    "core": (
        (PERCENTILE_CVAE, "CVAE_D2_multibin"), (PERCENTILE_AR, "AR_multibin"),
        ("CVAE_D2_continuous_energy", "CVAE_D2_multibin"),
        ("AR_continuous_energy", "AR_multibin"),
        (PERCENTILE_CVAE, PERCENTILE_AR),
        (PERCENTILE_CVAE, "training_interval_one_swap"),
        (PERCENTILE_AR, "training_interval_one_swap"),
    ),
    "local": (("Local_AR", PERCENTILE_AR), ("Local_CVAE", PERCENTILE_CVAE),
              ("Local_Free_Nats", "Local_CVAE")),
    "hierarchy": (("Hierarchical_AR", PERCENTILE_AR), ("Hierarchical_CVAE", PERCENTILE_CVAE),
                  ("SOAP_CVAE", PERCENTILE_CVAE)),
    "denoiser": (("Denoiser", PERCENTILE_AR), ("Denoiser", "training_interval_one_swap")),
    "soap_recipes": (("soap_6000", "soap_4000"), ("soap_beta02", "soap_4000"),
                     ("soap_joint_prior", "soap_4000"), ("radial_ar_val", "radial_ar_terminal"),
                     ("radial_cvae_val", "radial_cvae_terminal")),
    "soap_common_size": (("soap_moredata", "soap_4000"),),
    "soap_priors": (("conditional_prior", "standard_prior"), ("pooled_prior", "standard_prior")),
    "soap_order": (("conditional", "standard"),),
    "joint": (("SOAP_CVAE_calibrated", "SOAP_CVAE"), ("Explicit_AR", "SOAP_CVAE_calibrated")),
}


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def convert(metric: str, value: str) -> float:
    if "yield" in metric or metric == "orbit_changed":
        return 100 * float(value)
    return float(value)


def quantity(metric: str) -> str:
    if metric.endswith("_yield_shift"):
        return "percentage_points"
    if "yield" in metric or metric == "orbit_changed":
        return "percent"
    if "nats" in metric:
        return "nats_per_mask"
    if "meV" in metric:
        return "meV_per_cell"
    if "_SD" in metric:
        return "TRAIN_standard_deviations"
    return "count"


def collect() -> tuple[dict, dict]:
    values, sources = {}, {}
    for group, (original, native, filter_name) in SOURCES.items():
        for label in LABELS:
            path = ARCHIVE / original if label == "mixed" else RUN / label / native
            sources[f"{label}/{group}"] = {"path": str(path), "sha256": sha(path)}
            for row in read_csv(path):
                if label != "mixed" and filter_name and row["group"].lower() != filter_name:
                    continue
                if group == "soap_order" and int(row["request_index"]) != -1:
                    continue
                if group == "latent_ablation" and row["request"] != "all":
                    continue
                method = row["prior"] if group == "soap_order" else row["method"]
                if group == "latent_ablation":
                    method = f'{method}/{row["high"]}_vs_{row["low"]}'
                seed = int(row["fit_seed"])
                for metric in METRICS[group]:
                    key = (group, method, metric, label)
                    by_seed = values.setdefault(key, {})
                    if seed in by_seed:
                        raise ValueError(f"Duplicate fit for {key}, {seed}")
                    by_seed[seed] = convert(metric, row[metric])
    return values, sources


def paired(values: dict) -> tuple[list[dict], list[dict], list[dict]]:
    comparisons, contrasts, per_seed = [], [], []
    for group, method, metric, label in sorted(values):
        if label != "mixed":
            continue
        base = values[group, method, metric, "mixed"]
        expected = set(range(2026111601, 2026111604 if group == "denoiser" else 2026111606))
        if set(base) != expected:
            raise ValueError(f"Invalid original seed cohort {group}/{method}: {sorted(base)}")
        for variant in LABELS:
            current = values[group, method, metric, variant]
            if set(current) != expected:
                raise ValueError(f"Native seeds mismatch for {group}/{method}/{variant}: {sorted(current)}")
            avg, sd = mean_sd(current.values())
            delta, delta_sd = mean_sd([current[seed] - base[seed] for seed in current])
            for seed in sorted(expected):
                per_seed.append(dict(group=group, method=method, metric=metric, labels=variant, seed=seed,
                                     value=current[seed], difference_from_mixed=current[seed] - base[seed]))
            comparisons.append(dict(group=group, method=method, metric=metric, units=quantity(metric),
                                    labels=variant, seeds=len(current), mean=avg, sample_sd=sd,
                                    mean_difference_from_mixed=delta, sd_difference_from_mixed=delta_sd))
    for group, pairs in CONTRASTS.items():
        for treatment, control in pairs:
            for metric in METRICS[group]:
                effects = {}
                for label in LABELS:
                    a = values[group, treatment, metric, label]
                    b = values[group, control, metric, label]
                    effects[label] = {seed: a[seed] - b[seed] for seed in a}
                for label, effect in effects.items():
                    avg, sd = mean_sd(effect.values())
                    change, change_sd = mean_sd([effect[seed] - effects["mixed"][seed] for seed in effect])
                    contrasts.append(dict(group=group, treatment=treatment, control=control, metric=metric,
                                          units="percentage_points" if "yield" in metric else quantity(metric),
                                          labels=label, seeds=len(effect), paired_mean_delta=avg, paired_sd_delta=sd,
                                          change_in_contrast_from_mixed=change, paired_sd_change=change_sd))
    return comparisons, contrasts, per_seed


def audit_campaign() -> dict:
    manifest_path = RUN / "campaign.json"
    manifest = json.loads(manifest_path.read_text())
    tasks = manifest["tasks"]
    statuses = Counter()
    fit_counts = Counter()
    fit_updates = Counter()
    bound = {}
    fits = []
    for label in ("uma", "mace"):
        core = RUN / label / "core"
        preparing = json.loads((core / "preparation_receipt.json").read_text())
        if preparing["sealed_TEST_labels_read"] or preparing["train_rows"] != 2048 or preparing["val_rows"] != 128:
            raise ValueError("Unexpected native preparation role contract")
        replay = core / "frozen_proposal_replay/receipt.json"
        if json.loads(replay.read_text())["status"] != "COMPLETE_CACHED_PROPOSAL_REPLAY":
            raise ValueError("Missing fixed-proposal analysis")
        bound[label] = {"preparation_receipt": sha(core / "preparation_receipt.json"), "replay_receipt": sha(replay)}
    for task in tasks:
        outcome = RUN / "receipts/tasks" / task["id"] / "outcome.json"
        result = json.loads(outcome.read_text())
        statuses[result["status"]] += 1
        if result["status"] != "complete":
            raise ValueError(f"Task has no successful execution receipt: {task['id']}")
        if task["updates"]:
            label, arm, seed = task["id"].split(".")
            if arm.startswith(("AR_", "CVAE_D2_")):
                branch = "core/fits"
            elif arm.startswith("Local_"):
                branch = "local/fits"
            elif arm == "Denoiser":
                branch = "denoiser/fits"
            elif arm in ("SOAP_CVAE", "Hierarchical_AR", "Hierarchical_CVAE"):
                branch = "soap/hierarchical/fits"
            else:
                branch = "soap/followup/fits"
            fit_dir = RUN / label / branch / arm / seed
            summary_path = fit_dir / "summary.json"
            summary = json.loads(summary_path.read_text())
            terminal = fit_dir / "last_update.pt"
            actual = summary["optimizer_updates"]
            checkpoint_sha = summary.get("terminal_checkpoint", {}).get("sha256", summary["checkpoint_sha256"])
            if actual != task["updates"] or sha(terminal) != checkpoint_sha:
                raise ValueError(f"Wrong fit budget or checkpoint digest for {task['id']}")
            fit_counts[label] += 1
            fit_updates[label] += actual
            fits.append(dict(task=task["id"], updates=actual, terminal_checkpoint=str(terminal),
                             terminal_checkpoint_sha256=checkpoint_sha, summary_sha256=sha(summary_path)))
    if dict(fit_counts) != {"uma": 88, "mace": 88} or sum(fit_updates.values()) != 724000:
        raise ValueError("Unexpected completed fit budget")
    return dict(status="COMPLETE_PAIRED_NATIVE_ENDPOINT_STUDY", campaign_sha256=sha(manifest_path),
                successful_tasks=statuses["complete"], fits=dict(fit_counts), updates=dict(fit_updates),
                role_and_fixed_proposal_receipts=bound, fit_receipts=fits)


REPORT_ROWS = (
    ("core", "uniform_fixed_count", YIELD, "Uniform fixed count"),
    ("core", "training_interval_one_swap", YIELD, "One-swap mutation"),
    ("core", "AR_multibin", YIELD, "AR, three energy bins"),
    ("core", "CVAE_D2_multibin", YIELD, "CVAE, three energy bins"),
    ("core", "AR_continuous_energy", YIELD, "AR, continuous energy"),
    ("core", "CVAE_D2_continuous_energy", YIELD, "CVAE, continuous energy"),
    ("core", PERCENTILE_AR, YIELD, "AR, continuous percentile"),
    ("core", PERCENTILE_CVAE, YIELD, "CVAE, continuous percentile"),
    ("local", "Local_AR", YIELD, "Local AR"),
    ("local", "Local_CVAE", YIELD, "Local CVAE"),
    ("local", "Local_Free_Nats", YIELD, "Local CVAE, free nats"),
    ("hierarchy", "Hierarchical_AR", YIELD, "Layer-first AR"),
    ("hierarchy", "Hierarchical_CVAE", YIELD, "Layer-first CVAE"),
    ("denoiser", "Denoiser", YIELD, "Masked denoiser, three seeds"),
    ("denoiser", PERCENTILE_AR, YIELD, "Matched radial AR, three seeds"),
    ("denoiser", "Denoiser", NOVELTY, "Denoiser novelty alone"),
    ("denoiser", PERCENTILE_AR, NOVELTY, "Matched radial AR novelty alone"),
    ("soap_priors", "standard_prior", YIELD, "SOAP, standard prior"),
    ("soap_priors", "conditional_prior", YIELD, "SOAP, window-calibrated prior"),
    ("joint", "SOAP_CVAE", JOINT, "SOAP, joint request"),
    ("joint", "SOAP_CVAE_calibrated", JOINT, "Calibrated SOAP, joint request"),
    ("joint", "Explicit_AR", JOINT, "Explicit-order AR, joint request"),
)


def frozen_replay_rows(values: dict) -> tuple[list[dict], list[dict]]:
    """Compare archived proposals only, with masks held fixed across label definitions."""
    specs = [
        ("Nov16_radial", "core", method, YIELD, YIELD)
        for method in (
            "uniform_fixed_count", "training_interval_one_swap", "AR_multibin",
            "CVAE_D2_multibin", "AR_continuous_energy", "CVAE_D2_continuous_energy",
            PERCENTILE_AR, PERCENTILE_CVAE,
        )
    ] + [
        ("Dec1_joint_order", "joint", method, JOINT, "joint_native_order_yield")
        for method in ("SOAP_CVAE", "SOAP_CVAE_calibrated", "Explicit_AR")
    ]
    replay = {
        label: read_csv(RUN / label / "core/frozen_proposal_replay/per_fit.csv")
        for label in ("uma", "mace")
    }
    rows, adaptation = [], []
    for panel, group, method, original_metric, native_metric in specs:
        original = values[group, method, original_metric, "mixed"]
        for label in LABELS:
            if label == "mixed":
                by_seed = original
            else:
                selected = [
                    row for row in replay[label]
                    if row["panel"] == panel and row["family"] == method and row["variant"] == "primary"
                ]
                by_seed = {int(row["fit_seed"]): 100 * float(row[native_metric]) for row in selected}
                if len(by_seed) != len(selected):
                    raise ValueError(f"Duplicate frozen proposal seed: {panel}/{method}/{label}")
            if set(by_seed) != set(original):
                raise ValueError(f"Frozen proposal cohort mismatch: {panel}/{method}/{label}")
            avg, sd = mean_sd(by_seed.values())
            delta, delta_sd = mean_sd([by_seed[seed] - original[seed] for seed in by_seed])
            rows.append(dict(panel=panel, method=method, metric=original_metric, labels=label,
                             seeds=len(by_seed), mean_percent=avg, sample_sd_percent=sd,
                             paired_delta_pp=delta, paired_delta_sd_pp=delta_sd))
            if label != "mixed":
                retrained = values[group, method, original_metric, label]
                gain, gain_sd = mean_sd([retrained[seed] - by_seed[seed] for seed in by_seed])
                adaptation.append(dict(panel=panel, method=method, metric=original_metric, labels=label,
                                       seeds=len(by_seed), frozen_percent=avg,
                                       native_proposal_percent=statistics.mean(retrained.values()),
                                       paired_native_proposal_minus_frozen_pp=gain, paired_sd_pp=gain_sd))
    return rows, adaptation


def report(output: Path, values: dict, comparisons: list[dict], contrasts: list[dict], replay: list[dict]) -> None:
    index = {(r["group"], r["method"], r["metric"], r["labels"]): r for r in comparisons}
    lines = [
        "# Native-endpoint generator comparison",
        "",
        "We repeated the half-lithiated N24 generator study with five paired seeds, or three for the masked denoiser.",
        "All percentages below are means ± sample SD across fits. Energy-only yield counts distinct novel structures",
        "in their requested windows per raw attempt. Joint yield deduplicates within each of 18 energy-and-order",
        "requests before averaging request yields. Novelty alone omits the energy and ordering checks.",
        "Each label definition has its own TRAIN-derived windows. The original SEARCH and VAL roles are preserved.",
        "These are comparisons of three surrogate references on the same finite development catalogue.",
        "",
        "| Method and metric | UMA on MACE endpoints | UMA on UMA endpoints | MACE on MACE endpoints |",
        "| --- | ---: | ---: | ---: |",
    ]
    for group, method, metric, name in REPORT_ROWS:
        cells = [
            f'{index[group, method, metric, label]["mean"]:.2f} ± {index[group, method, metric, label]["sample_sd"]:.2f}%'
            for label in LABELS
        ]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines.extend(("", "## Paired contrasts", "",
                  "The entries are treatment minus control on each paired seed, in percentage points.",
                  "A positive value favors the first named method on the specified yield.",
                  "",
                  "| Contrast | Mixed | UMA-only | MACE-only |",
                  "| --- | ---: | ---: | ---: |"))
    by_contrast = {(r["group"], r["treatment"], r["control"], r["metric"], r["labels"]): r for r in contrasts}
    for group, pairs in CONTRASTS.items():
        metric = JOINT if group == "joint" else YIELD
        if metric not in METRICS[group]:
            continue
        for treatment, control in pairs:
            cells = []
            for label in LABELS:
                row = by_contrast[group, treatment, control, metric, label]
                cells.append(f'{row["paired_mean_delta"]:+.2f} ± {row["paired_sd_delta"]:.2f}')
            lines.append(f"| {group}, `{treatment}` − `{control}` | {' | '.join(cells)} |")
    lines.extend(("", "## Latent interventions", "",
                  "With the requested energy and random site draws held fixed, we either set the full latent to zero",
                  "or sweep a TRAIN-defined ordering direction from its low to high value.",
                  "",
                  "| Diagnostic | Mixed | UMA-only | MACE-only |",
                  "| --- | ---: | ---: | ---: |"))
    for method, metric, name in (
        ("SOAP_CVAE/zero_vs_prior", "novel_correct_interval_yield_shift", "SOAP, zero minus prior yield (pp)"),
        ("Full_CVAE/zero_vs_prior", "novel_correct_interval_yield_shift", "Radial CVAE, zero minus prior yield (pp)"),
        ("SOAP_CVAE/train_high_vs_train_low", "order_power_shift_in_TRAIN_SD", "SOAP, ordering shift (TRAIN SD)"),
        ("Full_CVAE/train_high_vs_train_low", "order_power_shift_in_TRAIN_SD", "Radial CVAE, ordering shift (TRAIN SD)"),
    ):
        cells = [
            f'{index["latent_ablation", method, metric, label]["mean"]:+.3f} ± '
            f'{index["latent_ablation", method, metric, label]["sample_sd"]:.3f}' for label in LABELS
        ]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines.extend(("", "## Fixed-proposal replay", "",
                  "These are the original generators' saved masks, scored against each alternative label definition.",
                  "Changing the reference changes both mask energies and the TRAIN-derived request cutoffs.",
                  "Joint requests also use layer-order thresholds refit inside each TRAIN energy window.",
                  "",
                  "| Method | Mixed (%) | UMA-only (%) | MACE-only (%) |",
                  "| --- | ---: | ---: | ---: |"))
    for offset in range(0, len(replay), 3):
        trio = replay[offset:offset + 3]
        cells = [f'{row["mean_percent"]:.2f} ± {row["sample_sd_percent"]:.2f}' for row in trio]
        lines.append(f'| `{trio[0]["method"]}` | {" | ".join(cells)} |')
    lines.extend(("", "The comparison CSVs retain novelty, low-tail yield, energy miss, posterior-swap results, and order response.",
                  "Per-teacher replay CSVs retain all archived intervention and checkpoint variants.",
                  "The native-versus-frozen proposal comparison measures retraining for neural methods",
                  "and the change of donor pool for mutation.", ""))
    (output / "RESULTS.md").write_text("\n".join(lines))
    plot(output, values)


def plot(output: Path, values: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(output / "native_endpoint_comparison.pdf") as pdf:
        for start, end, title in (
            (0, 8, "Energy conditioning"),
            (8, 17, "Decoder and denoising comparisons"),
            (17, 22, "SOAP calibration and joint energy–order control"),
        ):
            fig, ax = plt.subplots(figsize=(9.3, 4.8))
            rows = list(reversed(REPORT_ROWS[start:end]))
            for offset, label, color in zip((-0.21, 0., 0.21), LABELS, ("#58677d", "#057975", "#a7580f")):
                means, deviations = zip(*(mean_sd(values[g, m, q, label].values()) for g, m, q, _ in rows))
                ax.errorbar(means, [i + offset for i in range(len(rows))], xerr=deviations,
                            fmt="o", capsize=2.5, color=color, label=DISPLAY[label])
            ax.set_yticks(range(len(rows)), [row[3] for row in rows])
            ax.set_xlim(left=0)
            ax.set_xlabel("Percent of generation attempts (mean ± sample SD)" if start else
                          "Novel correct-window yield (%)")
            ax.set_title(title, loc="left")
            ax.grid(axis="x", alpha=.25)
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.20), ncol=3)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(RUN):
        parser.error("Output must be inside the campaign run")
    receipt = audit_campaign()
    values, sources = collect()
    comparisons, contrasts, per_seed = paired(values)
    replay, adaptation = frozen_replay_rows(values)
    for label in ("uma", "mace"):
        replay_path = RUN / label / "core/frozen_proposal_replay/per_fit.csv"
        sources[f"{label}/replay"] = {"path": str(replay_path), "sha256": sha(replay_path)}
    output.mkdir()
    write_csv(output / "three_way_results.csv", comparisons)
    write_csv(output / "three_way_contrasts.csv", contrasts)
    write_csv(output / "per_seed.csv", per_seed)
    write_csv(output / "frozen_proposal_summary.csv", replay)
    write_csv(output / "native_proposals_minus_frozen_replay.csv", adaptation)
    report(output, values, comparisons, contrasts, replay)
    receipt["sources"] = sources
    receipt["analysis_source_sha256"] = sha(Path(__file__))
    receipt["outputs"] = {p.name: sha(p) for p in sorted(output.iterdir())}
    (output / "integration_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
