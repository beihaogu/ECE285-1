"""Native-teacher assessment of the matched local and masked-denoising reruns.

Uses the pre-existing SEARCH-only energy readout contract. All fits use the same
2,048 TRAIN and 128 VAL identities within a teacher; fixed windows are fitted on
that teacher's TRAIN values. No result here is a cross-teacher DFT accuracy test.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

CORE = ("uniform_fixed_count", "training_interval_one_swap", "AR_continuous_percentile",
        "CVAE_D2_continuous_percentile")
LOCAL = ("Local_AR", "Local_CVAE", "Local_Free_Nats")
METRICS = ("novel_correct_interval_yield", "novel_unique_yield", "eligible_orbit_coverage",
           "low_requests_novel_bottom20_yield", "SEARCH_mean_interval_miss_meV_cell",
           "SEARCH_mean_target_percentile_error")
LABELS = {"uniform_fixed_count": "Uniform", "training_interval_one_swap": "TRAIN one-swap",
          "AR_continuous_percentile": "Radial AR", "CVAE_D2_continuous_percentile": "Radial CVAE",
          "Local_AR": "Local AR", "Local_CVAE": "Local CVAE",
          "Local_Free_Nats": "Local CVAE + free nats", "Denoiser": "Masked denoiser"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_tail_metric(row, draw_codes, requested, population, role, train, energy, cutoff):
    lookup = {int(code): i for i, code in enumerate(population)}
    positions = np.asarray([lookup[int(code)] for code in draw_codes])
    first_two = np.isin(requested, (0, 1))
    eligible = first_two & (role[positions] == "search") & ~train[positions]
    # Never obtain a protected energy: the lookup is restricted first.
    good = np.zeros(len(draw_codes), dtype=bool)
    good[eligible] = energy[positions[eligible]] <= cutoff
    row["low_request_attempts"] = int(first_two.sum())
    row["unique_low_request_bottom20_orbits"] = len(np.unique(draw_codes[good]))
    row["low_requests_novel_bottom20_yield"] = len(np.unique(draw_codes[good])) / first_two.sum()


def summarize(rows, contrasts):
    summaries, differences = [], []
    for group in dict.fromkeys(row["group"] for row in rows):
        selected = [row for row in rows if row["group"] == group]
        index = {(row["method"], row["fit_seed"]): row for row in selected}
        methods = list(dict.fromkeys(row["method"] for row in selected))
        for method in methods:
            fit_rows = [row for row in selected if row["method"] == method]
            entry = dict(group=group, method=method, fits=len(fit_rows))
            for metric in (*METRICS, "sampling_seconds", "fit_seconds"):
                values = [row[metric] for row in fit_rows if row[metric] is not None]
                entry[metric + "_mean"] = float(np.mean(values)) if values else None
                entry[metric + "_SD"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            summaries.append(entry)
        for name, treatment, control in contrasts[group]:
            seeds = sorted({seed for method, seed in index if method == treatment}
                           & {seed for method, seed in index if method == control})
            if len(seeds) < 3:
                raise ValueError("A paired comparison needs every declared fit seed")
            for metric in METRICS:
                values = [index[treatment, seed][metric] - index[control, seed][metric] for seed in seeds]
                differences.append(dict(group=group, contrast=name, treatment=treatment, control=control,
                    metric=metric, fits=len(seeds), paired_mean=float(np.mean(values)),
                    paired_SD=float(np.std(values, ddof=1)),
                    seed_differences=json.dumps(dict(zip(map(str, seeds), values)))))
    return summaries, differences


def plot(output, summaries, differences, teacher):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = list(dict.fromkeys(row["group"] for row in summaries))
    fig, axes = plt.subplots(len(groups), 3, figsize=(13, 4.8 * len(groups)), squeeze=False,
                             constrained_layout=True)
    for group, group_axes in zip(groups, axes):
        chosen = [row for row in summaries if row["group"] == group]
        for ax, metric, title in zip(group_axes,
                (METRICS[0], METRICS[3], METRICS[1]),
                ("Novel correct energy window", "Novel bottom-20%\n(first two requests)", "Novel SEARCH orbits")):
            y = np.arange(len(chosen))
            ax.errorbar([100 * row[metric + "_mean"] for row in chosen], y,
                        xerr=[100 * row[metric + "_SD"] for row in chosen], fmt="o", capsize=3)
            ax.set_yticks(y, [f'{LABELS[row["method"]]} (n={row["fits"]})' for row in chosen])
            ax.invert_yaxis()
            ax.set(title=title, xlabel="Distinct successes / all attempted draws (%)")
            ax.grid(axis="x", alpha=.25)
    fig.suptitle(f"{teacher.upper()} native-endpoint labels · matched within-teacher TRAIN/VAL and windows\n"
                 "Mean ± sample SD across fits; SEARCH is previously opened development evidence", fontsize=12)
    fig.savefig(output / "native_comparison.pdf", bbox_inches="tight")
    fig.savefig(output / "native_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--denoiser", type=Path)
    parser.add_argument("--group", choices=("all", "local", "denoiser"), default="all")
    parser.add_argument("--project-source", type=Path,
        default=Path(__file__).resolve().parents[3] / "runs/local_latent_20261124/worktree/final_project")
    args = parser.parse_args()
    from cathode_cvae.continuous_energy import quantiles
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    started = time.perf_counter()
    if args.output.exists():
        raise FileExistsError("Preserve existing assessment output")
    if args.group in {"all", "local"} and args.local is None:
        parser.error("Local assessment requires --local")
    if args.group in {"all", "denoiser"} and args.denoiser is None:
        parser.error("Denoiser assessment requires --denoiser")
    legacy_path = args.project_source / "scripts/local_latent_20261124/analyse_comparison.py"
    legacy = module(legacy_path, "native_legacy_scoring")
    denoising_score_path = Path(__file__).resolve().parents[3] / "runs/denoising_joint_20261201/scripts/score_denoiser.py"
    denoising_score = module(denoising_score_path, "native_denoising_stream_validation")
    protocol_path = args.inputs / "protocol.json"
    protocol = read(protocol_path)
    if (protocol["n_sites"] != 24 or protocol["n_target"] != 12
            or protocol["interval_count"] != 9 or protocol["draws_per_interval"] != 512):
        raise ValueError("Expected the frozen N24 half-lithiated 9x512 request design")
    requests_path = args.inputs / "requests.json"
    request_sha = sha(requests_path)
    requests = read(requests_path)
    reference_path = args.inputs / "continuous_reference.json"
    reference = read(reference_path)
    bottom20 = float(quantiles(reference, 12, .2))
    population, role, train, energy, inverse, paths = legacy.protected_source(args.inputs, protocol)
    teacher = protocol.get("native_teacher_key", str(protocol["teacher"]))
    groups = ("local", "denoiser") if args.group == "all" else (args.group,)
    contrasts = {
        "local": [("local_latent", "Local_CVAE", "Local_AR"),
                  ("free_nats", "Local_Free_Nats", "Local_CVAE"),
                  ("local_vs_radial_CVAE", "Local_CVAE", "CVAE_D2_continuous_percentile"),
                  ("local_vs_radial_AR", "Local_AR", "AR_continuous_percentile"),
                  ("radial_latent", "CVAE_D2_continuous_percentile", "AR_continuous_percentile")],
        "denoiser": [("denoiser_vs_" + method, "Denoiser", method) for method in CORE],
    }
    rows, per_request, bindings = [], [], []
    for group in groups:
        seeds = tuple(range(2026111601, 2026111606 if group == "local" else 2026111604))
        methods = CORE + (LOCAL if group == "local" else ("Denoiser",))
        for seed in seeds:
            # Every method shares site uniforms; the denoiser's additional
            # reveal/completion streams are independently verified below.
            expected = []
            for request in requests:
                rng = np.random.default_rng(np.random.SeedSequence([20261116, seed, request["index"], 0]))
                expected.append(hashlib.sha256(rng.random((512, 24), dtype=np.float32).tobytes()).hexdigest())
            for method in methods:
                root = args.inputs if method in CORE else args.local if group == "local" else args.denoiser
                path = root / "proposals" / method / f"{seed}.npz"
                sidecar = read(path.with_suffix(".json"))
                codes, requested, archive = legacy.frozen_attempts(
                    path, seed, method, request_sha, expected, protocol, inverse)
                checkpoint = None
                fit_seconds = None
                if method not in CORE[:2]:
                    checkpoint = root / "fits" / method / str(seed) / "last_update.pt"
                    summary = read(checkpoint.parent / "summary.json")
                    if (sha(checkpoint) != sidecar["checkpoint_sha256"]
                            or summary["status"] != "FIT_COMPLETE" or summary["optimizer_updates"] != 4000):
                        raise ValueError(f"Model/proposal or update budget mismatch: {checkpoint}")
                    fit_seconds = summary.get("training_seconds", summary.get("fit_seconds"))
                    if method not in CORE and (sidecar["fit_data_sha256"] != sha(args.inputs / "learning.npz")
                            or sidecar["optimizer_updates"] != 4000):
                        raise ValueError("New models must use the matched native survey and exact update budget")
                elif sidecar["checkpoint_sha256"] is not None:
                    raise ValueError("Non-neural controls cannot bind a model checkpoint")
                if method == "Denoiser":
                    denoising_score.verify_denoising_streams(seed, requests, sidecar, 512, 24)
                row, request_rows = legacy.measure(method, seed, codes, requested, role, train,
                    energy, population, requests, reference, protocol)
                row.update(group=group, teacher=teacher, count_validity=1., sampling_seconds=sidecar.get("sampling_seconds"),
                           fit_seconds=fit_seconds)
                add_tail_metric(row, codes, requested, population, role, train, energy, bottom20)
                for item in request_rows:
                    item.update(group=group, teacher=teacher)
                rows.append(row)
                per_request.extend(request_rows)
                bindings.append(dict(group=group, method=method, seed=seed, proposals=archive,
                    checkpoint=bind(checkpoint) if checkpoint else None))
    summary, paired = summarize(rows, contrasts)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, values in (("per_fit.csv", rows), ("per_request.csv", per_request),
                         ("summary.csv", summary), ("paired_contrasts.csv", paired)):
        write_csv(args.output / name, values)
    plot(args.output, summary, paired, teacher)
    receipt = dict(status="COMPLETE_NATIVE_LOCAL_AND_DENOISER_ASSESSMENT", teacher=teacher,
        groups=groups, elapsed_seconds=time.perf_counter() - started, source=bind(__file__),
        legacy_scoring_source=bind(legacy_path), denoising_stream_validator_source=bind(denoising_score_path),
        protocol=bind(protocol_path), requests=bind(requests_path), energy_reference=bind(reference_path),
        source_inputs={key: bind(path) for key, path in paths.items()}, proposals=bindings,
        primary="Novel untrained SEARCH symmetry orbits in the requested energy window / all4608attempts",
        low_tail="Unique novel orbits at/below original within-teacher TRAIN q20 among requests0+1 / all1024attempts",
        pairing="Fit seeds; shared first site-uniform tables. Denoiser reveal and later completion use separate frozen streams.",
        uncertainty="Sample SD across5localor3denoiserfits; paired differences use identical seed subsets; no proposal-level pseudoreplication",
        selection="Terminal4000update checkpoints; no method selection using these readouts",
        scientific_scope="Native UMA or MACE fixed-relaxation-map MLIP targets; not DFT, equilibrium geometry generation, or a fair absolute cross-teacher energy comparison",
        protected_TEST_energy_members_read=0, new_MLIP_calls=0, new_DFT_calls=0)
    write_path = args.output / "receipt.json"
    with write_path.open("x") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(dict(status=receipt["status"], teacher=teacher, groups=groups, output=str(args.output))))


if __name__ == "__main__":
    main()
