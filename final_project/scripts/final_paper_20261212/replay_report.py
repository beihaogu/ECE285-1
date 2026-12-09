"""Rebuild the N24 native-label comparison from the published per-fit records."""

import argparse
import importlib.util
from math import isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ARTIFACT = HERE.parents[1] / "artifacts" / "final_paper_20261212"


def load_analysis():
    path = HERE / "archive" / "scripts" / "integrate_results.py"
    spec = importlib.util.spec_from_file_location("executed_analysis", path)
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    return analysis


def fit_values(analysis, path):
    values = {}
    for row in analysis.read_csv(path):
        group, method, metric, label = (row[k] for k in ("group", "method", "metric", "labels"))
        if label not in analysis.LABELS or metric not in analysis.METRICS.get(group, ()):
            raise ValueError(f"Unexpected analysis group, metric, or label in {path}: {row}")
        group_fits = values.setdefault((group, method, metric, label), {})
        seed, value = int(row["seed"]), float(row["value"])
        if seed in group_fits or not isfinite(value):
            raise ValueError(f"Duplicate seed or nonfinite fit value in {path}: {row}")
        group_fits[seed] = value
    for group, methods in analysis.CONTRASTS.items():
        for treatment, control in methods:
            for method in (treatment, control):
                for metric in analysis.METRICS[group]:
                    for label in analysis.LABELS:
                        if (group, method, metric, label) not in values:
                            raise ValueError(f"Missing fit values for {group}/{method}/{metric}/{label}")
    return values


def verify_table(analysis, rows, path):
    recorded = analysis.read_csv(path)
    if len(rows) != len(recorded):
        raise ValueError(f"Table row count differs: {path}")
    for line, (actual, expected) in enumerate(zip(rows, recorded, strict=True), start=2):
        if tuple(actual) != tuple(expected):
            raise ValueError(f"Table columns differ: {path}:{line}")
        for key, value in actual.items():
            # Allow arithmetic and formatting roundoff at the CSV serialization scale.
            equal = (isclose(value, float(expected[key]), rel_tol=1e-12, abs_tol=1e-12)
                     if isinstance(value, float) else str(value) == expected[key])
            if not equal:
                raise ValueError(f"Report replay differs: {path}:{line}, column {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--output", type=Path, required=True, help="Create a fresh directory")
    parser.add_argument("--plots", action="store_true", help="Rebuild the Markdown report and its figures using matplotlib")
    args = parser.parse_args()
    evidence = args.artifact.resolve() / "results" / "n24"
    reference = evidence / "three_way"
    analysis = load_analysis()
    values = fit_values(analysis, reference / "per_seed.csv")
    methods, contrasts, per_seed = analysis.paired(values)
    with TemporaryDirectory(prefix="ece285-fit-records-") as staging:
        # The archived scorer expects the original run layout. Only two public per-fit tables are needed here.
        analysis.RUN = Path(staging)
        for label in ("uma", "mace"):
            destination = analysis.RUN / label / "core" / "frozen_proposal_replay" / "per_fit.csv"
            destination.parent.mkdir(parents=True)
            destination.symlink_to(evidence / label / "frozen_proposal_per_fit.csv")
        replay, adaptation = analysis.frozen_replay_rows(values)
    tables = {
        "three_way_results.csv": methods,
        "three_way_contrasts.csv": contrasts,
        "per_seed.csv": per_seed,
        "frozen_proposal_summary.csv": replay,
        "native_proposals_minus_frozen_replay.csv": adaptation,
    }
    for name, rows in tables.items():
        verify_table(analysis, rows, reference / name)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        analysis.write_csv(output / name, rows)
    if args.plots:
        analysis.report(output, values, methods, contrasts, replay)
        if (output / "RESULTS.md").read_text() != (reference / "RESULTS.md").read_text():
            raise ValueError("Regenerated report differs from the published Markdown")
    print(f"Verified and rebuilt {len(tables)} tables from {len(per_seed)} seed-level values in {output}")


if __name__ == "__main__":
    main()
