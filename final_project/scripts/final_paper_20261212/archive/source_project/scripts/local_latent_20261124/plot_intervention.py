"""Plot the paired effect of changing z, with uncertainty across fitted models."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cathode_cvae.runtime import require_compute_allocation


def load(directory, target):
    with (directory / target).open() as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--follow-up", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_compute_allocation()
    pairs = load(args.primary, "paired_summary.csv")
    if args.follow_up:
        pairs += load(args.follow_up, "paired_summary.csv")
    scale = json.loads((args.primary / "score_schema.json").read_text())["ordering_training_sd"]
    methods = list(dict.fromkeys(r["method"] for r in pairs))
    labels = {"Full_CVAE": "Full CVAE", "Local_CVAE": "Local CVAE", "Local_Free_Nats": "Local CVAE\n+ free nats"}
    labels.update(Hierarchical_CVAE="Layer CVAE", SOAP_CVAE="SOAP CVAE")
    positions = np.arange(len(methods))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), constrained_layout=True)

    def bars(axis, name, contrast, unit, label, shift, color):
        subset = {r["method"]: r for r in pairs if r["high"] == contrast}
        axis.bar(positions + shift, [unit*float(subset[m][f"{name}_mean"]) for m in methods],
                 width=.31 if shift else .55,
                 yerr=[unit*float(subset[m][f"{name}_sd"]) for m in methods],
                 color=color, label=label, capsize=3)

    bars(axes[0], "orbit_changed", "zero", 100., "", 0., "#2e6872")
    axes[0].set(ylabel="Changed orbit (%)", title="Set z to zero")
    bars(axes[1], "order_power_shift", "train_high", 1./scale, "All draws", -.17, "#2e6872")
    bars(axes[1], "both_correct_order_power_shift", "train_high", 1./scale,
         "Both hit energy interval", .17, "#bd6732")
    axes[1].set(ylabel="Ordering change (TRAIN SD)", title="Ordering along a TRAIN direction")
    axes[1].legend(fontsize=8, loc="best")
    bars(axes[2], "novel_correct_interval_yield_shift", "zero", 100.,
         "Zero − prior", -.17, "#2e6872")
    bars(axes[2], "novel_correct_interval_yield_shift", "train_high", 100.,
         "High − low projection", .17, "#bd6732")
    axes[2].set(ylabel="Targeted novel yield change (pp)", title="Effect on energy targeting")
    axes[2].legend(fontsize=8, loc="best")

    for axis in axes:
        axis.set_xticks(positions, [labels.get(m, m) for m in methods], fontsize=8)
        axis.axhline(0., color="0.35", linewidth=.7)
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=.22)
        axis.set_axisbelow(True)
    fig.suptitle("Latent interventions at fixed lithiation and energy request\nMean ± SD over five fits")
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".png"), dpi=180)


if __name__ == "__main__":
    main()
