"""Figure for Beihao's Section 6: the SOAP latent is used, yet yield does not rise.

Source (committed): artifacts/final_paper_20261212/results/n24/three_way/three_way_results.csv
Scope: 24-site benchmark, three energy references, mean and sample SD over five paired fits.
  (a) group soap_posterior, metric KL_prior_nats_per_mask (VAL masks)
  (b) group soap_posterior, metric swap_delta_nats_per_mask (VAL masks)
  (c) metric novel_correct_interval_yield, nine-request energy-only task:
      core/AR_continuous_percentile, core/CVAE_D2_continuous_percentile,
      hierarchy/SOAP_CVAE, soap_priors/conditional_prior (window-calibrated SOAP)
Run from the repository root:  python final_project/docs/final_submission_20261212/make_beihao_figure.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "artifacts/final_paper_20261212/results/n24/three_way/three_way_results.csv"
OUT = HERE / "figures" / "soap_latent_use.pdf"

REFERENCES = ("mixed", "uma", "mace")
REFERENCE_LABELS = ("UMA on MACE", "UMA on UMA", "MACE on MACE")
INK = "#1e3144"
TEAL = "#057a78"    # radial CVAE, as in latent_control.pdf
RUST = "#b45130"    # SOAP CVAE, as in latent_control.pdf
VIOLET = "#6a5aa8"  # radial AR

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42})

with SRC.open(newline="") as handle:
    summary = {
        (r["group"], r["method"], r["metric"], r["labels"]):
        (float(r["mean"]), float(r["sample_sd"]), int(r["seeds"]))
        for r in csv.DictReader(handle)
    }

# (legend name, group, method, color, marker, filled)
RADIAL_AR = ("Radial AR", "core", "AR_continuous_percentile", VIOLET, "D", True)
RADIAL_CVAE = ("Radial CVAE", "core", "CVAE_D2_continuous_percentile", TEAL, "o", True)
SOAP = ("SOAP CVAE", "hierarchy", "SOAP_CVAE", RUST, "s", True)
SOAP_CALIBRATED = ("SOAP CVAE, window-calibrated", "soap_priors", "conditional_prior", RUST, "s", False)
POSTERIOR = (
    ("Radial CVAE", "soap_posterior", "Full_CVAE", TEAL, "o", True),
    ("SOAP CVAE", "soap_posterior", "SOAP_CVAE", RUST, "s", True),
)
PANELS = (
    ("(a) Validation KL", "Nats per mask",
     "KL_prior_nats_per_mask", POSTERIOR),
    ("(b) Posterior-swap penalty", "Nats per mask",
     "swap_delta_nats_per_mask", POSTERIOR),
    ("(c) Energy-window yield", "Novel, in-window yield (%)",
     "novel_correct_interval_yield", (RADIAL_AR, RADIAL_CVAE, SOAP_CALIBRATED, SOAP)),
)

fig, axes = plt.subplots(1, 3, sharey=True, figsize=(7.1, 2.4),
                         gridspec_kw={"wspace": .14})
handles = {}
for ax, (title, xlabel, metric, series) in zip(axes, PANELS):
    ax.grid(axis="y", color="#e6ebee")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylim(-.5, 2.5)
    ax.set_yticks(range(3), REFERENCE_LABELS)
    ax.invert_yaxis()
    ax.tick_params(axis="both", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    step = .17 if len(series) > 2 else .24
    for k, (name, group, method, color, marker, filled) in enumerate(series):
        offset = (k - (len(series) - 1) / 2) * step
        values = [summary[group, method, metric, ref] for ref in REFERENCES]
        if any(n != 5 for _, _, n in values):
            raise SystemExit(f"{group}/{method}/{metric}: expected five fits")
        means = [m for m, _, _ in values]
        sds = [s for _, s, _ in values]
        handles[name] = ax.errorbar(
            means, [i + offset for i in range(3)], xerr=sds, fmt=marker, ms=4.4,
            color=color, mfc=color if filled else "white", capsize=2.4, lw=1, label=name)
        print(f"{metric:30s} {name:30s} " + "  ".join(
            f"{ref}={m:.4g}±{s:.2g}" for ref, m, s in zip(REFERENCES, means, sds)))
for ax in axes[:2]:
    ax.axvline(0, color="#a0aab1", linewidth=.8, zorder=0)
    ax.set_xlim(-.6, 10.2)
    ax.set_xticks(range(0, 11, 2))
axes[2].set_xlim(19, 29)
axes[2].set_xticks(range(20, 29, 2))

order = ("Radial AR", "Radial CVAE", "SOAP CVAE", "SOAP CVAE, window-calibrated")
fig.legend([handles[n] for n in order], order, loc="lower center", ncol=4, frameon=False,
           fontsize=8, columnspacing=1.4, handletextpad=.3)
fig.subplots_adjust(left=.16, right=.985, bottom=.30, top=.90)
fig.savefig(OUT)
print("wrote", OUT)
