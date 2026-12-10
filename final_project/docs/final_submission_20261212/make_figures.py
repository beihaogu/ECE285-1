"""Build manuscript figures and tables from the published development summary."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

PAPER = Path(__file__).resolve().parent
SUMMARY = (
    PAPER.parents[1] / "artifacts/final_paper_20261212"
    / "results/n24/three_way/three_way_results.csv"
)
REFERENCES = ("mixed", "uma", "mace")
REFERENCE_LABELS = ("UMA on MACE", "UMA on UMA", "MACE on MACE")
INK = "#1e3144"
TEAL = "#057a78"
RUST = "#b45130"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42})

with SUMMARY.open(newline="") as handle:
    summary = {
        (r["group"], r["method"], r["metric"], r["labels"]):
        (float(r["mean"]), float(r["sample_sd"]))
        for r in csv.DictReader(handle)
    }


def make_main_table():
    methods = (
        ("Uniform fixed count", "uniform_fixed_count"),
        ("One-swap mutation", "training_interval_one_swap"),
        ("Percentile-conditioned radial AR", "AR_continuous_percentile"),
        ("Percentile-conditioned radial CVAE", "CVAE_D2_continuous_percentile"),
    )
    rows = []
    for display_name, key in methods:
        cells = [display_name]
        for reference in REFERENCES:
            mean, sd = summary["core", key, "novel_correct_interval_yield", reference]
            cells.append(rf"${mean:.2f}\pm{sd:.2f}$")
        rows.append(" & ".join(cells) + r" \\")
    header = r"""\begin{table}[t]
\centering
\caption{Novel, correct-window yield (\%) on the 24-site development catalogue.
Columns identify the energy model and the model used to relax atomic positions.
Each column uses its own TRAIN-derived windows. Entries show mean and sample
standard deviation over five paired fits or proposal replicates.}
\label{tab:n24-main}
\small
\begin{tabular}{lrrr}
\toprule
Method & UMA on MACE & UMA on UMA & MACE on MACE \\
\midrule
"""
    footer = r"""\bottomrule
\end{tabular}
\end{table}
"""
    (PAPER / "tables/n24_main.tex").write_text(header + "\n".join(rows) + "\n" + footer)


def make_workflow():
    fig, ax = plt.subplots(figsize=(7.1, 2.03))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 100), ylim=(0, 29))
    ax.axis("off")
    for x, title in ((2, "1  Vacancy mask"), (34, "2  Conditional generator"),
                     (69, "3  Check each attempt")):
        ax.text(x, 26, title, weight="bold", fontsize=11, va="top")
    # Eight sites illustrate site order and periodic geometry in one Li layer.
    for i, occupied in enumerate([1, 0, 1, 1, 0, 0, 1, 0]):
        column, row = i % 4, i // 4
        x, y = 5 + 5.1 * column + 1.9 * row, 18 - row * 4.8
        ax.scatter(x, y, s=54, linewidth=1.1, facecolor=TEAL if occupied else "white",
                   edgecolor=TEAL)
        ax.text(4 + 2.9 * i, 6.1, str(occupied), fontsize=8, ha="center")
    ax.text(2, 2.5, "Sites repeat across the cell.", fontsize=8.5)
    ax.text(34, 19, "Set Li count and energy range.", fontsize=8.5)
    ax.text(34, 14, "Predict each site in order.", fontsize=8.5)
    ax.text(34, 9, "A CVAE also draws a latent.", fontsize=8.5)
    ax.text(69, 19, "Identify the symmetry orbit.", fontsize=8.5)
    ax.text(69, 14, "Look up the endpoint energy.", fontsize=8.5)
    ax.text(69, 9, "Count new orbits in the window.", fontsize=8.5)
    for start, finish in ((26.5, 31.4), (62.2, 66.5)):
        ax.add_patch(FancyArrowPatch((start, 12), (finish, 12), color="#607486",
                                     arrowstyle="-|>", mutation_scale=11))
    fig.savefig(PAPER / "figures/workflow.pdf")
    plt.close(fig)


def make_joint_table():
    methods = (
        ("SOAP CVAE", "SOAP_CVAE"),
        ("Window-calibrated SOAP CVAE", "SOAP_CVAE_calibrated"),
        ("Explicit-order AR", "Explicit_AR"),
    )
    rows = []
    for label, method in methods:
        cells = [label]
        for reference in REFERENCES:
            mean, sd = summary["joint", method, "joint_targeted_novel_yield_mean", reference]
            cells.append(rf"\({mean:.2f}\pm{sd:.2f}\)")
        rows.append(" & ".join(cells) + r" \\")
    header = r"""\begin{table}[tb]
\centering
\caption{Novel yield (\%) when both energy and layer order are requested
on the 24-site catalogue. Entries are means and sample standard deviations
over five fits. The first model in each column scores the energy, and
the second relaxes the geometry.}
\label{tab:n24-joint}
\small
\begin{tabular}{lrrr}
\toprule
Method & UMA on MACE & UMA on UMA & MACE on MACE \\
\midrule
"""
    footer = r"""\bottomrule
\end{tabular}
\end{table}
"""
    (PAPER / "tables/n24_joint.tex").write_text(header + "\n".join(rows) + "\n" + footer)


def make_latent_figure():
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.1, 2.4),
                             gridspec_kw={"width_ratios": (1.3, 1.0), "wspace": .21})
    specifications = (
        ("(a) Remove the latent", "Zero minus sampled latent (pp)",
         "novel_correct_interval_yield_shift", "zero_vs_prior"),
        ("(b) Vary the ordering direction", "High minus low order (TRAIN SD)",
         "order_power_shift_in_TRAIN_SD", "train_high_vs_train_low"),
    )
    for ax, (title, xlabel, metric, treatment) in zip(axes, specifications):
        ax.axvline(0, color="#a0aab1", linewidth=.8)
        ax.grid(axis="y", color="#e6ebee")
        ax.set(title=title, xlabel=xlabel, ylim=(-.44, 2.43))
        ax.set_yticks(range(3), REFERENCE_LABELS)
        ax.invert_yaxis()
        ax.tick_params(axis="both", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        for name, prefix, color, offset, marker in (
            ("Radial CVAE", "Full_CVAE", TEAL, -.12, "o"),
            ("SOAP CVAE", "SOAP_CVAE", RUST, .12, "s"),
        ):
            values = [summary["latent_ablation", f"{prefix}/{treatment}", metric, ref]
                      for ref in REFERENCES]
            means, sds = zip(*values)
            ax.errorbar(means, [i + offset for i in range(3)], xerr=sds, fmt=marker,
                        ms=4.4, color=color, capsize=2.6, label=name)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.17, right=.98, bottom=.30, top=.88)
    fig.savefig(PAPER / "figures/latent_control.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_main_table()
    make_joint_table()
    make_workflow()
    make_latent_figure()
