"""Task 2 figures from the recomputed benchmark tables (Varad).

Reads only runs/varad_new_benchmark/*.csv (the byte-identical recompute) and writes
PNG + PDF figures to runs/varad_figures/.

  fig1_seed_yield        Unique new in-range yield per method, each fit/sampling seed shown
  fig2_requested_vs_measured   Which energy range you get vs. the range you asked for
  fig3_budget_curves     Unique new in-range structures found vs. number of attempts

Usage (from final_project/):
  python varad_checks/plot_task2.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = Path("runs/varad_new_benchmark")
OUT = Path("runs/varad_figures")

# Fixed method order and names; CVAE variants first, then baselines.
METHODS = ["multibin", "binary", "composition", "uniform", "mutation_low", "mutation_bin"]
LABELS = {"multibin": "Multibin CVAE", "binary": "Binary CVAE", "composition": "Composition-only CVAE",
          "uniform": "Uniform random", "mutation_low": "Mutation (low-energy seeds)",
          "mutation_bin": "Mutation (same requested range)"}
CVAE = {"multibin", "binary", "composition"}
TEACHERS = [("uma", "UMA"), ("mace", "MACE")]
BINS = ["low", "middle", "high"]

# Validated reference palette (light mode)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BLUE_RAMP = ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def rows(name):
    with open(SRC / name) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig1_seed_yield():
    seeds = defaultdict(list)
    for r in rows("seed_metrics.csv"):
        seeds[r["teacher"], r["method"]].append(float(r["macro_composition_bin_inbin_yield"]))
    summary = {(r["teacher"], r["method"]): float(r["mean_novel_inbin_yield"]) for r in rows("summary.csv")}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    x = np.arange(len(METHODS))
    for ax, (t, tname) in zip(axs, TEACHERS):
        for i, m in enumerate(METHODS):
            ys = seeds[t, m]
            assert abs(np.mean(ys) - summary[t, m]) < 1e-12, (t, m)  # bar height = published mean
            color = SERIES[0] if m in CVAE else SERIES[1]
            ax.bar(i, np.mean(ys), width=0.62, color=color, alpha=0.85, edgecolor=SURFACE, linewidth=2)
            ax.scatter([i] * len(ys), ys, s=22, color=INK, zorder=3, edgecolor=SURFACE, linewidth=0.8)
            ax.text(i, max(ys) + 0.015, f"{100 * np.mean(ys):.1f}%", ha="center", va="bottom", fontsize=8, color=INK)
        ax.axhline(summary[t, "uniform"], color=INK2, linestyle=(0, (3, 3)), linewidth=1)
        ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=30, ha="right")
        ax.set_title(f"{tname} energies", loc="left", fontsize=10, color=INK)
        ax.set_ylim(0, 0.7)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("New structures in the requested range\nper attempt")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[0], alpha=0.85),
               plt.Rectangle((0, 0), 1, 1, color=SERIES[1], alpha=0.85),
               plt.Line2D([], [], marker="o", color=INK, linestyle="", markersize=5),
               plt.Line2D([], [], color=INK2, linestyle=(0, (3, 3)))]
    fig.legend(handles, ["CVAE variants", "Baselines", "One seed", "Uniform random mean"],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    save(fig, "fig1_seed_yield")


def fig2_requested_vs_measured(teacher="uma", methods=("multibin", "uniform", "mutation_bin")):
    counts = defaultdict(float)
    totals = defaultdict(float)
    for r in rows("confusion.csv"):
        if r["teacher"] != teacher or r["method"] not in methods:
            continue
        c = float(r["count"])
        counts[r["method"], r["requested_bin"], r["measured_outcome"]] += c
        totals[r["method"], r["requested_bin"]] += c
    fig, axs = plt.subplots(1, len(methods), figsize=(11, 3.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    other_note = []
    for ax, m in zip(axs, methods):
        mat = np.array([[counts[m, q, o] / totals[m, q] for o in BINS] for q in BINS])
        other = 1 - mat.sum(axis=1)  # failed / invalid / unknown-energy attempts
        if other.max() > 1e-9:
            other_note.append(f"{LABELS[m]}: up to {100 * other.max():.1f}% of attempts had no measured range")
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                v = mat[i, j]
                ax.text(j, i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=9,
                        color=SURFACE if v > 0.5 else INK, fontweight="bold" if i == j else "normal")
        hit = np.mean(np.diag(mat))
        ax.set_title(f"{LABELS[m]}\nlands in requested range: {100 * hit:.0f}%", loc="left", fontsize=9.5, color=INK)
        ax.set_xticks(range(3), BINS)
        ax.set_yticks(range(3), BINS)
        ax.set_xlabel("Measured range")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].set_ylabel("Requested range")
    note = "Each row sums to 100% of attempts for that request. All seeds and Li counts pooled. " + \
           f"{dict(TEACHERS)[teacher]} energies."
    if other_note:
        note += " " + "; ".join(other_note) + "."
    fig.text(0.0, -0.04, note, fontsize=8, color=INK2, ha="left")
    fig.tight_layout()
    save(fig, f"fig2_requested_vs_measured_{teacher}")


def fig3_budget_curves():
    # One curve per (method, replicate, Li count, requested bin) cell; average the cells.
    curve = defaultdict(lambda: defaultdict(list))
    for r in rows("budget_curves.csv"):
        key = (r["teacher"], r["method"])
        curve[key][int(r["proposal_attempts"])].append(float(r["distinct_novel_inbin_orbits_seen"]))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (t, tname) in zip(axs, TEACHERS):
        for i, m in enumerate(METHODS):
            pts = curve[t, m]
            xs = np.array(sorted(pts))
            n_cells = {len(pts[k]) for k in xs}
            assert len(n_cells) == 1, (t, m, n_cells)  # every cell has the same attempt budget
            ys = np.array([np.mean(pts[k]) for k in xs])
            ax.plot(xs, ys, color=SERIES[i], linewidth=2, label=LABELS[m])
        ax.set_title(f"{tname} energies", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Attempts (per Li count × requested range × seed)")
        ax.set_xlim(0, xs[-1])
        ax.set_ylim(0, None)
    axs[0].set_ylabel("New structures in the requested range\n(cumulative, mean over cells)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.1))
    save(fig, "fig3_budget_curves")


def _cell_curves(x_col, y_fn, keep=lambda r: True):
    """Mean over (replicate, sampling seed, Li count, requested bin) cells of y at each x."""
    curve = defaultdict(lambda: defaultdict(list))
    for r in rows("budget_curves.csv"):
        if keep(r):
            curve[r["teacher"], r["method"]][int(r[x_col])].append(y_fn(r))
    return curve


def _two_panel_lines(curve, xlabel, ylabel, name, same_x=True):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (t, tname) in zip(axs, TEACHERS):
        for i, m in enumerate(METHODS):
            pts = curve[t, m]
            xs = np.array(sorted(pts))
            if same_x:
                assert len({len(pts[k]) for k in xs}) == 1, (t, m)
            ys = np.array([np.mean(pts[k]) for k in xs])
            ax.plot(xs, ys, color=SERIES[i], linewidth=2, label=LABELS[m])
        ax.set_title(f"{tname} energies", loc="left", fontsize=10, color=INK)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, None)
    axs[0].set_ylabel(ylabel)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.1))
    save(fig, name)


def fig4_best_energy():
    """Best energy found so far on 'low' requests, relative to that Li count's training q20 cutoff."""
    q20 = {}
    for t, _ in TEACHERS:
        schema = json.loads(Path(f"artifacts/overnight_20261107/data/condition_schema_{t}.json").read_text())
        for n, c in schema["compositions"].items():
            q20[t, int(n)] = c["edges_eV_atom"][0]
    curve = _cell_curves("proposal_attempts",
                         lambda r: 1000 * (float(r["best_observed_energy_eV_atom"]) - q20[r["teacher"], int(r["n_Li"])]),
                         keep=lambda r: r["requested_bin"] == "low")
    _two_panel_lines(curve, "Attempts (per Li count × seed, 'low' requests only)",
                     "Best energy so far minus training q20\n(meV/atom, lower is better)", "fig4_best_energy")


def fig5_scoring_calls():
    """Same discoveries as fig3, but against unique structures sent to the energy model."""
    # Repeated proposals add an attempt but not a new scoring call, so a cell can have several
    # rows at the same call count. Keep each cell's latest value per call count, then average
    # over cells, only up to the call count that every cell reached.
    per_cell = defaultdict(dict)
    for r in rows("budget_curves.csv"):
        cell = (r["teacher"], r["method"], r["replicate_id"], r["sampling_seed"], r["n_Li"], r["requested_bin"])
        per_cell[cell][int(r["unique_score_queries_seen"])] = float(r["distinct_novel_inbin_orbits_seen"])
    reach = defaultdict(list)
    for cell, pts in per_cell.items():
        reach[cell[:2]].append(max(pts))
    curve = defaultdict(lambda: defaultdict(list))
    for cell, pts in per_cell.items():
        limit = min(reach[cell[:2]])
        for k, v in pts.items():
            if k <= limit:
                curve[cell[:2]][k].append(v)
    _two_panel_lines(curve, "Unique structures scored by the energy model (per cell)",
                     "New structures in the requested range\n(cumulative, mean over cells)", "fig5_scoring_calls",
                     same_x=False)


if __name__ == "__main__":
    import json
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_seed_yield()
    fig2_requested_vs_measured("uma")
    fig2_requested_vs_measured("mace")
    fig3_budget_curves()
    fig4_best_energy()
    fig5_scoring_calls()
    print("Wrote:", *sorted(p.name for p in OUT.iterdir()), sep="\n  ")
