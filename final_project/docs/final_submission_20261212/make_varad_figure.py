"""Figure for Varad's latent section: validation KL during training, 48-site frozen assessment fits.

Source (committed): reports/conditioning_20261107/spatial_confirmed_diagnostics/fit_history.csv
Scope: 48-site parent, VAL split, three fits (seeds 20261106-08) per model, 4,000 updates, beta warmed to 0.1.
Run from the repository root:  python final_project/docs/final_submission_20261212/make_varad_figure.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "reports/conditioning_20261107/spatial_confirmed_diagnostics/fit_history.csv"
OUT = HERE / "figures" / "kl_curves_n48.pdf"

hist = defaultdict(list)
with open(SRC, newline="") as fh:
    for r in csv.DictReader(fh):
        hist[r["fit"]].append((int(r["optimizer_updates"]), float(r["val_KL"])))

MODELS = [("latent_d4", "Dense CVAE", "#c9822b"),
          ("symmetry_augment", "Dense CVAE + sym. aug.", "#e0b070"),
          ("graph_encoder", "Graph CVAE", "#6c8ebf"),
          ("graph_context", "Graph CVAE + context", "#1f4e9a")]
SEEDS = ("20261106", "20261107", "20261108")

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(4.2, 2.3))
final = {}
for prefix, label, color in MODELS:
    for i, seed in enumerate(SEEDS):
        h = sorted(hist[f"{prefix}_{seed}"])
        if len(h) < 2:
            raise SystemExit(f"missing curve {prefix}_{seed}")
        ax.plot([u for u, _ in h], [k for _, k in h], color=color, lw=1, label=label if i == 0 else None)
        final[(prefix, seed)] = h[-1][1]
ax.set_yscale("log")
ax.set_ylim(1e-3, 3e3)
ax.set_xlabel("Optimizer updates")
ax.set_ylabel("Validation KL (nats)")
ax.legend(frameon=False, fontsize=6.5, loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.4)
fig.tight_layout()
fig.savefig(OUT)
for k, v in sorted(final.items()):
    print(f"{k[0]:18s} {k[1]}  final val KL = {v:.4f}")
print("wrote", OUT)
