"""Part B: independent audit of the adaptive-label iteration study (Varad).

Does not import cathode_cvae. Recomputes, from per-seed or per-composition rows
in the compact packet, and compares with the packet's own summaries:

  1. Causal control (relabel H0 vs add rows): see part_a_recompute.py.
  2. Round-2 range drop split into novelty and conditional bin accuracy
     (per cell: Y = novelty * accuracy; dY = dN*mean(A) + dA*mean(N)).
  3. Fixed-H0 yield versus observed endpoint growth beyond the H0 TRAIN range.
  4. Rebinning changes class-balanced loss weights, not only labels
     (multiplier N/(K*count); loss-weight ESS = (sum w)^2 / sum w^2).
  5. UMA condition edges never classify MACE energies in reported metrics.

Writes varad_checks/figures/fig6_part_b_iteration_audit.{pdf,png}.

Usage (from final_project/):
  python varad_checks/part_b_audit.py
"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IT = Path("artifacts/adaptive_20261112/iteration")
SV = IT / "study_v2"
FIG = Path("varad_checks/figures")
failures = []


def rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, tol, what):
    if abs(a - b) > tol:
        failures.append(f"{what}: recomputed {a:.6g}, packet {b:.6g}")


# 2. Round-2 decomposition. The per-cell file holds seed means, so the bilinear
# split is reproduced to within the seed-averaging error; the yield change is linear.
cells = defaultdict(list)
for r in rows(SV / "interpretation_diagnostics/range_R2_per_cell_summary.csv"):
    cells[(r["teacher"], r["family"])].append(r)
summary = {(r["teacher"], r["family"], r["metric"]): float(r["mean"])
           for r in rows(SV / "interpretation_diagnostics/range_R2_decomposition_summary.csv")}
decomposition = {}
for key, cell_rows in cells.items():
    dy, nov, acc = [], [], []
    for r in cell_rows:
        npol, nref = float(r["mean_policy_novelty"]), float(r["mean_reference_novelty"])
        apol, aref = float(r["mean_policy_accuracy"]), float(r["mean_reference_accuracy"])
        dy.append(float(r["mean_yield_change_pp"]))
        nov.append(100 * (npol - nref) * (apol + aref) / 2)
        acc.append(100 * (apol - aref) * (npol + nref) / 2)
    decomposition[key] = (np.mean(dy), np.mean(nov), np.mean(acc))
    close(np.mean(dy), summary[key + ("yield_change_pp",)], 1e-9, f"R2 dY {key}")
    close(np.mean(nov), summary[key + ("novelty_contribution_pp",)], 0.05, f"R2 novelty part {key}")
    close(np.mean(acc), summary[key + ("accuracy_contribution_pp",)], 0.05, f"R2 accuracy part {key}")
print("2. round-2 range drop (pp):  total = novelty + accuracy")
for (t, f), (dy, nov, acc) in sorted(decomposition.items()):
    print(f"   {t.upper():4} {f:2}  {dy:6.2f} = {nov:5.2f} + {acc:5.2f}   ({100 * acc / dy:.0f}% accuracy)")

# 3. Endpoint growth beyond the H0 TRAIN range (UMA only: the only frozen extrema reference).
growth = defaultdict(lambda: defaultdict(list))
for r in rows(SV / "acquisition_coverage/by_fit_count.csv"):
    v = {k: float(r[k]) for k in ("H0_TRAIN_minimum_eV_atom", "H0_TRAIN_maximum_eV_atom",
                                  "new_minimum_eV_atom", "new_maximum_eV_atom")}
    lower = max(0.0, 1000 * (v["H0_TRAIN_minimum_eV_atom"] - v["new_minimum_eV_atom"]))
    upper = max(0.0, 1000 * (v["new_maximum_eV_atom"] - v["H0_TRAIN_maximum_eV_atom"]))
    close(lower, float(r["lower_endpoint_gain_meV_atom"]), 1e-9, f"lower gain {r['policy']} {r['seed']}")
    close(upper, float(r["upper_endpoint_gain_meV_atom"]), 1e-9, f"upper gain {r['policy']} {r['seed']}")
    if int(r["selected_unique_physical_queries"]) > int(r["declared_querycap"]):
        failures.append(f"query cap exceeded {r['policy']} {r['seed']}")
    g = growth[(int(r["round"]), r["policy"])]
    g["upper"].append(upper)
    g["lower"].append(lower)
    g["above"].append(int(r["above_H0_maximum"]))
fixed_gain = {(int(r["round"]), r["family"], r["mode"]): float(r["paired_gain_pp"])
              for r in rows(SV / "analysis/paired_fit_summary.csv")
              if r["teacher"] == "uma" and r["metric"] == "balanced_fixed_yield"}
print("3. UMA: fixed-H0 yield change vs no-new control, and upper endpoint growth")
for rnd in (1, 2):
    for fam in ("ar", "d2"):
        for mode in ("fixed", "adaptive", "range"):
            policy = f"{fam}_{mode}" if rnd == 2 else f"{fam}_anchor"
            g = growth[(rnd, policy)]
            print(f"   r{rnd} {fam:2} {mode:8} fixed-yield gain {fixed_gain[(rnd, fam, mode)]:+6.2f} pp | "
                  f"upper growth {np.mean(g['upper']):5.2f} meV/atom, {np.mean(g['above']):5.1f} above H0 max"
                  + ("   (round-1 pools are shared by all rules)" if rnd == 1 and mode == "fixed" else ""))
lowest = max(np.mean(g["lower"]) for g in growth.values())
print(f"   largest mean lower-endpoint growth over all policies: {lowest:.3f} meV/atom")

# 4. Class-balanced loss weights rebuilt from per-composition class counts.
weights = defaultdict(list)
for r in rows(SV / "analysis/training_bin_support.csv"):
    counts = [int(r[c]) for c in ("low_count", "middle_count", "high_count") if int(r[c]) > 0]
    n, k = int(r["train_rows"]), len(counts)
    if sum(counts) != n:
        failures.append(f"class counts do not sum to train rows: {r['fit_id']}")
    mult = [n / (k * c) for c in counts]
    s1 = sum(c * m for c, m in zip(counts, mult))
    s2 = sum(c * m * m for c, m in zip(counts, mult))
    close(s1 * s1 / s2, float(r["loss_weight_ESS"]), 1e-6 * n, f"ESS {r['fit_id']} n={r['n_target']}")
    close(max(mult), float(r["maximum_class_loss_multiplier"]), 1e-9 * max(mult), f"max mult {r['fit_id']}")
    mode = r["fit_id"].split("_")[2]
    weights[(int(r["round"]), mode)].append((s1 * s1 / s2 / n, max(mult), min(counts), int(r["high_count"]) / n))
print("4. class-balanced loss weights (all fits x compositions)")
for key in sorted(weights):
    a = np.array(weights[key])
    print(f"   r{key[0]} {key[1]:8} ESS fraction {a[:, 0].mean():.3f}  max multiplier {a[:, 1].max():7.1f}"
          f"  smallest class {int(a[:, 2].min()):5d} rows  HIGH share {a[:, 3].mean():.4f}")

# 5. Teacher separation of condition edges.
corrected = rows(SV / "analysis/corrected_aggregate_metrics.csv")
mace = [r for r in corrected if r["teacher"] == "mace"]
if not mace or any(r["balanced_moving_yield"] != "" for r in mace):
    failures.append("MACE moving-bin values are not all blank")
if any(r["balanced_fixed_yield"] == "" for r in mace):
    failures.append("MACE fixed-bin value missing")
repair = json.loads((SV / "analysis/metric_semantics_repair.json").read_text())
plan = json.loads((IT / "causal_range/plan.json").read_text())["fixed_teacher_schemas"]
edges = {}
for teacher in ("uma", "mace"):
    path = Path(f"artifacts/overnight_20261107/data/condition_schema_{teacher}.json")
    if not path.exists():
        failures.append(f"missing local schema {path} (shipped with the Nov 7 packet)")
        continue
    if sha(path) != plan[teacher]["sha256"]:
        failures.append(f"{teacher} schema hash differs from causal plan")
    edges[teacher] = json.loads(path.read_text())["compositions"]
for n in ("12", "24", "36"):
    if n in edges.get("uma", {}) and edges["uma"][n]["edges_eV_atom"] == edges["mace"][n]["edges_eV_atom"]:
        failures.append(f"UMA and MACE edges identical at n={n}")
reported = [p.name for p in Path("reports/adaptive_20261112").glob("table_*.tex") if "moving" in p.read_text().lower()]
if reported:
    failures.append(f"moving metric appears in report tables {reported}")
print(f"5. MACE moving-bin values blanked: {len(mace)}/{len(mace)}; repair status {repair['status']}")
print("   fixed schemas: separate files, hashes match causal plan; edges at n=12 "
      f"UMA {edges['uma']['12']['edges_eV_atom'][0]:.4f} vs MACE {edges['mace']['12']['edges_eV_atom'][0]:.4f} eV/atom; "
      "no report table uses the moving metric")

# Figure: the three audited distinctions side by side.
FIG.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
ax = axes[0]
labels, nov, acc = [], [], []
for t in ("uma", "mace"):
    for f in ("ar", "d2"):
        labels.append(f"{t.upper()}\n{'AR' if f == 'ar' else 'CVAE D=2'}")
        nov.append(decomposition[(t, f)][1])
        acc.append(decomposition[(t, f)][2])
x = np.arange(len(labels))
ax.bar(x, acc, color="#4c72b0", label="bin accuracy")
ax.bar(x, nov, bottom=acc, color="#dd8452", label="novelty")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x, labels, fontsize=8)
ax.set_ylabel("round-2 yield change vs control (pp)")
ax.set_title("a. Range round-2 drop is mostly accuracy", fontsize=10)
ax.set_ylim(-8, 0.5)
ax.legend(fontsize=8, loc="lower center", ncol=2)
ax = axes[1]
for fam, marker in (("ar", "o"), ("d2", "s")):
    for mode, color in (("fixed", "#55a868"), ("adaptive", "#8172b2"), ("range", "#c44e52")):
        g = growth[(2, f"{fam}_{mode}")]
        ax.scatter(np.mean(g["upper"]), fixed_gain[(2, fam, mode)], s=60, marker=marker, color=color,
                   label=f"{'AR' if fam == 'ar' else 'D=2'} {mode}")
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("UMA upper-endpoint growth beyond H0 (meV/atom)")
ax.set_ylabel("round-2 fixed-H0 yield change (pp)")
ax.set_title("b. Range explores upward, loses fixed yield", fontsize=10)
ax.legend(fontsize=7, ncol=2)
ax = axes[2]
modes = ("fixed", "adaptive", "range")
for i, rnd in enumerate((1, 2)):
    values = [np.array(weights[(rnd, m)])[:, 1].max() for m in modes]
    ax.bar(np.arange(3) + 0.38 * i, values, width=0.38, label=f"round {rnd}", color=("#64b5cd", "#4c72b0")[i])
ax.set_yscale("log")
ax.set_ylim(1, 5000)
ax.axhline(1, color="black", lw=0.8)
ax.set_xticks(np.arange(3) + 0.19, modes)
ax.set_ylabel("largest class loss multiplier (log)")
ax.set_title("c. Range rebinning reweights the loss", fontsize=10)
ax.legend(fontsize=8)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"fig6_part_b_iteration_audit.{ext}", dpi=200)
print(f"figure: {FIG}/fig6_part_b_iteration_audit.(pdf|png)")

print("inputs:")
for p in (SV / "interpretation_diagnostics/range_R2_per_cell_summary.csv",
          SV / "interpretation_diagnostics/range_R2_decomposition_summary.csv",
          SV / "acquisition_coverage/by_fit_count.csv", SV / "analysis/paired_fit_summary.csv",
          SV / "analysis/training_bin_support.csv", SV / "analysis/corrected_aggregate_metrics.csv"):
    print(f"   {sha(p)[:16]}  {p}")
if failures:
    print(f"\nFAILURES ({len(failures)}):\n" + "\n".join(failures))
    sys.exit(1)
print("\nALL PART B CHECKS PASS")
