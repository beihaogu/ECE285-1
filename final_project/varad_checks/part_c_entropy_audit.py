"""Part C (local items): audit of the 12-site (N12) entropy results (Varad).

Does not import cathode_cvae. Uses the compact packet plus Varad's independent
Nov 7 orbit enumeration (runs/varad_hu_support/finite_support.json, spglib).
The 87 orbit energies are not in the compact packet, so the full energy sum
(item 1) is not recomputed here.

  2. High/low-temperature limits of the exact entropy, from multiplicities only:
     S(T) increases with T, stays below ln C(12,n) = ln(sum of multiplicities),
     and approaches ln(ground-orbit multiplicity) at low T. At high T,
     ln C - S ~ var(E) / (2 (kB T)^2), so the deficit should scale as 1/T^2.
  3. Three separate error sources:
     a. Wang-Landau: total = binning bias (binned exact - exact)
                           + DOS estimation (WL - binned exact).
     b. Importance sampling: weight ESS versus entropy error, and the
        error-versus-draws slope (about -1/2 when random error dominates,
        about -1 when a finite-budget bias dominates).
     c. Naive (unweighted) frequencies estimate the proposal, not Boltzmann.
  4. 1000 K positive and 5000 K negative results, per composition and teacher.

Writes varad_checks/figures/fig7_part_c_entropy_audit.{pdf,png}.

Usage (from final_project/):
  python varad_checks/part_c_entropy_audit.py
"""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P = Path("artifacts/adaptive_20261112")
WL = P / "entropy_independent_audit/exact_binned_WL_comparison.csv"
CMP = P / "entropy_boltzmann_1000K/summary/matched_budget_comparison.csv"
SUPPORT = Path("runs/varad_hu_support/finite_support.json")
FIG = Path("varad_checks/figures")
failures, notes = [], []


def rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


# Independent multiplicities per composition (Varad, Nov 7, spglib enumeration).
support = json.loads(SUPPORT.read_text())
mult, start = {}, 0
for count in support["counts"]:
    k = count["representatives"]
    mult[count["n_target"]] = support["multiplicities"][start:start + k]
    start += k
for n in (3, 6, 9):
    if sum(mult[n]) != math.comb(12, n):
        failures.append(f"multiplicities at n={n} sum to {sum(mult[n])}, not C(12,{n})")

# 2. Limits of the exact entropy curve.
wl = rows(WL)
exact = defaultdict(dict)
for r in wl:
    exact[(r["teacher"], int(r["n_target"]))][float(r["temperature_K"])] = float(r["exact_discrete_orbit_multiplicity_sum_S_kB"])
print("2. exact entropy limits (kB per cell)")
print("   teacher n  S(100K)  ln g_ground?        S(10000K)  ln C(12,n)  deficit ratio 5000/10000 K (1/T^2 -> 4)")
for (teacher, n), curve in sorted(exact.items()):
    temps = sorted(curve)
    s = [curve[t] for t in temps]
    upper = math.log(math.comb(12, n))
    if any(b < a - 1e-12 for a, b in zip(s, s[1:])):
        failures.append(f"S(T) not increasing for {teacher} n={n}")
    if max(s) > upper + 1e-9 or min(s) < -1e-12:
        failures.append(f"S(T) outside [0, ln C] for {teacher} n={n}")
    candidates = sorted(set(mult[n]))
    nearest = min(candidates, key=lambda g: abs(math.log(g) - s[0]))
    ratio = (upper - curve[5000.0]) / (upper - curve[10000.0])
    if not 3.0 < ratio < 4.5:
        failures.append(f"high-T deficit does not scale like 1/T^2 for {teacher} n={n}: ratio {ratio:.2f}")
    print(f"   {teacher:4} {n:2}  {s[0]:7.4f}  ln {nearest:3d} = {math.log(nearest):6.4f}   {s[-1]:9.4f}  {upper:10.4f}  {ratio:6.2f}")

# 3a. Wang-Landau error split.
print("3a. Wang-Landau error = binning bias + DOS estimation (kB per cell)")
split = defaultdict(list)
for r in wl:
    e = float(r["exact_discrete_orbit_multiplicity_sum_S_kB"])
    b = float(r["binned_exact_counts_midpoint_S_kB"])
    w = float(r["WL_estimated_counts_midpoint_mean_S_kB"])
    if abs((b - e) - float(r["bin_midpoint_bias_kB"])) > 1e-9:
        failures.append(f"binning bias column disagrees: {r['teacher']} n={r['n_target']} {r['n_bins']} bins {r['temperature_K']} K")
    split[(r["teacher"], int(r["n_target"]), int(r["n_bins"]))].append((float(r["temperature_K"]), w - e, b - e, w - b))
for key in sorted(split):
    a = np.array(split[key])
    i = int(np.argmax(np.abs(a[:, 1])))
    print(f"   {key[0]:4} n={key[1]} {key[2]:2} bins: largest |total| {a[i, 1]:+.4f} at {a[i, 0]:.0f} K "
          f"= binning {a[i, 2]:+.4f} + DOS {a[i, 3]:+.4f};  max |binning| {np.abs(a[:, 2]).max():.4f}, max |DOS| {np.abs(a[:, 3]).max():.4f}")
uma300 = {nb: [x for x in split[("uma", 6, nb)] if x[0] == 300.0][0] for nb in (16, 32)}
print(f"   UMA Li6/12, 300 K: exact {exact[('uma', 6)][300.0]:.5f}; binned exact 16 bins "
      f"{exact[('uma', 6)][300.0] + uma300[16][2]:.5f}, 32 bins {exact[('uma', 6)][300.0] + uma300[32][2]:.5f}")

# 3b/3c. Importance sampling: ESS, error-versus-draws slope, naive error.
cmp_rows = rows(CMP)
by = defaultdict(dict)
for r in cmp_rows:
    key = (r["method"], r["evaluation_teacher"], int(r["n_target"]), float(r["temperature_K"]))
    by[key][int(r["draws"])] = (float(r["mean_absolute_entropy_error_kB"]), float(r["mean_weight_ESS_fraction"]),
                                float(r["mean_absolute_naive_error_kB"]))
own = lambda m, t: m in ("composition_diversity_AR", "uniform_microstate") or m.endswith(t)
print("3b. importance sampling, own-teacher proposals, 8192 draws (descriptive averages over n=3,6,9)")
print("   method                       T(K)   ESS/M   IS MAE   slope of log MAE vs log draws   naive MAE")
slopes_all, ess_err = [], []
for method in ("uniform_microstate", "composition_diversity_AR", "Boltzmann_T1000_train"):
    for temp in (300.0, 1000.0, 5000.0):
        ess, mae, naive, slopes = [], [], [], []
        for teacher in ("uma", "mace"):
            m = method if method != "Boltzmann_T1000_train" else f"{method}_{teacher}"
            for n in (3, 6, 9):
                curve = by[(m, teacher, n, temp)]
                draws = sorted(curve)
                slope = np.polyfit(np.log(draws), np.log([curve[d][0] for d in draws]), 1)[0]
                slopes.append(slope)
                e, s, nv = curve[8192][1], curve[8192][0], curve[8192][2]
                ess.append(e); mae.append(s); naive.append(nv)
                ess_err.append((e, s, method, temp))
        slopes_all += slopes
        print(f"   {method:28} {temp:5.0f}  {np.mean(ess):6.3f}  {np.mean(mae):7.5f}  "
              f"{np.mean(slopes):+.2f} (range {min(slopes):+.2f} to {max(slopes):+.2f})          {np.mean(naive):6.3f}")
e = np.array([x[0] for x in ess_err]); s = np.array([x[1] for x in ess_err])
rho = np.corrcoef(np.argsort(np.argsort(e)), np.argsort(np.argsort(s)))[0, 1]
print(f"   rank correlation of ESS/M with IS error over these {len(e)} cells: {rho:+.2f} "
      "(higher ESS usually means lower error, but not always: the weighted AR has ESS 0.64 at 5000 K "
      "and 0.47 at 300 K, yet a larger error at 5000 K)")
naive_min = min(v[8192][2] for v in by.values() if 8192 in v)
is_max = max(v[8192][0] for v in by.values() if 8192 in v)
print(f"3c. smallest naive error {naive_min:.3f} kB vs largest importance-sampling error {is_max:.4f} kB at 8192 draws")

# 4. 1000 K positive, 5000 K negative, per teacher and composition.
print("4. Boltzmann-1000K proposal versus uniform, 8192 draws, own teacher (IS MAE, kB)")
outcome = defaultdict(list)
for teacher in ("uma", "mace"):
    for temp in (300.0, 1000.0, 5000.0):
        for n in (3, 6, 9):
            weighted = by[(f"Boltzmann_T1000_train_{teacher}", teacher, n, temp)][8192][0]
            uniform = by[("uniform_microstate", teacher, n, temp)][8192][0]
            original = by[("composition_diversity_AR", teacher, n, temp)][8192][0]
            outcome[temp].append((weighted < uniform, weighted < original))
            print(f"   {teacher:4} {temp:5.0f} K n={n}: weighted {weighted:.5f}  uniform {uniform:.5f}  original AR {original:.5f}"
                  f"  -> {'better' if weighted < uniform else 'WORSE'} than uniform")
for temp in (300.0, 1000.0, 5000.0):
    better = sum(a for a, _ in outcome[temp])
    print(f"   {temp:.0f} K: weighted beats uniform in {better}/6 teacher-composition cells")
if sum(a for a, _ in outcome[1000.0]) != 6 or sum(a for a, _ in outcome[5000.0]) != 0:
    notes.append("1000 K / 5000 K pattern is not uniform across all cells; see table above")

# Figure.
FIG.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
ax = axes[0]
for (teacher, n), curve in sorted(exact.items()):
    temps = sorted(curve)
    upper = math.log(math.comb(12, n))
    ax.plot(temps, [curve[t] / upper for t in temps], marker="o", ms=3,
            ls="-" if teacher == "uma" else "--", label=f"{teacher.upper()} n={n}")
ax.axhline(1, color="black", lw=0.8)
ax.set_xscale("log")
ax.set_xlabel("temperature (K)")
ax.set_ylabel("exact S / ln C(12,n)")
ax.set_title("a. Exact entropy approaches ln C(12,n)", fontsize=10)
ax.legend(fontsize=7, ncol=2)
ax = axes[1]
for nb, color in ((16, "#dd8452"), (32, "#4c72b0")):
    a = np.array(sorted(split[("uma", 6, nb)]))
    ax.plot(a[:, 0], a[:, 2], color=color, marker="o", ms=3, label=f"{nb} bins: binning bias")
    ax.plot(a[:, 0], a[:, 3], color=color, ls=":", marker="x", ms=4, label=f"{nb} bins: DOS estimation")
ax.axhline(0, color="black", lw=0.8)
ax.set_xscale("log")
ax.set_xlabel("temperature (K)")
ax.set_ylabel("entropy error (kB per cell)")
ax.set_title("b. UMA Li6/12 Wang-Landau error split", fontsize=10)
ax.legend(fontsize=7)
ax = axes[2]
labels = {"uniform_microstate": "uniform", "composition_diversity_AR": "original AR", "Boltzmann_T1000_train": "1000 K-weighted AR"}
x = np.arange(3)
for i, method in enumerate(labels):
    values = []
    for temp in (300.0, 1000.0, 5000.0):
        vals = [by[((method if method != "Boltzmann_T1000_train" else f"{method}_{t}"), t, n, temp)][8192][0]
                for t in ("uma", "mace") for n in (3, 6, 9)]
        values.append(np.mean(vals))
    ax.bar(x + 0.27 * (i - 1), values, width=0.27, label=labels[method])
ax.set_xticks(x, ["300 K", "1000 K", "5000 K"])
ax.set_ylabel("importance-sampling MAE (kB per cell)")
ax.set_title("c. Weighted AR wins at 1000 K, loses at 5000 K", fontsize=10)
ax.legend(fontsize=7)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"fig7_part_c_entropy_audit.{ext}", dpi=200)
print(f"figure: {FIG}/fig7_part_c_entropy_audit.(pdf|png)")

print("inputs:")
for p in (WL, CMP, SUPPORT):
    print(f"   {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}  {p}")
for note in notes:
    print("NOTE:", note)
if failures:
    print(f"\nFAILURES ({len(failures)}):\n" + "\n".join(failures))
    sys.exit(1)
print("\nALL PART C LOCAL CHECKS PASS")
