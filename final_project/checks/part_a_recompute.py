"""Part A: independent recompute of the adaptive_20261112 report tables (Varad).

Does not import cathode_cvae or reuse build_tables.py. Where the compact packet
has per-seed rows, gains are rebuilt from the raw yields of both arms
(100 * (policy - reference)), then averaged with a sample SD (ddof=1), and the
result is compared with the numbers printed in the committed .tex tables.

Tables built only from aggregates (sampling baselines, entropy) cannot be
recomputed from a lower level with this packet; they are checked by the
byte-identical rebuild plus SHA-256 instead (see PART_A_RECEIPT.md).

Usage (from final_project/):
  python varad_checks/part_a_recompute.py
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PACKET = Path("artifacts/adaptive_20261112")
REPORT = Path("reports/adaptive_20261112")
TOL = 0.005  # tables print 2 decimals; allow rounding only


def rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def tex_rows(name):
    """Map row label -> list of (mean, sd) pairs printed in a LaTeX table."""
    out = {}
    for line in (REPORT / name).read_text().splitlines():
        if "\\pm" not in line or "&" not in line:
            continue
        label = line.split("&")[0].strip()
        pairs = re.findall(r"\$([+-]?[\d.]+)\\pm([\d.]+)\$", line)
        out[label] = [(float(m), float(s)) for m, s in pairs]
    return out


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return values.mean(), values.std(ddof=1)


failures = []


def compare(table, label, column, got, printed):
    for what, a, b in (("mean", got[0], printed[0]), ("sd", got[1], printed[1])):
        if abs(a - b) > TOL:
            failures.append(f"{table} | {label} | {column} {what}: recomputed {a:.4f}, printed {b:.2f}")


# 1. Iteration gains: per-seed paired rows -> table_iteration_gains.tex
# Each adaptive/range seed has two paired controls: the equal-update
# no-new-data continuation (control_id "*no_new*", the table's contrast) and
# the same round under fixed labels (control_id "*_fixed_*", the
# range-minus-fixed contrast quoted in the report text).
data = rows(PACKET / "iteration/study_v2/analysis/paired_fit_results.csv")
groups = defaultdict(list)
versus_fixed = defaultdict(list)
for r in data:
    if r["metric"] != "balanced_fixed_yield":
        continue
    gain = 100 * (float(r["yield_fraction"]) - float(r["control_yield_fraction"]))
    if abs(gain - float(r["paired_gain_pp"])) > 1e-9:
        failures.append(f"iteration row gain column disagrees: {r}")
    key = (r["family"], r["mode"], r["teacher"], int(r["round"]))
    if "no_new" in r["control_id"]:
        groups[key].append(gain)
    elif "_fixed_" in r["control_id"]:
        versus_fixed[key].append(gain)
    else:
        failures.append(f"unknown control type: {r['control_id']}")
printed = tex_rows("table_iteration_gains.tex")
checked = 0
for family, flabel in (("ar", "AR"), ("d2", r"CVAE $D=2$")):
    for mode in ("fixed", "adaptive", "range"):
        label = f"{flabel} / {mode}"
        columns = [("uma", 1), ("uma", 2), ("mace", 1), ("mace", 2)]
        for (teacher, rnd), pair in zip(columns, printed[label]):
            gains = groups[(family, mode, teacher, rnd)]
            if len(gains) != 3:
                failures.append(f"iteration {label} {teacher} r{rnd}: {len(gains)} seeds, expected 3")
            compare("iteration", label, f"{teacher} r{rnd}", mean_sd(gains), pair)
            checked += 1
print(f"table_iteration_gains: {checked} cells recomputed from per-seed yields")
# Text claim (short_results_iteration.tex): first-round UMA range-minus-fixed
# is +7.90 +/- 0.83 (AR) and +6.97 +/- 2.74 (D=2).
for family, claim in (("ar", (7.90, 0.83)), ("d2", (6.97, 2.74))):
    compare("iteration text", f"{family} range-minus-fixed", "uma r1",
            mean_sd(versus_fixed[(family, "range", "uma", 1)]), claim)
print("short_results_iteration text: range-minus-fixed claims (AR, D=2) recomputed")

# 2. Causal controls: per-seed paired rows -> table_causal_controls.tex
data = rows(PACKET / "iteration/causal_range/paired_results.csv")
groups = defaultdict(list)
for r in data:
    if r["metric"] != "balanced_fixed_yield":
        continue
    gain = 100 * (float(r["policy_yield"]) - float(r["reference_yield"]))
    if abs(gain - float(r["gain_pp"])) > 1e-9:
        failures.append(f"causal row gain column disagrees: {r}")
    groups[(r["family"], r["contrast"], r["teacher"])].append(gain)
printed = tex_rows("table_causal_controls.tex")
checked = 0
contrasts = (("H0_relabeling", "H0 range versus fixed"),
             ("added_rows_fixed", "New rows / fixed edges"),
             ("added_rows_identical_range_edges", "New rows / matched range edges"))
for family, flabel in (("ar", "AR"), ("d2", r"CVAE $D=2$")):
    for contrast, clabel in contrasts:
        label = f"{flabel} / {clabel}"
        for teacher, pair in zip(("uma", "mace"), printed[label]):
            gains = groups[(family, contrast, teacher)]
            if len(gains) != 3:
                failures.append(f"causal {label} {teacher}: {len(gains)} seeds, expected 3")
            compare("causal", label, teacher, mean_sd(gains), pair)
            checked += 1
print(f"table_causal_controls: {checked} cells recomputed from per-seed yields")

# 3. Latent tables: per-seed yields -> three latent tables
latent = (("latent_diagnostics", "table_latent_short.tex"),
          ("latent_diagnostics", "table_latent_primary.tex"),
          ("latent_phase2", "table_latent_strength.tex"))
labels = {"AR": "ar", r"CVAE $D=1$": "d1", r"CVAE $D=2$": "d2", r"CVAE $D=4$": "d4",
          r"Cyclic $D=2$": "cyclic_d2", r"Genuine physical head, $\lambda=1$": "physical_latent_d2",
          "Condition-only head": "physical_condition_d2", "Shuffled physical target": "physical_shuffled_d2",
          r"CVAE $D=2$ / condition controls": "d2",
          r"Genuine head, $\lambda=10$": "lambda10_latent_d2", r"Shuffled target, $\lambda=10$": "lambda10_shuffled_d2",
          r"Genuine head, $\lambda=100$": "lambda100_latent_d2", r"Shuffled target, $\lambda=100$": "lambda100_shuffled_d2"}
for phase, table in latent:
    data = rows(PACKET / phase / "analysis_oracle/oracle_yield_seed_balanced.csv")
    checked = 0
    for label, pairs in tex_rows(table).items():
        family = labels[label]
        for teacher, pair in zip(("uma", "mace"), pairs):
            fits = [100 * float(r["conditioned_novel_yield"]) for r in data
                    if r["family"] == family and r["teacher"] == teacher and r["intervention"] == "primary"]
            if len(fits) != 5 or len({r["seed"] for r in data if r["family"] == family
                                       and r["teacher"] == teacher and r["intervention"] == "primary"}) != 5:
                failures.append(f"{table} {label} {teacher}: expected five distinct seeds")
            compare(table, label, teacher, mean_sd(fits), pair)
            checked += 1
    print(f"{table.removesuffix('.tex')}: {checked} cells recomputed from per-seed yields")

print("aggregate-only (rebuild + SHA check): table_sampling_baselines, table_entropy_temperature")
if failures:
    print(f"\nFAILURES ({len(failures)}):")
    print("\n".join(failures))
    sys.exit(1)
print("\nALL RECOMPUTED CELLS MATCH THE PRINTED TABLES")
