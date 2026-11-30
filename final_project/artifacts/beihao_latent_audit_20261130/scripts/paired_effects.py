"""Independent recomputation of paired (arm - AR) balanced novel correct-bin yield.

Reads ONLY per-fit rows (oracle_yield_seed_balanced.csv, intervention == primary),
computes paired differences itself, then cross-checks against the committed
paired_primary_effects.csv. Makes one figure. Writes nothing inside the repo.
"""
import csv, json, math, statistics, sys
from pathlib import Path

ROOT = Path(sys.argv[1])          # artifacts/adaptive_20261112
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
T975_DF4 = 2.7764451051977987     # Student-t 0.975 quantile, 4 dof (5 paired fits)

PHASES = {                         # phase dir -> arms to show (label)
    "latent_diagnostics": [("d1", "CVAE D=1"), ("d2", "CVAE D=2"), ("d4", "CVAE D=4"),
                           ("cyclic_d2", "Cyclic D=2"),
                           ("physical_latent_d2", "Phys. head λ=1 (genuine)"),
                           ("physical_condition_d2", "Phys. head (condition-only)"),
                           ("physical_shuffled_d2", "Phys. head (shuffled)")],
}


def load(phase):
    rows = list(csv.DictReader(open(ROOT / phase / "analysis_oracle/oracle_yield_seed_balanced.csv")))
    d = {}
    for r in rows:
        if r["intervention"] == "primary":
            d[(r["teacher"], r["family"], r["seed"])] = 100 * float(r["conditioned_novel_yield"])
    return d, sorted({r["family"] for r in rows})


def diffs(d, teacher, fam):
    seeds = sorted(s for (t, f, s) in d if t == teacher and f == "ar")
    fseeds = sorted(s for (t, f, s) in d if t == teacher and f == fam)
    assert seeds == fseeds and len(seeds) == 5, (teacher, fam, seeds, fseeds)
    return seeds, [d[(teacher, fam, s)] - d[(teacher, "ar", s)] for s in seeds]


results, mismatches = [], []
for phase, arms in PHASES.items():
    d, fams = load(phase)
    committed = {}
    for r in csv.DictReader(open(ROOT / phase / "analysis_oracle/paired_primary_effects.csv")):
        if r["metric"] == "conditioned_novel_yield" and r["reference"] == "ar":
            committed[(r["teacher"], r["family"])] = r
    for teacher in ("uma", "mace"):
        for fam, label in arms:
            seeds, dv = diffs(d, teacher, fam)
            m, sd = statistics.mean(dv), statistics.stdev(dv)
            half = T975_DF4 * sd / math.sqrt(len(dv))
            c = committed[(teacher, fam)]
            # committed values are fractions (x100 = percentage points)
            cm, csd, chalf = 100 * float(c["mean_difference"]), 100 * float(c["SD_difference"]), 100 * float(c["CI95_halfwidth"])
            ok = max(abs(m - cm), abs(sd - csd), abs(half - chalf)) < 1e-6
            if not ok:
                mismatches.append((teacher, fam, (m, sd, half), (cm, csd, chalf)))
            results.append(dict(phase=phase, teacher=teacher, family=fam, label=label, seeds=seeds,
                                diffs_pp=dv, mean_pp=m, sd_pp=sd, ci95_half_pp=half,
                                matches_committed=ok))

json.dump(results, open(OUT / "paired_effects_recomputed.json", "w"), indent=1)
with open(OUT / "paired_effects_recomputed.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["teacher", "arm", "mean_diff_pp", "sd_pp", "ci95_halfwidth_pp", "interval_contains_0", "matches_committed_csv"])
    for r in results:
        w.writerow([r["teacher"], r["family"], f'{r["mean_pp"]:.3f}', f'{r["sd_pp"]:.3f}',
                    f'{r["ci95_half_pp"]:.3f}', abs(r["mean_pp"]) <= r["ci95_half_pp"], r["matches_committed"]])
print(f"{len(results)} arm/teacher contrasts recomputed; mismatches vs committed CSV: {len(mismatches)}")
for m in mismatches:
    print("MISMATCH", m)
for r in results:
    flag = "contains 0" if abs(r["mean_pp"]) <= r["ci95_half_pp"] else "EXCLUDES 0"
    print(f'{r["teacher"]:4s} {r["family"]:22s} {r["mean_pp"]:+6.2f} ± {r["ci95_half_pp"]:5.2f} (95% t, n=5)  {flag}')

# ---- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
arms = PHASES["latent_diagnostics"]
for ax, teacher in zip(axes, ("uma", "mace")):
    for i, (fam, label) in enumerate(arms):
        r = next(x for x in results if x["teacher"] == teacher and x["family"] == fam)
        y = len(arms) - 1 - i
        ax.scatter(r["diffs_pp"], [y] * 5, s=28, alpha=.55, color="#7a8aa0", zorder=3, label="individual paired fit" if i == 0 else None)
        ax.errorbar(r["mean_pp"], y, xerr=r["ci95_half_pp"], fmt="D", color="#c0392b", capsize=4, zorder=4,
                    label="mean ± 95% t-interval" if i == 0 else None)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([l for _, l in reversed(arms)])
    ax.set_title({"uma": "UMA (training teacher)", "mace": "MACE (independent audit)"}[teacher])
    ax.set_xlabel("arm − AR, balanced novel correct-bin yield (percentage points)")
    ax.grid(axis="x", alpha=.25)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, frameon=False)
fig.suptitle("No arm separates from the no-latent AR (5 paired fits; same seed = same pairing)", fontsize=11)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "paired_effect_vs_AR.png", dpi=200)
fig.savefig(OUT / "paired_effect_vs_AR.pdf")
print("figure written")
