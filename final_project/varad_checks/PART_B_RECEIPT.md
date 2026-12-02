# Part B receipt: adaptive-label iteration audit (Varad, Dec 1, 2026)

Task (docs/COLLABORATOR_TASKS.md, "Varad: audit denominator, iteration, and
entropy statistics"): reproduce the causal control's paired gains; separate
novelty from condition fidelity in the second-round drop; contrast fixed-reference
yield with observed endpoint growth; check that rebinning changes loss weights as
well as labels; check that moving UMA condition edges never classify MACE energy.

Setup: branch `varad/midterm-checks`, compact packet `artifacts/adaptive_20261112`
(94/94 files verified in Part A), Python 3.12.16. Script:
`python varad_checks/part_b_audit.py` (does not import cathode_cvae). Figure:
`varad_checks/figures/fig6_part_b_iteration_audit.{pdf,png}`. No training, MLIP,
DFT or job submission.

## 1. Causal control

Recomputed in Part A from per-seed yields (`part_a_recompute.py`): all 12 cells of
`table_causal_controls` match. Relabeling H0 alone: AR +6.48 ± 1.01 (UMA),
+6.11 ± 0.98 (MACE). Adding the acquired rows at identical range edges: AR
−1.36 ± 0.39 (UMA), −2.05 ± 0.84 (MACE). Most of the first-round gain does not
need new structures.

## 2. Round-2 range drop: novelty versus condition fidelity

Per cell, yield = novelty × conditional bin accuracy, so
ΔY = ΔN·mean(A) + ΔA·mean(N). Recomputed from the per-cell file (seed means);
the total matches exactly and the split matches the packet to within 0.01 pp.

| Teacher / model | Total (pp) | Novelty | Accuracy | Accuracy share |
|---|---:|---:|---:|---:|
| UMA AR | −5.41 | −1.05 | −4.36 | 81% |
| UMA CVAE D=2 | −6.28 | −1.97 | −4.30 | 69% |
| MACE AR | −6.31 | −1.05 | −5.25 | 83% |
| MACE CVAE D=2 | −6.22 | −1.98 | −4.24 | 68% |

Condition fidelity is the main term; novelty is a real but smaller part, larger
for the CVAE. Cellwise (UMA AR), the loss is in LOW and MIDDLE requests at 12 and
24 Li (−7 to −11 pp); HIGH requests stay near 100% accuracy. This is an
algebraic split, not a causal explanation.

## 3. Fixed-reference yield versus observed endpoint growth (UMA only)

Recomputed from 108 per-seed rows of `acquisition_coverage/by_fit_count.csv`
(all match; no query cap exceeded).

| Round 2 policy | Fixed-H0 yield vs no-new control | Upper-endpoint growth | Samples above H0 max (per count) |
|---|---:|---:|---:|
| AR fixed / adaptive | +1.39 / +0.61 pp | 0.00 meV/atom | 0 |
| AR range | −5.41 pp | 4.72 meV/atom | 21.6 |
| D=2 fixed / adaptive | −0.17 / +0.43 pp | 0.00 meV/atom | 0 |
| D=2 range | −6.28 pp | 5.37 meV/atom | 19.3 |

Range is the only rule that extends the observed upper energy endpoint, and it
is the only one that loses fixed-bin yield. The two outcomes measure different
things and neither substitutes for the other. No policy, baselines included,
meaningfully extends the lower endpoint (largest mean 0.075 meV/atom). Only UMA
has a frozen H0 extrema reference; there is no MACE endpoint check in this packet.

## 4. Rebinning changes loss weights, not only labels

Class-balanced weights rebuilt from per-composition class counts (multiplier
N/(K·count)); loss-weight ESS and largest multiplier match all 108 rows of
`training_bin_support.csv`.

| Round / rule | Loss-weight ESS fraction | Largest class multiplier | Smallest class (rows) | HIGH share of TRAIN |
|---|---:|---:|---:|---:|
| 1 fixed / adaptive | 0.78 / 0.77 | 1.7 | ≈2,800 | 0.20 |
| 1 range | 0.011 | 1,561 | 3 | 0.0013 |
| 2 fixed / adaptive | 0.79 / 0.77 | 1.7 | ≈3,000 | 0.20 |
| 2 range | 0.012 | 1,006 | 5 | 0.0014 |

Range edges leave the HIGH class with about 0.1% of TRAIN rows (as few as three
structures in one composition); class balancing then multiplies each such row by
up to about 1,500 and the loss-weight ESS falls to about 1% of rows. Relabeling is
therefore also a large reweighting of the objective. This is consistent with the
first-round range gain being concentrated in HIGH-class fidelity, but the packet
does not separate label change from reweighting causally.

## 5. UMA condition edges and MACE energies

- A frozen helper did apply UMA absolute edges to MACE energies in the *moving*
  metric. The packet repair (`metric_semantics_repair.json`, status
  `DERIVED_MACE_MOVING_METRIC_MARKED_NOT_APPLICABLE`) blanks it: 120/120 MACE
  moving values are empty in `corrected_aggregate_metrics.csv`; all 120 MACE fixed
  values are present.
- Fixed metrics use separate teacher schemas. The local `condition_schema_uma.json`
  and `condition_schema_mace.json` match the SHA-256 recorded in the causal plan,
  and their edges differ (n=12 LOW edge: UMA −5.7138, MACE −5.6984 eV/atom).
  Applying UMA edges to MACE would therefore misclassify almost all MACE energies.
- None of the seven report tables uses the moving metric.

## Limits

These are compact summary files. Novelty/accuracy are available only as seed
means per cell, so the bilinear split is reproduced to within seed-averaging error.
Raw proposal exclusions, per-attempt identities, and MACE endpoint growth need
the full HPC archive.
