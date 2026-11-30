# Latent audit: useful conditioning vs. a useful latent

Independent check for the task "Beihao: distinguish useful conditioning from a useful latent" in
[`COLLABORATOR_TASKS.md`](COLLABORATOR_TASKS.md). Supporting figures, scripts and the training receipt are in
`artifacts/beihao_latent_audit_20261130/`.

---

## 0. Data and methods

- The report tables and the paired-effect figure are regenerated from the committed per-fit CSVs in
  `artifacts/adaptive_20261112/` (aggregates, not raw attempts); the scripts are included.
- Report tables reproduced: `build_tables.py` was run on a copy outside the repository (so no tracked file was overwritten).
  All seven `.tex` tables are byte-identical to the committed ones; `table_sources.json` differs only in path prefix (HPC absolute
  vs. local relative), with identical SHA256 for all six bound inputs.
- The probe, untrained-encoder control and intervention use models trained locally (5 seeds; D = 2 graph-encoder CVAE plus a
  no-latent AR control). Primary analysis uses terminal checkpoints (`last_update.pt`); validation-selected checkpoints are
  reported separately as a sensitivity check only.
- Physical-head results (λ = 1, 10, 100) and mean supervision were read from the committed CSVs, not retrained (see sections 2 and 6).
- Data use: the local probe and intervention read only TRAIN and VAL rows (no TEST mask was processed), use new seeds
  (fits 2026113001–05, untrained encoders 2026120001–50, uniform tables 2026120101–02) and a new output directory. No model was
  selected using old assessment results.
- Energy-bin schema: `artifacts/overnight_20261107/data/condition_schema_uma.json` (SHA256 `678cc23f…`). The Nov 13 latent
  analysis receipts (`latent_diagnostics` and `latent_mean_supervision` `receipt.json`) bind the same file by SHA256.

## 1. Summary

In this setting no benefit from the variational latent was detected. Across five paired fits per arm, no latent variant (D = 1/2/4, cyclic KL,
physical-head controls, mean supervision) changed balanced novel correct-bin yield relative to the matched no-latent AR by a
detectable amount; every 95% interval includes zero. The deterministic encoder mean μ does carry a readable trace of the
vacancy-pair descriptor C_s, but an *untrained* encoder carries it too, so the trace is not evidence that training learned it.
Sampled z does not carry it, because posterior noise (σ ≈ 1) is far larger than the variation in μ (~1e-6). Intervening on z at
generation time changes *which* mask is produced but not C_s. The useful part of the model is the condition plus the
autoregressive decoder.

## 2. Paired effects vs. the no-latent AR (recomputed from per-fit rows)

Metric: balanced novel correct-bin yield, percentage points, arm − AR, mean ± 95% Student-t half-width (n = 5 paired fits; same
fit seed = same pairing). Primary terminal checkpoints only. Source: `oracle_yield_seed_balanced.csv` (per fit, `intervention == primary`);
all 14 contrasts match the committed `paired_primary_effects.csv`.

Terminal vs. validation-selected: the committed yield rows contain only `primary` (terminal) and z-intervention rows; there is no
yield for validation-selected checkpoints. Validation-selected checkpoints appear only in `checkpoint_information_per_fit.csv`
(KL, active dimensions) as a sensitivity diagnostic, kept separate from these yield contrasts.

Condition-only is not an independent yield control: its head has no gradient path to the generator, so the report states
(technical report, line 212) that its generator tensors are exactly the ordinary D = 2 tensors after 4,000 updates. Its row is
therefore identical to D = 2 (UMA −0.156, MACE −0.330). It checks that adding a head does not change the generator; the
comparison that tests the target is genuine vs. shuffled.

| Arm | UMA | MACE |
|---|---|---|
| CVAE D = 1 | +0.21 ± 0.69 | −0.14 ± 1.87 |
| CVAE D = 2 | −0.16 ± 2.05 | −0.33 ± 2.70 |
| CVAE D = 4 | +0.47 ± 0.88 | +0.21 ± 1.32 |
| Cyclic-β D = 2 | −0.97 ± 2.28 | −0.43 ± 2.63 |
| Physical head λ=1, genuine target | −0.56 ± 2.05 | −0.40 ± 2.62 |
| Physical head λ=1, condition-only | −0.16 ± 2.05 | −0.33 ± 2.70 |
| Physical head λ=1, shuffled target | −0.49 ± 2.70 | −0.43 ± 3.10 |

Stronger physical heads (λ = 10 and 100, separate phase, own paired streams; source
`latent_phase2/analysis_oracle/paired_primary_effects.csv`):

| Arm (phase 2) | UMA | MACE |
|---|---|---|
| CVAE D = 2 (= condition-only at λ = 10 and 100) | −0.71 ± 2.00 | −0.99 ± 2.76 |
| Genuine head, λ = 10 | −0.35 ± 3.05 | −0.83 ± 3.30 |
| Shuffled target, λ = 10 | −1.16 ± 1.78 | −1.60 ± 2.22 |
| Genuine head, λ = 100 | +0.04 ± 2.28 | −0.19 ± 1.77 |
| Shuffled target, λ = 100 | +0.50 ± 1.87 | −0.04 ± 2.48 |

Mean supervision (λ = 10, head reads μ instead of sampled z; separate phase, own paired streams; source
`latent_mean_supervision/analysis_oracle/paired_primary_effects.csv`): UMA genuine −0.139 ± 1.874, condition-only −0.747 ± 1.905,
shuffled −0.243 ± 1.527; MACE genuine −0.122 ± 2.540, condition-only −0.365 ± 1.667, shuffled −0.660 ± 2.263.

Every interval in all three phases includes zero. **Do not compare D = 2 across phases**: each phase has its own fresh history, so
D = 2 vs. AR (UMA) is −0.16 in the first phase, −0.71 in the λ = 10/100 phase and −0.75 in the mean-supervision phase.

Figure: [`artifacts/beihao_latent_audit_20261130/figures/paired_effect_vs_AR.png`](../artifacts/beihao_latent_audit_20261130/figures/paired_effect_vs_AR.png) (gray dots = the five paired fits, red diamond = mean, bar = 95% interval, black line = no
difference). It shows the first-phase arms only; the condition-only row duplicates D = 2 by construction (see above).

## 3. Why μ can carry a trace that sampled z does not

The encoder outputs, per structure, a mean μ and a variance σ². The z the decoder sees is z = μ + σ·ε with ε ~ N(0, 1). μ is
deterministic: the same structure always gives the same μ. The noise enters only when z is sampled.

- Report (24 Li / middle, D = 2, five fits; `fixed_condition_random_comparison.csv`): the SD of μ across TRAIN structures is
  ~6e-8 to 2e-6 (per dimension and fit), while the mean posterior variance is ~0.91. The noise SD (σ ≈ 0.95) is roughly a million
  times larger than the variation that carries the trace.
- Report (`checkpoint_information_per_fit.csv`, terminal checkpoints): validation KL to the prior is 0.0018–0.0034 nats for D = 1,
  0.0040–0.0066 for D = 2 and 0.0044–0.0179 for D = 4, with no active dimension (cutoff 0.001) in any of them. Cyclic D = 2 has one
  active dimension at that cutoff, and a validation-selected D = 4 checkpoint also has one. These values were read from the
  committed CSV, not recomputed.
- Own models (5 terminal D = 2 checkpoints): validation KL 0.0126 ± 0.0085 nats (range 0.003–0.025), no active dimension
  (cutoff 0.001); SD of μ across TRAIN structures in the 24 Li / middle cell at most ~1e-7 to 1e-6; mean posterior variance ~0.87
  (σ ≈ 0.93). Reconstruction is the same with or without z: VAL reconstruction 22.601 ± 0.016 (CVAE) vs. 22.601 ± 0.034 nats per
  mask (no-latent AR).
- A probe standardizes μ (TRAIN mean and SD, within the cell) and so magnifies the tiny variation; it can read it. Applying the
  same fitted probe to sampled z gives MSE ~1e12–1e15. That number is an artifact of dividing by a ~1e-6 standard deviation; it
  simply means "unreadable".

## 4. Probe vs. random initialization (own models, 24 Li / middle cell)

Probe: ridge regression, α = 1 (intercept unpenalized), fitted on TRAIN only, standardizing μ with TRAIN mean/SD, C_s target
standardized within the cell; MSE on VAL (fp64 forward pass). Baseline ≈ 1 = predict the TRAIN mean (1.02 here, because VAL differs
slightly from TRAIN). Five trained D = 2 graph-encoder CVAEs, terminal checkpoints, seeds 2026113001–05. 8,127 TRAIN / 986 VAL rows.
Columns: "guess-mean" predicts the TRAIN mean for every VAL row; "shuffled TRAIN labels" refits the probe after permuting C_s
within the cell on TRAIN.

| Seed | guess-mean | shuffled TRAIN labels | trained μ | untrained encoder (same seed) | probe applied to sampled z |
|---|---|---|---|---|---|
| 2026113001 | 1.02 | 1.00 | 0.009 | 0.300 | 3.8e13 |
| 2026113002 | 1.02 | 1.05 | 0.102 | 0.009 | 9.1e12 |
| 2026113003 | 1.02 | 1.00 | 0.002 | 0.311 | 8.4e13 |
| 2026113004 | 1.02 | 1.03 | 0.062 | 0.002 | 2.0e12 |
| 2026113005 | 1.02 | 1.00 | 0.032 | 0.0003 | 4.3e15 |
| mean ± SD | 1.02 | 1.02 ± 0.02 | 0.041 ± 0.041 | 0.125 ± 0.165 | ~1e15 |

Sensitivity (validation-selected `best_validation_beta_0p1.pt`, fp32 forward pass): trained μ 0.062 ± 0.035. For seed 2026113002
the selected checkpoint is the final epoch, so it equals the terminal one.

Because a single untrained encoder is one random draw, I also built **50 untrained encoders** (fresh seeds 2026120001–50, same
configuration read from a trained checkpoint, no training) and probed each:

- fp64 MSE: median 0.0079; 10–90% range 0.0005–0.068; 54% below 0.01; 4% at or above 0.2.
- The five trained encoders (0.0018, 0.0086, 0.032, 0.062, 0.102) all lie inside this distribution. The fraction of untrained
  encoders that read C_s better than each trained one is 32%, 52%, 80%, 88%, 90%. This leans toward "trained is no better, perhaps
  slightly worse", but with five models it is not significant.
- The two ~0.3 values among the first five untrained encoders are in the tail of the distribution (2 of 50 at or above 0.2, i.e.
  about 4%). If that rate were exact, seeing two of five would have probability ≈ 1.5%; the rate itself is uncertain from 2/50, so
  this is unusual but not proven to be anything other than chance. Cause not identified.
- fp32 vs fp64 matters: with an fp32 forward pass, the same-seed untrained encoders give only 267–1,512 distinct μ values among
  8,127 TRAIN structures (trained encoders: 1,644–8,093); with fp64 every structure has a distinct μ. All numbers above are fp64
  unless marked.
- The report's five untrained values (0.0067 ± 0.0059) fall in the body of this distribution.

Figure: [`random_vs_trained_mse.png`](../artifacts/beihao_latent_audit_20261130/figures/random_vs_trained_mse.png) (histogram of
the 50 untrained encoders, with the five trained encoders marked; fp64 primary, fp32 for reference).

## 5. Intervention at generation time (own models; 24 Li / middle)

For each of the five trained CVAEs: fix the condition and one 500×48 table of uniform random numbers (seed 2026120101), vary one
latent coordinate over {−2, −1, 0, 1, 2} with the other at 0, generate 500 masks per value, and compute C_s for each (10 axes in total:
two coordinates × five models). The no-latent AR uses the same table. A second table (seed 2026120102) measures the noise floor. Only C_s
is measured (no MLIP, no energies). Every generated mask has exactly 24 Li.

- TRAIN C_s in this cell: mean 0.2416, SD 0.0136. Spread of C_s across generated structures: SD ≈ 0.023 for both CVAE and AR.
- Largest change in mean C_s between z = −2 and z = +2: 0.0021 (≈ 0.15 TRAIN SD). Noise floor from re-drawing the random table:
  0.0001–0.0010. Two standard errors of a 500-sample mean: ≈ 0.002.
- Correlation of z with C_s: r between −0.018 and +0.029 (r² < 0.001). Slopes −0.020 to +0.036 TRAIN SD per unit z.
- 5 of 10 slope intervals exclude zero (2 positive, 3 negative): statistically detectable, practically tiny, inconsistent in sign
  (a latent axis has arbitrary sign per model).
- Between z = −2 and z = +2, 35–90% of masks change: z changes which structure is produced, but not in the direction of C_s. It
  acts like an additional random source.

Figure: [`Cs_vs_z.png`](../artifacts/beihao_latent_audit_20261130/figures/Cs_vs_z.png) (left: change in mean C_s vs. z for every
axis, with the AR noise floor; right: per-mask C_s at z = −2, z = +2 and for the AR, one seed).

## 6. What these tests do and do not establish

**Do establish (for this parent, these budgets, five fits):**
1. None of the tested latent variants differs detectably from the matched AR in balanced yield under either teacher; intervals have
   half-widths of about 0.7–3.3 points across the three phases.
2. Genuine and shuffled physical-head targets give no detectable yield difference from AR at λ = 1, 10 or 100, or with mean
   supervision. Condition-only reproduces the D = 2 generator exactly, so it is a check that the added head leaves the generator
   unchanged, not a separate yield result.
3. μ carries a readable C_s trace, but untrained encoders do too; no stable training effect is detected.
4. That trace does not survive sampling, and the decoder does not use z to control C_s.

**Do not establish:**
- Equivalence. With n = 5 the intervals cannot exclude effects of about one point.
- That a latent is useless in general. Other decoders (for example non-autoregressive ones, where z is the only randomness), other
  descriptors, longer training, or other parents are untested.
- Anything about other cells, other D, or properties other than C_s. The probe and intervention cover one cell and one D.
- That my models reproduce the frozen checkpoints. The configuration was reconstructed from the report text (the exact training
  arguments are not in the repository; `--remaining-count-features` was left off). The energy-bin schema file is the same one the
  Nov 13 latent analysis receipts bind by SHA256, but the frozen fits' own training commands could not be checked.
- Anything about physical heads or mean supervision beyond what the committed CSVs show: I did not retrain them, and the λ = 10/100
  and mean-supervision contrasts were read from the committed `paired_primary_effects.csv`, not recomputed from per-fit rows.
- Anything about DFT, relaxed structures, or equilibrium. All labels are static MLIP energies on unrelaxed fixed-parent masks.

**Not independently checked:** the report's KL values (read from the committed CSV; my own models' KL is computed independently in
section 3), the posterior-information bound, and the AR/CVAE-vs-uniform/mutation yields (taken from the report).

## 7. Reproduce

- Paired-effect figure and table (run from `final_project/`):
  `python artifacts/beihao_latent_audit_20261130/scripts/paired_effects.py artifacts/adaptive_20261112 <out_dir>` (needs numpy,
  matplotlib).
- Report tables: copy `reports/adaptive_20261112/build_tables.py` to a scratch directory and run
  `python <copy>/build_tables.py --run-root artifacts/adaptive_20261112`. The script writes next to itself, so running it in place
  overwrites the tracked tables. It uses the standard library only.
- Local models, probe, untrained-encoder distribution and intervention: figures and scripts are in
  `artifacts/beihao_latent_audit_20261130/`; the training command, environment and per-fit results are in its
  [`TRAINING_RECEIPT.md`](../artifacts/beihao_latent_audit_20261130/TRAINING_RECEIPT.md). Run from `final_project/` with
  `S=artifacts/beihao_latent_audit_20261130/scripts`; outputs go to the git-ignored `runs/beihao_probe/`:
  1. Train the 10 fits (about 15 minutes per seed on CPU): `bash $S/run_all.sh`
  2. Probe A: `python $S/probe_a.py --fits runs/beihao_probe/fits --seeds 2026113001 2026113002 2026113003 2026113004 2026113005 --out runs/beihao_probe/probe_a`,
     then the fp64 check: `PROBE_OUT=runs/beihao_probe/probe_a python $S/probe_a_fp64_check.py 2026113001 2026113002 2026113003 2026113004 2026113005`,
     then the per-seed table: `python $S/probe_table.py runs/beihao_probe/probe_a`
  3. Untrained encoders: `python $S/random_init_distribution.py --n 50 --out runs/beihao_probe/random_init_dist`, then
     `python $S/plot_random_init.py` (the plot also reads the step-2 table to mark the trained encoders)
  4. Intervention: `python $S/intervention_b.py --seeds 2026113001 2026113002 2026113003 2026113004 2026113005 --out runs/beihao_probe/intervention_b`,
     then `python $S/plot_intervention_b.py`

  The 10 trained checkpoints (~59 MB) and raw per-sample outputs are kept locally and are not in the repository.

## 8. Proposed follow-up experiment (hypothesis and matched controls, declared before training)

This is a proposal only; nothing in this section has been trained or evaluated.

**Hypothesis.** With the same graph-context autoregressive decoder, giving the vacancy-pair fraction C_s as an explicit low/high
condition shifts the C_s of generated masks in the requested direction by at least 0.5 TRAIN-cell standard deviations
(high request minus low request). A latent-control mechanism of comparable size (a D = 2 CVAE with a C_s head, steered in z at
generation time) shifts it by less. Sections 3–5 motivate this: μ carries C_s but sampled z does not, and moving z over ±2 changes
mean C_s by at most ~0.15 TRAIN SD.

**How it differs from the Nov 7 descriptor pilot** (`docs/CONDITIONING_STUDY.md`, negative: 28.13% joint yield vs. 28.52% for a
plain CVAE). That pilot had one fit and used a joint yield that needs MLIP scoring as its only endpoint. Here: five paired fits per
arm, the spatial AR decoder, a shuffled-condition control, a latent-control comparator, and a primary endpoint that measures
control of C_s directly and needs no energy calls.

**Arms** (all five use the same data, splits, Nov 7 UMA schema, radial-shell decoder context, hidden width 64, batch 512,
learning rate 1e-3, class balancing, 4,000 updates and the same five new fit seeds, e.g. 2026120201–05):

| Arm | Model | Role |
|---|---|---|
| A | No-latent AR + explicit C_s low/high condition | Test arm |
| B | Same as A, but the low/high labels are permuted within each TRAIN (Li count × energy bin) cell | Control: an extra input with no real C_s information |
| C | No-latent AR, no C_s condition | Reference for natural C_s spread and for energy-bin fidelity |
| D | D = 2 CVAE + genuine C_s head (λ = 10); low/high requests implemented by stepping z toward the TRAIN lower/upper C_s quartile (20 steps of 0.1, clamped to ±3, as in the report's guidance test) | Latent-control comparator |
| E | Same as D with within-cell shuffled C_s targets | Control for D |

The low/high threshold is the existing TRAIN-only, per-composition median of the descriptor (`src/cathode_cvae/descriptor.py`;
its undirected-pair fraction equals C_s). Requests are made only where the (Li count, energy bin, C_s range) cell has TRAIN
support. Arms A–C differ only in the condition input; D and E have an encoder and a head, so parameter counts differ and are
reported.

**Generation.** For each fit, every supported (Li count, energy bin) cell and each request (low, high), generate 500 masks using
one fixed table of uniform random numbers shared by all arms and both requests (common random numbers). Terminal checkpoints
only; validation-selected checkpoints are a separately reported sensitivity check. All attempts are kept in every denominator.

**Primary endpoint (no MLIP).** Per fit and cell: Δ = mean C_s(high request) − mean C_s(low request), in units of the TRAIN SD of
C_s in that cell, then averaged over cells with equal weight. Primary comparison: A − B, paired by fit seed, mean ± 95%
Student-t interval (n = 5). The hypothesis is supported if A − B ≥ 0.5 SD and its interval excludes 0. Secondary: A − D and
D − E, analysed the same way, and Δ for every arm on its own.

**Secondary measures.** Exact Li count (must be 100%); fraction of masks on the requested side of the TRAIN median; distinct
orbits and novelty against the training history; and C_s spread within a request. Energy-bin fidelity requires MLIP scoring;
it is an optional second stage (UMA, with MACE as audit) and is not needed to test the hypothesis. Because C_s is strongly
correlated with energy, that stage would check whether a C_s request costs energy-bin accuracy.

**Rules fixed before training.** TRAIN-only thresholds and standardization; TEST masks not used; no model or setting is chosen
using the Nov 13 assessment results; a new output and assessment namespace; arms, seeds, endpoint, threshold (0.5 SD) and
analysis code frozen before generation. A failure of A is reported as a negative result. If A succeeds but B also moves C_s,
the effect is attributed to the extra input, not to C_s information.

**Cost estimate** (CPU, from this audit's timings): about 3 minutes per AR fit and 12 minutes per CVAE fit, so roughly 3 hours
for 25 fits; generation and the primary endpoint take minutes and need no MLIP.
