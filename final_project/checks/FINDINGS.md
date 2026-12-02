# Varad's verification notes (Nov 7, 2026)

Raw material for the midterm write-up. All numbers come from runs on Varad's Mac
(Python 3.12, `--core-only` install), using the cached data only. No MLIP or DFT was run.

## What reproduces

| Check | Command / script | Result |
|---|---|---|
| Historical benchmark | `cathode-cvae evaluate --snapshot artifacts/current` | 5/5 tables byte-identical to `artifacts/current/improvement_v1/reports/final/` |
| Historical, independent recount | `varad_checks/recount_historical.py` | symmetry (192 ops), canonical IDs (63,870 + 101,046), Li counts and all 28 method/teacher yields match exactly |
| New benchmark | `python -m cathode_cvae.condition_evaluation ...` | 12/12 tables byte-identical to `evaluation/benchmark/` |
| Demo | same, with `--reference-plans` | 12/12 tables byte-identical to `evaluation/demo/` |
| 12-site support | `python -m cathode_cvae.acquisition --reference-kind exhaustive_orbits ...` + focused test | 87 orbits, 144 permutations, n=6: 17 orbits / 924 raw; matches our own spglib enumeration at every Li count; test passes |
| Allocation plans | `python -m cathode_cvae.acquisition ... --budget 128` | attempts identical; floats differ only at ~1e-15 (Mac vs cluster), so plan IDs differ |
| Allocation, independent | `varad_checks/check_allocation.py` | units, atom counts, raw frequencies, budgets, weights, ESS, max mass, mixtures, nested prefixes all match (worst rel. diff 3.5e-15) |
| DFT ranking | `reports/ranking_audit_20261107/recompute.py` | 5/5 tables byte-identical; five-member Hu Li10 example: UMA and M3GNet pick structure_4159 (+7.97 meV/atom), MACE picks 4157 (+1.74) |

## Findings for the report

1. **No conditional control.** Requested-vs-measured (fig2): the multibin CVAE gives ~36% low / 55% middle / 8% high
   whatever range is requested; lands in the requested range 33% of the time, the same as uniform random (UMA; MACE same).
   Mutation lands 58%.
2. **But the CVAE has learned a low-energy bias.** On *low* requests only (`fixed_q20_low_request.csv`, original q20):
   multibin 33.0%, binary 33.9%, uniform 17.5%, mutation 51.6–52.0% (UMA). So the CVAE is ~2x uniform at finding
   new low-energy structures, yet ties uniform on the balanced three-range metric because it under-produces "high".
3. **Best energy found** on low requests (fig4): mutation of low-energy seeds goes deepest (~-3.8 meV/atom below q20 by
   256 attempts, UMA); CVAEs and uniform end near -3 meV/atom. Under MACE the CVAEs pull ahead of uniform.
4. **Temperature does nothing in practice.** Without exploration every plan puts all 128 attempts in "low" at all four
   temperatures; demo yields are ~0.32 for every policy. The split is stable when using only the first 2,048/4,096 draws
   (L1 change < 1e-4), but ESS is only ~2-7 and does not grow with more draws (Li24: 4.7 at 4,096 draws, 1.8 at 8,192):
   the weights are dominated by the few lowest structures found so far. A finding, not proof of equilibrium.
5. **Small pattern spaces.** 12-site parent has 6 / 3 / 1 patterns at 9 / 10 / 11 Li, so novelty can't be tested there.
6. **Ranking numbers changed since the Nov 3 brief.** New cohort split: historical O3 UMA median rho 0.974, top-20%
   precision 96.3% (brief said 0.9565 / 91.7%). Use `cohort_summary.csv`.

## Cost statement (new benchmark, Phase 1)

- Compute: 12.40 GPU-hours (3.64 node-hours) across two Slurm jobs, all allocation time including startup and idle.
  Recomputed from the job start/end times: matches.
- Energy-model calls: 127,481 single-point evaluations = 81,324 benchmark (40,662 unique x 2 models) + 21,558 demo
  + 24,575 UMA reference + 24 interface pilots. UMA 76,016, MACE 51,441. Sums check.
- Training: each multibin fit took ~28-31 s (3 seeds, early-stopped at 44-53 epochs), negligible next to scoring.
- Per method (UMA, 6,912 attempts each): unique structures scored per new in-range success:
  mutation_bin 1.71, mutation_low 2.95, uniform 3.03, binary 3.10, composition 3.11, multibin 3.18.
  Scoring dominates cost, so the CVAEs are the most expensive per success.
- Not counted: historical labelling of the 50,247 training orbits (CVAE training data, mutation seeds and the bin
  edges all depend on it; uniform needs none of it). The receipt says so explicitly.
- No new DFT, MLIP fine-tuning or geometry-CVAE runs.

## Open questions for Ricardo

- `evaluation/benchmark/receipt.json` lists score hashes c32bf5.../94583e..., but the shipped
  `benchmark/scores_{uma,mace}.npz` are a55eaf.../afe8e5... (matching `manifest.json`). Tables still reproduce
  byte-for-byte. Were the score files re-saved after evaluation?
- Proposal tables store only canonical masks, so the raw-mask -> canonical step can't be checked independently.

## Figures (`varad_checks/figures/`, copied from `runs/varad_figures/`, made by `varad_checks/plot_task2.py`)

fig1 seed yields · fig2 requested vs measured (UMA, MACE) · fig3 discoveries vs attempts ·
fig4 best energy vs attempts · fig5 discoveries vs scoring calls
