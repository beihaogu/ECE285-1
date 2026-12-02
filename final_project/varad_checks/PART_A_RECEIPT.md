# Part A receipt: adaptive_20261112 report tables (Varad, Dec 1, 2026)

Task (docs/COLLABORATOR_TASKS.md, "Varad: audit denominator, iteration, and
entropy statistics"): regenerate all seven report tables from the compact packet
and check each against its SHA-bound source CSV.

Setup: branch `varad/midterm-checks` at `952ccc9` (origin/main `b4926f3` merged),
Varad's Mac, Python 3.12.16, numpy 2.3.4, cached packet only. No training, MLIP
inference, DFT or job submission.

## Results

| Check | How | Result |
|---|---|---|
| Packet integrity | every file in `artifacts/adaptive_20261112/manifest.json` re-hashed (SHA-256 + byte size) | 94 / 94 match |
| Source CSV binding | `shasum -a 256` on the 6 inputs vs committed `table_sources.json` | 6 / 6 match |
| Table rebuild | `python reports/adaptive_20261112/build_tables.py --run-root artifacts/adaptive_20261112` | 7 / 7 `.tex` tables byte-identical to the committed versions |
| Independent recompute | `python varad_checks/part_a_recompute.py` (own code; gains rebuilt from per-seed raw yields, mean and sample SD) | 72 / 72 table cells match (24 iteration, 12 causal, 36 latent), plus the two range-minus-fixed text claims (+7.90 ± 0.83, +6.97 ± 2.74) |

The rebuild rewrites `table_sources.json` with local paths instead of the
cluster paths; the six hashes are unchanged, and the committed file was restored.

## Notes for the methods audit

- In `iteration/study_v2/analysis/paired_fit_results.csv`, adaptive and range seeds
  each have two paired controls: the equal-update no-new-data continuation
  (`*no_new*`, used in `table_iteration_gains`) and the fixed-label arm of the same
  round (`*_fixed_*`, used for the range-minus-fixed text claims). The two must not
  be pooled: pooling them gives, for example, AR/range UMA round 2 = −2.08 instead of −5.41.
- `table_sampling_baselines` and `table_entropy_temperature` are built from
  aggregate CSVs only. With this packet they are verified by rebuild and hash, not
  from a lower level; their per-seed and raw-draw inputs are in the HPC archive.
- As the packet scope states, compact tables cannot replay raw proposal exclusions;
  that deeper check needs the full run archive.
