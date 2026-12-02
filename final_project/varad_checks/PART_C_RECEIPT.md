# Part C receipt (local items): N12 entropy audit (Varad, Dec 1, 2026)

Task (docs/COLLABORATOR_TASKS.md): independently recompute the N12 entropy sum
with orbit multiplicities and verify its high-temperature limit; separate
importance-weight ESS, entropy estimator bias, and Wang–Landau energy-bin bias;
preserve the positive 1000 K proposal result and the negative 5000 K transfer.

Setup: branch `varad/midterm-checks`, compact packet `artifacts/adaptive_20261112`,
plus Varad's own Nov 7 12-site orbit enumeration (`runs/varad_hu_support/finite_support.json`,
spglib, 87 orbits). Script: `python varad_checks/part_c_entropy_audit.py`
(does not import cathode_cvae). Figure: `varad_checks/figures/fig7_part_c_entropy_audit.{pdf,png}`.

**Not done yet (item 1):** the 87 orbit energies (`entropy_input/orbit_representatives.npz`)
are not in the compact packet. The exact entropy sum is therefore checked
through its limits and multiplicities below, not recomputed from energies.

## 2. Limits of the exact entropy (multiplicities only)

The multiplicities from the independent enumeration sum to C(12,n) for n = 3, 6, 9
(220, 924, 220).

| Teacher, n | S(100 K) | Closest ln g | S(10,000 K) | ln C(12,n) |
|---|---:|---:|---:|---:|
| UMA, 3 | 3.964 | ln 72 = 4.277 | 5.369 | 5.394 |
| UMA, 6 | 1.795 | **ln 6 = 1.792** | 6.776 | 6.829 |
| UMA, 9 | 1.387 | **ln 4 = 1.386** | 5.367 | 5.394 |
| MACE, 3 | 4.136 | ln 72 = 4.277 | 5.368 | 5.394 |
| MACE, 6 | 5.226 | ln 144 = 4.970 | 6.785 | 6.829 |
| MACE, 9 | 3.824 | ln 36 = 3.584 | 5.364 | 5.394 |

- For all six curves, S(T) increases with T, stays between 0 and ln C(12,n),
  and reaches 99.2–99.6% of ln C(12,n) at 10,000 K. The limit is ln C(12,n), not
  ln(number of orbits).
- At high T the deficit ln C − S should fall as 1/T² (ratio 4 between 5000 and
  10,000 K). The measured ratios are 3.05–3.51: the curves approach the limit,
  but 5000 K is not yet fully in the 1/T² regime.
- For UMA n=6 and n=9, S(100 K) equals ln 6 and ln 4 to within 0.004 kB. This is
  what one orbit of multiplicity 6 or 4 dominating at low T would give. Without
  multiplicities, S would go to ln 1 = 0. This supports correct multiplicity
  weighting. It is consistency, not proof: the ground orbit cannot be identified
  without the energies. The other four curves have several orbits still active at 100 K.

## 3. Three separate error sources

**a. Wang–Landau: binning bias versus DOS estimation.** The total WL error splits
exactly into binning bias (exact counts evaluated at bin midpoints minus the
exact discrete sum) and DOS estimation (WL counts minus exact binned counts).
The packet's bias column agrees with this split in all 108 rows.

- Binning bias dominates. For UMA Li6/12 at 300 K: exact 3.26849 kB; exact
  binned values 4.34857 (16 bins) and 3.51230 (32 bins). The total WL error is
  +1.02 (16 bins) and +0.20 (32 bins). The DOS estimation part is only −0.06 and
  −0.04.
- Doubling bins reduces UMA bias four-fold at 300 K but does not remove it. A
  completed flat-histogram schedule therefore does not show bin-width convergence.
- **Open question:** for MACE n=3 and n=6, the binning bias is identical at 16 and
  32 bins (e.g. +0.1494 at 100 K for n=6). The packet does not explain why.

**b. Importance sampling: ESS versus estimator error.**

| Proposal (own teacher, 8192 draws, mean of n=3,6,9) | 300 K ESS/M | 300 K MAE | 1000 K ESS/M | 1000 K MAE | 5000 K ESS/M | 5000 K MAE |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 0.180 | 0.0186 | 0.275 | 0.0103 | 0.826 | 0.0017 |
| Original AR | 0.165 | 0.0237 | 0.245 | 0.0134 | 0.759 | 0.0020 |
| 1000 K-weighted AR | 0.471 | 0.0068 | 0.736 | 0.0037 | 0.639 | 0.0091 |

- Across 54 cells, higher ESS goes with lower error (rank correlation −0.87), but
  not always: the weighted AR has a higher ESS at 5000 K than at 300 K, yet a
  larger error. ESS measures weight concentration, not accuracy.
- Error versus draws (128 → 8192): the log–log slope is −0.45 to −0.57 on average,
  close to the −1/2 expected when random sampling error dominates. A dominant
  finite-budget bias would give a slope near −1. The self-normalized entropy
  estimator is biased in principle; at these budgets the bias is not the main
  error. This uses aggregate MAE only; per-draw estimates would separate bias and
  variance directly.

**c. Naive frequencies.** Unweighted sample frequencies estimate the proposal's
own entropy, not the Boltzmann entropy. At 8192 draws, every naive error
(smallest 0.045 kB) is larger than every importance-sampling error (largest 0.033 kB).

## 4. The 1000 K positive and 5000 K negative results

Importance-sampling MAE, 1000 K-weighted AR versus uniform, own teacher, 8192 draws:

| Temperature | Weighted AR better than uniform |
|---|---|
| 300 K | 5 of 6 teacher–composition cells (exception: UMA n=6) |
| 1000 K (training target) | **6 of 6** |
| 5000 K | **0 of 6**; also worse than the original AR in 6 of 6 |

The positive result holds in every cell at the training temperature. The
negative transfer holds in every cell at 5000 K: weighting toward low energies
is the wrong proposal when all states count almost equally. Both results must be
reported together.

## Limits

- Item 1 (the energy sum) waits for `orbit_representatives.npz`.
- The 12-site enumeration used here is Varad's Nov 7 one. Its orbit counts match
  the report (87 orbits; 17 orbits / 924 masks at n=6), but it is not proven to
  be the same atom-level parent as the Nov 12 entropy lattice.
- Importance-sampling checks use seed-averaged MAE, not per-draw estimates.
