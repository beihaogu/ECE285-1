# Native-endpoint generator comparison

We repeated the half-lithiated N24 generator study with five paired seeds, or three for the masked denoiser.
All percentages below are means ± sample SD across fits. Energy-only yield counts distinct novel structures
in their requested windows per raw attempt. Joint yield deduplicates within each of 18 energy-and-order
requests before averaging request yields. Novelty alone omits the energy and ordering checks.
Each label definition has its own TRAIN-derived windows. The original SEARCH and VAL roles are preserved.
These are comparisons of three surrogate references on the same finite development catalogue.

| Method and metric | UMA on MACE endpoints | UMA on UMA endpoints | MACE on MACE endpoints |
| --- | ---: | ---: | ---: |
| Uniform fixed count | 7.80 ± 0.62% | 7.77 ± 0.76% | 8.21 ± 0.43% |
| One-swap mutation | 19.91 ± 0.82% | 20.57 ± 0.57% | 18.80 ± 0.89% |
| AR, three energy bins | 17.05 ± 0.26% | 17.02 ± 0.47% | 16.56 ± 0.58% |
| CVAE, three energy bins | 16.87 ± 0.50% | 16.74 ± 0.37% | 16.18 ± 0.87% |
| AR, continuous energy | 25.45 ± 0.61% | 24.93 ± 1.10% | 24.08 ± 0.67% |
| CVAE, continuous energy | 25.03 ± 0.95% | 24.90 ± 1.00% | 24.30 ± 0.69% |
| AR, continuous percentile | 26.60 ± 0.73% | 26.19 ± 0.22% | 24.51 ± 0.74% |
| CVAE, continuous percentile | 27.34 ± 0.96% | 26.53 ± 1.24% | 25.01 ± 0.68% |
| Local AR | 18.78 ± 0.34% | 18.91 ± 0.64% | 17.96 ± 0.39% |
| Local CVAE | 18.19 ± 0.33% | 18.12 ± 0.35% | 18.19 ± 0.16% |
| Local CVAE, free nats | 18.15 ± 0.49% | 17.93 ± 0.54% | 18.14 ± 0.24% |
| Layer-first AR | 17.97 ± 0.37% | 18.34 ± 0.40% | 19.51 ± 0.39% |
| Layer-first CVAE | 18.11 ± 0.34% | 18.22 ± 0.55% | 19.57 ± 0.68% |
| Masked denoiser, three seeds | 16.90 ± 0.24% | 16.78 ± 0.19% | 17.44 ± 1.01% |
| Matched radial AR, three seeds | 26.97 ± 0.32% | 26.09 ± 0.19% | 25.00 ± 0.43% |
| Denoiser novelty alone | 54.73 ± 0.98% | 54.57 ± 1.52% | 54.62 ± 0.68% |
| Matched radial AR novelty alone | 49.43 ± 0.31% | 49.41 ± 0.57% | 49.45 ± 0.80% |
| SOAP, standard prior | 21.43 ± 0.89% | 21.12 ± 0.88% | 20.16 ± 0.13% |
| SOAP, window-calibrated prior | 23.74 ± 0.58% | 23.44 ± 0.75% | 20.96 ± 0.33% |
| SOAP, joint request | 9.38 ± 0.72% | 9.03 ± 0.43% | 7.65 ± 0.06% |
| Calibrated SOAP, joint request | 9.41 ± 0.74% | 9.08 ± 0.57% | 7.71 ± 0.36% |
| Explicit-order AR, joint request | 11.72 ± 0.26% | 11.51 ± 0.66% | 9.24 ± 0.30% |

## Paired contrasts

The entries are treatment minus control on each paired seed, in percentage points.
A positive value favors the first named method on the specified yield.

| Contrast | Mixed | UMA-only | MACE-only |
| --- | ---: | ---: | ---: |
| core, `CVAE_D2_continuous_percentile` − `CVAE_D2_multibin` | +10.47 ± 0.91 | +9.79 ± 1.19 | +8.83 ± 1.31 |
| core, `AR_continuous_percentile` − `AR_multibin` | +9.55 ± 0.50 | +9.18 ± 0.46 | +7.95 ± 0.55 |
| core, `CVAE_D2_continuous_energy` − `CVAE_D2_multibin` | +8.17 ± 1.22 | +8.16 ± 0.90 | +8.11 ± 0.57 |
| core, `AR_continuous_energy` − `AR_multibin` | +8.39 ± 0.54 | +7.91 ± 0.65 | +7.53 ± 0.70 |
| core, `CVAE_D2_continuous_percentile` − `AR_continuous_percentile` | +0.73 ± 1.35 | +0.33 ± 1.40 | +0.51 ± 1.24 |
| core, `CVAE_D2_continuous_percentile` − `training_interval_one_swap` | +7.42 ± 1.00 | +5.96 ± 1.22 | +6.22 ± 0.97 |
| core, `AR_continuous_percentile` − `training_interval_one_swap` | +6.69 ± 0.57 | +5.62 ± 0.72 | +5.71 ± 1.24 |
| local, `Local_AR` − `AR_continuous_percentile` | -7.82 ± 1.05 | -7.28 ± 0.55 | -6.55 ± 0.98 |
| local, `Local_CVAE` − `CVAE_D2_continuous_percentile` | -9.15 ± 0.87 | -8.41 ± 1.10 | -6.83 ± 0.73 |
| local, `Local_Free_Nats` − `Local_CVAE` | -0.03 ± 0.24 | -0.18 ± 0.47 | -0.04 ± 0.33 |
| hierarchy, `Hierarchical_AR` − `AR_continuous_percentile` | -8.63 ± 0.70 | -7.86 ± 0.39 | -4.99 ± 1.08 |
| hierarchy, `Hierarchical_CVAE` − `CVAE_D2_continuous_percentile` | -9.23 ± 1.12 | -8.31 ± 1.31 | -5.44 ± 1.32 |
| hierarchy, `SOAP_CVAE` − `CVAE_D2_continuous_percentile` | -5.91 ± 1.07 | -5.41 ± 1.85 | -4.86 ± 0.69 |
| denoiser, `Denoiser` − `AR_continuous_percentile` | -10.08 ± 0.55 | -9.31 ± 0.29 | -7.56 ± 1.12 |
| denoiser, `Denoiser` − `training_interval_one_swap` | -3.47 ± 0.99 | -3.73 ± 0.73 | -1.08 ± 1.38 |
| soap_recipes, `soap_6000` − `soap_4000` | -0.06 ± 0.32 | +0.06 ± 0.62 | +0.29 ± 0.63 |
| soap_recipes, `soap_beta02` − `soap_4000` | +1.21 ± 1.30 | +1.20 ± 1.05 | +1.57 ± 0.39 |
| soap_recipes, `soap_joint_prior` − `soap_4000` | +0.25 ± 0.68 | +0.28 ± 1.03 | +0.31 ± 0.50 |
| soap_recipes, `radial_ar_val` − `radial_ar_terminal` | -1.21 ± 0.35 | -0.20 ± 0.30 | +0.41 ± 0.90 |
| soap_recipes, `radial_cvae_val` − `radial_cvae_terminal` | -1.35 ± 1.00 | -0.51 ± 0.72 | -0.18 ± 0.93 |
| soap_common_size, `soap_moredata` − `soap_4000` | +0.03 ± 1.21 | +0.24 ± 0.68 | +0.58 ± 0.74 |
| soap_priors, `conditional_prior` − `standard_prior` | +2.31 ± 0.81 | +2.32 ± 0.98 | +0.80 ± 0.44 |
| soap_priors, `pooled_prior` − `standard_prior` | -0.27 ± 0.82 | +0.04 ± 0.48 | +0.46 ± 0.21 |
| joint, `SOAP_CVAE_calibrated` − `SOAP_CVAE` | +0.03 ± 0.17 | +0.05 ± 0.27 | +0.07 ± 0.41 |
| joint, `Explicit_AR` − `SOAP_CVAE_calibrated` | +2.31 ± 0.81 | +2.43 ± 0.91 | +1.53 ± 0.53 |

## Latent interventions

With the requested energy and random site draws held fixed, we either set the full latent to zero
or sweep a TRAIN-defined ordering direction from its low to high value.

| Diagnostic | Mixed | UMA-only | MACE-only |
| --- | ---: | ---: | ---: |
| SOAP, zero minus prior yield (pp) | -9.753 ± 1.747 | -9.375 ± 1.073 | -9.171 ± 0.504 |
| Radial CVAE, zero minus prior yield (pp) | -0.048 ± 0.351 | -0.022 ± 0.180 | -0.273 ± 0.436 |
| SOAP, ordering shift (TRAIN SD) | +1.449 ± 0.136 | +1.389 ± 0.115 | +1.478 ± 0.136 |
| Radial CVAE, ordering shift (TRAIN SD) | -0.008 ± 0.011 | +0.004 ± 0.016 | -0.006 ± 0.019 |

## Fixed-proposal replay

These are the original generators' saved masks, scored against each alternative label definition.
Changing the reference changes both mask energies and the TRAIN-derived request cutoffs.
Joint requests also use layer-order thresholds refit inside each TRAIN energy window.

| Method | Mixed (%) | UMA-only (%) | MACE-only (%) |
| --- | ---: | ---: | ---: |
| `uniform_fixed_count` | 7.80 ± 0.62 | 7.77 ± 0.76 | 8.21 ± 0.43 |
| `training_interval_one_swap` | 19.91 ± 0.82 | 19.42 ± 0.72 | 15.01 ± 0.55 |
| `AR_multibin` | 17.05 ± 0.26 | 17.11 ± 0.33 | 15.24 ± 0.56 |
| `CVAE_D2_multibin` | 16.87 ± 0.50 | 16.87 ± 0.37 | 15.44 ± 0.58 |
| `AR_continuous_energy` | 25.45 ± 0.61 | 24.98 ± 0.46 | 18.44 ± 0.59 |
| `CVAE_D2_continuous_energy` | 25.03 ± 0.95 | 24.86 ± 1.00 | 18.78 ± 0.52 |
| `AR_continuous_percentile` | 26.60 ± 0.73 | 26.05 ± 0.92 | 18.33 ± 0.31 |
| `CVAE_D2_continuous_percentile` | 27.34 ± 0.96 | 26.78 ± 0.67 | 18.65 ± 0.36 |
| `SOAP_CVAE` | 9.38 ± 0.72 | 9.20 ± 0.57 | 6.40 ± 0.25 |
| `SOAP_CVAE_calibrated` | 9.41 ± 0.74 | 9.26 ± 0.61 | 6.24 ± 0.36 |
| `Explicit_AR` | 11.72 ± 0.26 | 11.51 ± 0.24 | 6.65 ± 0.14 |

The comparison CSVs retain novelty, low-tail yield, energy miss, posterior-swap results, and order response.
Per-teacher replay CSVs retain all archived intervention and checkpoint variants.
The native-versus-frozen proposal comparison measures retraining for neural methods
and the change of donor pool for mutation.
