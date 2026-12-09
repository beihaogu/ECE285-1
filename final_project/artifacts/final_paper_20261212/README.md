# Evidence for the ECE 285 final report

The packet contains the numerical inputs to the report figures, matched fit-level evidence, and the data needed to reproduce training and development scoring for the half-lithiated 24-site parent. All paths below are relative to this directory.

| Evidence | Start here |
| --- | --- |
| Matched 24-site comparison and native endpoint sensitivity | [Results and definitions](results/n24/three_way/RESULTS.md), [per-seed results](results/n24/three_way/per_seed.csv), [paired contrasts](results/n24/three_way/three_way_contrasts.csv), [figure](figures/n24_native_endpoint_comparison.pdf) |
| Unchanged historical proposals scored with new energy labels | [Replay summary](results/n24/three_way/frozen_proposal_summary.csv), [native regeneration versus replay](results/n24/three_way/native_proposals_minus_frozen_replay.csv), [independent method audit](results/n24/independent_core_audit.md) |
| Three-composition, 48-site frozen assessment | [Yields](results/n48/frozen_final/static_per_fit.csv), [paired effects](results/n48/frozen_final/static_paired_per_fit.csv), [condition and latent interventions](results/n48/frozen_final/static_sensitivity_table.csv) |
| Separate 48-site dimension comparison | [Dimension-sweep table](results/n48/development/dimension_sweep.tex) and the corresponding development fit tables in the same folder |
| 48-site supervised latent control for vacancy pairing | [Common-pool scorecard](results/n48/anchor_common_pool/dimension_scorecard.csv), [per-fit structural response](results/n48/anchor_common_pool/all_physical_control_fit_replicates.csv), [figure](figures/n48_anchored_vacancy_pair_control.pdf) |

The three 24-site energy definitions share the same masks and cell shape. In `mixed`, UMA evaluates structures at MACE-relaxed endpoints. In `uma` and `mace`, each potential evaluates its own relaxed endpoints. Relaxation held the cell fixed. The generator outputs a binary mask on the pristine parent, and the archived energies label that mask through the chosen endpoint convention. Keep the teacher-specific energy cutoffs with their own energy definition.

Each `data/{mixed,uma,mace}` directory has the same 2,048 TRAIN and 128 VAL masks in `learning.npz`, along with the TRAIN-derived coarse schema, percentile calibration, and two layer-order targets per energy window. `SEARCH_reference.npz` pairs 9,856 enumerated orbit identities with scalar energies in eV per 84-atom cell. It includes the TRAIN identities so the scorer can detect them, leaving 7,808 novelty-eligible SEARCH identities. That table supports development scoring. The separate VAL reference is for validation. Its mixed copy restores eV per cell from the exact VAL records used by the original fit. This packet contains no TEST identities or energies, no raw proposal archives, and no learned checkpoint weights.

From the `final_project` directory, verify the packet with Python 3.11 or newer and NumPy. The project's learning environment includes NumPy.

```bash
python artifacts/final_paper_20261212/verify_artifacts.py
```

[The manifest](manifest.json) records a SHA-256 and byte count for each evidence file plus its source path relative to the integration workspace. Verification uses only the files under this directory and needs neither the source workspace nor an interatomic potential. The per-fit and per-request tables support independent statistical checks. Each energy-only 24-site fit makes 4,608 attempts across nine requests. The joint energy/order panel deduplicates hits within each of 18 requests and averages those request yields. The reported SD describes the matched fit/proposal replicates.

In the 48-site frozen assessment, the generator proposes vacancy masks for 25%, 50%, and 75% lithiation, and three broad energy classes use energies at the parent coordinates after Li deletion. Its novelty reference includes the frozen archive of known masks. The 24-site experiment instead uses nine finer energy windows at 50% lithiation and measures novelty relative to TRAIN within the development catalogue. Compare the yields within their own protocol. The 48-site common-pool latent result measures restoration of the requested nearest-neighbor vacancy-pair gap. The 24-site joint experiment uses a different structural quantity, the first layer-normal occupancy Fourier power. Both are properties of the vacancy mask. Agreement across these energy references describes robustness to surrogate labels.
