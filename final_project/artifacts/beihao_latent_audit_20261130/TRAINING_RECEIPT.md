# Training receipt: locally trained models for the latent audit

These fits were trained independently on a laptop CPU for the probe, untrained-encoder and intervention tests in
[docs/BEIHAO_LATENT_AUDIT.md](../../docs/BEIHAO_LATENT_AUDIT.md). They are not the frozen Nov 13 checkpoints, and their numbers are
compared with the report only qualitatively.

## Environment and inputs

- Repository `rsilvabuarque/ECE285-1`, branch `beihao`, based on `b4926f3`. Checkpoints and raw outputs are kept locally in the
  git-ignored `runs/beihao_probe/` and are not in the repository.
- macOS on Apple Silicon (8-core CPU), Python 3.12.10, torch 2.13.0, `--device cpu --threads 4`. Installed with
  `scripts/install.sh --core-only`; `pip check` passed; `cathode-cvae data verify --snapshot artifacts/current` passed (434 files).
- Data: `artifacts/current/improvement_v1/training_round0.npz` (TRAIN 40,157 / VAL 4,967 / TEST 5,123 rows). The training script
  reads TEST rows only to check that symmetry orbits do not cross splits; `heldout_test_evaluated` is false. Parent:
  `artifacts/current/core/data/parents/O3_N48_pilot.npz`.
- Energy-bin schema: `artifacts/overnight_20261107/data/condition_schema_uma.json` (SHA256 `678cc23f…`). Edges are the 20th and 80th
  percentiles of TRAIN energies, fitted separately per Li count; for 24 Li they are −5.72045 and −5.71518 eV/atom (UMA MLIP labels).
  The Nov 13 latent analysis receipts (`latent_diagnostics` and `latent_mean_supervision` `receipt.json`) bind the same file by
  SHA256. The frozen fits' own training commands are not in the repository and could not be checked.

## Command

`scripts/run_all.sh` calls `scripts/train.sh <cvae|ar> <seed> 4000 <out>` for seeds 2026113001–05. Full arguments:

```
python -m cathode_cvae.learning.train_mask \
  --data artifacts/current/improvement_v1/training_round0.npz \
  --parent artifacts/current/core/data/parents/O3_N48_pilot.npz \
  --condition-schema-in artifacts/overnight_20261107/data/condition_schema_uma.json \
  --condition-mode multibin --counts 12 24 36 --teacher uma --teacher-head omat \
  --orientation canonical --hidden-dim 64 --graph-context \
  --context-kernel-mode radial_shells --context-shell-tolerance-A 0.00001 \
  [CVAE] --kind ar_cvae --encoder graph --latent-dim 2
  [AR]   --kind ar_baseline --encoder dense --latent-dim 0
  --beta-schedule reference_updates --beta-reference-updates-per-epoch 79 \
  --beta-warmup 20 --beta-final 0.1 --validation-beta 1 --selection-betas 1 0.1 \
  --class-balance --max-updates 4000 --epochs 1000 --minimum-epochs 1000 --patience 1000 \
  --batch-size 512 --learning-rate 0.001 \
  --geometry-protocol 'pristine-derived deletion; unrelaxed; exact canonical parent coordinates' \
  --seed <seed> --device cpu --threads 4 --max-seconds 36000 --output-dir runs/beihao_probe/fits/<kind>_<seed>
```

The configuration was reconstructed from the text of `reports/adaptive_20261112/technical_report.tex`: radial-shell decoder context,
β rising to 0.1 over 1,580 updates, hidden width 64, batch 512, learning rate 1e-3, 4,000 updates. `--remaining-count-features` was
left off because the report does not say whether it was used. Early stopping was effectively disabled so that every fit reaches
4,000 updates. This is a similar configuration, not a bit-for-bit reproduction.

## Results (primary checkpoint: terminal `last_update.pt`)

| Model | Seed | Parameters | Updates | Stopped by time cap | Training time (s) | VAL reconstruction (nats/mask) | VAL KL (nats) | Active dims (cutoff 0.001) | Epoch of `best_validation_beta_0p1` |
|---|---|---|---|---|---|---|---|---|---|
| CVAE D=2 | 2026113001 | 37,625 | 4000 | no | 722 | 22.610 | 0.0082 | 0 | 48 |
| CVAE D=2 | 2026113002 | 37,625 | 4000 | no | 691 | 22.599 | 0.0253 | 0 | 51 |
| CVAE D=2 | 2026113003 | 37,625 | 4000 | no | 757 | 22.606 | 0.0100 | 0 | 50 |
| CVAE D=2 | 2026113004 | 37,625 | 4000 | no | 712 | 22.574 | 0.0163 | 0 | 51 |
| CVAE D=2 | 2026113005 | 37,625 | 4000 | no | 662 | 22.615 | 0.0032 | 0 | 49 |
| AR, no latent | 2026113001 | 15,937 | 4000 | no | 145 | 22.644 | 0 | — | 46 |
| AR, no latent | 2026113002 | 15,937 | 4000 | no | 154 | 22.582 | 0 | — | 49 |
| AR, no latent | 2026113003 | 15,937 | 4000 | no | 160 | 22.557 | 0 | — | 51 |
| AR, no latent | 2026113004 | 15,937 | 4000 | no | 146 | 22.620 | 0 | — | 50 |
| AR, no latent | 2026113005 | 15,937 | 4000 | no | 170 | 22.604 | 0 | — | 51 |

Mean ± sample SD: CVAE reconstruction 22.601 ± 0.016, AR reconstruction 22.601 ± 0.034; CVAE VAL KL 0.0126 ± 0.0085 nats. Mean
posterior variance per CVAE dimension is 0.74–0.94. One epoch is 79 updates, so 4,000 updates is about 51 epochs (the last one
partial). The two models have different parameter counts (the AR has no encoder), so this is not an equal-parameter comparison.

## Interruptions and checks

- The first run of `ar_2026113003` was interrupted at update 2,370 when the session ended and the process was killed. The partial
  run is kept locally in `runs/beihao_probe/interrupted/` and was not used for any result; the fit was rerun from scratch to 4,000
  updates, and the table above uses the rerun.
- Before the full runs, a 2-update smoke test and a 158-update timing run were made for both models. They were used only to check
  the pipeline and estimate run time, not for any result. The smoke check reloaded each checkpoint and generated 64 masks at 12, 24
  and 36 Li; every mask was binary with exactly the requested Li count.
- Per-fit logs and `progress.txt` (exit code and wall time of each run) are kept locally in `runs/beihao_probe/logs/`.
  `scripts/fit_receipts.py` regenerates the table values from the fit directories.
