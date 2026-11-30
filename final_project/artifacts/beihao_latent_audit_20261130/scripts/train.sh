#!/usr/bin/env bash
# Usage: train.sh <cvae|ar> <seed> <max_updates> <output_dir>
# Recipe reconstructed from technical_report.tex (exact 11/13 argv is not in the repo).
set -euo pipefail
kind=$1; seed=$2; updates=$3; out=$4
if [[ $kind == cvae ]]; then model=(--kind ar_cvae --encoder graph --latent-dim 2)
else model=(--kind ar_baseline --encoder dense --latent-dim 0); fi
python -m cathode_cvae.learning.train_mask \
  --data artifacts/current/improvement_v1/training_round0.npz \
  --parent artifacts/current/core/data/parents/O3_N48_pilot.npz \
  --condition-schema-in artifacts/overnight_20261107/data/condition_schema_uma.json \
  --condition-mode multibin --counts 12 24 36 --teacher uma --teacher-head omat \
  --orientation canonical --hidden-dim 64 --graph-context \
  --context-kernel-mode radial_shells --context-shell-tolerance-A 0.00001 \
  "${model[@]}" \
  --beta-schedule reference_updates --beta-reference-updates-per-epoch 79 \
  --beta-warmup 20 --beta-final 0.1 --validation-beta 1 --selection-betas 1 0.1 \
  --class-balance --max-updates "$updates" --epochs 1000 --minimum-epochs 1000 --patience 1000 \
  --batch-size 512 --learning-rate 0.001 \
  --geometry-protocol 'pristine-derived deletion; unrelaxed; exact canonical parent coordinates' \
  --seed "$seed" --device cpu --threads 4 --max-seconds 36000 --output-dir "$out"
