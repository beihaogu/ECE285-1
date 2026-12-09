# Reproduce the N24 generator comparisons

The comparison uses a periodic parent with 24 candidate Li sites and 12 occupied sites per structure. The `mixed` energy reference evaluates MACE-relaxed endpoints with UMA. The `uma` and `mace` references each use the same model for relaxation and energy evaluation. All three use the same vacancy identities, with 2,048 TRAIN and 128 VAL masks. The endpoint energy supplies the target for the occupancy generator. The generator outputs vacancy masks on the pristine parent.

## Rebuild the result tables

Run from `final_project/` with Python 3.11 or later.

```bash
ece285_work=$(mktemp -d)
python scripts/final_paper_20261212/stage_source.py
python scripts/final_paper_20261212/replay_report.py --output "$ece285_work/tables"
```

The replay pairs fits by seed before taking the mean and sample standard deviation. It reads 2,070 normalized fit-level values and two frozen-proposal per-fit tables from the published artifacts. It regenerates and checks five CSVs, including the effect of changing the reference on the same saved proposals and the effect of retraining under that new reference. It uses the Python standard library. The optional PDF and Markdown build requires matplotlib.

```bash
python scripts/final_paper_20261212/replay_report.py --plots --output "$ece285_work/figures"
```

This rebuilds the native-endpoint comparison figure and checks the Markdown against the published version. PDF metadata can vary between builds. The input records already contain measured SEARCH yields. The replay is a statistical verification of those records.

## Train a radial occupancy model from the published survey

Use an approved compute node or a GPU workstation for fitting and generation. Install the project dependencies in a clean Python 3.11 or 3.12 environment with `python -m pip install -e .`. Use a PyTorch build appropriate to your device. The archive staging command verifies the executed source hashes and assembles the fit package in a fresh directory, leaving the installed project available for other work.

```bash
python scripts/final_paper_20261212/stage_source.py --output "$ece285_work/source"
export PYTHONPATH="$ece285_work/source/src${PYTHONPATH:+:$PYTHONPATH}"
data="$PWD/artifacts/final_paper_20261212/data"
label=uma
seed=2026111601
kind=ar_cvae
encoder=graph
mode=continuous_percentile

mapfile -t lineage < <(python - "$data/$label/condition_schema.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    record = json.load(handle)["provenance"]
for field in ("teacher", "teacher_head", "geometry_protocol"):
    print(record[field])
PY
)

python -m cathode_cvae.learning.train_mask \
  --data "$data/$label/learning.npz" --parent "$data/parent.npz" \
  --output-dir "$ece285_work/$label/$kind/$mode/$seed" \
  --kind "$kind" --condition-mode "$mode" --latent-dim 2 --encoder "$encoder" \
  --graph-context --context-kernel-mode radial_shells --remaining-count-features \
  --max-updates 4000 --epochs 10000 --minimum-epochs 10000 --patience 10000 \
  --batch-size 512 --validation-samples 2 --hidden-dim 64 --seed "$seed" \
  --beta-final .1 --beta-schedule reference_updates --device cuda --threads 4 --max-seconds 900 \
  --teacher "${lineage[0]}" --teacher-head "${lineage[1]}" --energy-target endpoint \
  --label-energy-protocol "${lineage[2]}" \
  --proposal-geometry-protocol 'pristine-derived deletion masks; no generated coordinates'
```

The command mirrors the native radial D2 CVAE fit. Set `kind=ar_baseline` and `encoder=dense` for its paired AR control. The trainer gives the AR model a zero-dimensional latent. The other energy conditions use `mode=continuous_energy` or `mode=multibin`. Repeat across the five seeds from `2026111601` through `2026111605`. The run directory is per fit. Reserve one visible GPU per training process, check `summary.json` for 4,000 optimizer updates, and use `last_update.pt` for the fixed-budget comparison. A short CPU check can use `--device cpu --max-updates 1` in a fresh output directory. It tests wiring. The five-seed study used 4,000 updates on CUDA.

For a single request, sample the locally trained continuous-percentile checkpoint.

```bash
python -m cathode_cvae.learning.generate_mask \
  --checkpoint "$ece285_work/$label/$kind/$mode/$seed/last_update.pt" \
  --parent "$data/parent.npz" --n-li 12 --energy-percentile 0.5 \
  --count 512 --seed "$seed" --device cuda \
  --output "$ece285_work/sample.npz"
```

For SOAP fitting, install `dscribe==2.1.2`, the version recorded in the experiment, and build the cache from the parent and vacancy masks in the TRAIN/VAL archive.

```bash
python -m pip install 'dscribe==2.1.2'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  python scripts/final_paper_20261212/archive/source_project/scripts/local_latent_20261124/build_soap_cache.py \
  --data "$data/$label/learning.npz" --parent "$data/parent.npz" \
  --output "$ece285_work/$label-soap.npz" --workers 4
```

For a SOAP CVAE choose the graph encoder and add `--soap-cache "$ece285_work/$label-soap.npz"` to the fit command. The builder uses periodic environments at every candidate Li site of the pristine-derived mask. It standardizes channels from TRAIN. Endpoint coordinates supply the energy labels only. The layer-first models add `--coarse-layer-decoder`. The explicit-order AR uses `--layer-order-reference-in "$data/$label/layer_order_reference.json"` and the continuous-percentile condition. Use the same seed, parent and energy label protocol for comparisons. Individual raw sampling commands are useful checks. The paired benchmark uses its archived nine energy requests, 512 attempts per request, and common per-site draws. The joint study crosses each energy request with two layer-order targets.

## Full historical execution

The `archive/` sources preserve the executed analysis and training drivers with their original imports and site paths. `source_manifest.json` binds them to the native campaign and its completion receipt. The exact scorer amendment is also recorded there. The small staging command overlays only the archived model files needed for these recipes and verifies the unchanged shared modules against the executed package.

| Study | Executed entry point or reusable implementation |
| --- | --- |
| Core label preparation, six radial fits, fixed-count controls | `archive/scripts/native_core.py` and `archive/source_project/scripts/energy_aware_20261116/learning/run_comparison.py` |
| Local AR, local CVAE and free-nats comparisons | `archive/scripts/native_local.py` |
| Layer-first, SOAP and explicit-order fits and readouts | `archive/scripts/soap_native.py` and the `local_latent_20261124` and `soap_training_20261125` helper folders |
| Masked denoiser, seeds 2026111601 through 2026111603 | `archive/scripts/native_denoiser.py` and `archive/scripts/native_generation_analysis.py` |
| Gaussian prior intervention with fixed joint requests | `archive/scripts/calibrated_joint.py` |
| Original frozen masks rescored under the new references | `archive/scripts/native_replay.py` |

The recorded run first verified the frozen input roles and hashes. It then fit the same seeds under each label reference, froze all proposals, and scored with cached SEARCH energies. The suite also generated 4,000- and 6,000-update SOAP checkpoints, rebuilt SOAP on a 4,096-row training expansion, and computed latent and prior interventions. Its Slurm layout dispatched fits to separate single-GPU workers. The corresponding task dependencies and budgets are in the archived `campaign.py`.

Exact orchestration and raw proposal replay depend on the original run tree, complete frozen catalogue and archived proposal arrays. Those private inputs, original checkpoints, protected TEST labels and Slurm launch settings are outside the published packet. The included TRAIN/VAL surveys support fresh fits, the SEARCH cache supports development assessment, and the per-fit records support the published paired comparison. The original scripts preserve checks for the protected assessment boundary. Keep that boundary and the TRAIN-fitted cutoffs when rerunning the original campaign on its authorized infrastructure.
