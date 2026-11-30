#!/usr/bin/env bash
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../../.."
source .venvs/learning/bin/activate
mkdir -p runs/beihao_probe/fits runs/beihao_probe/logs
for seed in 2026113001 2026113002 2026113003 2026113004 2026113005; do
  for k in cvae ar; do
    out=runs/beihao_probe/fits/${k}_${seed}
    [[ -f $out/summary.json ]] && continue
    start=$(date +%s)
    bash "$here/train.sh" $k $seed 4000 $out > runs/beihao_probe/logs/${k}_${seed}.log 2>&1
    echo "$k $seed exit=$? wall_seconds=$(( $(date +%s) - start ))" >> runs/beihao_probe/logs/progress.txt
  done
done
echo ALL_DONE >> runs/beihao_probe/logs/progress.txt
