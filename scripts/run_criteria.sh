#!/usr/bin/env bash
# Grouping-criterion extension: Activity-Level and Diverse partitions,
# capacity-matched to the Soft-DTW partitions of completed v10 studies.
# Usage: bash scripts/run_criteria.sh <batch-id> [dataset=reference_batch ...]
set -uo pipefail
cd "$(dirname "$0")/.."
batch="results/runs/v10/${1:?batch id required}"; shift
pairs=("$@")
[ $# -eq 0 ] && pairs=(dominicks=main online_retail=main food_demand=main historicas=main uci_weekly=main)
declare -A env=([chronos2]=.venv-chronos [timesfm3]=.venv-chronos [toto313m]=.venv-toto [moirai11]=.venv-moirai)
mkdir -p "$batch/logs"
failures=0
for pair in "${pairs[@]}"; do
  dataset="${pair%%=*}"; reference="${pair#*=}"
  for model in chronos2 timesfm3 toto313m moirai11; do
    out="$batch/$model/$dataset"; log="$batch/logs/${model}_${dataset}.log"
    if [ -f "$out/status.json" ] && grep -q '"complete"' "$out/status.json"; then echo "[skip] $model/$dataset complete"; continue; fi
    echo "[run] $model/$dataset (reference $reference) — $log"
    if ! "${env[$model]}/bin/demand-forecast" criteria "$dataset" --model "$model" \
        --reference "results/runs/v10/$reference/$model/$dataset" --output "$out" > "$log" 2>&1; then
      echo "[failed] $model/$dataset"; failures=$((failures+1))
    fi
  done
done
.venv-toto/bin/demand-forecast criteria-collect "$batch"
echo "Criteria batch $batch finished with $failures failure(s)."
exit $((failures > 0))
