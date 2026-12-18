#!/usr/bin/env bash
# Complete v10 (MAE) experiment: main study, grouping criteria and report.
# Re-running resumes the same batch. Pass --install the first time to create the environments.
# Each stage waits for free GPU memory and is retried after a failure (default: 6 attempts).
set -uo pipefail
cd "$(dirname "$0")/.."
min_free_mib="${MIN_FREE_MIB:-12000}"; attempts="${ATTEMPTS:-6}"; pause="${RETRY_SECONDS:-600}"
wait_gpu() {
    local free
    while free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "${free:-0}" -lt "$min_free_mib" ]; do
        echo "$(date -Is) waiting for GPU memory: ${free:-0} < ${min_free_mib} MiB free"; sleep 300
    done
}
stage() {
    local i
    for i in $(seq "$attempts"); do
        wait_gpu
        echo "$(date -Is) $* (attempt $i)"
        "$@" && return 0
        sleep "$pause"
    done
    echo "$(date -Is) failed after $attempts attempts: $*"; exit 1
}
main() {
    local resume=(); [ -f results/runs/v10/main/batch.json ] && resume=(--resume)
    bash scripts/run_all.sh --run-id main "${resume[@]}" "$@"
}
stage main "$@"
stage bash scripts/run_criteria.sh criteria
.venv-toto/bin/demand-forecast report
