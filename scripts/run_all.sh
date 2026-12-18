#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
export PYTHONDONTWRITEBYTECODE=1
if [[ ! -x .venv-chronos/bin/python ]]; then
    if [[ " $* " == *" --dry-run "* || " $* " == *" --help "* ]]; then
        echo 'The controller environment is absent. Run this script with --install to bootstrap it.' >&2
        exit 1
    fi
    command -v uv >/dev/null || { echo 'Install uv before running this script.' >&2; exit 1; }
    uv venv --python 3.12 .venv-chronos
    uv pip install --python .venv-chronos/bin/python -r requirements/chronos2.lock \
        --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
    uv pip install --python .venv-chronos/bin/python -e . --no-deps
fi
exec .venv-chronos/bin/python -m demand_forecasting run-all "$@"
