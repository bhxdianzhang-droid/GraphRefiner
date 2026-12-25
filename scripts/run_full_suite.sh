#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [ -f ".env" ]; then
    set -a
    source .env
    set +a
fi

PY="${GRAPHREFINER_PYTHON:-python3}"
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/src:${PYTHONPATH:-}"
mkdir -p logs results/evals figures checkpoints data

"$PY" -u scripts/load_datasets.py --dataset all --download-encoders 2>&1 | tee logs/load_datasets.log
"$PY" -u scripts/run_experiments.py --config configs/default.yaml --stage all 2>&1 | tee logs/run_experiments.log
"$PY" -u scripts/plot_figures.py --results-dir results --figures-dir figures 2>&1 | tee logs/plot_figures.log

echo "[$(date '+%Y-%m-%d %H:%M:%S')] All GraphRefiner evaluation stages completed."
