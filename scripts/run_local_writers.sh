#!/usr/bin/env bash
# Generate replies with local Ollama writers, one model at a time.
# Usage: bash scripts/run_local_writers.sh pilot|full MODEL [MODEL ...]
# pilot: 30 Design B replies per model.
# full: Design A (183), Design B (1,440), Design C (832), one draw each.
# Needs the capped Ollama server (see docs/additional_experiments.md).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

stage="$1"
shift
for model in "$@"; do
  slug="${model//[:.]/_}"
  echo "=== $(date -Is) $stage $model"
  if [[ "$stage" == pilot ]]; then
    python -m thesis.analysis.q1 --local "$model" --design full --limit 30       --progress-every 5 --out "data/interim/pilot_local_${slug}.parquet" \
      || echo "analysis skipped (pilot too small); replies were written"
  else
    python -m thesis.analysis.pairs --local "$model" --progress-every 20       --out "data/interim/pairs_${slug}.parquet"
    python -m thesis.analysis.q1 --local "$model" --design full --progress-every 50       --out "data/interim/q1_direction_grid_${slug}_full.parquet"
    python -m thesis.analysis.q1_personas --model "$model" --design pilot       --out "data/interim/q1_persona_grid_${slug}_pilot.parquet"
  fi
  echo "=== $(date -Is) done $model"
done
