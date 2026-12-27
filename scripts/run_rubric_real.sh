#!/usr/bin/env bash
# Scores the Design A rubric run (thesis.analysis.rubric_real) with one Groq
# judge, across Groq's daily cap. Optionally waits first until another tmux
# session has ended, so two runs never share one model's daily quota.
#
#   scripts/run_rubric_real.sh openai/gpt-oss-20b@low full_judges_20b
#
# The score command exits 75 at the cap. Every answer is cached, so the next
# attempt repeats nothing. The wake_watchdog session ends the cooldown sleep
# after the laptop wakes.
set -u
cd ~/projects/thesis || exit 1
source .venv/bin/activate
set -a; source .env; set +a

model=$1
wait_for=${2:-}
cooldown=3600
echo "=== rubric runner for $model started $(date) ==="
if [ -n "$wait_for" ]; then
  echo "=== waiting for tmux session $wait_for to end ==="
  while tmux has-session -t "$wait_for" 2>/dev/null; do
    sleep 600
  done
  echo "=== $wait_for ended $(date) ==="
fi
while true; do
  echo "=== rubric attempt $(date) ==="
  python -m thesis.analysis.rubric_real score --judge-model "$model"
  code=$?
  python -m thesis.analysis.rubric_real report > /dev/null 2>&1
  if [ "$code" -eq 0 ]; then
    echo "=== rubric finished $(date) ==="
    break
  fi
  echo "=== rubric stopped with code $code; next try in ${cooldown}s ==="
  sleep "$cooldown"
done
