#!/usr/bin/env bash
# Scores the full strict real-email benchmark with one Groq judge, task by
# task, across Groq's daily cap (100 requests a day per model).
#
#   scripts/run_full_real_judges.sh openai/gpt-oss-120b@low tone layer1
#   scripts/run_full_real_judges.sh openai/gpt-oss-20b@low tone
#
# The score command exits 75 at the cap. Every answer is cached, so the next
# attempt repeats nothing. After each attempt the cache-only report is
# rebuilt (docs/full_benchmark_judges.md). The wake_watchdog session ends the
# cooldown sleep after the laptop wakes.
set -u
cd ~/projects/thesis || exit 1
source .venv/bin/activate
set -a; source .env; set +a

model=$1; shift
cooldown=3600
echo "=== runner for $model started $(date) ==="
for task in "$@"; do
  while true; do
    echo "=== $task attempt $(date) ==="
    python -m thesis.analysis.judges_full_real score --task "$task" --judge-model "$model"
    code=$?
    python -m thesis.analysis.judges_full_real report > /dev/null 2>&1
    if [ "$code" -eq 0 ]; then
      echo "=== $task finished $(date) ==="
      break
    fi
    echo "=== $task stopped with code $code; next try in ${cooldown}s ==="
    sleep "$cooldown"
  done
done
echo "=== runner for $model finished $(date) ==="
